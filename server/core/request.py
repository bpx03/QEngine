"""Request mapping shared by the OpenAI and Anthropic routes: field checks, reasoning effort and template
variables, structured output and tool_choice of a request, content parts and input errors."""
import json
import re

from starlette.requests import ClientDisconnect

from features import tool_choice
from features.grammar import GrammarError, schema_of
import formats
from qe_env import env_str


def logprob_params(body):
    """(logprobs, top_logprobs) of a chat request: None without logprobs, else the alternatives per token; a string:
    what is wrong with the fields."""
    lp, top = body.get("logprobs"), body.get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        return "logprobs must be a boolean"
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20:
            return f"top_logprobs must be an integer between 0 and 20, got {top!r}"
        if top and not lp:
            return "top_logprobs requires logprobs to be true"
    return (top or 0) if lp else None


def bad_param(body, stop_key, keys):
    """(field, message) of a request field that would fail on the scheduler thread, where an error can end other clients'
    replies too (Job.feed: all active jobs) or leave a started prefill behind (Job.begin_start). None: all fine. The
    conversions are the ones the engine call makes, so what worked before still does."""
    stop = body.get(stop_key)
    if stop is not None and not isinstance(stop, str) and not (isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
        return stop_key, f"{stop_key} must be a string or a list of strings"
    conv = {"temperature": None, "max_tokens": None, "max_completion_tokens": None,
            "top_p": float, "min_p": float, "presence_penalty": float, "frequency_penalty": float, "top_k": int, "seed": int}
    for k in keys:
        v = body.get(k)
        if v is None:
            continue
        if k == "temperature" or k.startswith("max_"):
            if isinstance(v, int) or (k == "temperature" and isinstance(v, float)):
                continue
            return k, f"{k} must be {'a number' if k == 'temperature' else 'an integer'}"
        try:
            conv[k](v)
        except (TypeError, ValueError, OverflowError):
            return k, f"{k} must be a number"
    return None


def reply_thinking(gen, ids, kw):
    """The reply starts in reasoning: what the template really rendered (`enable_thinking` null or 0 still opens <think>,
    the template's test is `is false`), as ThinkControl decides it. Without the tag tokens: the request's setting."""
    ti = getattr(gen, "think_ids", None)
    if ti is not None and ti.ok:
        return ti.open_at_end(ids, gen.im_start)
    return kw.get("enable_thinking", True)


# reasoning efforts qwen38_syssafe.jinja knows: 'high' renders as 'xhigh', 'medium' adds no instruction, and
# any other value (typos) renders as 'medium' (the model's own template raises instead); the server rewrites
# 'max' to 'xhigh' and 'minimal' to 'low' before rendering (think_budget.QWEN_RULES.client), and 'none' (the
# OpenAI "no reasoning" value, any case) to enable_thinking=false before any template sees it (template_kwargs)
KNOWN_EFFORTS = ("xhigh", "high", "medium", "low")
CLIENT_EFFORTS = ("max", "minimal")
NO_EFFORT = "none"


def is_no_effort(e, off=()):
    """The effort means "no reasoning" (OpenAI `none`, or a template's own thinking-off effort in `off`, e.g. Qwen4's
    `off`: EffortRules.off; case and surrounding blanks ignored)."""
    return isinstance(e, str) and (e.strip().lower() == NO_EFFORT or e.strip().lower() in off)


def effort_warning(effort, rules):
    """The start-up warning for a --reasoning-effort the served template does not know (None: known, or unset). Read
    from the template's probed EffortRules (review q4-fix174 L1: Qwen4 does not render unknown efforts as medium)."""
    if effort is None or is_no_effort(effort, rules.off):
        return None
    if effort in rules.levels or effort in rules.alias or effort in rules.client:
        return None
    if rules.other is not None:
        how = f"the server sends {rules.other} instead"
    elif rules.fallback is not None:
        how = f"the template renders it as {rules.fallback}"
    elif rules.refuses:
        how = "the template refuses it: every request without its own effort fails"
    else:
        how = "the template gets it as sent"
    return f"[server] warning: --reasoning-effort {effort!r} is not an effort of this chat template ({rules.describe()}): {how}"


def guard_budget(ids, budget, src):
    """(think budget, source) of a request whose turn the loop guard generates with reasoning on (prompt():
    guard["think"]): at most --loop-guard-think tokens; otherwise the request's own."""
    g = getattr(ids, "guard", None)
    if not g or not g.get("think"):
        return budget, src
    return (g["think"] if budget is None else min(budget, g["think"])), "loop_guard"


def model_effort(name):
    """QE_EFFORT_BY_MODEL="<model>=<effort>,..." (opt-in): requests that name such a model (llama-swap aliases of one
    server, e.g. qe-off=none, qe-low=low) think at that effort whatever they send; other names keep their own."""
    global _MODEL_EFFORT
    if _MODEL_EFFORT is None:
        _MODEL_EFFORT = {}
        for item in (env_str("QE_EFFORT_BY_MODEL") or "").split(","):
            k, _, v = item.partition("=")
            if k.strip() and v.strip():
                _MODEL_EFFORT[k.strip()] = v.strip().lower()
    return _MODEL_EFFORT.get(name) if isinstance(name, str) else None


_MODEL_EFFORT = None


def template_kwargs(body, default_think, default_effort=None, anthropic=False, off=()):
    """Template variables of a request. Effort: the request's chat_template_kwargs.reasoning_effort, else its
    top-level reasoning_effort (OpenAI field, also read on the Anthropic path), else reasoning.effort (OpenAI
    Responses / OpenRouter object, both paths), else (anthropic: /v1/messages) output_config.effort, else
    --reasoning-effort (default_effort; None = the template's own default, xhigh).
    A null value counts as not sent. enable_thinking: chat_template_kwargs.enable_thinking, else a top-level
    enable_thinking (a real bool only; issue #31), else --think.

    Effort `none` (any case, surrounding blanks ignored): thinking off, i.e. the variables of enable_thinking=false
    (reasoning_effort is dropped, so the prompt is byte for byte that of enable_thinking=false). A `none` the request
    sends (any of the fields above) wins over its own enable_thinking: true, as enable_thinking: false wins over an
    effort (any "off" wins). The server default `none` (--reasoning-effort) only sets the default: a request that
    turns thinking on itself (chat_template_kwargs.enable_thinking: true, thinking.type enabled / adaptive) thinks with
    the template's own default effort, one that names an effort thinks at that effort. `off`: the template's own
    thinking-off efforts (EffortRules.off, Qwen4 `off`), handled exactly as `none` (review q4-fix174 L1: a server
    default `off` no longer overrides a request that turns thinking on).

    reasoning.enabled (OpenRouter; true / false only) has the lowest precedence. false (= effort none) applies only when
    the request sends none of the fields above (no effort, no enable_thinking, no thinking.type); true turns thinking on
    over the server default (--think 0, --reasoning-effort none) unless the request turns it off itself, at the effort
    the request names, else the server's, else the template's own default."""
    me = model_effort(body.get("model"))
    if me is not None:  # (the model alias's effort wins: the template variable, the highest precedence below)
        body = dict(body, chat_template_kwargs=dict(body.get("chat_template_kwargs") or {}, reasoning_effort=me))
    kw = dict(body.get("chat_template_kwargs") or {})
    if kw.get("enable_thinking") is None:  # [kb-server] a null counts as not sent (server-small N2: it kept the default off)
        kw.pop("enable_thinking", None)
        if isinstance(body.get("enable_thinking"), bool):  # issue #31: the top-level form (only a real bool), was ignored
            kw["enable_thinking"] = body["enable_thinking"]
    th = body.get("thinking")
    th_type = th.get("type") if isinstance(th, dict) else None
    rs = body.get("reasoning")  # OpenAI Responses / OpenRouter: reasoning: {"effort": ..., "enabled": ...}
    rs = rs if isinstance(rs, dict) else {}
    oc = body.get("output_config")
    # OpenRouter reasoning.enabled (a real bool only), the lowest-precedence switch: false only when the request sends no
    # other thinking switch or effort (fields above); true unless the request turns thinking off itself (enable_thinking
    # false, thinking.type disabled, an effort none), with the effort the request names (OpenRouter clients send both)
    en = rs.get("enabled")
    efforts = [kw.get("reasoning_effort"), body.get("reasoning_effort"), rs.get("effort")]
    if anthropic and isinstance(oc, dict):
        efforts.append(oc.get("effort"))
    sent = kw.get("enable_thinking") is not None or th_type is not None or any(x is not None for x in efforts)
    asked_off = kw.get("enable_thinking") is False or th_type == "disabled" or any(is_no_effort(x, off) for x in efforts)
    en = en if isinstance(en, bool) and not (sent if en is False else asked_off) else None
    if th_type == "disabled":
        kw.setdefault("enable_thinking", False)
    from_request = True
    if kw.get("reasoning_effort") is None:
        kw.pop("reasoning_effort", None)
        eff = body.get("reasoning_effort")
        if eff is None:
            eff = rs.get("effort")
        if eff is None and anthropic and isinstance(oc, dict):
            eff = oc.get("effort")
        if eff is None:
            eff, from_request = default_effort, False
        if eff is not None:
            kw["reasoning_effort"] = eff
    if is_no_effort(kw.get("reasoning_effort"), off):
        del kw["reasoning_effort"]
        # (only a real bool is a switch: the template tests `is true` / `is false`, so 0 or "false" still think)
        asked_on = kw.get("enable_thinking") is True or th_type in ("enabled", "adaptive")
        if from_request or not asked_on:
            kw["enable_thinking"] = False
    if en is False:  # as effort none: the prompt of enable_thinking=false
        kw.pop("reasoning_effort", None)
        kw["enable_thinking"] = False
    elif en is True:  # on even under --think 0 / --reasoning-effort none (then at the template's own default effort)
        kw["enable_thinking"] = True
    kw.setdefault("enable_thinking", default_think)
    if env_str("QE_LOG_EFFORT"):  # (opt-in: which thinking setting each request resolved to)
        oc = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
        print(f"[effort] model {body.get('model')!r}: thinking {kw.get('enable_thinking')}, effort {kw.get('reasoning_effort')!r} "
              f"(request: output_config.effort {oc.get('effort')!r}, thinking {body.get('thinking')!r})", flush=True)
    return kw


# fields with which a client asks for reasoning, or for a budget of it (think_budget.budget_source), on /v1/messages; Claude Code sends none of them
OWN_REASONING = ("reasoning_effort", "reasoning", "enable_thinking", "thinking_budget", "thinking_token_budget", "max_thinking_tokens", "custom_params", "chat_template_kwargs")
CLAUDE_CODE_USER = re.compile(r"user_\w*_account_[\w-]*_session_[0-9a-f-]{8,}")


def of_claude_code(body):
    """metadata.user_id as Claude Code sends it: JSON with a session_id, in older versions user_..._account_..._session_..."""
    meta = body.get("metadata")
    uid = meta.get("user_id") if isinstance(meta, dict) else None
    if not isinstance(uid, str) or len(uid) > 1000:  # (Claude Code's has under 300 characters; the pattern below takes long on a long one made for it)
        return False
    try:
        d = json.loads(uid)
    except (ValueError, RecursionError):
        return CLAUDE_CODE_USER.fullmatch(uid) is not None
    return isinstance(d, dict) and bool(d.get("session_id"))


def anthropic_kwargs(body, think, effort, rules, side):
    """The template variables of a request on /v1/messages; side: the format's SIDE_EFFORT"""
    kw = template_kwargs(body, think, effort, anthropic=True, off=rules.off)
    return rules.client_effort(side_effort(body, kw) if side else kw)


def side_effort(body, kw):
    """[srv-side-effort] QE_SIDE_EFFORT (default low; 0 or off: the session's): the effort of a request on /v1/messages that is no agent's turn and does not
    ask for reasoning: one user message, no tools, no `thinking` field, from Claude Code (metadata.user_id). It reads a web page
    and names a session like that, at the effort of the session; the reasoning is never shown to anybody (its conversations send
    `thinking`, also without tools). From another client it may be the first turn of a chat: the effort stands in front of the first message, so the second
    turn, at its own effort, would read all of it again. A request that asks for reasoning in any other way keeps its own
    (OWN_REASONING, a model name of QE_EFFORT_BY_MODEL), but for output_config.effort: there Claude Code sends the session's."""
    e = (env_str("QE_SIDE_EFFORT") or "low").strip().lower()
    if (e not in KNOWN_EFFORTS + CLIENT_EFFORTS or body.get("tools") or body.get("thinking") is not None or len(body.get("messages") or ()) != 1
            or any(body.get(k) not in (None, {}) for k in OWN_REASONING) or kw.get("enable_thinking") is False
            or model_effort(body.get("model")) is not None or not of_claude_code(body)):
        return kw
    return dict(kw, reasoning_effort=e)


def reasoning_excluded(body):
    """OpenRouter reasoning.exclude: true: the model reasons as usual (same prompt, same budget, reasoning tokens in
    usage), the reply carries no reasoning_content (/v1/chat/completions; streamed reasoning deltas are dropped)."""
    rs = body.get("reasoning")
    return isinstance(rs, dict) and rs.get("exclude") is True


def structured(gen, body, kw):
    """Grammar of a structured-output request (None if unconstrained). The grammar applies from
    the first generated token, so such requests run without thinking (enable_thinking=false), unless the format says otherwise."""
    schema = schema_of(body)
    if schema is None:
        return None
    if gen.grammars is None:
        why = getattr(gen.engine, "refused", {}).get("grammar")
        raise GrammarError(why or "structured output is not supported by this engine (no grammar C API)")
    formats.active().schema_kw(kw, schema, body)  # (most formats: no thinking)
    c = gen.grammars.matcher(schema)
    # [srv-gptoss] gpt-oss: its analysis first (free), then the final header, then the schema's body (forcing the
    # final header at once broke the JSON on the GPU: city " Warsaw\xa0?...")
    formats.active().structured(gen.tok, c)
    return c


def tool_choice_of(gen, body, tools, grammar):
    """The tool_choice of a request for its job (params["tool_choice"]; None: auto, nothing to enforce). Raises
    tool_choice.ToolChoiceError (HTTP 400). With the grammar tier the job masks the reply (server/tool_choice.py);
    without it `none` ends the reply at its first tool call ("cut") and a required / named choice is not enforced
    (one log line at the first such request). A structured-output request (response_format) cannot also force a call;
    its JSON grammar already allows no tool call, so `none` needs nothing more."""
    spec = tool_choice.parse(body.get("tool_choice"), tools)
    if spec is None:
        return None
    if grammar is not None:
        if spec["mode"] == tool_choice.REQUIRED:
            raise tool_choice.ToolChoiceError("a tool_choice that forces a call cannot be combined with structured "
                                              "output (response_format / output_format)")
        return None
    if gen.tool_tier is not None:
        return spec
    if spec["mode"] == tool_choice.NONE:
        return dict(spec, cut=True)
    gen.tool_choice_noted = True  # (logged once by the feature table: ParamNotes)
    return None


class InputError(ValueError):
    """A request input the server cannot use (unreadable image, unsupported content part): HTTP 400."""
    status, etype = 400, "invalid_request_error"


class VisionDown(InputError):
    """[i127-vision-oom] the vision encoder failed on the device and is unavailable for now (vision.VisionUnavailable):
    a server error, HTTP 503 (a client or gateway may retry; with --replicas the router sends images elsewhere)."""
    status, etype = 503, "server_error"


UNSUPPORTED_PARTS = {"video_url": "video", "video": "video", "input_video": "video", "input_audio": "audio",
                     "audio_url": "audio", "audio": "audio"}
# documents / files (e.g. a PDF an agent read): a text note instead of an error, so that a conversation that
# carries one in its history goes on
OMITTED_PARTS = {"file", "document", "input_file"}
OMITTED_NOTE = "[document omitted: this server reads only text and images]"


def image_part(p):
    """OpenAI / Anthropic image content part -> {"type": "image", "_src": url or base64} or None."""
    if not isinstance(p, dict):
        return None
    t = p.get("type")
    if t == "image_url":
        u = p.get("image_url")
        return {"type": "image", "_src": u.get("url") if isinstance(u, dict) else u}
    if t == "image":
        s = p.get("source")
        if isinstance(s, dict):  # Anthropic
            return {"type": "image", "_src": s.get("data") if s.get("type") == "base64" else s.get("url")}
        if isinstance(p.get("image"), str):
            return {"type": "image", "_src": p["image"]}
    return None


def video_part(p):
    """OpenAI (vLLM's form) / Anthropic-like video part -> {"type": "video", "_src": url or base64, "fps", "max_frames": of the request or None,
    "_as": its type} or None. Generator.prompt refuses it where the model takes no video."""
    if not isinstance(p, dict) or UNSUPPORTED_PARTS.get(p.get("type")) != "video":
        return None
    v = p.get("video_url") if p["type"] == "video_url" else p.get("source") if isinstance(p.get("source"), dict) else p.get("video") or p.get("input_video")
    src = v if isinstance(v, str) else (v.get("url") or v.get("data")) if isinstance(v, dict) else None
    if not isinstance(src, str) or not src:
        return None
    how = {k: x for k in ("fps", "max_frames") for x in [v.get(k) if isinstance(v, dict) else None, p.get(k)] if isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < 1e6}
    return {"type": "video", "_src": src, "_as": p["type"], "fps": how.get("fps"), "max_frames": int(how["max_frames"]) if "max_frames" in how else None}


def no_video(kind, why=""):
    """why: what the server is missing for a model that takes videos"""
    return InputError(f"video input is not available (content part type {kind!r}): {why}" if why else
                      f"video input is not supported (content part type {kind!r}); only text and images")


def no_part(kind, what="part"):
    """An audio part, or a video part without anything in it"""
    return InputError(f"a video without a url or data (content {what} type {kind!r})" if UNSUPPORTED_PARTS[kind] == "video" else
                      f"{UNSUPPORTED_PARTS[kind]} input is not supported (content {what} type {kind!r}); only text, images and, on models that take them, videos")


def content_parts(parts):
    """Content list -> plain string if it has no images or videos, else [text / image / video parts]."""
    out = []
    for p in parts or []:
        if video_part(p):
            out.append(video_part(p))
            continue
        if isinstance(p, dict) and p.get("type") in UNSUPPORTED_PARTS:
            raise no_part(p["type"])
        if isinstance(p, dict) and p.get("type") in OMITTED_PARTS:
            out.append({"type": "text", "text": OMITTED_NOTE})
            continue
        im = image_part(p)
        if im and im["_src"]:
            out.append(im)
        elif isinstance(p, dict) and p.get("type") == "text":
            out.append({"type": "text", "text": p.get("text", "")})
    if not any(p["type"] in ("image", "video") for p in out):
        return "".join(p["text"] for p in out)
    return out


def _parts_error(where, c, anthropic):
    """The error of a content value (None: fine): a string, or a list of parts whose text fields are strings
    (Anthropic: every block an object; OpenAI also takes null, and skips list items that are no object, as before)."""
    if c is None and not anthropic:
        return None
    if isinstance(c, str):
        return None
    if not isinstance(c, list):
        return f"{where} must be a string or a list of content {'blocks' if anthropic else 'parts'}"
    for k, b in enumerate(c):
        if not isinstance(b, dict):
            if anthropic:
                return f"{where}[{k}] must be an object"
            continue  # (OpenAI parts that are no object are skipped, as before)
        f = {"text": "text", "thinking": "thinking"}.get(b.get("type"))  # (other parts: their text is not read)
        if f and f in b and not isinstance(b[f], str):
            return f"{where}[{k}].{f} must be a string"
        if b.get("type") == "tool_use" and b.get("input") and not isinstance(b["input"], dict):  # (falsy: {} as before)
            return f"{where}[{k}].input must be an object"
        if b.get("type") == "tool_use" and b.get("name") is not None and not isinstance(b["name"], str):
            return f"{where}[{k}].name must be a string"
        if b.get("type") == "tool_result" and b.get("content") is not None:
            e = _parts_error(f"{where}[{k}].content", b["content"], False)
            if e:
                return e
    return None


class NotJson(str):
    """Stands for a request body that is no JSON: why"""


async def json_body(req):
    """The JSON value of a request's body. One that is no JSON: NotJson, which request_shape_error answers with HTTP 400 in each API's own form"""
    try:
        return await req.json()
    except ValueError as ex:  # (JSONDecodeError, UnicodeDecodeError: they name the place, never the text)
        return NotJson(f"the request body is not valid JSON: {ex}")
    except RecursionError:
        return NotJson("the request body is not valid JSON: nested too deeply")
    except ClientDisconnect:  # (nobody reads the answer: only no traceback in the log)
        return NotJson("the client left while it sent the request body: no valid JSON")


def request_shape_error(body, anthropic=False):
    """(param, message) for a request whose fields have the wrong JSON types (HTTP 400 invalid_request_error instead of
    an exception in the message conversion or the template: a 500), None: fine. Checks only what the conversion reads;
    values that worked before still do (review PR-500)."""
    if isinstance(body, NotJson):
        return None, str(body)
    if not isinstance(body, dict):
        return None, "the request body must be a JSON object"
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return "messages", "messages is required and must be a list of messages"
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return "messages", f"messages[{i}] must be an object"
        if not isinstance(m.get("role"), str):
            return "messages", f"messages[{i}].role must be a string"
        if anthropic or "content" in m:
            e = _parts_error(f"messages[{i}].content", m.get("content"), anthropic)
            if e:
                return "messages", e
        tc = m.get("tool_calls")
        if not anthropic and tc is not None:
            if not isinstance(tc, list):
                return "messages", f"messages[{i}].tool_calls must be a list"
            for k, c in enumerate(tc):
                f = c.get("function", {}) if isinstance(c, dict) else None
                if not isinstance(f, dict):
                    return "messages", f"messages[{i}].tool_calls[{k}] must be an object with a function object"
                if f.get("name") is not None and not isinstance(f["name"], str):
                    return "messages", f"messages[{i}].tool_calls[{k}].function.name must be a string"
                if f.get("arguments") is not None and not isinstance(f["arguments"], (str, dict)):
                    return "messages", f"messages[{i}].tool_calls[{k}].function.arguments must be a string or an object"
    tools = body.get("tools")
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        return "tools", "tools must be a list of objects"
    ck = body.get("chat_template_kwargs")
    if ck is not None and not isinstance(ck, dict):
        return "chat_template_kwargs", "chat_template_kwargs must be an object"
    clash = sorted(set(ck or ()) & {"messages", "tools", "add_generation_prompt"})
    if clash:  # (the server sets these template variables itself)
        return "chat_template_kwargs", f"chat_template_kwargs may not set {', '.join(clash)}"
    if anthropic:
        sy = body.get("system")
        if sy is not None and not isinstance(sy, str):
            e = _parts_error("system", sy, True)
            if e:
                return "system", e
    return None
