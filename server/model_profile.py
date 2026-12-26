"""Model family detection and per-model server defaults (Qwen3.8-27B vs Qwen3.8-Flash-Next).

Everything the server needs to know about the model that is not the engine's business: tokenizer
(with the right pre-tokenizer), end-of-turn ids, recommended sampling, served name, MTP drafts,
the engine library and the chat-history cleanups that are on by default for the model.
"""
import json
import os

from core.history import once

# Qwen/Qwen3.8-Flash-Next tokenizer.json (HF, 2026-10): the same vocab / merges / added tokens /
# normalizer as Qwen3.8-27B, but combining marks (\p{M}) join the letters before them. The
# Intel AutoRound checkpoint (and so our converted QE-INT4 directory) ships the 27B tokenizer.json
# instead (sha256 06b95093...), which splits e.g. Devanagari / Thai words at every vowel sign:
# different ids than the model was trained on. Patched here when loading a Flash-Next model.
FLASH_PRETOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split",
         "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                              " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
    ],
}
FLASH_DECODER = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}

# Sampling recommended by the Qwen3.8-27B and Qwen3.8-Flash-Next model cards (the same values on both), per mode
CARD_SAMPLING = {
    True: dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),   # thinking
    False: dict(temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5),  # instruct (non-thinking)
}

FAMILIES = {
    # 27B defaults are the ones the server always had (unchanged)
    "qwen38-27b": dict(
        served_name="qwen3.8-27b-qengine", mtp_k=7, split="",
        lib="build/libqengine.so", vision=True, prefill_chunk_idle=0,
        drop_empty_turns=False,   # HF #50 cleanup: off (would change 27B prompts)
        merge_system=False,       # server-side merge of leading system messages (syssafe does it)
    ),
    "glm53-flash": dict(
        served_name="glm-5.3-flash-qengine",
        temperature=None,         # generation_config.json (the engine samples: T / top_p / top_k / min_p / seed per slot)
        mtp_k=3,                  # MTP chain k=3 since round 13 (tau 0.10 + EFF: Maya-like k=2 104.8 -> k=3 104.3, listing 114.5 -> 122.6, std +1..15 %)
        split="", lib="build/libqglm.so", vision=False, prefill_chunk_idle=0,
        drop_empty_turns=False, merge_system=False,
        tool_format="glm",        # <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
        # default checkpoint of --model glm: the QEngine INT4 quant (hf_repo) downloaded to models/; QE_GLM_MODEL
        # overrides
        default_dir="models/GLM-5.3-Flash-INT4-QEngine",
        hf_repo="bpx03/GLM-5.3-Flash-INT4-QEngine",  # the upload package (not uploaded yet: the user's OK)
        own_template=True,        # the model's chat_template.jinja (reasoning_effort low / high / max)
    ),
    # [shared-srv] DeepSeek-V4.1-Flash from a GGUF split set (e.g. Maya-S) on the DSV4 engine: a single-sequence engine
    # behind the slot interface through its adapter (server/dsv4_engine.py); prompt format dsv4_chat.py, DSML tool calls.
    # Extension point: another engine family (gpt-oss, harmony) names its adapter / renderer / tool_format the same way
    "dsv4": dict(
        served_name="deepseek-v4.1-flash-qengine",
        mtp_k=5,                  # DSpark drafts per pass (at most 5; the engine plans them itself)
        split="", lib="build_dsv4/libqdsv4.so", vision=False, prefill_chunk_idle=0,
        drop_empty_turns=False, merge_system=False,
        tool_format="dsml",       # "\n\n<｜DSML｜ calls>" blocks (dsv4_chat.parse_completion)
        think_close="",           # the forced think close writes "</think>" alone: dsv4_chat renders reasoning + "</think>" + content
        adapter="dsv4_engine:Dsv4Engine",
        renderer="dsv4",          # dsv4_chat.encode instead of a jinja template
        prefill_chunk=10240,      # the engine's prefill pass (2,048-token chunks cost -20 / -10 % aggregate at c = 4 / 8)
        # [dsv4-rel8-ctxdef] without --max-ctx: 262144 with both context reservations (user 11-19). The lazy one (peer
        # access between every pair) holds memory for the base context only, the rest is lent by the expert pool on
        # demand; the static one maps every position at load (fewer experts in VRAM). An explicit --max-ctx always wins
        max_ctx="auto", max_ctx_lazy=262144, max_ctx_static=262144,
        prefill_turns="slices",   # a prompt chunk, then one 16-pass slice per decoding request (dsv4_app's turns)
        stats_file="~/.cache/qengine/stats-dsv4.json",
    ),
    # [srv-gptoss] gpt-oss-120B (src/models/gptoss, harmony format): the engine implements server/qe_capi.h itself (no adapter);
    # the model's own chat template renders, server/formats/harmony.py parses the reply (channels, tool calls)
    "gptoss": dict(
        served_name="gpt-oss-120b-qengine",
        mtp_k=1,                  # (the C API takes k and ignores it: greedy replies draft by prompt lookup, GPTOSS_LOOKUP)
        split="", lib="build_gptoss/libqgptoss.so", vision=False,
        # [gptoss-pf90-idle] a prompt alone on the server: one engine chunk (10,240 rows, 3 staggered lanes) per call
        # instead of --prefill-chunk 2048 (2 lanes of 1,024: fixed costs per lane, attention grid of 1.2 waves at depth);
        # server (club bench.sh) 10K 9.7K -> 13.1K tok/s, 90K 3.7K -> 4.6K tok/s (TTFT ~24 -> 19 s). Busy or a request
        # waiting: 2048 as before; idle, a cut-in / cancel waits for the call in flight (<= ~3.5 s at 90K depth)
        prefill_chunk_idle=10240,
        drop_empty_turns=False, merge_system=False,
        tool_format="harmony",
        own_template=True,        # chat_template.jinja (Reasoning: low / medium / high, the functions namespace)
        seg_mark="<|start|>",     # encode() splits the prompt at this atomic token
        no_effort="low",          # gpt-oss always reasons: effort none = the lowest level (open decision, design 9.2 (5))
    ),
    # [ink-srv-capi] Inkling 2 Mini on one card (src/models/inkling, build_srv/libqinkling.so: the engine implements
    # server/qe_capi.h itself); the model's own chat template renders (reasoning_effort, tools), server/formats/inkling.py parses
    # the reply (content_thinking / content_text / content_invoke_tool_json messages)
    "inkling": dict(
        served_name="inkling-2-mini-qengine",
        mtp_k=7,                  # (the C API takes k and ignores it: the DSpark drafter plans its rows per slot, INK_BPOL)
        split="", lib="build_srv/libqinkling.so", vision=False,
        # [ink-srv-gap] a prompt alone on the server: 10,240-row calls (the engine chunks them itself, one cut tail per
        # call) instead of --prefill-chunk 2048 (each 2,048-row call paid its own 1,024-row exact tail: 120K 4,625 tok/s
        # vs the engine's 5,551 in one call); busy or a request waiting: 2048 as before
        prefill_chunk_idle=10240,
        drop_empty_turns=False, merge_system=False,
        tool_format="inkling",
        own_template=True,        # chat_template.jinja (reasoning_effort none .. max or a number, tool_declare)
        seg_mark="<|end_message|>",   # encode() splits the prompt at this atomic token (an agent has one user message and hundreds of others)
        # [ink-ctx-cap] without --max-ctx: the model's own limit (config model_max_length, 1,048,576; no RoPE, nothing to
        # scale); the engine serves what its KV pool holds (one start-up 'context:' line), one conversation may use the
        # whole pool (idle slots go to the RAM store, busy ones keep their reply room)
        max_ctx="model",
    ),
    # Mistral 5 Nano (src/models/mistral5) from the vendor's checkpoint: params.json + tekken.json, no config.json, no chat
    # template. server/formats/mistral.py renders the prompt and parses the reply, server/formats/tekken.py reads the tokenizer
    "mistral5": dict(
        served_name="mistral-5-nano-qengine",
        mtp_k=5,                  # the most MTP drafts per step; the engine picks the number itself
        split="", lib="build_mistral5/libqmistral5.so", vision=True, prefill_chunk_idle=8192,  # the engine's chunk
        prefill_chunk=8192, prefill_share_min=0.10,   # also while replies run: a chunk goes over the whole history, whatever its rows (agents on long conversations, m5-queue)
        libs={1: "build_mistral5_1/libqmistral5.so", 2: "build_mistral5_2/libqmistral5.so", 4: "build_mistral5_4/libqmistral5.so"},   # QE_DEVICES with one, two or four cards: a build of its own (NG=1, NG=2, NG=4 src/models/mistral5/build.sh)
        drop_empty_turns=False, merge_system=False,
        tool_format="mistral",
        seg_mark="</s>",          # encode() splits the prompt here: one segment per reply of the history
        seg_cut=("[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"),   # and behind the last of these atomic tokens in a segment, in front of the reply
        max_ctx="cap",            # the model ends at 1,048,576 tokens; the default stays 262144
        read_ahead=True,          # core/read_ahead.py: the last system parts are read again after a start
    ),
    # Muse Glimmer 1.5 30B (src/models/glimmer) from the vendor's INT4 checkpoint; the model's own chat template renders,
    # server/formats/glimmer.py parses the reply (messages with a recipient: to=self / commentary / user / a tool)
    "glimmer": dict(
        served_name="muse-glimmer-1.5-30b-qengine",
        mtp_k=7,                  # the most drafts of a step with token masks (8 mask rows); free steps: DFlash2 plans its own
        split="", lib="build_glimmer/libqglimmer.so",
        vision=True, vision_on=1,  # (the tower is in the engine and takes no memory before the first image)
        prefill_chunk_idle=8192, prefill_chunk=1024,   # beside replies, one card: 0.45 s behind 70K tokens; 512 make agents' turns 4 % longer, 2,048 nothing shorter
        by_cards={2: dict(prefill_chunk=2048, prefill_share_min=0.10), 3: dict(prefill_chunk=2048, prefill_share_min=0.10)},   # more prompts wait than replies run: reading gets more than half of the time
        drop_empty_turns=False, merge_system=False,
        tool_format="glimmer",
        own_template=True,        # chat_template.jinja (reasoning_effort low .. xhigh, response_format, current_date)
        seg_mark="<|eot|>",       # encode() splits the prompt here: one segment per turn
        seg_cut=("<|start|>assistant",), seg_opens=True,   # and behind the head of an assistant turn: the reply, all its messages, is a segment of its own
        max_ctx="cap",            # the model ends at 1,048,576 tokens; the default stays 262144
    ),
    "qwen38-flash-next": dict(
        served_name="qwen3.8-flash-next-qengine",
        mtp_k=3,                  # best k 2..4 at c=1 (measured)
        split="176,160,176",      # expert groups per card (the middle card, often the desktop one, less)
        lib="build/libqflash.so", vision=True,
        prefill_chunk_idle=4096,  # a prompt alone on the server: the engine's big batch (prefill-r3)
        preempt_max=8192,         # tool results up to 8K join the shared prefill batches at once
        drop_empty_turns=True, merge_system=True,
    ),
}


# [qwen4-35b] overrides of the Flash family for Qwen4-35B-A3B: one card by default (the model fits one 24 GB card),
# equal expert groups on 2 cards, the model's own template
Q35_DEFAULTS = dict(served_name="qwen4-35b-a3b-qengine", lib="build/libqflash_q35.so", split="", own_template=True,
                    vision=True,  # [q35-vision] the Qwen ViT on demand (server/features/vision.py)
                    mtp_k=2,  # [q35-conf] 1 card: k=2 with the trunk-hidden chain beats k=3 and the confidence chain
                    # [loop-guards-def] only Qwen4 ever looped (user 2026-12-21): both loop guards are on by default here alone
                    # (as in 2.5.0); every other model starts with them off (core/args.py resolve_model_args)
                    think_loop_guard=True, loop_guard_turns=3)

# Standalone Qwen3.8-Flash-Next W8A16 + zero-FP8 INT8 KV engine (src/models/qfn_w8 -> build/libqflash_w8.so):
# activated automatically when a qwen4_exp checkpoint carries qfn-int8-manifest.json, leaving W4A16 on libqflash.so untouched.
QFN_W8_DEFAULTS = dict(served_name="qwen3.8-flash-next-w8a16", lib="build/libqflash_w8.so", split="")


class Profile:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.gguf = None
        try:   # [shared-srv] a DSV4 GGUF split set (the DSV4 modules are not in the public export: then never)
            import dsv4_gguf
            if dsv4_gguf.is_dsv4_dir(model_dir):
                self.gguf = dsv4_gguf
        except ImportError:
            pass
        if self.gguf is not None:
            kv = self.gguf.read_kv(self.gguf.first_file(model_dir))
            self.model_type, self.family = "deepseek_v4_gguf", "dsv4"
            self.vocab_size = len(kv.get("tokenizer.ggml.tokens") or []) or None
            self.max_position, self.mtp_layers = None, 0
            self.gen = {"temperature": kv.get("general.sampling.temp"), "top_p": kv.get("general.sampling.top_p")}
            eos = kv.get("tokenizer.ggml.eos_token_id")
            self.eos_ids = [int(eos)] if eos is not None else [1]
            self.defaults = dict(FAMILIES[self.family])
            return
        self.tekken = None
        if is_mistral5_dir(model_dir):
            from formats import tekken
            self.tekken = tekken
            par = _load(os.path.join(model_dir, "params.json"))
            self.model_type, self.family, self.q35 = "mistral5", "mistral5", False
            self.vocab_size, self.max_position = par.get("vocab_size"), par.get("max_position_embeddings")
            self.mtp_layers = (par.get("mtp") or {}).get("n_layers") or 0
            self.gen, self.eos_ids = {}, [2]  # </s>
            self.defaults = dict(FAMILIES[self.family])
            return
        cfg = _load(os.path.join(model_dir, "config.json"))
        text = cfg.get("text_config") or cfg
        self.model_type = cfg.get("model_type") or text.get("model_type") or ""
        self.family = ("qwen38-flash-next" if self.model_type.startswith("qwen4_exp") else
                       "glm53-flash" if self.model_type.startswith("glm5_next") else
                       "gptoss" if self.model_type == "gpt_oss" else
                       "inkling" if self.model_type.startswith("inkling2") else
                       "glimmer" if self.model_type.startswith("muse_glimmer") else "qwen38-27b")
        # [qwen4-35b] Qwen4-35B-A3B (qwen4_moe): the Flash-Next engine compiled with its dims (libqflash_q35.so); the
        # Flash family's server behaviour, its own library, name, card split and chat template (reasoning efforts
        # xhigh / high / low / off, a system line per effort)
        self.q35 = self.model_type.startswith("qwen4_moe")
        if self.q35:
            self.family = "qwen38-flash-next"
        self.qfn_w8 = (self.family == "qwen38-flash-next" and not self.q35 and
                       os.path.isfile(os.path.join(model_dir, "qfn-int8-manifest.json")))
        self.vocab_size = text.get("vocab_size")
        # (Inkling: model_max_length, 1,048,576; the server default context of that family, [ink-ctx-cap])
        self.max_position = text.get("max_position_embeddings") or text.get("model_max_length")
        self.mtp_layers = text.get("mtp_num_hidden_layers") or 0
        self.gen = _load(os.path.join(model_dir, "generation_config.json"))
        eos = self.gen.get("eos_token_id", text.get("eos_token_id"))
        self.eos_ids = sorted(set(eos if isinstance(eos, list) else [eos] if eos is not None else []))
        self.defaults = dict(FAMILIES[self.family])
        if self.q35:
            self.defaults.update(Q35_DEFAULTS)
            # [q4int2-merge] checkpoint B (GPTQ dense trunk INT4) is served under its own name next to checkpoint A
            qq = cfg.get("qengine_quant") or {}
            if qq.get("dense_gptq_int4_trunk") or qq.get("dense_rtn_int4_trunk"):  # ([q4int2-review L9] RTN too)
                self.defaults["served_name"] = Q35_DEFAULTS["served_name"] + "-int4"
        elif self.qfn_w8:
            self.defaults.update(QFN_W8_DEFAULTS)

    @property
    def is_glm(self):
        return self.family == "glm53-flash"

    @property
    def is_gptoss(self):
        return self.family == "gptoss"

    @property
    def is_inkling(self):
        return self.family == "inkling"

    @property
    def is_mistral5(self):
        return self.family == "mistral5"

    @property
    def is_glimmer(self):
        return self.family == "glimmer"

    @property
    def is_dsv4(self):
        return self.family == "dsv4"

    @property
    def is_flash(self):
        return self.family == "qwen38-flash-next"

    def sampling(self, thinking, temperature=None, top_p=None, top_k=None, min_p=None, presence_penalty=None):
        """Server defaults of one mode for requests without them: command line > the model card's for this mode. An
        explicit 0 is a value (top_k 0: no top-k cut; top_p 0: greedy, Job.begin_start); only None takes the default."""
        c = CARD_SAMPLING[bool(thinking)]
        if self.family == "gptoss":   # OpenAI's recommendation for gpt-oss (generation_config.json has no values)
            t0, p0 = self.gen.get("temperature"), self.gen.get("top_p")
            return {"temperature": float(temperature if temperature is not None else (t0 if t0 is not None else 1.0)),
                    "top_p": float(top_p if top_p is not None else (p0 if p0 is not None else 1.0)),
                    "top_k": int(top_k if top_k is not None else 0), "min_p": float(min_p if min_p is not None else 0.0),
                    "presence_penalty": float(presence_penalty if presence_penalty is not None else 0.0)}
        if self.family == "mistral5":   # the model card; the vendor warns that a lower top_p makes endless replies more likely
            c = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.0)
        if self.family == "glimmer":   # generation_config.json, the same values as the model card
            c = {**dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0),
                 **{k: v for k, v in self.gen.items() if k in ("temperature", "top_p", "top_k") and v is not None}}
        if self.family == "inkling":   # generation_config.json (temperature 1.0; no top_p / top_k: the engine's own sampler)
            t0, p0 = self.gen.get("temperature"), self.gen.get("top_p")
            return {"temperature": float(temperature if temperature is not None else (t0 if t0 is not None else 1.0)),
                    "top_p": float(top_p if top_p is not None else (p0 if p0 is not None else 1.0)),
                    "top_k": int(top_k if top_k is not None else 0), "min_p": float(min_p if min_p is not None else 0.0),
                    "presence_penalty": float(presence_penalty if presence_penalty is not None else 0.0)}
        if self.family == "dsv4":   # the GGUF's general.sampling.* (dsv4_app's defaults), else 1.0; the engine sampler: top_k 0 = 64
            t0, p0 = self.gen.get("temperature"), self.gen.get("top_p")
            return {"temperature": float(temperature if temperature is not None else (t0 if t0 is not None else 1.0)),
                    "top_p": float(top_p if top_p is not None else (p0 if p0 is not None else 1.0)),
                    "top_k": int(top_k if top_k is not None else 0), "min_p": float(min_p if min_p is not None else 0.0),
                    "presence_penalty": float(presence_penalty if presence_penalty is not None else 0.0)}
        return {"temperature": float(temperature if temperature is not None else c["temperature"]),
                "top_p": float(top_p if top_p is not None else c["top_p"]),
                "top_k": int(top_k if top_k is not None else c["top_k"]),
                "min_p": float(min_p if min_p is not None else c["min_p"]),
                "presence_penalty": float(presence_penalty if presence_penalty is not None else c["presence_penalty"])}

    def tokenizer_json(self, override=None):
        """(tokenizer.json text, note): the model's file (or `override`) without truncation / padding, with the
        Flash-Next pre-tokenizer when the file has the 27B one. (Some finetunes ship `"truncation": {"max_length":
        4096}` (Swift-1.5 27B): every longer prompt would be cut silently.)"""
        path = override or os.path.join(self.model_dir, "tokenizer.json")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        tj = json.loads(text)
        notes = []
        if tj.get("truncation") or tj.get("padding"):
            tj["truncation"] = tj["padding"] = None
            notes.append("truncation / padding off")
        if self.is_flash and not override and (tj.get("pre_tokenizer") != FLASH_PRETOKENIZER
                                                or tj.get("decoder") != FLASH_DECODER):
            tj["pre_tokenizer"] = FLASH_PRETOKENIZER
            tj["decoder"] = FLASH_DECODER
            notes.append("pre-tokenizer patched")
        if not notes:
            return text, path
        return json.dumps(tj, ensure_ascii=False), path + " (" + ", ".join(notes) + ")"

    def tokenizer(self, override=None):
        if self.gguf is not None and not override:   # [shared-srv] built from the GGUF metadata (cached JSON)
            tok, text, _kv = self.gguf.load_tokenizer(self.model_dir, os.environ.get("QE_DSV4_CACHE_DIR") or None)
            return tok, text, "from the GGUF metadata"
        from tokenizers import Tokenizer
        if getattr(self, "tekken", None) is not None and not override:
            text, note = self.tekken.tokenizer_json(os.path.join(self.model_dir, self.tekken.FILE))
        else:
            text, note = self.tokenizer_json(override)
        return Tokenizer.from_str(text), text, note


def is_mistral5_dir(model_dir):
    """The vendor's Mistral 5 layout: params.json (with the GDP layers, which no other family has) and tekken.json"""
    return os.path.exists(os.path.join(model_dir or "", "tekken.json")) and \
        isinstance(_load(os.path.join(model_dir, "params.json")).get("gdp"), dict)


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ----------------------------------------------------------------------------- history cleanup


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return "" if c is None else str(c)


def drop_empty_turns(messages):
    """HF Qwen3.8-Flash-Next #50: an earlier assistant turn with nothing but reasoning (no text,
    no tool call) in the history makes the model end later turns empty ("No response requested."
    after tool results; 3/40 -> 0/40 with this). Drops such turns except the last message.
    Returns (messages, dropped count)."""
    out, n = [], 0
    last = len(messages) - 1
    for i, m in enumerate(messages):
        if (i < last and m.get("role") == "assistant" and not m.get("tool_calls")
                and not _text(m.get("content")).strip()):
            n += 1
            continue
        out.append(m)
    return out, n


class DroppedTurnLog:
    """The HF #50 cleanup's log line, once per conversation: a client resends the same reasoning-only turns with
    every request of a long conversation, and a line per request reads like an error. Logs a conversation again
    only when its count grows; counts for /api/stats. key: the conversation's identity (the agent tracker's
    conversation id, else a hash of its root)."""

    def __init__(self, cap=1024):
        import collections
        import threading
        self.seen, self.cap, self.lock = collections.OrderedDict(), cap, threading.Lock()
        self.counts = {"requests": 0, "turns": 0, "logged": 0}

    def note(self, key, n):
        """n reasoning-only turns left out of this request's prompt: the count seen before when it grew (log
        now), else None."""
        with self.lock:
            self.counts["requests"] += 1
            self.counts["turns"] += n
            prev = self.seen.get(key)
            self.seen[key] = max(n, prev or 0)
            self.seen.move_to_end(key)
            while len(self.seen) > self.cap:
                self.seen.popitem(last=False)
            if prev is not None and n <= prev:
                return None
            self.counts["logged"] += 1
            return prev or 0

    def stats(self):
        with self.lock:
            return dict(self.counts, conversations=len(self.seen))


def merge_leading_system(messages):
    """HF #75/#76: the stock template rejects more than one system message at the start (some
    clients send several). Merges them into one, joined like qwen38_syssafe.jinja does (trimmed,
    '\\n'), so the rendering with that template is byte-identical. Developer role counts too."""
    k = 0
    while k < len(messages) and messages[k].get("role") in ("system", "developer"):
        k += 1
    if k <= 1:
        return messages

    def one():
        parts = [_text(m.get("content")).strip() for m in messages[:k]]
        return {"role": "system", "content": "\n".join(p for p in parts if p)}
    return [once(messages[0], "merged", one, messages[1:k])] + list(messages[k:])


# ----------------------------------------------------------------------------- what each model supports
# [feature-matrix] One table for the settings that work on some models only. The server logs at start one line per
# flag / environment variable that is set but has no effect for the loaded model, and at request time one line per
# unsupported request parameter (once per process). A new flag or variable needs one row here.
#   on:   the families where it has an effect (None: every family, then only `cap` decides)
#   cap:  a capability the loaded engine must have (Generator.caps: checked after the engine loads)
#   note: what happens instead (shown in parentheses)
#   when: f(value, args) -> True when the value matters at all (default: always)
# The README feature matrix (public README "Feature matrix") and list the same facts.

Q27, QFN, DSV4, GLM, GPTOSS, INK, M5 = "qwen38-27b", "qwen38-flash-next", "dsv4", "glm53-flash", "gptoss", "inkling", "mistral5"
GL = "glimmer"
MODEL_NAMES = {Q27: "Qwen3.8-27B", QFN: "Qwen3.8-Flash-Next", DSV4: "DeepSeek-V4.1-Flash", GLM: "GLM-5.3-Flash",
               GPTOSS: "gpt-oss-120B", INK: "Inkling-2-Mini", M5: "Mistral-5-Nano", GL: "Muse-Glimmer-1.5-30B"}
ALL = frozenset(MODEL_NAMES)
QWEN = frozenset({Q27, QFN})


_OFF = ("", "0", "off", "false", "no", "none")  # (lsa_map.OFF)


def _nonzero(v):
    try:
        return float(str(v).strip()) != 0.0
    except ValueError:
        return True


def _card_ids(v):
    return [x.strip() for x in str(v or "").split(",") if x.strip()]


def dsv4_cards():
    """The cards the DSV4 engine uses: the first 3 visible ones, 4 with DSV4_NC=4 (it refuses any other value)."""
    return 4 if os.environ.get("DSV4_NC", "").strip() == "4" else 3


class Knob:
    __slots__ = ("on", "cap", "note", "when", "notes")

    def __init__(self, on=None, cap=None, note="", when=None, notes=None):
        self.on = None if on is None else frozenset(on)
        self.cap, self.note, self.when = cap, note, when
        self.notes = notes or {}  # family -> its own text instead of `note`


_ALWAYS = dict.fromkeys((M5, GL), "the model has no thinking-off mode: rendered at reasoning effort low")

# server flags (argparse dest -> row); only flags given on the command line are checked
FLAGS = {
    "lsa": Knob({Q27}, when=lambda v, a: str(v).strip().lower() not in _OFF, note="Latent Sparse Attention is for Qwen3.8-27B only; the model keeps its own attention"),
    "vision": Knob(QWEN | {M5, GL}, note="no image input; images in requests are replaced by a text note",
                   when=lambda v, a: bool(v)),
    "vision_device": Knob(QWEN | {M5}, note="no image input", notes={GL: "the engine runs the vision tower on its own cards"}),
    "max_image_pixels": Knob(QWEN | {M5, GL}, note="no image input"),
    "mtp_k": Knob(ALL - {DSV4, GPTOSS, INK, GL}, note="the engine ignores the draft count: DSV4's and Inkling's DSpark drafters plan their own, gpt-oss drafts by prompt lookup (GPTOSS_LOOKUP)",
                  notes={GL: "the DFlash2 drafter plans its own"}),
    "mtp_file": Knob({Q27}, note="the engine loads its own MTP head (Flash-Next: mtp*.safetensors in the model directory)"),
    "split": Knob(QWEN | {GLM}, note="the engine places its weights itself"),  # (GLM: routed expert columns per card)
    # (server/run.sh always passes --devices 0..n-1 of the visible cards: only another order or subset counts; GLM takes
    # the first 4 of more, unless GLM_NGPU is set)
    # (feature_matrix_review L2: DSV4, the only engine without the flag, runs on the first 3 visible cards, or the
    # first 4 with DSV4_NC=4, so a leading subset or a longer list is ignored too)
    "devices": Knob(ALL - {DSV4}, note="the engine uses the first 3 visible cards (4 with DSV4_NC=4); choose them with CUDA_VISIBLE_DEVICES",
                    when=lambda v, a: _card_ids(v) != [str(i) for i in range(dsv4_cards())]),
    "max_ctx": Knob(QWEN | {DSV4, INK, M5, GL}, when=lambda v, a: v is not None and v > 262144,
                    note="the engine serves its own maximum: GLM-5.3-Flash 262,144 (GLM_MAX_CTX sets it), gpt-oss-120B "
                         "131,072 (start-up 'context:' line)"),
    "dense_weights": Knob({INK}, note="the dense weight form (g15 / int8) is an Inkling-2-Mini option"),
    "template": Knob(ALL - {DSV4, M5}, note="DeepSeek-V4.1-Flash renders its own prompt format", notes={M5: "the server renders this model's prompt format itself"}),
    "park": Knob(cap="park", when=lambda v, a: bool(v), note="the engine cannot park a reply in host memory; requests beyond the seats wait"),
    "park_reserve": Knob(cap="park", note="no parking on this engine"),
    "long_share": Knob(cap="multi", note="no shared prefill batches on this engine"),
    "fill_passes": Knob(cap="multi", when=lambda v, a: bool(v), note="no shared prefill batches on this engine"),
    "bg_archive": Knob(cap="archive", note="the engine has no background archive call"),
    "pause_wait": Knob(cap="pause", note="the engine cannot pause decoding sequences; a request that does not fit waits"),
    "disk_cache": Knob(QWEN, note="no disk cache: conversations live in VRAM and host RAM only",
                       when=lambda v, a: bool(v)),
    "disk_cache_gb": Knob(QWEN, note="no disk cache"),
    "persist_idle": Knob(QWEN, note="no disk cache"),
    "disk_eager": Knob(QWEN, note="no disk cache", when=lambda v, a: bool(v)),
    "presence_penalty": Knob(cap="penalty", note="the sampler has no presence / frequency penalty",
                             when=lambda v, a: bool(v)),
    "frequency_penalty": Knob(cap="penalty", note="the sampler has no presence / frequency penalty",
                              when=lambda v, a: bool(v)),
    "loop_guard_penalty": Knob(cap="penalty", note="the loop guard runs without its penalty"),
    "thinking_budget": Knob(cap="force", note="no forced close of the reasoning: budgets are ignored",
                            when=lambda v, a: v not in (None, "", "0")),
    "think": Knob(ALL - {GPTOSS, M5, GL}, when=lambda v, a: not v, notes=_ALWAYS,
                  note="gpt-oss always reasons: thinking off renders at reasoning effort low"),
    "reasoning_effort": Knob(ALL - {GPTOSS, M5, GL}, when=lambda v, a: str(v).strip().lower() == "none", notes=_ALWAYS,
                             note="gpt-oss always reasons: none renders as low"),
    # the DSV4 engine's own flags (dsv4_flags); --tier-reset / --no-prefix-share also turn off gpt-oss's shared
    # system-part snapshot
    "engine_args": Knob({DSV4}), "cache_dir": Knob({DSV4}), "no_dspark": Knob({DSV4}), "archive_gib": Knob({DSV4}),
    "kv_pool_mib": Knob({DSV4}), "route_margin": Knob({DSV4}), "drop_w": Knob({DSV4}), "serial": Knob({DSV4}),
    "max_active": Knob({DSV4}), "tier_reset": Knob({DSV4, GPTOSS}), "no_prefix_share": Knob({DSV4, GPTOSS}),
    # Flash-Next / QFN3.8-W8A16 engine options (server/core/args.py -> FLASH_* env vars)
    "engram_ram": Knob({QFN}, when=lambda v, a: v is not None, note="N-gram table RAM pinning is a Flash-Next option"),
    "kv_ram": Knob({QFN}, when=lambda v, a: v is not None, note="host-RAM KV streaming is a Flash-Next option"),
    "kv_ram_tokens": Knob({QFN}, when=lambda v, a: v is not None, note="host-RAM KV token budget is a Flash-Next option"),
    "pcie_bal": Knob({QFN}, when=lambda v, a: v is not None, note="PCIe-balanced expert split is a Flash-Next W8A16 option"),
    "kv_dec_blocks": Knob({QFN}, when=lambda v, a: v is not None, note="streaming-KV decode block cap is a Flash-Next W8A16 option"),
    "kv_idle_s": Knob({QFN}, when=lambda v, a: v is not None, note="streaming-KV idle shrink cooldown is a Flash-Next W8A16 option"),
    "idx_tc_dec": Knob({QFN}, when=lambda v, a: v is not None, note="Tensor-Core decode indexer is a Flash-Next W8A16 option"),
    "mtp_win": Knob({QFN}, when=lambda v, a: v is not None, note="MTP local attention window is a Flash-Next W8A16 option"),
    "idx_lend": Knob({QFN}, when=lambda v, a: v is not None, note="indexer scratch lending is a Flash-Next W8A16 option"),
    "disk_pause": Knob({QFN}, when=lambda v, a: v is not None, note="busy-aware disk-cache pausing is a Flash-Next W8A16 option"),
    "kv_pf_expand_toks": Knob({QFN}, when=lambda v, a: v is not None, note="streaming-KV prefill expand threshold is a Flash-Next W8A16 option"),
    "kv_ec_restore": Knob({QFN}, when=lambda v, a: v is not None, note="post-prefill EC restore is a Flash-Next W8A16 option"),
    "cpu_lane": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert decode lane is a Flash-Next W8A16 option"),
    "no_cpu_lane": Knob({QFN}, when=lambda v, a: bool(v), note="CPU cold-expert decode lane is a Flash-Next W8A16 option"),
    "cpu_threads": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert lane threads is a Flash-Next W8A16 option"),
    "os_cpus": Knob({QFN}, when=lambda v, a: v is not None, note="reserved OS cores is a Flash-Next W8A16 option"),
    "cpu_isa": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert ISA dispatch is a Flash-Next W8A16 option"),
    "cpu_pct": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert offload %% is a Flash-Next W8A16 option"),
    "cpu_pct_b": Knob({QFN}, when=lambda v, a: v is not None, note="batched CPU cold-expert offload %% is a Flash-Next W8A16 option"),
    "cpu_min_cold": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert min-cold threshold is a Flash-Next W8A16 option"),
    "cpu_max_single": Knob({QFN}, when=lambda v, a: v is not None, note="CPU cold-expert single-seq cap is a Flash-Next W8A16 option"),
    "cpu_pin": Knob({QFN}, when=lambda v, a: v is not None, note="CPU lane / TP thread pinning is a Flash-Next W8A16 option"),
    "ar_host_fast": Knob({QFN}, when=lambda v, a: v is not None, note="single-flag host-RAM allreduce is a Flash-Next W8A16 option"),
    "ec_adapt": Knob({QFN}, when=lambda v, a: v is not None, note="adaptive expert-cache admission is a Flash-Next W8A16 option"),
    "cpu_pcie_aware": Knob({QFN}, when=lambda v, a: v is not None, note="PCIe-aware CPU offload is a Flash-Next W8A16 option"),
    "kv_pf_mid_blocks": Knob({QFN}, when=lambda v, a: v is not None, note="mid-turn streaming-KV prefill cap is a Flash-Next W8A16 option"),
    "idx_lend_sub": Knob({QFN}, when=lambda v, a: v is not None, note="MAXM QSA sub-chunking is a Flash-Next W8A16 option"),
    "cpu_m1_first": Knob({QFN}, when=lambda v, a: v is not None, note="m=1-first CPU offload is a Flash-Next W8A16 option"),
    "cpu_btouch": Knob({QFN}, when=lambda v, a: v is not None, note="Phase-1 barrier pre-touch is a Flash-Next W8A16 option"),
}

# environment variables of an engine's own namespace: set for another model, they have no effect
ENV_OWNERS = (("QE_DSV4_", DSV4), ("FLASH_", QFN), ("GLM_", GLM), ("GPTOSS_", GPTOSS), ("DSV4_", DSV4), ("INK_", INK), ("GLIMMER_", GL))
# read by the server itself or by more than one engine (never warned by the prefix rule)
# (FLASH_FATAL_BT: the fatal-signal handler of src/gpu_diag.h, installed by every engine's C API since issue #83)
ENV_SERVER = frozenset({"FLASH_PAR_FALLBACK", "FLASH_DISK_CACHE", "FLASH_DISK_CACHE_GB", "QE_DSV4_LEGACY", "FLASH_FATAL_BT"})

_SEATS = "QE_MAX_SEQS sets the conversations at once on every model"
_KVF = "K/V format: Qwen3.8-27B, Flash-Next and Qwen4-35B-A3B QE_KV_BITS (Flash-Next W8: FLASH_KV_FMT), gpt-oss GPTOSS_KV (Inkling: BF16, fixed)"
_ARCH = "QE_KV_ARCHIVE_GB sets the host-RAM archive on every model"
ENV = {
    # rows with a note of their own (the prefix rule covers the rest of each namespace)
    "FLASH_KV": Knob({QFN}, note="KV stays in VRAM; KV in host RAM is Flash-Next only"),
    "FLASH_YARN": Knob({QFN}, note="Qwen3.8-27B: QE_YARN; the other models keep their own RoPE"),
    "FLASH_MAX_SEQS": Knob({QFN}, note=_SEATS),
    "M5_SLOTS": Knob({M5}, note=_SEATS), "GLIMMER_SLOTS": Knob({GL}, note=_SEATS),
    "M5_ROWS": Knob({M5}, note=_SEATS),
    "FLASH_KV_BITS": Knob({QFN}, note=_KVF),
    "FLASH_KV_FMT": Knob({QFN}, note=_KVF),
    "FLASH_KV_ARCHIVE_GB": Knob({QFN}, note=_ARCH),
    "FLASH_COMM": Knob({QFN}, note="QE_COMM is the common name: Qwen3.8-27B, Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano"),
    "FLASH_PIN_WAIT_S": Knob(QWEN),  # (the 27B's fallback for QE_GPU_LOCK_WAIT_S)
    "GPTOSS_DFLASH": Knob(frozenset(), note="the server ignores it and does not load the drafter (engine tool only)"),
    # the 27B engine's variables; the common names among them (COMMON below) work on the other models too
    "QE_MAX_SEQS": Knob(ALL, note=_SEATS),
    "QE_KV_BITS": Knob(QWEN, note=_KVF), "QE_KV_FP8": Knob({Q27}, note=_KVF), "QE_KV_SCALES": Knob({Q27}),
    "QE_KV_SPLIT": Knob({Q27}), "QE_POOL_TOKENS": Knob({Q27}), "QE_SPLIT": Knob({Q27}),
    "QE_YARN": Knob({Q27}, note="Flash-Next: FLASH_YARN; the other models keep their own RoPE"),
    "QE_LSA": Knob({Q27}, note="Latent Sparse Attention is for Qwen3.8-27B only"),
    "QE_LSA_MODE": Knob({Q27}), "QE_LSA_PF_MIN": Knob({Q27}), "QE_LSA_DEC_MIN": Knob({Q27}),
    "QE_DFLASH": Knob({Q27}, note="the DFlash2 drafter is Qwen3.8-27B's"), "QE_DRAFTER": Knob({Q27}),
    "QE_DF_SIB": Knob({Q27}), "QE_DRAFT_VOCAB": Knob({Q27}), "QE_MTP_VOCAB": Knob({Q27}), "QE_LOOKUP": Knob({Q27}),
    "QE_MTP_FILE": Knob({Q27}, note="the engine loads its own MTP head"), "QE_INT8_MTP_FT": Knob({Q27}),
    "QE_ARCH_SUBS": Knob({Q27}), "QE_ARCH_DEMOTE": Knob({Q27}), "QE_ARCH_REPLY": Knob({Q27}),
    "QE_SNAPSHOTS": Knob({Q27}), "QE_PREFIX_GB": Knob({Q27}), "QE_ADMIT_HEADROOM": Knob({Q27}),
    "QE_ADMIT_BY_LIMIT": Knob({Q27}), "QE_RESERVE_GB": Knob({Q27, M5}, note="Flash-Next and Qwen4-35B-A3B: FLASH_EC_MARGIN_MB, which counts differently"),
    "QE_VRAM_ADAPT": Knob({Q27, GL}),
    "QE_KV_ARCHIVE_GB": Knob(ALL, note=_ARCH),
    "QE_COMM": Knob(QWEN | {M5}, note="the prefill transfer path of Qwen3.8-27B, Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano"),
    "QE_P2P": Knob({Q27, QFN, GLM, M5, GL}),
    "QE_STEER": Knob(QWEN | {DSV4, GLM, INK, M5, GL}, note="activation steering is for Qwen3.8-27B, Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Mistral 5 Nano and Muse-Glimmer-1.5"),
    "QE_STEER_DIR": Knob(QWEN | {DSV4, GLM, INK, M5, GL}), "QE_STEER_DEFAULT": Knob(QWEN | {DSV4, GLM, INK, M5, GL}),
    "QE_DISK_CACHE": Knob(QWEN, note="no disk cache on this engine"),
    "QE_READ_AHEAD": Knob({M5}, when=lambda v, a: str(v).strip() != "0", note="only Mistral 5 Nano reads the last system prompts and tools again after a start"),
    "QE_SIDE_EFFORT": Knob({M5}, note="the effort of requests that ask for no reasoning is set apart on Mistral 5 Nano only"),
    "QE_GLM_MODEL": Knob({GLM}),
    # server defaults that need an engine capability
    "QE_VRAM_LOW_MB": Knob({Q27}), "QE_VRAM_TARGET_MB": Knob({Q27}), "QE_SNAP_ASYNC": Knob({Q27}), "QE_SNAP_DEMOTE": Knob({Q27}), "QE_ARCHIVE_WAIT_S": Knob({Q27}),
    "QE_DF_BATCH": Knob({Q27}), "QE_SHARE_PREFIX": Knob({Q27}),
    "QE_GPU_LOCK_WAIT_S": Knob(QWEN), "QE_ALLOW_SHARED_GPU": Knob(QWEN),
    "QE_REASONING_EFFORT": Knob(ALL - {GPTOSS, M5, GL}, when=lambda v, a: str(v).strip().lower() == "none", notes=_ALWAYS,
                                note="gpt-oss always reasons: none renders as low"),
    "QE_PRESENCE_PENALTY": Knob(cap="penalty", when=lambda v, a: _nonzero(v), note="the sampler has no presence / frequency penalty"),
    "QE_FREQUENCY_PENALTY": Knob(cap="penalty", when=lambda v, a: _nonzero(v), note="the sampler has no presence / frequency penalty"),
    "QE_LOOP_GUARD_PENALTY": Knob(cap="penalty", note="the loop guard runs without its penalty"),
    "QE_THINKING_BUDGET": Knob(cap="force", when=lambda v, a: str(v).strip() not in ("", "0"), note="no forced close of the reasoning: budgets are ignored"),
}


# [common-names] One name per main setting on every model: common name -> (value check, {family: the model's own name}).
# The engines keep reading their own names; parse_args (server/core/args.py) sets them from the common ones before the
# engine loads. A family that is not listed reads the common name itself or cannot use it (its ENV row says which).
# Own name: an environment variable or a command line flag. (own name, convert) where the units differ: the common
# archive size is in GiB on every model, Flash-Next, GLM and Glimmer count their own in 1e9 bytes.
def _whole(v):
    return int(v)


def _size(v):
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(v)
    return max(0.0, f)


def _gib_to_gb(v):
    return round(v * 1.073741824, 9)


COMMON = {
    "QE_MAX_SEQS": (_whole, {QFN: "FLASH_MAX_SEQS", GPTOSS: "GPTOSS_SLOTS", GLM: "GLM_CONVS", INK: "INK_SLOTS",
                             DSV4: "--max-active", M5: "M5_SLOTS", GL: "GLIMMER_SLOTS"}),
    "QE_KV_ARCHIVE_GB": (_size, {QFN: ("FLASH_KV_ARCHIVE_GB", _gib_to_gb), GLM: ("GLM_ARC_GB", _gib_to_gb), GL: ("GLIMMER_HOST_GB", _gib_to_gb),
                                 DSV4: "--archive-gib"}),
    "QE_KV_BITS": (_whole, {QFN: "FLASH_KV_BITS"}),
    "QE_COMM": (str, {QFN: "FLASH_COMM"}),
}

# [common-names] the most conversations each engine is built for (DSV4 has no limit of its own)
SEATS_MAX = {QFN: 32, GPTOSS: 16, INK: 16, GLM: 64, DSV4: 64, M5: 32, GL: 32}
COMM_PATHS = ("auto", "p2p", "pull", "push", "ce", "host")  # (comm_select_path, src/common/kernels/comm_probe.cuh)


def common_seats(v, family, host):
    """QE_MAX_SEQS=v (1 to SEATS_MAX): "" = the model's own name may be set to v, it cannot cost the start; else the reason why
    only the engine knows what fits: its own name stays unset, it chooses its slots, and the scheduler serves at most v
    of them at once (scheduler.seats_of)."""
    if family == INK:  # (any set INK_SLOTS lowers the KV pool at which the engine starts to halve its slots)
        return "the model fits its slots to the free memory"
    if family == GPTOSS and v > (8 if host["max_ctx"] >= 32768 else 4):
        return "more slots would come out of the KV pool"
    if family != QFN or v == 1 or (v <= 16 and not (host["q35"] and host["cards"] <= 2)):
        return ""  # (GLM, DSV4: time slices, no card memory; Mistral 5: its default is the most, 32, all in one pool; Flash-Next: 16 is its smallest automatic choice)
    want = (18 if host["cards"] == 1 else 16) if v > 16 else 0  # (GiB free, below)
    gib = host["gib"](want)
    if gib is None:
        return "the card's memory size is unknown"
    total, free = gib
    if host["q35"] and host["cards"] <= 2 and total < (18 if host["cards"] == 1 else 14):
        # A set FLASH_MAX_SEQS stops the engine's small-VRAM mode from lowering the count when the load runs out of memory
        # (exchange_pp_plan.h small_card, small_retry_step)
        return f"a card of {total:.0f} GiB: what fits is chosen at the load"
    # above 16: the part without experts needs at most 14.5 GB per card with 32 slots at the lowest context (tp_fixed_need)
    if v > 16 and not host["ctx_fit"]:
        return "the context is not fitted to the free memory with FLASH_KV=ram or FLASH_CTX_FIT=0"
    if v > 16 and (total < 22 or free < want):
        return f"more than 16 need cards of 22 GiB with {want} GiB free, the smallest has {total:.0f} and {free:.0f}"
    return ""


def common_fit(name, v, family, host):
    """[common-names] A common name is a wish: it never keeps a model from starting (user 2026-12-19). (value to use, why);
    value None = the own name stays unset and the model chooses as without the setting; why "" = taken as it is.
    host: q35, cards, max_ctx, ctx_fit, windows, kv_ram, share (replicas on this machine) and the functions gib(want) = (size, free
    memory) of the smallest card, waiting a little for `want` GiB free, ram_gib() = the host's memory, both None when unknown."""
    if name == "QE_MAX_SEQS":
        if v < 1:
            return None, "at least 1"
        top = SEATS_MAX[family]
        return (top, f"at most {top} on this model") if v > top else (v, "")
    if name == "QE_KV_BITS" and v not in (4, 8):
        return None, "this model knows 4 and 8"
    if name == "QE_COMM" and v != "auto":
        if v not in COMM_PATHS:
            return None, "known are " + ", ".join(COMM_PATHS)
        if host["cards"] >= 4 and host["kv_ram"]:  # (a forced path that fails its check leaves only pp, which has no KV in RAM)
            return None, "FLASH_KV=ram on 4 cards needs the path that passes the start-up check"
    if name == "QE_KV_ARCHIVE_GB" and v > 0:
        if family == QFN and host["windows"]:  # (memory_budget.h pin_cap: a set size is not cut to what the cards may map)
            return None, "Windows limits the memory the cards may map, the model's host-RAM plan decides"
        ram = host["ram_gib"]()
        if ram is not None:  # (the engines' margin, memory_host.h; what else the model pins is known only to its own plan)
            room = int(max(0.0, ram - max(8.0, 0.05 * ram)) / max(1, host["share"]))
            if v > room:
                return (float(room) if room else None), f"the host has {ram:.0f} GiB of RAM" + \
                    (f" for {host['share']} replicas" if host["share"] > 1 else "")
    return v, ""


def common_settings(family, given, env, host):
    """[common-names] ({the model's own name: value}, start-up lines, seats) for the common names set in `env`. The model's
    own name wins when it is set (a flag: when it is in `given`) and is never changed; empty values count as unset.
    seats: None, or (the most conversations to serve at once, the number to report as wanted, the model's own name, why
    the engine chooses its slots itself or ""). host: see common_fit."""
    out, shown, lines, seats = {}, [], [], None
    model = "Qwen4-35B-A3B" if host["q35"] else MODEL_NAMES[family]
    for name, (check, own) in COMMON.items():
        raw = (env.get(name) or "").strip()
        if not raw or family not in own:
            continue
        to, convert = own[family] if isinstance(own[family], tuple) else (own[family], None)
        flag = to.startswith("--")
        mine = given.get(to[2:].replace("-", "_")) if flag else (env.get(to) or "").strip() or None
        if mine is not None:
            lines.append(f"[settings] {name}={raw} is not used: {to}{' ' if flag else '='}{mine}, this model's own name for "
                         "the same setting, wins")
            continue
        try:
            if "_" in raw and check is not str:  # (Python reads 1_000, the engines do not)
                raise ValueError(raw)
            v = check(raw)
        except ValueError:
            lines.append(f"[settings] {name}={raw} is not a {'whole ' if check is _whole else ''}number: ignored")
            continue
        want = v
        v, why = common_fit(name, v, family, host)
        own_why = common_seats(v, family, host) if name == "QE_MAX_SEQS" and v is not None else ""
        if own_why:  # (reported once the engine's slots are known: scheduler.Admission)
            seats = (v, want, to, own_why)
            continue
        if why:
            lines.append(f"[settings] warning: {name}: wanted {raw}, used "
                         f"{'the automatic choice' if v is None else f'{v:g}'} ({why}); {to} sets it exactly")
        if v is None:
            continue
        if name == "QE_MAX_SEQS":
            seats = (v, v, to, "")
        out[to] = convert(v) if convert else v
        shown.append(f"{name}={raw} -> {to}{' ' if flag else '='}{out[to]}" + (" (GiB -> GB)" if convert else ""))
    if shown:
        lines.insert(0, f"[settings] common names for {model}: " + ", ".join(shown))
    return out, lines, seats


def engine_caps(engine, family, grammar, force, vision, tool_tier=None):
    """{capability: bool} of a loaded engine (engine.Engine or an adapter) for the FLAGS / ENV / PARAMS rows. grammar /
    force / vision: the server's own view (grammar tier built, thinking close enforceable, vision encoder loaded)."""
    fns = getattr(engine, "fns", set())
    return {"penalty": "qe_set_penalty" in fns, "park": bool(getattr(engine, "can_park", lambda: False)()),
            "multi": bool(getattr(engine, "can_prefill_multi", lambda: False)()),
            "archive": engine.has("archive") and family != DSV4,  # (DSV4: archive_more is a no-op)
            "pause": "qe_pause_for" in fns, "grammar": bool(grammar), "force": bool(force),
            "logprobs": engine.has("logprobs"), "vision": bool(vision), "steering": "qe_set_steering" in fns,
            "logit_bias": bool(getattr(engine, "bias_mode", "")),
            "logit_bias_values": getattr(engine, "bias_mode", "") != "ban",  # (no bias at all: the row above says it)
            "tool_tier": bool(grammar if tool_tier is None else tool_tier)}  # (the tool-call mask tier loaded)


def _env_row(name):
    """(row, owner family or None) of an environment variable; (None, None): not a model-specific one."""
    row = ENV.get(name)
    if row is not None or name in ENV_SERVER:
        return row, None
    for prefix, fam in ENV_OWNERS:
        if name.startswith(prefix):
            return Knob({fam}, note=f"a {MODEL_NAMES[fam]} engine setting"), fam
    return None, None


def _ignored(row, family, caps):
    """True when the row has no effect: phase 1 (caps None) checks the family, phase 2 the engine's capabilities
    (rows whose family check passed or that have none)."""
    if caps is None:
        return row.on is not None and family not in row.on
    if row.on is not None and family not in row.on:
        return False  # (logged in phase 1)
    return row.cap is not None and not caps.get(row.cap, False)


def _why(row, family=None):
    """ (note), or the models the setting is for"""
    note = row.notes.get(family, row.note)
    if note:
        return f" ({note})"
    if row.on:
        return " (a setting of " + " / ".join(MODEL_NAMES[f] for f in sorted(row.on, key=list(MODEL_NAMES).index)) + ")"
    return ""


def has_disk_cache(family):
    """Conversations of this family can be saved to disk (the row of --disk-cache)"""
    return family in FLAGS["disk_cache"].on


def ignored_settings(family, given=None, env=None, caps=None, args=None):
    """Log lines for the settings that are set but have no effect for `family`. given: {argparse dest: value} of
    the flags on the command line; env: the environment at start (empty values = unset); caps: None = the start-up
    check by family, else {capability: bool} of the loaded engine (the second check)."""
    name = MODEL_NAMES.get(family, family)
    out = []
    for dest, v in sorted((given or {}).items()):
        row = FLAGS.get(dest)
        if row is None or (row.when is not None and not row.when(v, args)) or not _ignored(row, family, caps):
            continue
        flag = "--" + dest.replace("_", "-")
        shown = flag if isinstance(v, bool) else f"{flag} {v}"
        out.append(f"[settings] {shown} is set but has no effect for {name}" + _why(row, family))
    for k in sorted(env or {}):
        v = (env or {})[k]
        if v is None or not str(v).strip():
            continue
        row, _ = _env_row(k)
        if row is None or (row.when is not None and not row.when(v, args)) or not _ignored(row, family, caps):
            continue
        out.append(f"[settings] {k}={v} is set but has no effect for {name}" + _why(row, family))
    return out


# request parameters (OpenAI / Anthropic) that some engines do not support: (name, row, present(body), behaviour).
# Logged once per parameter per process when a request uses one; the behaviour is what the server does (documented in
# the README "Feature matrix").
def _has(body, *keys):
    return any(body.get(k) not in (None, 0, 0.0, False, {}, []) for k in keys)


def _tool_choice(body):
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        return "none" if tc.get("type") == "none" else "auto" if tc.get("type") == "auto" else "required"
    return tc if tc in ("none", "auto") else ("required" if tc in ("required", "any") else None)


def _budget(body):
    if _has(body, "thinking_budget", "thinking_token_budget", "max_thinking_tokens"):
        return True
    ck, cp, rs, th = (body.get(k) for k in ("chat_template_kwargs", "custom_params", "reasoning", "thinking"))
    return ((isinstance(ck, dict) and _has(ck, "thinking_budget")) or (isinstance(cp, dict) and _has(cp, "thinking_budget"))
            or (isinstance(rs, dict) and _has(rs, "max_tokens"))
            or (isinstance(th, dict) and th.get("type") == "enabled" and _has(th, "budget_tokens")))


def _images(body):
    def has(c):
        return isinstance(c, list) and any(isinstance(p, dict) and (p.get("type") in ("image", "image_url", "input_image")
                                                                    or (p.get("type") == "tool_result" and has(p.get("content"))))
                                           for p in c)
    return any(isinstance(m, dict) and has(m.get("content")) for m in body.get("messages") or ())


def _bias_values(body):  # (for an engine that can only ban; one without any bias logs the "logit_bias" row alone)
    lb = body.get("logit_bias")
    return isinstance(lb, dict) and any(v not in (0, -100) for v in lb.values())


def _think_off(body):
    ck = body.get("chat_template_kwargs")
    rs = body.get("reasoning")
    th = body.get("thinking")
    def none(v):  # (effort none in any case, blanks ignored: app.template_kwargs)
        return isinstance(v, str) and v.strip().lower() == "none"
    return ((isinstance(ck, dict) and (ck.get("enable_thinking") is False or none(ck.get("reasoning_effort"))))
            # (issue #31: the top-level form, when chat_template_kwargs has none, as app.template_kwargs reads it)
            or (body.get("enable_thinking") is False
                and (ck if isinstance(ck, dict) else {}).get("enable_thinking") is None)
            or none(body.get("reasoning_effort")) or (isinstance(rs, dict) and (none(rs.get("effort"))
                                                                                  or rs.get("enabled") is False))
            or (isinstance(th, dict) and th.get("type") == "disabled"))


PARAMS = (
    ("presence_penalty", Knob(cap="penalty"), lambda b: _has(b, "presence_penalty"),
     "ignored (the sampler has no presence / frequency penalty)"),
    ("frequency_penalty", Knob(cap="penalty"), lambda b: _has(b, "frequency_penalty"),
     "ignored (the sampler has no presence / frequency penalty)"),
    ("logprobs", Knob(cap="logprobs"), lambda b: b.get("logprobs") is True, "HTTP 400 (no logits read-back)"),
    ("response_format", Knob(cap="grammar"),
     lambda b: any(isinstance(b.get(k), dict) and b[k].get("type") not in (None, "text")
                   for k in ("response_format", "output_format")) or isinstance((b.get("output_config") or {}).get("format"), dict),
     "HTTP 400 (no grammar masks: structured output is not available)"),
    ("tool_choice", Knob(cap="tool_tier"), lambda b: _tool_choice(b) == "required",
     "not enforced: the model decides as with auto"),
    ("tool_choice none", Knob(cap="tool_tier"), lambda b: _tool_choice(b) == "none",
     "the reply ends at its first tool call (no token masks)"),
    ("thinking budget", Knob(cap="force"), _budget, "ignored (no forced close of the reasoning)"),
    ("steering", Knob(cap="steering"), lambda b: b.get("steering") not in (None, False),
     "HTTP 400 for a named vector, ignored otherwise (no activation steering)"),
    ("ablate", Knob(cap="steering"), lambda b: b.get("ablate") is True, "ignored (no activation steering)"),
    ("images", Knob(cap="vision"), _images, "replaced by a text note (no image input on this server)"),
    ("thinking off", Knob(ALL - {GPTOSS}), _think_off, "gpt-oss always reasons: rendered at reasoning effort low"),
    ("thinking off", Knob(ALL - {M5, GL}), _think_off, "the model has no thinking-off mode: rendered at reasoning effort low"),
    ("n", Knob(frozenset()), lambda b: b.get("n") not in (None, 1), "ignored: one choice per request"),
    ("logit_bias", Knob(cap="logit_bias"), lambda b: bool(b.get("logit_bias")), "ignored (the engine cannot bias tokens)"),
    ("logit_bias values", Knob(cap="logit_bias_values"), _bias_values,
     "only bans (-100) are applied, every other value is ignored"),
    ("parallel_tool_calls", Knob(frozenset()), lambda b: b.get("parallel_tool_calls") is False,
     "ignored: the model may still call several tools in one reply"),
)


class ParamNotes:
    """Request parameters the loaded model does not support: one log line per parameter per process."""

    def __init__(self, family, caps, log=print):
        import threading
        self.name = MODEL_NAMES.get(family, family)
        self.rows = [(p, pred, how) for p, row, pred, how in PARAMS
                     if (row.on is not None and family not in row.on) or (row.cap is not None and not caps.get(row.cap, False))]
        self.seen, self.lock, self.log = set(), threading.Lock(), log

    def check(self, body):
        """Logs the unsupported parameters of this request not logged before; returns their names (all of them)."""
        hit = []
        for p, pred, how in self.rows:
            try:
                if not pred(body):
                    continue
            except Exception:  # (a malformed field: the request's own checks answer it)
                continue
            hit.append(p)
            with self.lock:
                if p in self.seen:
                    continue
                self.seen.add(p)
            self.log(f"[api] request parameter '{p}' is not supported for {self.name}: {how} (logged once)", flush=True)
        return hit
