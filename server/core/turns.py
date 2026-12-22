"""Keys of generated assistant turns for prefix reuse (canonical tool-call arguments, QE_TURN_KEY_CANON)."""
import hashlib
import json
import os
import re

from formats.tools import _canon_json


WS = re.compile(r"\s+")


_TC_BLOCK = re.compile(r"(<tool_call>)(.*?)(</tool_call>)", re.S)
_TC_HY4_BLOCK = re.compile(r"(<tool_call:opensource>)(.*?)(</tool_call:opensource>)", re.S)
_TC_XML = re.compile(r"\s*<function=([^>\n]+)>(.*)</function>\s*", re.S)
_TC_XML_P = re.compile(r"\s*<parameter=([^>\n]+)>(.*?)</parameter>", re.S)
_TC_GLM_P = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)
_TC_HY4_P = re.compile(r"\s*<arg_key:opensource>(.*?)</arg_key:opensource>\s*<arg_value:opensource>(.*?)</arg_value:opensource>", re.S)


def _canon_value(v):
    """A parameter value as rendered text: a JSON object / array with its keys sorted (the client re-serialized it),
    anything else (strings, numbers, true / True, text that is not JSON) exactly as written"""
    try:
        x = json.loads(v)
    except Exception:
        return v
    return json.dumps(_canon_json(x), ensure_ascii=False) if isinstance(x, (dict, list)) else v


def _canon_params(pairs, body, pat):
    """[(key, value)] sorted by key (stable), or None when the pairs do not cover the whole body (not a clean parse)"""
    if "".join(m.group(0) for m in pat.finditer(body)).strip() != body.strip():
        return None
    return sorted(((k.strip(), _canon_value(v)) for k, v in pairs), key=lambda kv: kv[0])


def _canon_call(body):
    """One <tool_call> body with its argument keys in a canonical order (issue #101), None when it does not parse.
    Forms: JSON ({"name", "arguments"}), Qwen XML (<function=..><parameter=..>), GLM (name<arg_key>..<arg_value>..)."""
    b = body.strip()
    if b.startswith("{"):
        try:
            x = json.loads(b)
        except Exception:
            return None
        if isinstance(x, dict) and isinstance(x.get("arguments"), str):
            try:
                x = dict(x, arguments=json.loads(x["arguments"]))
            except Exception:
                return None
        return json.dumps(_canon_json(x), ensure_ascii=False)
    m = _TC_XML.fullmatch(body)
    if m:
        ps = _canon_params(_TC_XML_P.findall(m.group(2)), m.group(2), _TC_XML_P)
        return None if ps is None else (f"<function={m.group(1).strip()}>" +
                                        "".join(f"<parameter={k}>{v}</parameter>" for k, v in ps) + "</function>")
    name, sep, rest = body.partition("<arg_key:opensource>")
    if sep and "<" not in name:
        rest = sep + rest
        ps = _canon_params(_TC_HY4_P.findall(rest), rest, _TC_HY4_P)
        return None if ps is None else (name.strip() +
                                        "".join(f"<arg_key:opensource>{k}</arg_key:opensource><arg_value:opensource>{v}</arg_value:opensource>"
                                                for k, v in ps))
    name, sep, rest = body.partition("<arg_key>")
    if sep and "<" not in name:
        rest = sep + rest
        ps = _canon_params(_TC_GLM_P.findall(rest), rest, _TC_GLM_P)
        return None if ps is None else (name.strip() +
                                        "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in ps))
    return None


def canon_turn(text):
    """[i101-turnkey] An assistant turn's text with each tool call's arguments in a canonical order: a client that
    re-serializes `arguments` with its keys in another order sends back the same turn. Values are kept as written
    (a changed value, or "True" vs true, still differs). The text unchanged when any call does not parse."""
    has_std = "<tool_call>" in text
    has_hy4 = "<tool_call:opensource>" in text
    if not has_std and not has_hy4:
        return text
    bad = False

    def sub(m):
        nonlocal bad
        c = _canon_call(m.group(2))
        if c is None:
            bad = True
            return m.group(0)
        return m.group(1) + c + m.group(3)
    out = _TC_BLOCK.sub(sub, text) if has_std else text
    if has_hy4 and not bad:
        out = _TC_HY4_BLOCK.sub(sub, out)
    return text if bad else out


def turn_key(text):
    """The key of an assistant turn's generated ids (Generator.remember_turn / encode): the turn's text without
    whitespace, tool-call arguments in a canonical key order (canon_turn; QE_TURN_KEY_CANON=0: the text as sent)"""
    if TURN_KEY_CANON:
        text = canon_turn(text)
    return hashlib.blake2b(WS.sub("", text).encode(), digest_size=16).digest()


TURN_KEY_CANON = os.environ.get("QE_TURN_KEY_CANON", "1") != "0"
