"""Tool schema helpers shared by every format: canonical tool order, parameter schemas, typed arguments."""
import json
import re


_TOOL_HEAD = {"type": 0, "function": 1, "name": 2, "description": 3, "parameters": 4}


def _canon_json(x, head=False):
    """x with every mapping's keys sorted (head: the stock tool keys first, in the order clients send them)."""
    if isinstance(x, dict):
        keys = sorted(x, key=(lambda k: (_TOOL_HEAD.get(k, 9), str(k))) if head else str)
        return {k: _canon_json(x[k], head and k == "function") for k in keys}
    if isinstance(x, list):
        return [_canon_json(v) for v in x]
    return x


def canonical_tools(tools):
    """The tools in a canonical form, so an equal tool set renders a byte-identical prompt whatever order the client
    sends it in (clients such as omp re-inject MCP tools between turns; the tools block sits at the very start of the
    prompt, so a reordering used to invalidate the whole prompt cache): sorted by function name (stable: equal names
    keep their order), every key of each tool's JSON sorted (the head keys type / function / name / description /
    parameters keep the stock order). Tool-call parsing looks tools up by name, so it does not depend on the order."""
    if not tools or not isinstance(tools, list):
        return tools

    def name(t):
        f = t.get("function", t) if isinstance(t, dict) else None
        n = f.get("name") if isinstance(f, dict) else None
        return n if isinstance(n, str) else ""

    return [_canon_json(t, head=True) for t in sorted(tools, key=name)]


def _tool_props(tools):
    """name -> properties of the tool's parameter schema (None: the schema lists none)"""
    schemas = {}
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties")
        schemas[f.get("name")] = props if isinstance(props, dict) and props else None
    return schemas


# [tc-open-repair] a Qwen call whose opening tag lost its '>' (issue #160: "<function=edit\n<parameter=path>\n..."), also with a
# stray '</parameter>' behind the name. Only at the start of the call and only in front of a finished parameter tag or
# </function>: a tag still being written, or prose behind the name, is no call. A whole tag ('<function=NAME>') never matches.
_TC_OPEN_NOGT = re.compile(r"\s*<function=([^<>\s]+)\s*(?:</parameter>\s*)?(?=<parameter=[^<>\n]+[>\n]|</function>)")


def open_tag_nogt(block):
    """(NAME, the function body) of a <tool_call> body that begins with '<function=NAME' without its '>', else None. The
    caller checks NAME. Used by the reply parser (formats/qwen.py) and the turn key (core/turns.py): the client gets such a
    call and sends it back whole, so both must read it alike, or the reply's tokens are not found again."""
    m = _TC_OPEN_NOGT.match(block)
    return (m.group(1), block[m.end():]) if m else None


def _schema_types(sch):
    """The JSON types a parameter schema allows: its "type" (a name or a list), plus those of anyOf / oneOf branches"""
    if not isinstance(sch, dict):
        return set()
    out = set()
    for s in [sch] + [b for k in ("anyOf", "oneOf") if isinstance(sch.get(k), list) for b in sch[k]]:
        t = s.get("type") if isinstance(s, dict) else None
        out.update(x for x in (t if isinstance(t, list) else [t]) if isinstance(x, str))
    return out


_PY_TRUE, _PY_FALSE, _PY_NONE = {"true"}, {"false"}, {"none", "null"}


def coerce_tool_arg(val, sch):
    """[i100-toolbool] The value of one non-string tool parameter, written as text by the model, as the type its schema
    declares (issue #100). JSON first, so whatever parsed before is unchanged. Text that is not JSON: models (Qwen4)
    often write Python literals (True / False / None / [True, False] / {'a': 1}); those become the declared type only
    when the schema allows it: true / false (any case) -> bool for boolean, None / null -> None for null or no declared
    type, a Python list / dict literal (ast.literal_eval, never eval) -> list / dict for array / object. Anything else,
    and every value of a parameter that allows string, stays text. Declared string parameters are never touched."""
    if not isinstance(val, str):
        return val
    types = _schema_types(sch)
    if types == {"string"}:
        return val
    try:
        return json.loads(val)
    except Exception:   # (ValueError; RecursionError on deep nesting)
        pass
    if "string" in types:   # text is a valid value: no guessing
        return val
    v = val.strip()
    low = v.lower()
    if "boolean" in types and (low in _PY_TRUE or low in _PY_FALSE):
        return low in _PY_TRUE
    if low in _PY_NONE and ("null" in types or not types):
        return None
    want = (list if "array" in types and v.startswith("[") else
            dict if "object" in types and v.startswith("{") else None)
    if want is not None:
        import ast
        try:
            x = ast.literal_eval(v)
            if isinstance(x, (list, tuple, dict)):  # a JSON round trip: tuples -> lists; bytes / sets / NaN -> text
                x = json.loads(json.dumps(x, allow_nan=False))
                if isinstance(x, want):
                    return x
        except Exception:   # (SyntaxError, ValueError, TypeError, RecursionError, MemoryError ...)
            pass
    return val
