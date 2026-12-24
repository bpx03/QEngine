"""Chat formats: one ChatFormat per model family (formats/base.py), looked up by name.

Two lookups, as the server always picked them:
- active(): the reply side (reply parser, tool-call parser, marked tokens, think ids, tool_choice tier, answer /
  call split, structured output), by TOOL_FORMAT. resolve_model_args sets it from the model profile (select);
  tests set formats.TOOL_FORMAT (or app.TOOL_FORMAT through the compatibility entry) directly.
- of_profile(profile): the prompt side (render, history preparation), by the model profile's family.
In a server both name the same format. Unknown names fall back to the Qwen format, as before.
Formats load lazily: the GLM, gpt-oss and Inkling modules are exported only with their family (manifest.json).
"""
import importlib

from content_markers import unmark
from core.runtime import diag
from features import tool_choice
from formats.qwen import Parser

PARSER = Parser  # the reply parser of the model's format (select / resolve_model_args)


TOOL_FORMAT = "qwen"  # set from the model profile at startup ("glm": <arg_key> / <arg_value> pairs)

_REGISTRY = {  # name -> "module:class"
    "qwen": "formats.qwen:QwenFormat",
    "qwen4": "formats.qwen:Qwen4Format",     # Qwen4-35B-A3B's prompt rules (its replies are Qwen's: TOOL_FORMAT "qwen")
    "glm": "formats.glm:GlmFormat",
    "dsml": "formats.dsml:DsmlFormat",
    "harmony": "formats.harmony:HarmonyFormat",
    "inkling": "formats.inkling:InklingFormat",
    "mistral": "formats.mistral:MistralFormat",
    "muse_glimmer": "formats.muse_glimmer:MuseGlimmerFormat",
}
_LOADED = {}


def get(name):
    """The ChatFormat of a name (an unknown name: the Qwen format)."""
    name = name if name in _REGISTRY else "qwen"
    f = _LOADED.get(name)
    if f is None:
        mod, cls = _REGISTRY[name].split(":")
        f = _LOADED[name] = getattr(importlib.import_module(mod), cls)()
    return f


def active():
    """The reply side of the served format (TOOL_FORMAT)."""
    return get(TOOL_FORMAT)


def of_profile(prof):
    """The prompt side of a model profile's format: GLM, Qwen4-35B-A3B, gpt-oss (harmony), Inkling, Mistral 5, DSV4 (dsml), else
    Qwen (27B, Flash-Next); the families are exclusive."""
    if getattr(prof, "is_glm", False):
        return get("glm")
    if getattr(prof, "q35", False):
        return get("qwen4")
    if getattr(prof, "is_gptoss", False):
        return get("harmony")
    if getattr(prof, "is_inkling", False):
        return get("inkling")
    if getattr(prof, "is_mistral5", False):
        return get("mistral")
    if getattr(prof, "is_dsv4", False):
        return get("dsml")
    if getattr(prof, "is_glimmer", False):
        return get("muse_glimmer")
    return get("qwen")


def select(name):
    """Start-up: the served format (TOOL_FORMAT = the profile's tool_format, kept as given) and its reply parser."""
    global TOOL_FORMAT, PARSER
    TOOL_FORMAT = name
    PARSER = get(name).Parser


def parse_tool_calls(text, tools, ended=False):
    """The tool calls ([{"name", "arguments"}]) of a reply's tool text in the served format
    (ended: the model ended the reply itself, formats/base.py)."""
    return active().parse_calls(text, tools, ended)


def tool_calls_or_text(parser, tools, tchoice, no_calls, ended=False, cut=False):
    """The calls of a reply's tool text that tool_choice allows, and that tool text as plain content when no call is
    left (nothing parses, tool_choice filters the calls out, or tool_choice is none; raw, marks removed; "" otherwise). A model-emitted <tool_call> whose body is not a
    call (prose, broken markup) then reaches the client as text instead of an empty reply, as vLLM's tool parsers
    return the model output as content when the parse fails.
    cut ([tc-truncated], Job.reply_cut): the reply was ended from outside, so a call without its closing token is never
    returned as a call (the lenient parsers would run a Write with half a file). Alone it reaches the client as text; after
    complete calls it is dropped. reply_finish then gives the reason the client sees."""
    if not parser.tool_text:
        return [], ""
    text = parser.tool_text
    if cut and not no_calls:
        text, part = active().split_cut(parser)
        ended = True  # (what is left are calls the model closed itself: the cut did not touch them)
        if part:
            parser.call_cut = True
            diag("TOOL_CALL_CUT", f"the reply was cut inside a tool call ({len(part)} chars): not returned as a call; "
                                  f"starts {unmark(part)[:80]!r}")
    if ended and not no_calls and text:
        text = active().mend(text, tools)
    parsed = [] if no_calls or not text else parse_tool_calls(text, tools, ended)
    calls = tool_choice.filter_calls(tchoice, parsed) if not no_calls else []
    # review r17 L10: calls that parse but tool_choice filters out also leave the reply empty otherwise
    if calls:
        return calls, active().leftover(text)
    # (Inkling: never the control tokens of a call body that did not parse as text, rel160)
    return calls, active().plain(parser.tool_text)


def reply_finish(parser, calls, st):
    """The reply's finish reason (OpenAI names). "length" wins over "tool_calls", as both APIs do: calls that were complete
    before the cut are returned with it. A reply cut inside a call by anything but the client's own stop string (the
    repetition guard, no KV room) is "length" too: the client must see that it is incomplete."""
    if st["finish"] == "length" or (getattr(parser, "call_cut", False) and st.get("cut") != "stop"):
        return "length"
    return "tool_calls" if calls else st["finish"]
