"""ChatFormat: the interface every chat format implements (formats/__init__.py looks them up).

Prompt side (formats.of_profile(profile)):
  template(prof)             the renderer behind gen.tmpl (None: the jinja template of --template)
  system_end(tok, ids)       where the part shared by conversations ends (None: Generator's own rules)
  schema_kw(kw, schema, body)   template variables of a structured-output request
  render(gen, r_msgs, r_tools, kw, guard, guard_think) -> prompt text (Generator.prompt; may set kw["enable_thinking"]
      and guard["think"] for the loop guard's thinking turn, on the caller's dicts)
  message_at(tok, ids, i)    (number, role) of the message that holds token i of a prompt (log lines)
  prepare(messages) -> messages rewritten for the model's own template (before --merge-system / --drop-empty-turns); a kept
                             message gives the same object every time (core/history.py once)
  tuned(src) -> src          the source of the model's template with slow parts written in another way, the text stays the same
  settled(id) -> Rule        up to where a conversation's text does not change any more with the template of this id
                             (formats/settled.py; None, the default: not known, every prompt is rendered whole)
Reply side (formats.active(), TOOL_FORMAT):
  Parser                     streaming split of a reply into reasoning / content / tool text (feed(text, final, promote))
  parse_calls(text, tools, ended)   tool calls [{"name", "arguments"}] of the tool text; ended: the model ended the
                             reply itself (not max_tokens, a stop string, ...), so broken closers may be repaired
  split_cut(parser)          (the complete calls, the call left open) of the tool text of a reply that was cut
  leftover(tool_text)        the calls that did not parse, as client text, when others of the reply did
  stop_spans(text_mk)        (spans where client stop strings match, the end is one) of a marked reply (None: everywhere)
  VERBATIM                   a non-streamed reply keeps its leading and trailing whitespace, as a streamed one
  SIDE_EFFORT                QE_SIDE_EFFORT applies: another effort for requests that ask for no reasoning (core/request.py side_effort)
  plain(tool_text)           a tool text none of whose calls parsed, as client text
  marks(tok)                 {token id: marked text} of control tokens beyond the tokenizer's tags (Detok)
  think_ids(tok, default)    the thinking-budget token ids (ThinkIds unless the format has its own)
  CALL_TOKEN                 the token that opens a call (tool_choice none without masks ends the reply there)
  tier()                     the tool_choice mask tier class
  structured(tok, c)         a format's change to a structured-output constraint (default: none)
  answer_call(job)           (answer text, made a tool call) of a whole marked reply (Job.answer_call)
  REPLY_TAGS                 the control tokens its replies are made of, and the end token (inside a reply with ignore_eos) unless it
                             opens a turn too: a reply with any other one never goes back into a prompt as tokens (Generator.own_tokens)
  cut_open(text_mk)          whether a marked reply that was cut ends inside its reasoning or a call (it is not remembered)
  reply_content(text_mk)     (reasoning, text, calls) of a whole marked reply as the client gets it: a reply sent back with the
                             same content keeps its tokens (Generator.own_ids; None: only with the very same text). It works for
                             a family whose profile has seg_cut, which makes every reply of the history a segment of its own
The defaults below are the Qwen / <tool_call>-token behaviour the server had for every format without its own rule.
"""
from content_markers import OUT_MARK, PARSER_TAGS, mark, unmark
from features import tool_choice


class ChatFormat:
    name = ""
    Parser = None
    CALL_TOKEN = "<tool_call>"
    CALL_TAGS = ("<tool_call>", "</tool_call>")  # around one call ...
    CALL_TEXT = False                            # ... written as plain text, not as control tokens
    VALUE_TAGS = ("<parameter=", "</parameter>")  # around one value in it
    CALL_ENDS = ("</function>", "</tool_call>")  # a client stop string that holds one can end a call (whole_at_stop)

    TURN_END = "<|im_end|>"  # the end token only the model writes: a reply that ends with it was not cut (Job.model_ended)
    effort_rules = None      # think_budget.EffortRules of the model's template (None: the template's own, or probed)
    REPLY_TAGS = (*PARSER_TAGS, "<|im_end|>", "<|endoftext|>")
    VERBATIM = False
    SIDE_EFFORT = False
    stop_spans = None
    reply_content = None

    # ---- prompt side
    def template(self, prof):
        return None

    def system_end(self, tok, ids):
        return None

    def schema_kw(self, kw, schema, body):
        kw["enable_thinking"] = False  # (constrained from the first token: no thinking)

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        raise NotImplementedError

    def prepare(self, messages):
        return messages

    def tuned(self, src):
        return src

    def settled(self, template):
        return None

    def message_at(self, tok, ids, i):
        """(number from 1, role) of the message that token i of a prompt (array) lies in, None: not known. For the log, so never
        text of the message. Here the formats that write <|im_start|>role or <|start|>role."""
        part = ids[:i + 1]
        for m in map(tok.token_to_id, ("<|im_start|>", "<|start|>")):
            if m is not None and m in part:
                k = i - part[::-1].index(m)
                return part.count(m), tok.decode(list(ids[k + 1:k + 2])).strip()
        return None

    # ---- reply side
    def parse_calls(self, text, tools, ended=False):
        raise NotImplementedError

    def split_cut(self, parser):
        return self.split_open(parser.tool_text)

    def split_open(self, t):
        """(the complete calls, the rest from the first call that is not) of a text that was cut. A call is complete at its
        closing token, and only when each value opened in it is closed and nothing but the next call follows: a file that
        quotes closing tags has them inside an open value, with more of its text after them. The price, in a cut reply: a
        call whose tags do not balance (a forgotten closing tag, a quoted opening one) or that prose follows is not
        complete, nor are the calls after it. Not seen: a cut right after quoted tags that balance the open value."""
        call, end = self.CALL_TAGS
        if OUT_MARK in t and not self.CALL_TEXT:
            call, end = mark(call), mark(end)
        pos = 0
        while True:
            s = t.find(call, pos)
            if s < 0:
                return t, ""
            e = t.find(end, s)
            if e < 0 or not self.values_closed(t[s:e]):
                return t[:s], t[s:]
            pos = e + len(end)
            rest = t[pos:].lstrip()
            while rest.startswith(end):  # (a loop of closing tokens after the call)
                rest = rest[len(end):].lstrip()
            if not self.call_follows(rest, call):
                return t[:s], t[s:]

    def cut_open(self, text_mk):
        """(open reasoning needs no rule here: the template closes it, so such a reply is another text when it comes back)"""
        return mark(self.CALL_TAGS[0]) in text_mk and bool(self.split_open(text_mk)[1])

    def call_follows(self, rest, call):
        """After a call's closing token (rest: without leading whitespace): nothing more, or the next call."""
        return rest.startswith(call) or not rest

    def values_closed(self, call):
        call = unmark(call)
        return call.count(self.VALUE_TAGS[0]) == call.count(self.VALUE_TAGS[1])

    def whole_at_stop(self, text_mk, stop):
        """The client's stop string is the end of a call itself (it begins with a closing tag and holds the call's own), and
        with it every value is closed: the call the reply was cut in is complete. (Not seen: such a stop string that hit the
        same tags quoted in a value.)"""
        part = self.split_open(text_mk.rsplit(mark("</think>"), 1)[-1])[1]
        return (bool(part) and stop.lstrip().startswith("</") and any(x in stop for x in self.CALL_ENDS)
                and self.values_closed(part + stop))

    def mend(self, tool_text, tools):
        """The tool text of a reply that the model ended itself, with calls that cannot be read made readable"""
        return tool_text

    def unread(self, tool_text):
        """No call of a reply that the model ended itself can be read, though mend() may send one without arguments: complete()
        samples a reply of nothing else again. False: what mend() makes of it goes out at once"""
        return False

    def leftover(self, tool_text):
        return ""

    def plain(self, tool_text):
        return unmark(tool_text)

    def marks(self, tok):
        return {}

    def think_ids(self, tok, default):
        return default

    def tier(self):
        return tool_choice.Tier

    def structured(self, tok, c):
        pass

    def answer_call(self, job):
        """The reply's answer (marked text: after the real </think>, before the first real tool call) and whether the
        reply made a tool call: a real <tool_call> token, not the text (review L3)."""
        ans = job.text_mk
        if mark("</think>") in ans:
            ans = ans.split(mark("</think>"), 1)[1]
        return ans.split(mark("<tool_call>"), 1)[0], mark("<tool_call>") in job.text_mk
