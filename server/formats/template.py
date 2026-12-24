"""The jinja chat template renderer (HF chat_template.jinja semantics)."""
import json
from datetime import datetime

import jinja2
import jinja2.ext

from formats.settled import Settled, template_id


class _GenerationTag(jinja2.ext.Extension):
    """HF's {% generation %} ... {% endgeneration %} (marks the assistant tokens for training masks): renders its body
    as is. [ink-srv-capi] Inkling 2's template uses it; the other templates never do."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


class Template:
    """fmt: the model's ChatFormat, which knows what in its template can be written faster (tuned) and up to where the text of a
    conversation does not change any more (settled); None: every prompt is rendered whole."""

    def __init__(self, path, fmt=None):
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 extensions=["jinja2.ext.loopcontrols", _GenerationTag])

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)

        env.globals["raise_exception"] = raise_exception
        self.calendar = {}  # the forms of the date the template asks for

        def strftime_now(form):
            self.calendar[form] = None
            return datetime.now().strftime(form)
        env.globals["strftime_now"] = strftime_now
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        src = open(path, encoding="utf-8").read()
        rule = fmt.settled(template_id(src)) if fmt is not None else None
        self.t = env.from_string(fmt.tuned(src) if fmt is not None else src)
        self.settled = Settled(self._write, rule, lambda: tuple(datetime.now().strftime(f) for f in list(self.calendar))) if rule else None

    def _write(self, messages, tools, open_, kw):
        return self.t.render(messages=messages, tools=tools, add_generation_prompt=open_, **kw)

    def render(self, messages, tools=None, **kw):
        kw = {k: v for k, v in kw.items() if v is not None}
        text = self.settled.text(messages, tools or None, kw) if self.settled is not None and messages else None
        return self._write(messages, tools or None, True, kw) if text is None else text
