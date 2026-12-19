"""The jinja chat template renderer (HF chat_template.jinja semantics)."""
import json
from datetime import datetime

import jinja2
import jinja2.ext


class _GenerationTag(jinja2.ext.Extension):
    """HF's {% generation %} ... {% endgeneration %} (marks the assistant tokens for training masks): renders its body
    as is. [ink-srv-capi] Inkling 2's template uses it; the other templates never do."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


class Template:
    def __init__(self, path):
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 extensions=["jinja2.ext.loopcontrols", _GenerationTag])

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)

        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        self.t = env.from_string(open(path).read())

    def render(self, messages, tools=None, **kw):
        return self.t.render(messages=messages, tools=tools or None, add_generation_prompt=True,
                             **{k: v for k, v in kw.items() if v is not None})
