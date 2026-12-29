"""GET / on the API port: what this server is and where to go from here. A browser gets a small page, every other client JSON."""
from html import escape

from starlette.responses import HTMLResponse, JSONResponse

DOCS = "https://github.com/bpx03/QEngine#chat-and-coding-applications"
LOCAL = ("127.0.0.1", "::1", "localhost")
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QEngine</title>
<style>:root{color-scheme:light dark}body{font:16px/1.55 system-ui,sans-serif;max-width:44rem;margin:3rem auto;padding:0 1rem}
code,pre{font:14px/1.5 ui-monospace,monospace}pre{padding:.8rem;border:1px solid #8886;border-radius:6px;overflow-x:auto}dt{font-weight:600;margin-top:.8rem}dd{margin:0}</style></head>
<body><h1>QEngine is running</h1><p>This port is the API. It has no chat page of its own: connect a chat or coding application to it (<a href="%(docs)s">how to</a>).</p>
<dl><dt>Model</dt><dd><code>%(model)s</code></dd><dt>Base URL for OpenAI clients</dt><dd><code>%(base)s/v1</code> (API key: any value)</dd>
<dt>Base URL for Anthropic clients</dt><dd><code>%(base)s</code></dd><dt>Dashboard</dt><dd>%(dash)s</dd></dl>
<p>A first request:</p><pre>curl %(base)s/v1/chat/completions -H 'Content-Type: application/json' \\
  -d '{"model": "%(model)s", "messages": [{"role": "user", "content": "Hello"}]}'</pre></body></html>"""


def start_page(req, args):
    model, port = args.served_name, args.metrics_port
    base = f"{req.url.scheme}://{req.url.netloc}"
    here = (req.client.host if req.client else "") in LOCAL
    open_ = args.metrics_host not in LOCAL   # (from another computer only with --metrics-host)
    if "text/html" not in req.headers.get("accept", ""):
        return JSONResponse({"status": "ok", "server": "qengine", "model": model, "openai_base_url": base + "/v1", "anthropic_base_url": base,
                             "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/models", "/health"], "docs": DOCS})
    if not port:
        dash = "off (<code>--metrics-port</code>)"
    elif here or open_:
        url = escape(f"{req.url.scheme}://{f'[{req.url.hostname}]' if ':' in (req.url.hostname or '') else req.url.hostname}:{port}", quote=True)
        dash = f'<a href="{url}">{url}</a>'
    else:
        dash = f"port {port}, on the server itself only; <code>--metrics-host 0.0.0.0</code> opens it for other computers"
    return HTMLResponse(PAGE % {"docs": DOCS, "model": escape(model), "base": escape(base), "dash": dash})
