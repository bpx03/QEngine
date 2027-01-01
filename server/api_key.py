"""Optional API key (QE_API_KEY), shared by the main app, the replica router and DSV4-legacy.

Empty / whitespace-only QE_API_KEY = off: no middleware is registered, so the flag-off path is unchanged.
GET /health stays public for liveness and readiness probes (e.g. llama-swap, containers, load balancers).
"""
import hmac

from fastapi.responses import JSONResponse

from qe_env import env_str


def _clean_key(key):
    """Strip an API key and reject control characters (CR/LF/NUL cannot travel in HTTP headers)."""
    k = key.strip() if key else ""
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in k):
        raise ValueError("QE_API_KEY must not contain control characters")
    return k


def api_key():
    """The configured key, stripped; '' when authentication is off."""
    return _clean_key(env_str("QE_API_KEY"))


def auth_headers(key=None):
    """Headers for internal HTTP calls between the replica router and its workers."""
    key = api_key() if key is None else _clean_key(key)
    if not key:
        return {}
    if key.isascii():
        return {"Authorization": f"Bearer {key}"}
    return {b"Authorization": b"Bearer " + key.encode("utf-8")}


def _authorized(headers, want):
    """Check raw ASGI (name, value) byte headers for a matching Bearer token or x-api-key."""
    for name, val in headers:
        k = name.lower()
        if k == b"authorization":
            v = val.strip()
            if v[:7].lower() == b"bearer ":
                tok = v[7:].strip()
                if tok and hmac.compare_digest(tok, want):
                    return True
        elif k == b"x-api-key":
            tok = val.strip()
            if tok and hmac.compare_digest(tok, want):
                return True
    return False


class _ApiKeyMiddleware:
    """Pure ASGI middleware: no BaseHTTPMiddleware task groups or stream wrapping on SSE / disconnect watches."""

    def __init__(self, app, want):
        self.app = app
        self.want = want

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if (scope.get("method") == "GET" and path == "/health") or _authorized(scope.get("headers") or (), self.want):
            await self.app(scope, receive, send)
            return
        if path == "/v1/messages" or path.startswith("/v1/messages/"):
            body = {"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}}
        else:
            body = {"error": {"message": "Invalid API key", "type": "authentication_error", "code": "invalid_api_key"}}
        resp = JSONResponse(body, status_code=401, headers={"WWW-Authenticate": "Bearer"})
        await resp(scope, receive, send)


def add_auth(app, key=None, log=True):
    """Register the key check on app when a key is set; returns the key ('' = off)."""
    key = api_key() if key is None else _clean_key(key)
    if not key:
        return ""
    app.add_middleware(_ApiKeyMiddleware, want=key.encode("utf-8"))
    if log:
        print("[server] API key required (QE_API_KEY): Authorization: Bearer <key> or x-api-key (GET /health public)",
              flush=True)
    return key
