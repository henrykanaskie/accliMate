"""Rejects requests that did not come from this app's own pages.

The server has no login, so a browser on this machine is the trust boundary.
Binding to loopback is not enough: any website open in that browser can send
requests here, or point its own host name at 127.0.0.1 (DNS rebinding).
"""
from __future__ import annotations

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]")
_PAGES = {"/", "/index.html", "/view.html"}


def _rejection(scope) -> tuple[int, str] | None:
    headers = Headers(scope=scope)
    port = (scope.get("server") or ("", None))[1]
    hosts = {f"{h}:{port}" for h in _LOOPBACK_HOSTS}
    if port == 80:
        hosts.update(_LOOPBACK_HOSTS)

    if headers.get("host", "").lower() not in hosts:
        return 421, "Unrecognized Host header"

    # Applies to GETs as well: some of them start LLM work or write caches.
    origin = headers.get("origin")
    site = headers.get("sec-fetch-site")
    if origin is not None:
        own = origin.lower() in {f"http://{h}" for h in hosts}
    else:
        own = site in (None, "same-origin", "none")
    if not own:
        # Following a link to one of the pages is fine. The pages start no work
        # on load. Framing them is not.
        is_link = (
            scope["method"] in ("GET", "HEAD")
            and scope["path"] in _PAGES
            and origin is None
            and headers.get("sec-fetch-dest") == "document"
        )
        if not is_link:
            return 403, "Cross-site request rejected"

    has_body = headers.get("content-length", "0") != "0" or "transfer-encoding" in headers
    if scope["method"] not in ("GET", "HEAD", "OPTIONS") and has_body:
        if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return 415, "Content-Type must be application/json"
    return None


class RequestGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            rejected = _rejection(scope)
            if rejected:
                status, detail = rejected
                await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
                return
        await self.app(scope, receive, send)
