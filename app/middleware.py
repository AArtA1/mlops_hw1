"""Small ASGI adjustments around the FastAPI app."""

from starlette.types import ASGIApp, Receive, Scope, Send

from app.errors import error_response


class DeclaredBodyLimit:
    """Reject an oversized Content-Length with a protocol error object.

    FastAPI's own max_body_size answers such requests in plain text. It still guards the bodies that come
    without a Content-Length, and reports those through the handlers above.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            declared = dict(scope["headers"]).get(b"content-length", b"0")
            if declared.isdigit() and int(declared) > self.max_bytes:
                response = error_response(
                    413, f"request body is larger than {self.max_bytes} bytes", {"Connection": "close"}
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class JsonByDefault:
    """Read every POST body as JSON, whatever its Content-Type says.

    The protocol has no other request format, while FastAPI refuses to parse JSON that arrives without the
    header or with the form type that `curl -d` sends.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST":
            headers = [(name, value) for name, value in scope["headers"] if name != b"content-type"]
            scope = {**scope, "headers": [*headers, (b"content-type", b"application/json")]}
        await self.app(scope, receive, send)
