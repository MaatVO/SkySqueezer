"""Access token for the web UIs (shared servers: other users can reach localhost ports)."""

import secrets

from fastapi.responses import PlainTextResponse, RedirectResponse
from starlette.requests import HTTPConnection


class TokenMiddleware:
    """Plain ASGI, so that WebSocket connections are checked as well as pages."""

    def __init__(self, app, token: str):
        self.app, self.token = app, token

    def right(self, token: str) -> bool:
        return secrets.compare_digest(token.encode("utf-8", "replace"), self.token.encode())  # bytes: any character

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        answer = self.refusal(HTTPConnection(scope))
        if answer is None:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()  # websocket.connect
            return await send({"type": "websocket.close", "code": 1008})
        await answer(scope, receive, send)

    def refusal(self, request: HTTPConnection):
        """None when the connection may pass, else the response to give instead."""
        path = request.url.path
        if (path.startswith("/_nicegui/") and not path.startswith("/_nicegui/client")) or path.startswith("/_sks/"):
            return None  # static assets (/_sks/: the app's own, public data such as the basemap)
        # browsers share cookies between ports of one host: the laptop app and the servers it forwards are all
        # "localhost", so the cookie is named after the port the browser sees
        name = f"edh_token_{request.url.port or 80}"
        q = request.query_params.get("token")
        if q and self.right(q):
            resp = RedirectResponse(url=path)
            resp.set_cookie(name, self.token, httponly=True, samesite="strict")
            return resp
        c = request.cookies.get(name, "")
        if c and self.right(c):
            return None
        return PlainTextResponse("Open the link with the access token printed by `sks-dl serve`.", status_code=401)
