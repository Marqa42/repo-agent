import asyncio
import math
from collections import deque
from time import monotonic

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_REQUEST_BYTES = 4096
BODY_TIMEOUT_SECONDS = 10


class RepositoryLimits:
    """Process-local admission control for repository operations."""

    def __init__(self, app: ASGIApp, *, per_minute: int, concurrent: int) -> None:
        self.app = app
        self.per_minute = per_minute
        self.concurrent = concurrent
        self.active = 0
        self.starts: deque[float] = deque()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        if scope["method"] != "POST" or not path.startswith("/api/v1/repositories/"):
            await self.app(scope, receive, send)
            return

        now = monotonic()
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        if len(self.starts) >= self.per_minute:
            retry = max(1, math.ceil(self.starts[0] + 60 - now))
            await JSONResponse(
                {"detail": "Repository request rate limit reached"},
                status_code=429,
                headers={"Retry-After": str(retry)},
            )(scope, receive, send)
            return
        if self.active >= self.concurrent:
            await JSONResponse(
                {"detail": "Repository operations are busy"},
                status_code=429,
            )(scope, receive, send)
            return

        self.starts.append(now)
        self.active += 1
        try:
            await self.run_bounded(scope, receive, send)
        finally:
            self.active -= 1

    async def run_bounded(self, scope: Scope, receive: Receive, send: Send) -> None:
        body = bytearray()
        try:
            async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                        await JSONResponse(
                            {"detail": "Repository request body too large"},
                            status_code=413,
                        )(scope, receive, send)
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            await JSONResponse(
                {"detail": "Timed out receiving repository request"},
                status_code=408,
            )(scope, receive, send)
            return

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
