import asyncio
from http import HTTPStatus

from httpx import ASGITransport, AsyncClient, Response

from app.main import app


def test_health_returns_ok() -> None:
    async def request_health() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get("/health")

    response = asyncio.run(request_health())

    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"status": "ok"}
