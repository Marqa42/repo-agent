import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from app.api import limits, repositories
from app.core.config import Settings
from app.main import create_app
from app.schemas.repository import RepositoryInfo, RepositoryScanResult

URL = "https://github.com/example/project"
SCAN = "/api/v1/repositories/scan"
ARCH = "/api/v1/repositories/architecture"


def empty_scan() -> RepositoryScanResult:
    return RepositoryScanResult(
        repository=RepositoryInfo(
            url=f"{URL}.git", owner="example", name="project", commit_hash="a" * 40
        ),
        files=[],
        directories=[],
        file_count=0,
        languages={},
        readme_files=[],
        dependency_files=[],
    )


def test_rate_limit_is_global_per_worker_and_health_is_exempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REPOAGENT_API_REQUESTS_PER_MINUTE", "1")
    monkeypatch.setattr(repositories, "scan_repository", lambda *args: empty_scan())
    now = 100.0
    monkeypatch.setattr(limits, "monotonic", lambda: now)

    async def check() -> None:
        nonlocal now
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            assert (await client.post(SCAN, json={"url": URL})).status_code == 200
            blocked = await client.post(
                ARCH, json={"url": URL}, headers={"X-Forwarded-For": "192.0.2.8"}
            )
            assert blocked.status_code == 429
            assert blocked.headers["retry-after"] == "60"
            assert (await client.get("/health")).status_code == 200
            now += 60
            assert (await client.post(SCAN, json={"url": URL})).status_code == 200

    asyncio.run(check())


def test_concurrent_slot_is_released_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        entered = asyncio.Event()

        async def slow(*args: object) -> None:
            entered.set()
            await asyncio.Future()

        monkeypatch.setenv("REPOAGENT_API_MAX_CONCURRENT_OPERATIONS", "1")
        monkeypatch.setattr(repositories, "analyze_architecture", slow)
        monkeypatch.setattr(repositories, "scan_repository", lambda *args: empty_scan())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()),
            base_url="http://testserver",
        ) as client:
            work = asyncio.create_task(client.post(ARCH, json={"url": URL}))
            await asyncio.wait_for(entered.wait(), 2)
            blocked = await client.post(SCAN, json={"url": URL})
            assert blocked.status_code == 429
            assert blocked.json()["detail"] == "Repository operations are busy"
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
            assert (await client.post(SCAN, json={"url": URL})).status_code == 200

    asyncio.run(check())


def test_large_streaming_request_is_rejected_before_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("Oversized body reached operation")

    monkeypatch.setattr(repositories, "scan_repository", unexpected)

    async def check() -> None:
        async def chunks() -> AsyncIterator[bytes]:
            yield b" " * 3000
            yield b" " * 2000

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(Settings())),
            base_url="http://testserver",
        ) as client:
            response = await client.post(SCAN, content=chunks())
            assert response.status_code == 413

    asyncio.run(check())
