import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.repository_scan import scan_checkout
from app.tools.git_repository import check_clone_time, prepare_repository


async def run_local[T](
    function: Callable[[], T], on_cancel: Callable[[], None] | None = None
) -> T:
    # The directory must outlive its worker even if the awaiting task is cancelled.
    worker = asyncio.create_task(run_in_threadpool(function))
    cancellation = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as error:
            cancellation = error
            if on_cancel is not None:
                on_cancel()
        except Exception:
            break
    if cancellation is not None:
        if not worker.cancelled():
            worker.exception()
        raise cancellation
    return worker.result()


@asynccontextmanager
async def repository_checkout(
    request: RepositoryRequest, settings: Settings, deadline: float
) -> AsyncIterator[tuple[Path, RepositoryScanResult]]:
    scan_deadline = min(deadline, monotonic() + settings.scan_timeout_seconds)
    directory = TemporaryDirectory(prefix="repoagent-")
    root = Path(directory.name) / "repository"
    cancelled = Event()

    def prepare() -> RepositoryScanResult:
        commit = prepare_repository(
            request.url, root, settings.scan_max_bytes, scan_deadline, cancel=cancelled
        )
        return scan_checkout(
            request,
            root,
            commit,
            settings.scan_max_files,
            scan_deadline,
            check_cancel=partial(check_clone_time, scan_deadline, cancelled),
        )

    try:
        scan = await run_local(prepare, cancelled.set)
        yield root, scan
    finally:
        await run_local(directory.cleanup)
