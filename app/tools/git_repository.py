import os
import shutil
import signal
import stat
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from git import Git, Repo
from git.exc import GitError

from app.core.scan_limits import ScanLimitExceeded, ScanTimedOut, remaining_time
from app.schemas.repository import normalize_repository_url


class RepositoryUnavailable(Exception):
    pass


def check_download_size(
    root: Path, max_bytes: int, deadline: float, cancel: Event | None
) -> None:
    size = 0
    for directory, _, files in root.walk():
        check_clone_time(deadline, cancel)
        for name in files:
            check_clone_time(deadline, cancel)
            try:
                entry = (directory / name).lstat()
            except FileNotFoundError:
                # Git can rename pack files while a size check is in progress.
                continue
            if stat.S_ISREG(entry.st_mode):
                size += entry.st_size
                if size > max_bytes:
                    raise ScanLimitExceeded("Repository exceeds the size limit")


def clone_repository(
    url: str,
    root: Path,
    max_bytes: int,
    deadline: float,
    *,
    cancel: Event | None = None,
) -> None:
    executable = shutil.which(Git.GIT_PYTHON_GIT_EXECUTABLE or "git")
    if executable is None:
        raise FileNotFoundError("Git executable is unavailable")
    command = [
        executable,
        "-c",
        "http.followRedirects=false",
        "-c",
        f"core.hooksPath={os.devnull}",
        "clone",
        "--quiet",
        "--depth=1",
        "--single-branch",
        "--no-tags",
        "--no-recurse-submodules",
        "--template=",
        "--",
        normalize_repository_url(url),
        str(root),
    ]
    # Use an explicit environment so Git cannot inherit credential helpers,
    # URL rewrites, checkout filters or protocol settings from the server.
    env = {
        "PATH": os.defpath,
        "HOME": str(root.parent),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ALLOW_PROTOCOL": "https",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "LC_ALL": "C",
    }
    for key in ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
        if key in os.environ:
            env[key] = os.environ[key]
    check_clone_time(deadline, cancel)
    with subprocess.Popen(
        command,
        env=env,
        cwd=root.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as process:
        try:
            while True:
                try:
                    return_code = process.wait(
                        timeout=min(check_clone_time(deadline, cancel), 0.1)
                    )
                except subprocess.TimeoutExpired:
                    check_download_size(root, max_bytes, deadline, cancel)
                    continue
                check_download_size(root, max_bytes, deadline, cancel)
                remaining_time(deadline)
                if return_code:
                    raise RepositoryUnavailable("Could not clone the public repository")
                break
        except BaseException:
            # The transport and index-pack can survive termination of Git alone.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise


def check_clone_time(deadline: float, cancel: Event | None) -> float:
    if cancel is not None and cancel.is_set():
        raise ScanTimedOut("Repository preparation cancelled")
    return remaining_time(deadline)


@contextmanager
def downloaded_repository(
    url: str, max_bytes: int, deadline: float
) -> Iterator[tuple[Path, str]]:
    with TemporaryDirectory(prefix="repoagent-") as directory:
        root = Path(directory) / "repository"
        yield root, prepare_repository(url, root, max_bytes, deadline)


def prepare_repository(
    url: str,
    root: Path,
    max_bytes: int,
    deadline: float,
    *,
    cancel: Event | None = None,
) -> str:
    if cancel is None:
        clone_repository(url, root, max_bytes, deadline)
    else:
        clone_repository(url, root, max_bytes, deadline, cancel=cancel)
    check_clone_time(deadline, cancel)
    try:
        with Repo(root) as repository:
            commit_hash = repository.head.commit.hexsha
    except (GitError, ValueError) as error:
        raise RepositoryUnavailable("Repository has no readable HEAD commit") from error
    check_clone_time(deadline, cancel)
    return commit_hash
