import codecs
import stat
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from time import monotonic

from app.core.config import Settings
from app.core.scan_limits import ScanLimitExceeded, remaining_time
from app.schemas.repository import (
    FileInfo,
    RepositoryInfo,
    RepositoryRequest,
    RepositoryScanResult,
)
from app.tools.git_repository import downloaded_repository

LANGUAGES = {
    ".c": "C",
    ".cpp": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".h": "C/C++",
    ".html": "HTML",
    ".java": "Java",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".kt": "Kotlin",
    ".php": "PHP",
    ".py": "Python",
    ".rb": "Ruby",
    ".rs": "Rust",
    ".sh": "Shell",
    ".sql": "SQL",
    ".swift": "Swift",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
}
IGNORED_DIRECTORIES = {
    ".aws",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".ssh",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
SECRET_NAMES = {
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "credentials",
    "credentials.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
}
IGNORED_SUFFIXES = {
    ".bin",
    ".class",
    ".dll",
    ".exe",
    ".gif",
    ".gz",
    ".ico",
    ".jar",
    ".jpeg",
    ".jpg",
    ".key",
    ".p12",
    ".pdf",
    ".pem",
    ".pfx",
    ".png",
    ".pyc",
    ".so",
    ".sqlite",
    ".tar",
    ".webp",
    ".zip",
}
DEPENDENCY_NAMES = {
    "cargo.lock",
    "cargo.toml",
    "composer.json",
    "composer.lock",
    "gemfile",
    "gemfile.lock",
    "go.mod",
    "go.sum",
    "package.json",
    "package-lock.json",
    "pipfile",
    "pipfile.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pom.xml",
    "pyproject.toml",
    "uv.lock",
    "yarn.lock",
    "build.gradle",
    "build.gradle.kts",
}


def is_text_file(path: Path) -> bool:
    with path.open("rb") as source:
        sample = source.read(8192)
    if any(byte < 32 and byte not in b"\t\n\r\f\x1b" for byte in sample):
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)
    except UnicodeDecodeError:
        return False
    return True


def is_excluded_file(name: str, suffix: str) -> bool:
    return (
        name == ".env"
        or name.startswith(".env.")
        or name in SECRET_NAMES
        or suffix in IGNORED_SUFFIXES
    )


def is_utf8_name(name: str) -> bool:
    # POSIX filenames can contain bytes that cannot be represented in JSON.
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def raise_walk_error(error: OSError) -> None:
    raise error


def scan_worktree(
    root: Path,
    max_files: int,
    deadline: float,
    *,
    check_cancel: Callable[[], object] | None = None,
) -> tuple[list[FileInfo], list[str]]:
    files: list[FileInfo] = []
    directories: set[str] = set()
    inspected = 0
    for directory, subdirs, names in root.walk(on_error=raise_walk_error):
        remaining_time(deadline)
        if check_cancel is not None:
            check_cancel()
        subdirs[:] = [
            name
            for name in subdirs
            if name.casefold() not in IGNORED_DIRECTORIES and is_utf8_name(name)
        ]
        for name in names:
            remaining_time(deadline)
            if check_cancel is not None:
                check_cancel()
            path = directory / name
            entry = path.lstat()
            if not stat.S_ISREG(entry.st_mode):
                continue
            inspected += 1
            if inspected > max_files:
                raise ScanLimitExceeded("Repository exceeds the file count limit")
            suffix = path.suffix.casefold()
            if (
                not is_utf8_name(name)
                or is_excluded_file(name.casefold(), suffix)
                or not is_text_file(path)
            ):
                continue
            relative = path.relative_to(root)
            files.append(
                FileInfo(
                    path=relative.as_posix(),
                    size_bytes=entry.st_size,
                    language=LANGUAGES.get(suffix),
                )
            )
            directories.update(
                parent.as_posix() for parent in relative.parents if parent != Path(".")
            )
    remaining_time(deadline)
    return sorted(files, key=lambda file: file.path), sorted(directories)


def scan_repository(
    request: RepositoryRequest, settings: Settings
) -> RepositoryScanResult:
    deadline = monotonic() + settings.scan_timeout_seconds
    with downloaded_repository(request.url, settings.scan_max_bytes, deadline) as (
        root,
        commit_hash,
    ):
        return scan_checkout(
            request, root, commit_hash, settings.scan_max_files, deadline
        )


def scan_checkout(
    request: RepositoryRequest,
    root: Path,
    commit_hash: str,
    max_files: int,
    deadline: float,
    *,
    check_cancel: Callable[[], object] | None = None,
) -> RepositoryScanResult:
    files, directories = scan_worktree(
        root, max_files, deadline, check_cancel=check_cancel
    )
    owner, name = request.url.removeprefix("https://github.com/").split("/")
    languages = Counter(file.language for file in files if file.language is not None)
    readme_files = []
    dependency_files = []
    for file in files:
        name_lower = Path(file.path).name.casefold()
        if name_lower.split(".", 1)[0] == "readme":
            readme_files.append(file.path)
        if name_lower in DEPENDENCY_NAMES or (
            name_lower.startswith("requirements")
            and name_lower.endswith((".txt", ".in"))
        ):
            dependency_files.append(file.path)

    remaining_time(deadline)
    return RepositoryScanResult(
        repository=RepositoryInfo(
            url=request.url,
            owner=owner,
            name=name.removesuffix(".git"),
            commit_hash=commit_hash,
        ),
        files=files,
        directories=directories,
        file_count=len(files),
        languages=dict(sorted(languages.items())),
        readme_files=readme_files,
        dependency_files=dependency_files,
    )
