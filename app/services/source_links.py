import re
from collections.abc import Callable
from urllib.parse import quote

from app.schemas.repository import RepositoryInfo, normalize_repository_url
from app.tools.repository_reader import SECRET, SourceUnavailable

COMMIT_HASH = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")


def visible_path(path: str) -> bool:
    return (
        bool(path)
        and path.isprintable()
        and "\\" not in path
        and all(part and not part.startswith(".") for part in path.split("/"))
        and not SECRET.search(path)
    )


class SourceVerifier:
    def __init__(
        self,
        repository: RepositoryInfo,
        paths: set[str],
        read_lines: Callable[[str], list[str]],
    ) -> None:
        if COMMIT_HASH.fullmatch(repository.commit_hash) is None:
            raise ValueError("Expected an exact Git commit hash")
        self.url = normalize_repository_url(repository.url).removesuffix(".git")
        self.commit = repository.commit_hash
        self.paths = paths
        self.read_lines = read_lines
        self.line_counts: dict[str, int] = {}

    def link(self, path: str | None, start: int | None, end: int | None) -> str | None:
        if (
            path is None
            or path not in self.paths
            or not visible_path(path)
            or start is None
            or end is None
            or not 1 <= start <= end
        ):
            return None
        if path not in self.line_counts:
            try:
                self.line_counts[path] = len(self.read_lines(path))
            except (OSError, SourceUnavailable):
                self.line_counts[path] = 0
        if end > self.line_counts[path]:
            return None
        encoded = quote(path, safe="/")
        return f"{self.url}/blob/{self.commit}/{encoded}#L{start}-L{end}"
