import os
import re
import stat
from contextlib import ExitStack
from pathlib import Path

from app.schemas.repository import RepositoryScanResult

MAX_FILE_BYTES = 65536

SECRET = re.compile(
    r"""(?ix)
    -----BEGIN[\x20\t]+[^\r\n-]*(?:PRIVATE[\x20\t]+KEY|PGP[\x20\t]+PRIVATE)
    |\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}
        |github_pat_[A-Za-z0-9_]{12,}|xox[baprs]-[A-Za-z0-9-]{10,}
        |(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{30,})
    |\b(?:[\w-]{1,64}[_-])?(?:password|passwd|passphrase|secret|token
        |api[ _-]?key|access[ _-]?key|
        client[ _-]?secret|private[ _-]?key)[\w-]{0,40}["']?\s*[:=]\s*["']?[^\s"',}\]]+
    |\b(?:Bearer|Basic)[\x20\t]+[A-Za-z0-9+/=_-]{8,}
    |://[^\s/@]+:[^\s/@]+@
    |\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+
    """
)
UNSAFE_TEXT = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


class SourceUnavailable(Exception):
    pass


class RepositoryReader:
    def __init__(self, root: Path, scan: RepositoryScanResult) -> None:
        self.root = root
        self.files = {
            file.path: file
            for file in scan.files
            if file.path.isprintable() and not SECRET.search(file.path)
        }

    def read_source(self, path: str) -> str:
        return "\n".join(self.read_lines(path))

    def read_lines(self, path: str) -> list[str]:
        if path not in self.files:
            raise SourceUnavailable("Path is not on the scanner allowlist")
        parts = path.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise SourceUnavailable("Invalid relative path")
        # Open each component relative to its parent descriptor. O_NOFOLLOW
        # prevents both the final file and intermediate directories being links.
        with ExitStack() as stack:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            parent = os.open(self.root, directory_flags)
            stack.callback(os.close, parent)
            for part in parts[:-1]:
                parent = os.open(part, directory_flags, dir_fd=parent)
                stack.callback(os.close, parent)
            fd = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise SourceUnavailable("Path is not a regular file")
                raw = source.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise SourceUnavailable("File exceeds the content inspection limit")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise SourceUnavailable("File is not UTF-8 text") from None
        if SECRET.search(text):
            raise SourceUnavailable("File withheld because it may contain secrets")
        if UNSAFE_TEXT.search(text):
            raise SourceUnavailable("File contains unsupported control characters")
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        return [line.removesuffix("\r") for line in lines]
