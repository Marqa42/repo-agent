from html import unescape
from string import punctuation
from urllib.parse import quote

from markdown_it import MarkdownIt
from markdown_it.token import Token

from app.schemas.repository import RepositoryInfo, normalize_repository_url
from app.services.source_links import COMMIT_HASH
from app.tools.repository_reader import SECRET


def plain(value: str) -> str:
    if SECRET.search(value) or SECRET.search(unescape(value)):
        return "Скрыто фильтром содержимого"
    return "".join(char if char.isprintable() else " " for char in value)


def github_link(
    repository: RepositoryInfo,
    path: str,
    start: int | None = None,
    end: int | None = None,
) -> str | None:
    if (
        not COMMIT_HASH.fullmatch(repository.commit_hash)
        or not path.isprintable()
        or "\\" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or SECRET.search(path)
        or SECRET.search(repository.url)
    ):
        return None
    try:
        base = normalize_repository_url(repository.url).removesuffix(".git")
    except ValueError:
        return None
    anchor = ""
    if start is not None or end is not None:
        if start is None or end is None or not 1 <= start <= end:
            return None
        anchor = f"#L{start}-L{end}"
    return f"{base}/blob/{repository.commit_hash}/{quote(path, safe='/')}{anchor}"


def render_inline(tokens: list[Token], sources: set[str]) -> str:
    pieces: list[str] = []
    links: list[str | None] = []
    for token in tokens:
        if token.type == "link_open":
            address = token.attrGet("href")
            links.append(address if address in sources else None)
            if links[-1] is not None:
                pieces.append("[")
        elif token.type == "link_close":
            address = links.pop()
            if address is not None:
                pieces.append(f"]({address})")
        elif token.type in {"text", "code_inline"}:
            pieces.append(
                "".join(
                    f"&#{ord(char)};" if char in punctuation else char
                    for char in plain(token.content)
                )
            )
        elif token.type in {"softbreak", "hardbreak"}:
            pieces.append(" ")
        elif token.type in {"strong_open", "strong_close"}:
            pieces.append("**")
        elif token.type in {"em_open", "em_close"}:
            pieces.append("*")
    return "".join(pieces)


def safe_markdown(value: str, sources: set[str]) -> str:
    """Rebuild a small Markdown subset; fences are displayed as inert text."""
    lines: list[str] = []
    prefix = ""
    for token in MarkdownIt("commonmark", {"html": False, "linkify": False}).parse(
        value
    ):
        if token.type == "heading_open":
            prefix = "#" * min(int(token.tag[1:]), 6) + " "
        elif token.type == "list_item_open":
            prefix = "- "
        elif token.type == "inline":
            if SECRET.search(unescape(token.content)):
                lines.append(prefix + "Скрыто фильтром содержимого")
            else:
                lines.append(prefix + render_inline(token.children or [], sources))
            if not prefix.startswith("-"):
                lines.append("")
            prefix = ""
        elif token.type in {"bullet_list_close", "ordered_list_close"}:
            lines.append("")
        elif token.type in {"fence", "code_block"}:
            if SECRET.search(token.content):
                lines.extend(["Скрыто фильтром содержимого", ""])
            else:
                # Indented code never activates Mermaid, HTML or repository URLs.
                lines.extend(
                    f"    {plain(line)}" for line in token.content.splitlines()
                )
                lines.append("")
    return "\n".join(lines).strip("\n") + "\n"
