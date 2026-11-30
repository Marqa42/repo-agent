import re
from collections.abc import Callable
from pathlib import PurePosixPath
from string import punctuation
from typing import Literal
from urllib.parse import quote

from app.analysis.architecture import render_mermaid
from app.core.scan_limits import ScanLimitExceeded
from app.schemas.analysis import ProjectAnalysis
from app.schemas.architecture import ArchitectureGraph, MermaidDiagram
from app.schemas.documentation import DocumentationSource, RepositoryDocumentationResult
from app.schemas.repository import RepositoryScanResult, normalize_repository_url
from app.tools.repository_reader import SECRET, SourceUnavailable

MAX_MARKDOWN_BYTES = 64 * 1024
MAX_LISTED_FILES = 30
MAX_AGENT_ITEMS = 20
MISSING = "Недостаточно подтверждённых данных."
COMMIT_HASH = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")
HIDDEN_REFERENCE = re.compile(r"(?<![\w.])\.[\w-]+")
MANIFESTS = {
    "Cargo.toml": "Манифест Cargo",
    "go.mod": "Манифест Go Modules",
    "package.json": "Манифест npm-совместимого проекта",
    "poetry.lock": "Файл фиксации Poetry",
    "pom.xml": "Манифест Maven",
    "pyproject.toml": "Манифест Python",
    "uv.lock": "Файл фиксации uv",
}


def visible_path(path: str) -> bool:
    return (
        bool(path)
        and path.isprintable()
        and "\\" not in path
        and all(part and not part.startswith(".") for part in path.split("/"))
        and not SECRET.search(path)
    )


def markdown_text(value: str) -> str:
    # Entity-escape punctuation, including URL punctuation used by autolinkers.
    cleaned = " ".join("".join(c if c.isprintable() else " " for c in value).split())
    return "".join(f"&#{ord(c)};" if c in punctuation else c for c in cleaned)


def source_link(source: DocumentationSource) -> str:
    label = markdown_text(f"{source.path}:{source.start_line}–{source.end_line}")
    return f"[{source.id} · {label}]({source.url})"


def render_documentation(
    scan: RepositoryScanResult,
    analysis: ProjectAnalysis,
    graph: ArchitectureGraph,
    diagram: MermaidDiagram,
    read_lines: Callable[[str], list[str]],
    *,
    max_bytes: int = MAX_MARKDOWN_BYTES,
) -> RepositoryDocumentationResult:
    repository = scan.repository
    paths = sorted(file.path for file in scan.files if visible_path(file.path))
    allowed = set(paths)
    warnings: list[str] = []
    sources: list[DocumentationSource] = []
    line_counts: dict[str, int] = {}
    repo_url = normalize_repository_url(repository.url).removesuffix(".git")
    if COMMIT_HASH.fullmatch(repository.commit_hash) is None:
        raise ValueError("Expected an exact Git commit hash")

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    def model_text(value: str | None) -> str | None:
        if not value:
            return None
        if SECRET.search(value) or HIDDEN_REFERENCE.search(value):
            warn("Часть текста модели скрыта фильтром содержимого.")
            return None
        return markdown_text(value) or None

    def add_source(
        id_: str,
        kind: Literal["agent", "import"],
        path: str | None,
        start: int | None,
        end: int | None,
    ) -> DocumentationSource | None:
        if (
            path is None
            or path not in allowed
            or start is None
            or end is None
            or not 1 <= start <= end
        ):
            return None
        if path not in line_counts:
            try:
                line_counts[path] = len(read_lines(path))
            except (OSError, SourceUnavailable):
                line_counts[path] = 0
        if end > line_counts[path]:
            return None
        encoded_path = quote(path, safe="/")
        source = DocumentationSource(
            id=id_,
            kind=kind,
            path=path,
            start_line=start,
            end_line=end,
            url=f"{repo_url}/blob/{repository.commit_hash}/{encoded_path}#L{start}-L{end}",
        )
        sources.append(source)
        return source

    verified: dict[int, DocumentationSource] = {}
    observations: list[str] = []
    for item in analysis.evidence[:MAX_AGENT_ITEMS]:
        text = model_text(item.observation)
        if not text or item.id in verified or item.id <= 0:
            warn("Часть наблюдений модели исключена.")
            continue
        source = add_source(
            f"E{item.id}", "agent", item.path, item.start_line, item.end_line
        )
        if source is None:
            warn("Часть ссылок на строки не прошла проверку.")
            continue
        verified[item.id] = source
        observations.append(
            f"- **Интерпретация модели (гипотеза).** {text} ({source_link(source)})"
        )

    hypotheses = []
    for item in analysis.possible_features[:MAX_AGENT_ITEMS]:
        text = model_text(item.hypothesis)
        ids = list(dict.fromkeys(item.evidence_ids))
        if text and ids and all(id_ in verified for id_ in ids):
            refs = ", ".join(source_link(verified[id_]) for id_ in ids)
            hypotheses.append(f"- **Гипотеза.** {text} ({refs})")
        elif text:
            warn("Гипотезы с непроверенными ссылками исключены.")

    title = (
        markdown_text(repository.name)
        if not SECRET.search(repository.name)
        else "Проект"
    )
    purpose = model_text(analysis.purpose)
    description = model_text(analysis.description)
    architecture_summary = model_text(analysis.architecture_summary)
    technology_hypotheses = [
        f"- **Гипотеза модели.** {text}"
        for item in analysis.detected_technologies[:MAX_AGENT_ITEMS]
        if (text := model_text(item))
    ]
    interpretations = [
        f"- **Ограничение по оценке модели.** {text}"
        for item in analysis.limitations[:MAX_AGENT_ITEMS]
        if (text := model_text(item))
    ]
    if any(
        len(items) > MAX_AGENT_ITEMS
        for items in (
            analysis.evidence,
            analysis.possible_features,
            analysis.detected_technologies,
            analysis.limitations,
        )
    ):
        warn("Часть записей анализа опущена по лимиту документации.")

    languages = [
        f"- {markdown_text(name)} — {count} файлов по расширениям"
        for name, count in sorted(scan.languages.items())
        if not SECRET.search(name)
    ]
    manifests = sorted(
        {
            MANIFESTS[PurePosixPath(path).name]
            for path in scan.dependency_files
            if path in allowed and PurePosixPath(path).name in MANIFESTS
        }
    )

    if graph.partial:
        warn("Архитектурный граф неполон из-за ограничений или ошибок разбора.")
    if diagram.omitted_nodes or diagram.omitted_edges:
        warn("Mermaid-диаграмма содержит только часть графа.")
    edge_lines = []
    valid_diagram = bool(graph.nodes) and all(
        node.path in allowed for node in graph.nodes
    )
    graph_paths = {node.path for node in graph.nodes}
    for index, edge in enumerate(graph.edges, start=1):
        if (
            edge.source not in graph_paths
            or edge.target not in graph_paths
            or edge.source != edge.location.path
        ):
            valid_diagram = False
            continue
        source = add_source(
            f"I{index}",
            "import",
            edge.source,
            edge.location.start_line,
            edge.location.end_line,
        )
        if source is None:
            valid_diagram = False
            continue
        edge_lines.append(
            f"- {markdown_text(edge.source)} → {markdown_text(edge.target)} "
            f"({source_link(source)})"
        )
    # Only the existing renderer may supply Mermaid syntax.
    valid_diagram &= diagram == render_mermaid(graph)
    if not valid_diagram and graph.nodes:
        warn("Диаграмма опущена: граф или ссылки не прошли проверку.")
    if len(paths) > MAX_LISTED_FILES:
        warn("Структура исходников приведена в сокращённом виде.")
    if (
        not purpose
        or not description
        or not manifests
        or not edge_lines
        or not verified
    ):
        warn("Для части разделов недостаточно подтверждённых данных.")

    lines = [
        f"# {title}",
        "",
        "## Назначение",
        f"**Гипотеза модели.** {purpose}" if purpose else MISSING,
        "",
        "## Функциональность",
        f"**Гипотеза модели.** {description}" if description else MISSING,
        *hypotheses,
        "",
        "## Языки и технологии",
        *(languages or [MISSING]),
        "",
        "Подтверждённые признаки инструментов по наличию манифестов:",
        *([f"- {item}" for item in manifests] or [MISSING]),
        *technology_hypotheses,
        "",
        "## Архитектура и компоненты",
        f"**Гипотеза модели.** {architecture_summary}"
        if architecture_summary
        else MISSING,
        *(edge_lines or ["Подтверждённых локальных импортов в выдаче нет."]),
        "",
        "## Диаграмма зависимостей",
        *(["```mermaid", diagram.code, "```"] if valid_diagram else [MISSING]),
        "",
        "## Структура исходного кода",
        *(
            [f"- {markdown_text(path)}" for path in paths[:MAX_LISTED_FILES]]
            or [MISSING]
        ),
        "",
        "## Известные ограничения",
        "- Статический анализ не подтверждает поведение проекта во время выполнения.",
        "- Наличие манифеста не подтверждает установку или использование зависимостей.",
        *[f"- {warning}" for warning in warnings],
        *interpretations,
        "",
        "## Источники и доказательства",
        *(observations or ["Проверенных наблюдений модели нет."]),
        *(
            [
                f"- Источник импорта: {source_link(source)}"
                for source in sources
                if source.kind == "import"
            ]
        ),
        "",
    ]
    markdown = "\n".join(lines)
    if len(markdown.encode("utf-8")) > max_bytes:
        raise ScanLimitExceeded("Documentation exceeds the Markdown byte limit")
    return RepositoryDocumentationResult(
        repository=repository, markdown=markdown, sources=sources, warnings=warnings
    )
