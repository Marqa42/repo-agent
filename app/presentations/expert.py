from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Literal

from app.analysis.python_ast import CodeSymbol, Location
from app.core.scan_limits import ScanLimitExceeded
from app.documentation.markdown import MANIFESTS
from app.presentations.formatting import bounded_text, markdown_preview, point
from app.schemas.analysis import ProjectAnalysis
from app.schemas.architecture import ArchitectureGraph
from app.schemas.presentation import (
    MAX_TITLE,
    ExpertPresentation,
    ExpertPresentationResult,
    PresentationEvidence,
    PresentationPoint,
    PresentationSlide,
)
from app.schemas.repository import RepositoryScanResult
from app.services.source_links import SourceVerifier, visible_path
from app.tools.repository_reader import SECRET

MAX_EXPERT_BYTES = 32 * 1024
SYMBOL_LABELS = {"class": "Класс", "method": "Метод", "function": "Функция"}


def render_expert_presentation(
    scan: RepositoryScanResult,
    analysis: ProjectAnalysis,
    graph: ArchitectureGraph,
    read_lines: Callable[[str], list[str]],
    symbols: list[CodeSymbol],
    *,
    max_bytes: int = MAX_EXPERT_BYTES,
) -> ExpertPresentationResult:
    files = {file.path: file for file in scan.files if visible_path(file.path)}
    verifier = SourceVerifier(scan.repository, set(files), read_lines)
    warnings: list[str] = []

    def source(
        kind: Literal["agent", "import", "symbol"], location: Location
    ) -> PresentationEvidence | None:
        url = verifier.link(location.path, location.start_line, location.end_line)
        if url is None:
            return None
        return PresentationEvidence(kind=kind, url=url, **location.model_dump())

    seen_sources = set()
    agent_sources = []
    for item in sorted(analysis.evidence, key=lambda item: item.id)[:20]:
        key = (item.path, item.start_line, item.end_line)
        if (
            item.path is None
            or item.start_line is None
            or item.end_line is None
            or key in seen_sources
        ):
            continue
        loc = Location(
            path=item.path, start_line=item.start_line, end_line=item.end_line
        )
        if ref := source("agent", loc):
            seen_sources.add(key)
            agent_sources.append(ref)

    if len(agent_sources) < len(analysis.evidence):
        warnings.append(
            "Часть диапазонов агентного анализа опущена или не прошла проверку."
        )

    def symbol_order(symbol: CodeSymbol) -> tuple[bool, str, int]:
        loc = symbol.location
        highlighted = any(
            ref.path == loc.path
            and ref.start_line <= loc.end_line
            and loc.start_line <= ref.end_line
            for ref in agent_sources
        )
        return not highlighted, loc.path, loc.start_line

    definitions: list[PresentationPoint] = []
    for symbol in sorted(symbols, key=symbol_order):
        if SECRET.search(symbol.qualified_name):
            continue
        if ref := source("symbol", symbol.location):
            qualifier = " (async)" if symbol.is_async else ""
            title = SYMBOL_LABELS[symbol.kind]
            definitions.append(
                point("fact", f"{title} {symbol.qualified_name}{qualifier}.", ref)
            )
        if len(definitions) == 4:
            break
    if len(definitions) < len(symbols):
        warnings.append("Показана выборка объявлений AST.")

    links: list[PresentationPoint] = []
    for edge in sorted(graph.edges, key=lambda edge: (edge.source, edge.target)):
        if edge.source != edge.location.path or edge.target not in files:
            continue
        if ref := source("import", edge.location):
            left = bounded_text(edge.source, 85)
            right = bounded_text(edge.target, 85)
            links.append(point("fact", f"Локальный импорт {left} → {right}.", ref))
        if len(links) == 3:
            break
    if graph.partial or len(links) < len(graph.edges):
        warnings.append("Архитектурные связи представлены неполностью.")

    dependencies: list[PresentationPoint] = []
    for item in graph.unresolved_imports:
        name = item.module or ", ".join(item.names)
        if not name or SECRET.search(name):
            continue
        if ref := source("import", item.location):
            dependency = bounded_text("." * min(item.level, 8) + name, 110)
            dependencies.append(
                point(
                    "fact",
                    f"Объявлен импорт {dependency} без найденной локальной цели.",
                    ref,
                )
            )
        if len(dependencies) == 3:
            break

    if len(dependencies) < len(graph.unresolved_imports):
        warnings.append("Показана выборка импортов без локальной цели.")

    languages = sorted({file.language for file in files.values() if file.language})
    manifests = sorted(
        {
            MANIFESTS[PurePosixPath(path).name]
            for path in scan.dependency_files
            if path in files and PurePosixPath(path).name in MANIFESTS
        }
    )
    folders = sorted({path.split("/")[0] for path in files if "/" in path})
    title = scan.repository.name
    title = bounded_text(title, MAX_TITLE) if not SECRET.search(title) else ""
    readme_count = sum(path in files for path in scan.readme_files)
    slides = [
        PresentationSlide(
            title=title or "Технический обзор",
            kind="overview",
            bullets=[
                point("fact", f"В доступном снимке учтено файлов: {len(files)}."),
                point("unknown", "Подтверждённое назначение продукта."),
            ],
        ),
        PresentationSlide(
            title="Структура репозитория",
            kind="structure",
            bullets=[
                point(
                    "fact",
                    f"Верхнеуровневые каталоги в выборке: {', '.join(folders[:5])}.",
                )
                if folders
                else point("unknown", "Каталоги в доступной выборке."),
                point(
                    "fact",
                    f"Файлы README в выборке: {readme_count}.",
                ),
            ],
        ),
        PresentationSlide(
            title="Языки и технологии",
            kind="technology",
            bullets=[
                point("fact", f"Языки по расширениям: {', '.join(languages)}.")
                if languages
                else point("unknown", "Языки по расширениям."),
                point(
                    "fact",
                    f"Признаки инструментов по именам файлов: {', '.join(manifests)}.",
                )
                if manifests
                else point("unknown", "Признаки инструментов по манифестам."),
            ],
        ),
        PresentationSlide(
            title="Архитектура и связи модулей",
            kind="architecture",
            bullets=links or [point("unknown", "Подтверждённые локальные импорты.")],
        ),
        PresentationSlide(
            title="Классы и функции",
            kind="symbols",
            bullets=definitions or [point("unknown", "Проверенные объявления AST.")],
        ),
        PresentationSlide(
            title="Статические зависимости",
            kind="dependencies",
            bullets=dependencies
            or [point("unknown", "Импорты без локальной цели в выборке.")],
        ),
        PresentationSlide(
            title="Ограничения и технические риски",
            kind="risks",
            bullets=[
                point(
                    "fact", "Анализ ограничен статическим снимком и доступными файлами."
                ),
                *(
                    [point("fact", "Архитектурный граф неполон.")]
                    if graph.partial
                    else []
                ),
                point(
                    "unknown",
                    "Поведение, производительность и безопасность при запуске.",
                ),
            ],
        ),
        PresentationSlide(
            title="Итоговая техническая оценка",
            kind="assessment",
            bullets=[
                point(
                    "fact",
                    "Агент выделил проверяемые исходные диапазоны.",
                    *agent_sources[:2],
                )
                if agent_sources
                else point("unknown", "Подтверждённые диапазоны агентного анализа."),
                point("unknown", "Работоспособность и готовность к эксплуатации."),
            ],
        ),
    ]
    presentation = ExpertPresentation(slides=slides)
    result = ExpertPresentationResult(
        repository=scan.repository,
        presentation=presentation,
        markdown_preview=markdown_preview(slides),
        warnings=warnings,
    )
    if len(result.model_dump_json().encode("utf-8")) > max_bytes:
        raise ScanLimitExceeded("Expert presentation exceeds the result byte limit")
    return result
