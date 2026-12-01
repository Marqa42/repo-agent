from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Literal

from app.core.scan_limits import ScanLimitExceeded
from app.documentation.markdown import MANIFESTS, markdown_text
from app.schemas.analysis import ProjectAnalysis
from app.schemas.architecture import ArchitectureGraph
from app.schemas.presentation import (
    MAX_POINT_TEXT,
    MAX_TITLE,
    ClaimType,
    InvestorPresentation,
    InvestorPresentationResult,
    PresentationEvidence,
    PresentationPoint,
    PresentationSlide,
)
from app.schemas.repository import RepositoryScanResult
from app.services.source_links import SourceVerifier, visible_path
from app.tools.repository_reader import SECRET

MAX_RESULT_BYTES = 32 * 1024
CAPABILITY_HINTS = {
    "argparse": "интерфейс командной строки",
    "click": "интерфейс командной строки",
    "django": "веб-приложение",
    "fastapi": "HTTP API",
    "flask": "веб-приложение",
    "typer": "интерфейс командной строки",
}
STATUS_LABELS = {
    "fact": "Факт",
    "hypothesis": "Требует подтверждения",
    "unknown": "Данные отсутствуют",
}


def bounded_text(text: str, limit: int) -> str:
    clean = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def point(
    status: ClaimType, text: str, *sources: PresentationEvidence
) -> PresentationPoint:
    return PresentationPoint(
        status=status, text=bounded_text(text, MAX_POINT_TEXT), sources=list(sources)
    )


def markdown_preview(presentation: InvestorPresentation) -> str:
    sections = []
    for slide in presentation.slides:
        lines = [f"## {markdown_text(slide.title)}", ""]
        for bullet in slide.bullets:
            text = markdown_text(bullet.text)
            links = ", ".join(
                f"[{markdown_text(f'{source.path}:{source.start_line}–{source.end_line}')}]"
                f"({source.url})"
                for source in bullet.sources
            )
            suffix = f" ({links})" if links else ""
            lines.append(f"- **{STATUS_LABELS[bullet.status]}.** {text}{suffix}")
        sections.append("\n".join(lines))
    return "\n\n---\n\n".join(sections) + "\n"


def render_investor_presentation(
    scan: RepositoryScanResult,
    analysis: ProjectAnalysis,
    graph: ArchitectureGraph,
    read_lines: Callable[[str], list[str]],
    *,
    max_bytes: int = MAX_RESULT_BYTES,
) -> InvestorPresentationResult:
    files = {file.path: file for file in scan.files if visible_path(file.path)}
    verifier = SourceVerifier(scan.repository, set(files), read_lines)
    warnings: list[str] = []

    def source(
        kind: Literal["agent", "import"],
        path: str | None,
        start: int | None,
        end: int | None,
    ) -> PresentationEvidence | None:
        url = verifier.link(path, start, end)
        if url is None or path is None or start is None or end is None:
            return None
        return PresentationEvidence(
            kind=kind, path=path, start_line=start, end_line=end, url=url
        )

    agent_sources = {}
    for item in sorted(analysis.evidence, key=lambda item: item.id)[:20]:
        ref = source("agent", item.path, item.start_line, item.end_line)
        if ref is not None and item.id > 0:
            agent_sources[item.id] = ref
    if len(agent_sources) < len(analysis.evidence):
        warnings.append(
            "Часть ссылок агентного анализа исключена после проверки или сокращения."
        )
    selected = list(
        dict.fromkeys(
            id_
            for feature in analysis.possible_features
            if feature.evidence_ids
            and all(id_ in agent_sources for id_ in feature.evidence_ids)
            for id_ in feature.evidence_ids
        )
    )
    candidates = selected or list(agent_sources)
    candidate_sources = [agent_sources[id_] for id_ in candidates[:2]]

    capabilities = []
    seen_hints = set()
    for item in sorted(
        graph.unresolved_imports,
        key=lambda item: (item.location.path, item.location.start_line),
    ):
        module = (item.module or "").split(".", 1)[0]
        capability = CAPABILITY_HINTS.get(module)
        if item.level or capability is None or capability in seen_hints:
            continue
        location = item.location
        ref = source("import", location.path, location.start_line, location.end_line)
        if ref is None:
            continue
        seen_hints.add(capability)
        capabilities.append(
            point(
                "hypothesis",
                f"Возможен {capability}. Основание — импорт {module}.",
                ref,
            )
        )
        if len(capabilities) == 2:
            break

    architectures = []
    for edge in sorted(graph.edges, key=lambda edge: (edge.source, edge.target)):
        if edge.source != edge.location.path or edge.target not in files:
            continue
        ref = source(
            "import", edge.source, edge.location.start_line, edge.location.end_line
        )
        if ref is not None:
            architectures.append(
                point("fact", f"Локальный импорт {edge.source} → {edge.target}.", ref)
            )
            if len(architectures) == 2:
                break

    if graph.partial:
        warnings.append("Архитектурный анализ неполон. Показаны доступные связи.")
    if not agent_sources:
        warnings.append("Подтверждённых диапазонов из агентного анализа нет.")
    if not capabilities:
        warnings.append(
            "Назначение и функции продукта нельзя установить по доступным признакам."
        )

    title = scan.repository.name
    title = bounded_text(title, MAX_TITLE) if not SECRET.search(title) else ""
    languages = sorted({file.language for file in files.values() if file.language})
    manifests = sorted(
        {
            MANIFESTS[PurePosixPath(path).name]
            for path in scan.dependency_files
            if path in files and PurePosixPath(path).name in MANIFESTS
        }
    )
    tests_present = any(
        "tests" in PurePosixPath(path).parts[:-1]
        or PurePosixPath(path).name.startswith("test_")
        for path in files
    )
    slides = [
        PresentationSlide(
            title=title or "Программный проект",
            kind="overview",
            bullets=[
                point(
                    "fact",
                    f"В доступном снимке репозитория учтено файлов: {len(files)}.",
                ),
                *(capabilities[:1] or [point("unknown", "Краткое описание продукта.")]),
            ],
        ),
        PresentationSlide(
            title="Решаемая проблема",
            kind="problem",
            bullets=[
                point("unknown", "Пользовательская проблема и целевая аудитория.")
            ],
        ),
        PresentationSlide(
            title="Решение и функции",
            kind="solution",
            bullets=capabilities
            or [point("unknown", "Подтверждённый перечень функций.")],
        ),
        PresentationSlide(
            title="Технологии",
            kind="technology",
            bullets=[
                point("fact", f"Языки по расширениям: {', '.join(languages)}.")
                if languages
                else point("unknown", "Языки по расширениям файлов."),
                point(
                    "fact",
                    f"Найдены признаки по именам файлов: {', '.join(manifests)}.",
                )
                if manifests
                else point("unknown", "Подтверждённые признаки инструментов."),
            ],
        ),
        PresentationSlide(
            title="Архитектура продукта",
            kind="architecture",
            bullets=architectures
            or [point("unknown", "Подтверждённые локальные связи импортов.")],
        ),
        PresentationSlide(
            title="Техническая готовность",
            kind="readiness",
            bullets=[
                point(
                    "fact",
                    "В снимке есть файлы с признаками тестов по имени или каталогу.",
                )
                if tests_present
                else point("unknown", "Тестовые файлы по признакам имён."),
                point(
                    "unknown",
                    "Результаты тестов, развёртывание и готовность к эксплуатации.",
                ),
            ],
        ),
        PresentationSlide(
            title="Ограничения и риски",
            kind="risks",
            bullets=[
                point(
                    "fact", "Проверка ограничена статическим снимком исходного кода."
                ),
                *(
                    [point("fact", "Архитектурный граф неполон.")]
                    if graph.partial
                    else []
                ),
                point(
                    "unknown",
                    "Финансы, рынок, клиенты, команда, коммерческие результаты "
                    "и планы финансирования.",
                ),
            ],
        ),
        PresentationSlide(
            title="Потенциал и необходимые подтверждения",
            kind="potential",
            bullets=[
                point(
                    "hypothesis",
                    "Отмеченный код может стать основой технической демонстрации.",
                    *candidate_sources,
                )
                if candidate_sources
                else point("unknown", "Кандидаты для технической демонстрации."),
                point(
                    "hypothesis",
                    "Проверить сценарий использования, запуск и результаты тестов.",
                ),
            ],
        ),
    ]
    presentation = InvestorPresentation(slides=slides)
    result = InvestorPresentationResult(
        repository=scan.repository,
        presentation=presentation,
        markdown_preview=markdown_preview(presentation),
        warnings=warnings,
    )
    if len(result.model_dump_json().encode("utf-8")) > max_bytes:
        raise ScanLimitExceeded("Investor presentation exceeds the result byte limit")
    return result
