from app.documentation.markdown import markdown_text
from app.schemas.presentation import (
    MAX_POINT_TEXT,
    ClaimType,
    PresentationEvidence,
    PresentationPoint,
    PresentationSlide,
)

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


def markdown_preview(slides: list[PresentationSlide]) -> str:
    sections = []
    for slide in slides:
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
