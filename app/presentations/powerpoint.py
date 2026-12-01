from io import BytesIO
from pathlib import PurePosixPath
from textwrap import TextWrapper
from urllib.parse import quote

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.slide import Slide
from pptx.text.text import TextFrame
from pptx.util import Inches, Pt

from app.core.scan_limits import ScanLimitExceeded
from app.presentations.formatting import STATUS_LABELS, bounded_text
from app.schemas.architecture import ArchitectureEdge, ArchitectureGraph
from app.schemas.presentation import PresentationEvidence, PresentationSlide
from app.schemas.repository import RepositoryInfo, normalize_repository_url
from app.services.source_links import COMMIT_HASH, visible_path

PPTX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
)
MAX_PPTX_BYTES = 1024 * 1024
FONT = "Arial"
INK = RGBColor.from_string("172B43")
NAVY = RGBColor.from_string("10243B")
MUTED = RGBColor.from_string("425975")
WHITE = RGBColor.from_string("FFFFFF")
BACKGROUND = RGBColor.from_string("F1F5FA")
TEAL = RGBColor.from_string("0F766E")
LINK = RGBColor.from_string("1455A0")
STATUS_COLORS = {
    "fact": TEAL,
    "hypothesis": RGBColor.from_string("805100"),
    "unknown": RGBColor.from_string("475569"),
}


def wrap(text: str, width: int, lines: int) -> list[str]:
    wrapper = TextWrapper(
        width=width, max_lines=lines, placeholder="…", break_on_hyphens=False
    )
    return wrapper.wrap(bounded_text(text, max(1, len(text)))) or [""]


def style_frame(frame: TextFrame) -> None:
    frame.word_wrap = False
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0


def text_box(
    slide: Slide,
    box: tuple[float, float, float, float],
    lines: list[str],
    *,
    size: int,
    color: RGBColor,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    x, y, width, height = box
    frame = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(width), Inches(height)
    ).text_frame
    style_frame(frame)
    for index, text in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.alignment = align
        paragraph.space_before = paragraph.space_after = Pt(0)
        paragraph.line_spacing = Pt(size + 2)
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color


def rectangle(
    slide: Slide, box: tuple[float, float, float, float], color: RGBColor
) -> None:
    x, y, width, height = box
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def source_url(source: PresentationEvidence, repository: RepositoryInfo) -> str | None:
    if (
        not visible_path(source.path)
        or COMMIT_HASH.fullmatch(repository.commit_hash) is None
        or not 1 <= source.start_line <= source.end_line
    ):
        return None
    base = normalize_repository_url(repository.url).removesuffix(".git")
    path = quote(source.path, safe="/")
    expected = (
        f"{base}/blob/{repository.commit_hash}/{path}"
        f"#L{source.start_line}-L{source.end_line}"
    )
    return expected if source.url == expected else None


def source_links(
    slide: Slide,
    y: float,
    sources: list[PresentationEvidence],
    repository: RepositoryInfo,
) -> None:
    for index, source in enumerate(sources):
        url = source_url(source, repository)
        if url is None:
            continue
        frame = slide.shapes.add_textbox(
            Inches(3.05 + 4.5 * index), Inches(y), Inches(4.42), Inches(0.22)
        ).text_frame
        style_frame(frame)
        run = frame.paragraphs[0].add_run()
        label = bounded_text(PurePosixPath(source.path).name, 14)
        first, last = source.start_line, source.end_line
        run.text = f"Источник · {label}:{first}–{last}"
        run.hyperlink.address = url
        run.font.name = FONT
        run.font.size = Pt(9)
        run.font.color.rgb = LINK


def diagram_edges(
    slide: PresentationSlide, graph: ArchitectureGraph | None
) -> list[ArchitectureEdge]:
    if (
        slide.kind != "architecture"
        or graph is None
        or graph.partial
        or len(graph.nodes) > 4
        or not 1 <= len(graph.edges) <= 2
        or len(graph.edges) != len(slide.bullets)
    ):
        return []
    edges = sorted(graph.edges, key=lambda edge: (edge.source, edge.target))
    paths = {node.path for node in graph.nodes if visible_path(node.path)}
    for edge, bullet in zip(edges, slide.bullets, strict=True):
        if (
            edge.source not in paths
            or edge.target not in paths
            or edge.location.path != edge.source
            or bullet.status != "fact"
            or len(bullet.sources) != 1
        ):
            return []
        ref = bullet.sources[0]
        if (ref.path, ref.start_line, ref.end_line) != (
            edge.location.path,
            edge.location.start_line,
            edge.location.end_line,
        ):
            return []
    return edges


def render_pptx(
    repository: RepositoryInfo,
    slides: list[PresentationSlide],
    *,
    label: str,
    graph: ArchitectureGraph | None = None,
    max_bytes: int = MAX_PPTX_BYTES,
) -> bytes:
    deck = Presentation()
    deck.slide_width = Inches(40 / 3)
    deck.slide_height = Inches(7.5)
    deck.core_properties.title = slides[0].title
    deck.core_properties.author = "RepoAgent AI"

    for index, model in enumerate(slides):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = NAVY if index == 0 else BACKGROUND
        rectangle(slide, (0, 0, 40 / 3, 0.12), TEAL)
        header_color = WHITE if index == 0 else INK
        text_box(slide, (0.7, 0.34, 11.9, 0.25), [label], size=11, color=header_color)
        text_box(
            slide,
            (0.7, 0.74, 11.9, 1.28),
            wrap(model.title, 33, 3),
            size=24,
            color=header_color,
            bold=True,
        )
        scheme = diagram_edges(model, graph)
        for row, bullet in enumerate(model.bullets):
            y = 2.08 + row * 1.17
            rectangle(slide, (0.7, y, 11.93, 1.10), WHITE)
            rectangle(slide, (0.7, y, 0.06, 1.10), STATUS_COLORS[bullet.status])
            text_box(
                slide,
                (0.91, y + 0.15, 2.02, 0.50),
                wrap(STATUS_LABELS[bullet.status], 16, 2),
                size=10,
                color=STATUS_COLORS[bullet.status],
                bold=True,
            )
            if scheme:
                edge = scheme[row]
                for x, path in ((3.05, edge.source), (8.18, edge.target)):
                    rectangle(slide, (x, y + 0.15, 4.05, 0.59), BACKGROUND)
                    text_box(
                        slide,
                        (x + 0.12, y + 0.23, 3.82, 0.44),
                        wrap(path, 24, 2),
                        size=10,
                        color=INK,
                    )
                text_box(
                    slide,
                    (7.27, y + 0.27, 0.7, 0.35),
                    ["→"],
                    size=15,
                    color=TEAL,
                    align=PP_ALIGN.CENTER,
                )
            else:
                text_box(
                    slide,
                    (3.05, y + 0.05, 9.25, 0.78),
                    wrap(bullet.text, 58, 4),
                    size=11,
                    color=INK,
                )
            source_links(slide, y + 0.85, bullet.sources, repository)
        text_box(
            slide,
            (0.7, 7.02, 11.9, 0.22),
            ["RepoAgent AI"],
            size=10,
            color=WHITE if index == 0 else MUTED,
        )

    buffer = BytesIO()
    deck.save(buffer)
    if buffer.tell() > max_bytes:
        raise ScanLimitExceeded("PowerPoint presentation exceeds the result byte limit")
    return buffer.getvalue()
