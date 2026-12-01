from dataclasses import dataclass

import streamlit as st
from graphviz import Digraph
from pydantic import ValidationError

from app.documentation.markdown import markdown_text
from app.presentations.formatting import STATUS_LABELS
from app.schemas.architecture import ArchitectureGraph, RepositoryArchitectureResult
from app.schemas.documentation import RepositoryDocumentationResult
from app.schemas.presentation import PresentationSlide
from app.schemas.repository import RepositoryInfo, RepositoryScanResult
from app.ui.client import PPTX_TYPE, APIClient, APIError, Operation, Result, UISettings
from app.ui.safety import github_link, plain, safe_markdown

LABELS = {
    Operation.SCAN: "Сканирование",
    Operation.ARCHITECTURE: "Архитектура",
    Operation.DOCUMENTATION: "Техническая документация",
    Operation.INVESTOR: "Презентация для инвесторов",
    Operation.EXPERT: "Презентация для экспертов",
}
SCAN_LIMIT = 500
GRAPH_NODE_LIMIT = 32
GRAPH_EDGE_LIMIT = 64
MARKDOWN_DOWNLOAD_LIMIT = 256 * 1024


@dataclass
class Run:
    operation: Operation
    url: str
    result: Result


def error_message(error: APIError | ValidationError) -> str:
    if isinstance(error, APIError):
        return str(error)
    return "Настройки подключения к API некорректны. Проверьте окружение Streamlit."


def source_button(
    repository: RepositoryInfo,
    path: str,
    start: int | None = None,
    end: int | None = None,
    *,
    expected: str | None = None,
) -> None:
    url = github_link(repository, path, start, end)
    if url and (expected is None or url == expected):
        suffix = f" · строки {start}–{end}" if start is not None else ""
        label = path if len(path) <= 110 else "…" + path[-109:]
        st.link_button(markdown_text(f"{label}{suffix}"), url)


def show_scan(result: RepositoryScanResult) -> None:
    files_group, directories_group, languages_group = st.columns(3)
    files_group.metric("Файлы", result.file_count)
    directories_group.metric("Каталоги", len(result.directories))
    languages_group.metric("Языки", len(result.languages))
    if result.languages:
        st.dataframe(
            [
                {"Язык": plain(language), "Файлы": count}
                for language, count in result.languages.items()
            ],
            hide_index=True,
        )
    st.subheader("Файлы репозитория")
    if not result.files:
        st.info("В результате сканирования нет доступных файлов.")
        return
    st.dataframe(
        [
            {
                "Путь": plain(file.path),
                "Язык": plain(file.language or "—"),
                "Размер, байт": file.size_bytes,
            }
            for file in result.files[:SCAN_LIMIT]
        ],
        hide_index=True,
    )
    if len(result.files) > SCAN_LIMIT:
        st.caption(f"Показаны первые {SCAN_LIMIT} файлов.")
    featured = list(dict.fromkeys(result.readme_files + result.dependency_files))
    allowed = {item.path for item in result.files}
    if featured:
        with st.expander("README и манифесты"):
            for path in [item for item in featured if item in allowed][:20]:
                source_button(result.repository, path)


def dot_graph(graph: ArchitectureGraph) -> Digraph:
    chart = Digraph(graph_attr={"rankdir": "LR"})
    nodes = graph.nodes[:GRAPH_NODE_LIMIT]
    ids = {node.path: f"n{index}" for index, node in enumerate(nodes)}
    for node in nodes:
        # Labels never become DOT identifiers, attributes, markup or links.
        label = "".join(
            c if c.isalnum() or c in " /._-" else "·" for c in plain(node.path)
        )
        chart.node(ids[node.path], label=label[-100:], shape="box")
    edges = [edge for edge in graph.edges if edge.source in ids and edge.target in ids]
    for edge in edges[:GRAPH_EDGE_LIMIT]:
        chart.edge(ids[edge.source], ids[edge.target])
    return chart


def show_graph(result: RepositoryArchitectureResult) -> None:
    graph = result.graph
    st.subheader("Граф зависимостей")
    modules, links, unresolved = st.columns(3)
    modules.metric("Модули", len(graph.nodes))
    links.metric("Связи", len(graph.edges))
    unresolved.metric("Неразрешённые импорты", len(graph.unresolved_imports))
    if graph.nodes:
        st.graphviz_chart(dot_graph(graph), width="stretch")
        if len(graph.nodes) > GRAPH_NODE_LIMIT or len(graph.edges) > GRAPH_EDGE_LIMIT:
            st.caption(
                f"На схеме до {GRAPH_NODE_LIMIT} модулей и {GRAPH_EDGE_LIMIT} связей."
            )
        st.dataframe(
            [
                {
                    "Модуль": plain(node.path),
                    "Имя": plain(node.module or "—"),
                    "Пакет": plain(node.package_path or "—"),
                }
                for node in graph.nodes
            ],
            hide_index=True,
        )
    else:
        st.info("Доступные Python-модули не найдены.")
    if graph.partial:
        st.warning("Архитектурный анализ неполный.")
    if graph.omitted_nodes or graph.omitted_edges or graph.omitted_unresolved_imports:
        st.caption(
            f"Пропущено API: {graph.omitted_nodes} узлов, "
            f"{graph.omitted_edges} связей, "
            f"{graph.omitted_unresolved_imports} записей об импортах."
        )
    for warning in graph.warnings[:20]:
        st.warning(markdown_text(plain(warning.message)))
    if graph.edges:
        with st.expander("Исходный код импортов"):
            for edge in graph.edges[:20]:
                span = edge.location
                source_button(
                    result.repository, span.path, span.start_line, span.end_line
                )


def show_documentation(result: RepositoryDocumentationResult) -> None:
    sources = {
        address
        for source in result.sources
        if (
            address := github_link(
                result.repository, source.path, source.start_line, source.end_line
            )
        )
        == source.url
        and address is not None
    }
    document = safe_markdown(result.markdown, sources)
    st.subheader("Документация")
    encoded = document.encode("utf-8")
    if len(encoded) > MARKDOWN_DOWNLOAD_LIMIT:
        st.error("Безопасная версия Markdown превышает лимит размера.")
        return
    st.download_button(
        "Скачать Markdown",
        encoded,
        "documentation.md",
        "text/markdown",
        on_click="ignore",
    )
    st.markdown(document, unsafe_allow_html=False)


def show_slides(slides: list[PresentationSlide], repository: RepositoryInfo) -> None:
    st.subheader("Слайды")
    for index, slide in enumerate(slides):
        with st.expander(markdown_text(plain(slide.title)), expanded=index == 0):
            for bullet in slide.bullets:
                text = markdown_text(plain(bullet.text))
                st.markdown(
                    f"**{STATUS_LABELS[bullet.status]}.** {text}",
                    unsafe_allow_html=False,
                )
                for source in bullet.sources:
                    source_button(
                        repository,
                        source.path,
                        source.start_line,
                        source.end_line,
                        expected=source.url,
                    )


def show_result(run: Run) -> None:
    result = run.result
    repository = result.repository
    st.header(markdown_text(plain(f"{repository.owner}/{repository.name}")))
    st.caption(LABELS[run.operation])
    st.code(plain(repository.commit_hash), language=None)
    if isinstance(result, RepositoryScanResult):
        show_scan(result)
        return
    if isinstance(result, RepositoryArchitectureResult):
        show_graph(result)
        return
    for warning in result.warnings[:20]:
        st.warning(markdown_text(plain(warning)))
    if isinstance(result, RepositoryDocumentationResult):
        show_documentation(result)
        return

    if st.button("Подготовить PPTX"):
        try:
            with st.spinner("API готовит презентацию PowerPoint…"):
                st.session_state["pptx"] = APIClient(UISettings()).pptx(
                    run.operation, run.url
                )
        except (APIError, ValidationError) as error:
            st.error(error_message(error))
    if "pptx" in st.session_state:
        filename = (
            "investor.pptx" if run.operation == Operation.INVESTOR else "expert.pptx"
        )
        st.download_button(
            "Скачать PPTX",
            st.session_state["pptx"],
            filename,
            PPTX_TYPE,
            on_click="ignore",
        )
    st.caption("Подготовка PPTX запускает отдельный запрос к API.")
    show_slides(result.presentation.slides, repository)


def main() -> None:
    st.set_page_config(page_title="RepoAgent AI", layout="wide")
    st.title("RepoAgent AI")
    st.caption("Анализ публичных GitHub-репозиториев и подготовка материалов.")

    with st.form("repository"):
        url_area, operation_area = st.columns([3, 2])
        url = url_area.text_input(
            "Репозиторий GitHub",
            placeholder="https://github.com/owner/repository",
            max_chars=200,
        )
        operation = operation_area.selectbox(
            "Действие", list(Operation), format_func=LABELS.get
        )
        submitted = st.form_submit_button("Запустить", type="primary")

    if submitted:
        try:
            with st.spinner(f"Выполняется: {LABELS[operation].lower()}…"):
                result = APIClient(UISettings()).result(operation, url)
            st.session_state["last_run"] = Run(operation, url, result)
            st.session_state.pop("pptx", None)
        except (APIError, ValidationError) as error:
            st.error(error_message(error))
            if "last_run" in st.session_state:
                st.caption("Ниже показан предыдущий успешный результат.")

    if "last_run" in st.session_state:
        st.divider()
        show_result(st.session_state["last_run"])


if __name__ == "__main__":
    main()
