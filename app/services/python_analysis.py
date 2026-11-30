from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import PurePosixPath
from sys import stdlib_module_names
from typing import Literal

from pydantic import BaseModel, Field

from app.analysis.python_ast import (
    CodeImport,
    CodeSymbol,
    PythonAnalysisIssue,
    PythonFileAnalysis,
    analyze_python,
)
from app.core.scan_limits import remaining_time
from app.tools.repository_reader import SourceUnavailable

type View = Literal["symbols", "imports", "structure"]


class PythonFileSummary(BaseModel):
    classes: int
    functions: int
    methods: int
    async_functions_and_methods: int
    import_records: int
    resolved_local_imports: int


class PythonFilePage(BaseModel):
    path: str
    symbols: list[CodeSymbol] | None = None
    imports: list[CodeImport] | None = None
    summary: PythonFileSummary | None = None
    next_item_offset: int | None = None
    issues: list[PythonAnalysisIssue] = Field(default_factory=list)
    partial: bool = False


class PythonAnalysisPage(BaseModel):
    files: list[PythonFilePage]
    next_offset: int | None = None
    partial: bool


class LocalModules:
    def __init__(self, paths: Iterable[str], deadline: float) -> None:
        self.by_name: dict[str, list[str]] = defaultdict(list)
        self.by_path: dict[str, str] = {}
        paths = set(paths)
        for path in paths:
            remaining_time(deadline)
            parts = PurePosixPath(path).parts
            if parts[0] == "src" and "src/__init__.py" not in paths:
                parts = parts[1:]
            if not parts or not parts[-1].endswith(".py"):
                continue
            is_package = parts[-1] == "__init__.py"
            names = parts[:-1] if is_package else (*parts[:-1], parts[-1][:-3])
            if not names or not all(name.isidentifier() for name in names):
                continue
            self.by_name[".".join(names)].append(path)
            self.by_path[path] = ".".join(names)

    def resolve(self, origin: str, item: CodeImport) -> str | None:
        if (
            not item.level
            and item.module
            and item.module.split(".", 1)[0] in stdlib_module_names
        ):
            return None
        name = item.module
        if item.level:
            source = self.by_path.get(origin)
            if source is None or self.unique_module(source) != origin:
                return None
            package = source.split(".")
            if not origin.endswith("/__init__.py"):
                package.pop()
            if item.level > len(package):
                return None
            prefix = package[: len(package) - item.level + 1]
            name = ".".join([*prefix, *([name] if name else [])])
        target = self.unique_module(name) if name else None
        return target if target != origin else None

    def unique_module(self, name: str) -> str | None:
        candidates = self.by_name.get(name, [])
        if len(candidates) != 1:
            return None
        target = candidates[0]
        target_path = PurePosixPath(target)
        parent_path = target_path.parent
        if target_path.name == "__init__.py":
            parent_path = parent_path.parent
        parent_name = name.rpartition(".")[0]
        while parent_name:
            # A regular package must be unique at each level, in the same root.
            if self.by_name.get(parent_name) != [str(parent_path / "__init__.py")]:
                return None
            parent_path = parent_path.parent
            parent_name = parent_name.rpartition(".")[0]
        return target


class PythonAnalysisService:
    def __init__(
        self, paths: Iterable[str], read_source: Callable[[str], str], deadline: float
    ) -> None:
        self.paths = tuple(
            sorted(path for path in paths if path.lower().endswith(".py"))
        )
        self.allowed = frozenset(self.paths)
        self.read_source = read_source
        self.deadline = deadline
        self.modules: LocalModules | None = None

    def module_index(self) -> LocalModules:
        if self.modules is None:
            self.modules = LocalModules(self.paths, self.deadline)
        return self.modules

    def analyze_file(self, path: str) -> PythonFileAnalysis:
        remaining_time(self.deadline)
        if path not in self.allowed:
            raise SourceUnavailable("Path is not an allowed Python file")
        try:
            source = self.read_source(path)
        except (SourceUnavailable, OSError) as error:
            result = PythonFileAnalysis(path=path)
            message = (
                str(error)
                if isinstance(error, SourceUnavailable)
                else ("File could not be accessed safely")
            )
            result.note("unreadable", message)
            return result

        result = analyze_python(path, source, self.deadline)
        if result.imports:
            modules = self.module_index()
            for item in result.imports:
                item.local_path = modules.resolve(path, item)
        remaining_time(self.deadline)
        return result

    def page(
        self, view: View, path: str | None, offset: int, limit: int
    ) -> PythonAnalysisPage:
        if path is not None:
            result = self.analyze_file(path)
            page = file_page(result, view, offset, limit)
            return PythonAnalysisPage(
                files=[page],
                next_offset=page.next_item_offset,
                partial=page.partial or page.next_item_offset is not None,
            )

        files = [
            file_page(self.analyze_file(filename), view, 0, 2)
            for filename in self.paths[offset : offset + limit]
        ]
        next_offset = offset + len(files)
        more_files = next_offset < len(self.paths)
        return PythonAnalysisPage(
            files=files,
            next_offset=next_offset if more_files else None,
            partial=more_files
            or any(item.partial or item.next_item_offset is not None for item in files),
        )


def file_page(
    result: PythonFileAnalysis, view: View, offset: int, limit: int
) -> PythonFilePage:
    page = PythonFilePage(
        path=result.path, issues=result.issues, partial=result.partial
    )
    end = offset + limit
    if view == "symbols":
        page.symbols = result.symbols[offset:end]
        page.next_item_offset = end if end < len(result.symbols) else None
    elif view == "imports":
        page.imports = result.imports[offset:end]
        page.next_item_offset = end if end < len(result.imports) else None
    else:
        page.summary = PythonFileSummary(
            classes=sum(item.kind == "class" for item in result.symbols),
            functions=sum(item.kind == "function" for item in result.symbols),
            methods=sum(item.kind == "method" for item in result.symbols),
            async_functions_and_methods=sum(item.is_async for item in result.symbols),
            import_records=len(result.imports),
            resolved_local_imports=sum(
                item.local_path is not None for item in result.imports
            ),
        )
    return page
