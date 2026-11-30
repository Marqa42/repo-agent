import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

from pydantic import JsonValue, ValidationError

from app.agent.schemas import (
    ArchitectureArguments,
    DependencyArguments,
    LineRange,
    PageArguments,
    PathArguments,
    PythonAnalysisArguments,
    ReadArguments,
    SearchArguments,
    ToolArguments,
    ToolCall,
    ToolExchange,
    ToolResult,
)
from app.core.scan_limits import remaining_time
from app.schemas.repository import RepositoryScanResult
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService, View
from app.tools.repository_reader import SECRET, RepositoryReader, SourceUnavailable

MAX_LINES = 80
SEARCH_PAGE_FILES = 100


def safe_tool_arguments(raw: str) -> str | None:
    if len(raw) > 8192:
        return None
    try:
        value = json.loads(raw)
        canonical = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if not isinstance(value, dict) or len(canonical.encode("utf-8")) > 8192:
            return None
    except (ValueError, RecursionError):
        return None
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and SECRET.search(item):
            return None
    return canonical


def tool_error(message: str) -> ToolResult:
    return ToolResult(status="error", error=message)


class ToolInputError(Exception):
    pass


class ToolRegistry:
    def __init__(self, root: Path, scan: RepositoryScanResult, deadline: float) -> None:
        self.reader = RepositoryReader(root, scan)
        self.deadline = deadline
        self.files = self.reader.files
        self.dependencies = [
            path for path in scan.dependency_files if path in self.files
        ]
        self.source_paths = [
            path for path, file in self.files.items() if file.language is not None
        ]
        self.python = PythonAnalysisService(
            self.files, self.reader.read_source, deadline
        )
        self.definitions: list[dict[str, JsonValue]] = []
        self.handlers: dict[str, Callable[[str], Callable[[], ToolResult]]] = {}
        self.add(
            "get_file_tree",
            "List allowed relative file paths in tree order. Offset is zero-based.",
            PageArguments,
            self.file_tree,
        )
        self.add(
            "read_file",
            "Read inclusive 1-based lines of an allowed UTF-8 file. "
            "Null endpoints default to line 1 and up to 80 lines.",
            ReadArguments,
            self.read_file,
        )
        self.add(
            "search_code",
            "Find case-insensitive literal text in up to 100 source files per page. "
            "Offset is zero-based. Returns matching source line numbers.",
            SearchArguments,
            self.search_code,
        )
        self.add(
            "get_dependencies",
            "List dependency manifests (null path), or read up to 80 lines of one "
            "manifest using a zero-based line offset.",
            DependencyArguments,
            self.dependencies_info,
        )
        self.add(
            "get_file_info",
            "Get size and detected language for an allowed relative path.",
            PathArguments,
            self.file_info,
        )

        self.add(
            "get_code_symbols",
            "List Python classes, functions and methods from static syntax. "
            "With path null, offset and limit page through files (two symbols each). "
            "With a path, they page through that file's symbols.",
            PythonAnalysisArguments,
            partial(self.python_page, "symbols"),
        )
        self.add(
            "get_module_imports",
            "List Python import declarations and uniquely resolved local targets. "
            "With path null, offset and limit page through files (two imports each). "
            "With a path, they page through that file's import records.",
            PythonAnalysisArguments,
            partial(self.python_page, "imports"),
        )
        self.add(
            "get_code_structure",
            "Count Python definitions and imports per file. With path null, "
            "offset and limit page through files; with a path, summarize one file.",
            PythonAnalysisArguments,
            partial(self.python_page, "structure"),
        )

        self.add(
            "get_architecture_graph",
            "Summarize confirmed local Python imports as a bounded graph. Start with "
            "8 nodes and 8 edges. Graph locations are navigation, not citations.",
            ArchitectureArguments,
            self.architecture,
        )

    def architecture(self, args: ArchitectureArguments) -> ToolResult:
        result = architecture_graph(
            self.python,
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            max_unresolved=args.max_edges,
        )
        if SECRET.search(result.model_dump_json()):
            return tool_error(
                "Architecture metadata withheld because it may contain secrets"
            )
        return ToolResult(
            status="ok", data=result.model_dump(mode="json", exclude_none=True)
        )

    def python_page(self, view: View, args: PythonAnalysisArguments) -> ToolResult:
        try:
            result = self.python.page(view, args.path, args.offset, args.limit)
        except SourceUnavailable as error:
            return tool_error(str(error))
        # AST normalizes identifiers. Apply the content filter again after extraction.
        if SECRET.search(result.model_dump_json()):
            return tool_error("Python metadata withheld because it may contain secrets")
        # Static positions alone do not prove that a source range was read by the model.
        return ToolResult(
            status="ok", data=result.model_dump(mode="json", exclude_none=True)
        )

    def add[A: ToolArguments](
        self,
        name: str,
        description: str,
        arguments: type[A],
        handler: Callable[[A], ToolResult],
    ) -> None:
        def validate(raw: str) -> Callable[[], ToolResult]:
            parsed = arguments.model_validate_json(raw)
            return lambda: handler(parsed)

        self.definitions.append(
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": arguments.model_json_schema(),
                "strict": True,
            }
        )
        self.handlers[name] = validate

    def execute(self, call: ToolCall, max_bytes: int) -> ToolExchange:
        remaining_time(self.deadline)
        safe_call = call.model_copy(update={"arguments": "{}"})
        validate = self.handlers.get(call.name)
        if validate is None:
            return ToolExchange(call=safe_call, result=tool_error("Unknown tool"))

        arguments = safe_tool_arguments(call.arguments)
        if arguments is None:
            return ToolExchange(
                call=safe_call,
                result=tool_error("Invalid tool arguments or policy limit exceeded"),
            )
        try:
            invoke = validate(arguments)
        except ValidationError:
            return ToolExchange(
                call=safe_call, result=tool_error("Invalid tool arguments")
            )

        safe_call.arguments = arguments
        try:
            result = invoke()
        except (ToolInputError, SourceUnavailable) as error:
            result = tool_error(str(error))
        except OSError:
            result = tool_error("File could not be accessed safely")
        if len(result.model_dump_json().encode("utf-8")) > max_bytes:
            result = tool_error("Tool result too large; use a smaller range or page")
        return ToolExchange(call=safe_call, result=result)

    def file_tree(self, args: PageArguments) -> ToolResult:
        paths = list(self.files)
        return ToolResult(
            status="ok",
            data={
                "paths": paths[args.offset : args.offset + args.limit],
                "total": len(paths),
            },
        )

    def file_info(self, args: PathArguments) -> ToolResult:
        file = self.files.get(args.path)
        if file is None:
            raise ToolInputError("Path is not on the scanner allowlist")
        return ToolResult(status="ok", data=file.model_dump(mode="json"))

    def read_file(self, args: ReadArguments) -> ToolResult:
        start = args.start_line or 1
        end = args.end_line or (start + MAX_LINES - 1)
        if not 0 <= end - start < MAX_LINES:
            raise ToolInputError("Invalid line range; request at most 80 lines")
        return self.file_slice(args.path, start, end)

    def file_slice(self, path: str, start: int, end: int) -> ToolResult:
        lines = self.reader.read_lines(path)
        last = min(end, len(lines))
        excerpt = lines[start - 1 : last]
        sources = (
            [LineRange(path=path, start_line=start, end_line=last)] if excerpt else []
        )
        return ToolResult(
            status="ok",
            data={
                "path": path,
                "start_line": start,
                "lines": excerpt,
                "total_lines": len(lines),
            },
            sources=sources,
        )

    def dependencies_info(self, args: DependencyArguments) -> ToolResult:
        if args.path is None:
            return ToolResult(
                status="ok",
                data={
                    "paths": self.dependencies[args.offset : args.offset + args.limit],
                    "total": len(self.dependencies),
                },
            )
        if args.path not in self.dependencies:
            raise ToolInputError("Path is not an allowed dependency manifest")
        return self.file_slice(
            args.path, args.offset + 1, args.offset + min(MAX_LINES, args.limit)
        )

    def search_code(self, args: SearchArguments) -> ToolResult:
        query = args.query.casefold()
        matches: list[JsonValue] = []
        sources = []
        next_offset = min(args.offset + SEARCH_PAGE_FILES, len(self.source_paths))
        for path in self.source_paths[args.offset : next_offset]:
            remaining_time(self.deadline)
            try:
                lines = self.reader.read_lines(path)
            except (SourceUnavailable, OSError):
                continue
            for number, line in enumerate(lines, start=1):
                if query not in line.casefold():
                    continue
                matches.append({"path": path, "line": number, "text": line})
                sources.append(LineRange(path=path, start_line=number, end_line=number))
                if len(matches) >= 10:
                    return ToolResult(
                        status="ok",
                        data={"matches": matches, "truncated": True},
                        sources=sources,
                    )
        return ToolResult(
            status="ok",
            data={
                "matches": matches,
                "next_offset": next_offset,
                "total": len(self.source_paths),
            },
            sources=sources,
        )
