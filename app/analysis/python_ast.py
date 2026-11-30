import ast
import tokenize
from collections.abc import Iterator
from io import BytesIO
from itertools import chain
from typing import Literal

from pydantic import BaseModel, Field

from app.core.scan_limits import remaining_time

MAX_SOURCE_BYTES = 65536
MAX_TOKENS = 8000
MAX_NODES = 8000
MAX_RECORDS = 256
MAX_NAMES = 8
MAX_NAME_LENGTH = 120


class Location(BaseModel):
    path: str
    start_line: int
    end_line: int


class CodeSymbol(BaseModel):
    name: str
    qualified_name: str
    kind: Literal["class", "function", "method"]
    is_async: bool
    location: Location
    bases: list[str] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)


class ImportName(BaseModel):
    name: str
    alias: str | None = None


class CodeImport(BaseModel):
    kind: Literal["import", "from"]
    module: str | None
    level: int
    names: list[ImportName]
    location: Location
    local_path: str | None = None


class PythonAnalysisIssue(BaseModel):
    code: Literal["syntax", "encoding", "limit", "unreadable", "filtered"]
    message: str
    line: int | None = None


class PythonFileAnalysis(BaseModel):
    path: str
    symbols: list[CodeSymbol] = Field(default_factory=list)
    imports: list[CodeImport] = Field(default_factory=list)
    issues: list[PythonAnalysisIssue] = Field(default_factory=list)
    partial: bool = False

    def note(
        self,
        code: Literal["syntax", "encoding", "limit", "unreadable", "filtered"],
        message: str,
        line: int | None = None,
    ) -> None:
        self.issues.append(PythonAnalysisIssue(code=code, message=message, line=line))
        self.partial = True


type Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def display_name(name: str) -> str:
    if len(name) <= MAX_NAME_LENGTH:
        return name
    return name[: MAX_NAME_LENGTH - 1] + "…"


def expression_label(expression: ast.expr) -> str:
    # Avoid rendering arguments, string literals or arbitrary expressions.
    while isinstance(expression, (ast.Call, ast.Subscript)):
        expression = (
            expression.func if isinstance(expression, ast.Call) else expression.value
        )
    parts: list[str] = []
    while isinstance(expression, ast.Attribute):
        parts.append(expression.attr)
        expression = expression.value
        if len(parts) >= MAX_NAMES:
            return "<complex expression>"
    if not isinstance(expression, ast.Name):
        return "<complex expression>"
    parts.append(expression.id)
    return display_name(".".join(reversed(parts)))


def locate(path: str, node: Definition | ast.Import | ast.ImportFrom) -> Location:
    return Location(
        path=path, start_line=node.lineno, end_line=node.end_lineno or node.lineno
    )


def definitions_and_imports(
    tree: ast.Module, deadline: float, result: PythonFileAnalysis
) -> Iterator[tuple[ast.AST, tuple[Definition, ...]]]:
    stack = [(ast.iter_child_nodes(tree), ())]
    visited = 0
    while stack:
        remaining_time(deadline)
        while stack:
            children, scope = stack[-1]
            node = next(children, None)
            if node is not None:
                break
            stack.pop()
        else:
            return
        if visited == MAX_NODES:
            result.note("limit", "AST traversal limit reached")
            return
        visited += 1
        yield node, scope
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node)
        stack.append((ast.iter_child_nodes(node), scope))


def analyze_python(path: str, source: str, deadline: float) -> PythonFileAnalysis:
    result = PythonFileAnalysis(path=path)
    remaining_time(deadline)
    if len(source) > MAX_SOURCE_BYTES:
        result.note("limit", "Source exceeds the Python AST byte limit")
        return result
    try:
        raw = source.encode("utf-8")
    except UnicodeEncodeError:
        result.note("encoding", "Only UTF-8 Python source is supported")
        return result
    if len(raw) > MAX_SOURCE_BYTES:
        result.note("limit", "Source exceeds the Python AST byte limit")
        return result
    try:
        encoding, _ = tokenize.detect_encoding(BytesIO(raw).readline)
    except (SyntaxError, LookupError, UnicodeError):
        result.note("encoding", "Invalid Python encoding declaration")
        return result
    if encoding not in {"utf-8", "utf-8-sig"}:
        result.note("encoding", "Only UTF-8 Python source is supported")
        return result
    try:
        for count, _ in enumerate(tokenize.tokenize(BytesIO(raw).readline), start=1):
            if count % 256 == 0:
                remaining_time(deadline)
            if count > MAX_TOKENS:
                result.note("limit", "Python token limit reached")
                return result
        tree = ast.parse(source.removeprefix("\ufeff"), filename=path)
    except tokenize.TokenError as error:
        result.note("syntax", "Python source could not be tokenized", error.args[1][0])
        return result
    except SyntaxError as error:
        result.note("syntax", "Python source could not be parsed", error.lineno)
        return result
    except (MemoryError, RecursionError, OverflowError):
        result.note("limit", "Python parser resource limit reached")
        return result

    truncated = False
    for node, scope in definitions_and_imports(tree, deadline, result):
        if not isinstance(
            node,
            (
                ast.ClassDef,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Import,
                ast.ImportFrom,
            ),
        ):
            continue
        slots = MAX_RECORDS - len(result.symbols) - len(result.imports)
        if slots == 0:
            result.note("limit", "Per-file AST record limit reached")
            break
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            is_class = isinstance(node, ast.ClassDef)
            bases = node.bases if is_class else []
            truncated |= max(len(bases), len(node.decorator_list)) > MAX_NAMES
            kind = (
                "class"
                if is_class
                else (
                    "method"
                    if scope and isinstance(scope[-1], ast.ClassDef)
                    else "function"
                )
            )
            result.symbols.append(
                CodeSymbol(
                    name=display_name(node.name),
                    qualified_name=display_name(
                        ".".join([*(parent.name for parent in scope), node.name])
                    ),
                    kind=kind,
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                    location=locate(path, node),
                    bases=[expression_label(base) for base in bases[:MAX_NAMES]],
                    decorators=[
                        expression_label(decorator)
                        for decorator in node.decorator_list[:MAX_NAMES]
                    ],
                )
            )
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            from_import = isinstance(node, ast.ImportFrom)
            name_limit = MAX_NAMES if from_import else min(slots, MAX_NAMES)
            truncated |= len(node.names) > name_limit
            aliases = [
                ImportName(
                    name=display_name(alias.name),
                    alias=display_name(alias.asname) if alias.asname else None,
                )
                for alias in node.names[:name_limit]
            ]
            location = locate(path, node)
            if from_import:
                result.imports.append(
                    CodeImport(
                        kind="from",
                        module=display_name(node.module) if node.module else None,
                        level=node.level,
                        names=aliases,
                        location=location,
                    )
                )
            else:
                result.imports.extend(
                    CodeImport(
                        kind="import",
                        module=alias.name,
                        level=0,
                        names=[alias],
                        location=location,
                    )
                    for alias in aliases
                )
    labels = (
        label
        for item in result.symbols
        for label in (item.name, item.qualified_name, *item.bases, *item.decorators)
    )
    import_labels = (
        label
        for item in result.imports
        for name in item.names
        for label in (item.module, name.name, name.alias)
        if label is not None
    )
    if truncated or any(label.endswith("…") for label in chain(labels, import_labels)):
        result.note("limit", "Some AST labels or declaration lists were shortened")
    remaining_time(deadline)
    return result
