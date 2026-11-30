import json
from pathlib import Path
from time import monotonic

import pytest

from app.agent.registry import ToolRegistry
from app.agent.schemas import ToolCall, ToolResult
from app.analysis.python_ast import (
    MAX_RECORDS,
    MAX_SOURCE_BYTES,
    MAX_TOKENS,
    analyze_python,
)
from app.core.scan_limits import ScanTimedOut
from app.schemas.repository import RepositoryRequest
from app.services.python_analysis import PythonAnalysisService
from app.services.repository_scan import scan_checkout


def test_symbols_preserve_nested_scopes_decorators_bases_and_ranges() -> None:
    source = """@decorators.configure("hidden literal")
class Outer(pkg.Base[T]):
    @classmethod
    async def boot(cls):
        def nested():
            pass
        return nested
    class Inner:
        def run(self):
            pass

async def main():
    pass
"""
    result = analyze_python("src/main.py", source, monotonic() + 5)

    assert not result.partial
    assert [(s.qualified_name, s.kind, s.is_async) for s in result.symbols] == [
        ("Outer", "class", False),
        ("Outer.boot", "method", True),
        ("Outer.boot.nested", "function", False),
        ("Outer.Inner", "class", False),
        ("Outer.Inner.run", "method", False),
        ("main", "function", True),
    ]
    outer, boot, *_ = result.symbols
    assert outer.bases == ["pkg.Base"]
    assert outer.decorators == ["decorators.configure"]
    assert boot.decorators == ["classmethod"]
    assert boot.location.model_dump() == {
        "path": "src/main.py",
        "start_line": 4,
        "end_line": 7,
    }
    assert "hidden literal" not in result.model_dump_json()


@pytest.mark.parametrize(
    ("source", "code", "line"),
    [
        ("def broken(): return )\n", "syntax", 1),
        ("# coding: latin-1\nclass Demo: pass\n", "encoding", None),
        ("# coding: unknown-format\n", "encoding", None),
        ("# " + "x" * MAX_SOURCE_BYTES, "limit", None),
        ("+x" * MAX_TOKENS, "limit", None),
    ],
)
def test_parse_errors_are_partial_and_do_not_echo_source(
    source: str, code: str, line: int | None
) -> None:
    result = analyze_python("bad.py", source, monotonic() + 5)
    assert result.partial
    assert not result.symbols
    assert [(issue.code, issue.line) for issue in result.issues] == [(code, line)]
    assert source not in result.model_dump_json()


def test_limits_keep_bounded_partial_records_and_check_deadline() -> None:
    source = "".join(f"def f{i}(): pass\n" for i in range(MAX_RECORDS + 20))
    result = analyze_python("many.py", source, monotonic() + 5)
    assert result.partial
    assert len(result.symbols) == MAX_RECORDS
    assert result.symbols[-1].name == f"f{MAX_RECORDS - 1}"
    assert result.issues[0].code == "limit"
    with pytest.raises(ScanTimedOut):
        analyze_python("many.py", source, monotonic() - 1)


def test_import_resolution_only_links_unique_regular_packages_and_modules() -> None:
    source = """import pkg.helper as helper, external
from pkg.sub import runner as main
from . import helper
from ..pkg import helper
from .helper import run
from .. import sibling
from __future__ import annotations
import shared
import sys
import namespace.lib
import clash.leaf
"""
    files = {
        "src/pkg/main.py": source,
        "src/pkg/__init__.py": "",
        "src/pkg/helper.py": "",
        "src/pkg/sub/__init__.py": "",
        "shared.py": "",
        "src/shared.py": "",
        "namespace/lib.py": "",
        "__future__.py": "",
        "sys.py": "",
        "clash/__init__.py": "",
        "src/clash/__init__.py": "",
        "src/clash/leaf.py": "",
    }
    service = PythonAnalysisService(files, files.__getitem__, monotonic() + 5)

    imports = service.analyze_file("src/pkg/main.py").imports
    assert [(item.module, item.level, item.local_path) for item in imports] == [
        ("pkg.helper", 0, "src/pkg/helper.py"),
        ("external", 0, None),
        ("pkg.sub", 0, "src/pkg/sub/__init__.py"),
        (None, 1, "src/pkg/__init__.py"),
        ("pkg", 2, None),
        ("helper", 1, "src/pkg/helper.py"),
        (None, 2, None),
        ("__future__", 0, None),
        ("shared", 0, None),
        ("sys", 0, None),
        ("namespace.lib", 0, None),
        ("clash.leaf", 0, None),
    ]
    assert imports[0].names[0].alias == "helper"
    assert imports[2].names[0].name == "runner"
    assert imports[2].names[0].alias == "main"
    assert imports[2].location.start_line == 2


def tool(
    registry: ToolRegistry,
    name: str,
    path: str | None,
    offset: int = 0,
    limit: int = 1,
    max_bytes: int = 4096,
) -> ToolResult:
    call = ToolCall(
        call_id="call_python",
        name=name,
        arguments=json.dumps({"path": path, "offset": offset, "limit": limit}),
    )
    return registry.execute(call, max_bytes).result


def test_registry_pages_filters_and_never_follows_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "good.py").write_text(
        "class First: pass\nasync def second(): pass\nimport private_lib\n"
    )
    (root / "bad.py").write_text("def broken(:\n")
    (root / "huge.py").write_text("# " + "x" * MAX_SOURCE_BYTES)
    (root / "latin.py").write_bytes(b"# coding: latin-1\n# " + b"x" * 8192 + b"\xe9\n")
    (root / "secret.py").write_text('PASSWORD="fixture-only"\nclass Hidden: pass\n')
    (root / "text.txt").write_text("class Text: pass\n")
    (root / "private_lib.py").symlink_to("good.py")
    (root / "swapped.py").write_text("class WasSafe: pass\n")
    (root / ".hidden").mkdir()
    (root / ".hidden/ignored.bin").write_bytes(b"\0")
    request = RepositoryRequest(url="https://github.com/example/project")
    deadline = monotonic() + 5
    scan = scan_checkout(request, root, "a" * 40, 100, deadline)
    registry = ToolRegistry(root, scan, deadline)
    outside = tmp_path / "outside.py"
    outside.write_text("class Outside: pass\n")
    (root / "swapped.py").unlink()
    (root / "swapped.py").symlink_to(outside)

    for path in (
        "../outside.py",
        "/etc/passwd",
        "private_lib.py",
        "text.txt",
        "missing.py",
    ):
        assert tool(registry, "get_code_symbols", path).status == "error"
    for path in ("syntax", "unreadable"):
        assert (
            path
            in tool(registry, "get_code_structure", None, limit=4).model_dump_json()
        )
    for filename in ("huge.py", "latin.py", "secret.py", "swapped.py"):
        result = tool(registry, "get_code_symbols", filename)
        assert result.data["partial"]
        assert result.data["files"][0]["issues"]
        assert not result.data["files"][0]["symbols"]
        assert "fixture-only" not in result.model_dump_json()
        assert "Outside" not in result.model_dump_json()

    result = tool(registry, "get_code_symbols", "good.py")
    assert result.data["next_offset"] == 1
    assert result.data["partial"]
    assert not result.sources
    result = tool(registry, "get_code_symbols", "good.py", offset=1)
    assert result.data["files"][0]["symbols"][0]["is_async"]
    assert not result.data["partial"]
    result = tool(registry, "get_module_imports", "good.py")
    assert result.data["files"][0]["imports"][0]["module"] == "private_lib"
    assert "local_path" not in result.data["files"][0]["imports"][0]
    result = tool(registry, "get_code_structure", "good.py")
    assert result.data["files"][0]["summary"]["classes"] == 1
    assert (
        tool(registry, "get_code_symbols", "good.py", limit=2, max_bytes=256).status
        == "error"
    )


def test_multilevel_relative_imports_resolve_from_nested_package() -> None:
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/helper.py": "",
        "src/pkg/sub/__init__.py": "",
        "src/pkg/sub/impl.py": (
            "from .. import helper\nfrom ..helper import run\n"
            "from . import component\nfrom ... import too_far\n"
        ),
    }
    service = PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    result = service.analyze_file("src/pkg/sub/impl.py")
    assert [item.local_path for item in result.imports] == [
        "src/pkg/__init__.py",
        "src/pkg/helper.py",
        "src/pkg/sub/__init__.py",
        None,
    ]
