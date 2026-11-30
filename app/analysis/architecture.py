from collections import defaultdict
from collections.abc import Iterable

from app.analysis.python_ast import PythonFileAnalysis
from app.schemas.architecture import (
    ArchitectureEdge,
    ArchitectureGraph,
    ArchitectureGroup,
    ArchitectureNode,
    ArchitectureWarning,
    MermaidDiagram,
    UnresolvedImport,
)

MAX_DIAGRAM_NODES = 64
MAX_DIAGRAM_EDGES = 160
MAX_LABEL_CHARS = 120


def build_graph(
    nodes: list[ArchitectureNode],
    package_names: dict[str, str],
    files: Iterable[PythonFileAnalysis],
    *,
    omitted_nodes: int,
    max_edges: int,
    max_unresolved: int,
) -> ArchitectureGraph:
    nodes_by_path = {node.path: node for node in nodes}
    groups: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        if node.package_path is not None:
            groups[node.package_path].append(node.path)

    edges_by_key: dict[tuple[str, str], ArchitectureEdge] = {}
    omitted_targets: set[tuple[str, str]] = set()
    unresolved: list[UnresolvedImport] = []
    warnings: list[ArchitectureWarning] = []
    omitted_unresolved = 0

    for file in files:
        warnings.extend(
            ArchitectureWarning(
                code=issue.code, message=issue.message, path=file.path, line=issue.line
            )
            for issue in file.issues
        )
        for item in file.imports:
            if item.local_path is None:
                if len(unresolved) == max_unresolved:
                    omitted_unresolved += 1
                    continue
                unresolved.append(
                    UnresolvedImport(
                        location=item.location,
                        module=item.module,
                        level=item.level,
                        names=[name.name for name in item.names],
                    )
                )
                continue

            key = (file.path, item.local_path)
            if item.local_path not in nodes_by_path:
                omitted_targets.add(key)
            elif key in edges_by_key:
                edges_by_key[key].occurrences += 1
            else:
                edges_by_key[key] = ArchitectureEdge(
                    source=file.path, target=item.local_path, location=item.location
                )

    edges = sorted(edges_by_key.values(), key=lambda edge: (edge.source, edge.target))
    omitted_edges = max(0, len(edges) - max_edges) + len(omitted_targets)
    edges = edges[:max_edges]
    for edge in edges:
        nodes_by_path[edge.source].outgoing.append(edge.target)
        nodes_by_path[edge.target].incoming.append(edge.source)

    if omitted_nodes or omitted_edges or omitted_unresolved:
        warnings.append(
            ArchitectureWarning(
                code="graph_limit", message="Some graph items were omitted by limits"
            )
        )

    return ArchitectureGraph(
        nodes=nodes,
        edges=edges,
        groups=[
            ArchitectureGroup(package=package_names[path], path=path, members=members)
            for path, members in sorted(groups.items())
        ],
        unresolved_imports=unresolved,
        warnings=warnings,
        partial=bool(warnings),
        omitted_nodes=omitted_nodes,
        omitted_edges=omitted_edges,
        omitted_unresolved_imports=omitted_unresolved,
    )


def mermaid_label(text: str) -> str:
    # Visible codepoints avoid both Mermaid syntax and HTML entity expansion.
    escaped = "".join(
        char
        if char.isascii() and (char.isalnum() or char in " ._/-")
        else f" U+{ord(char):04X} "
        for char in text[:MAX_LABEL_CHARS]
    )
    return escaped + (" ..." if len(text) > MAX_LABEL_CHARS else "")


def render_mermaid(
    graph: ArchitectureGraph,
    *,
    max_nodes: int = MAX_DIAGRAM_NODES,
    max_edges: int = MAX_DIAGRAM_EDGES,
) -> MermaidDiagram:
    paths = sorted(node.path for node in graph.nodes)[:max_nodes]
    identifiers = {path: f"n{index}" for index, path in enumerate(paths)}
    lines = ["flowchart TD"]
    grouped = set()
    for index, group in enumerate(sorted(graph.groups, key=lambda group: group.path)):
        members = sorted(path for path in group.members if path in identifiers)
        if not members:
            continue
        lines.append(f'    subgraph g{index}["{mermaid_label(group.package)}"]')
        lines.extend(
            f'        {identifiers[path]}["{mermaid_label(path)}"]' for path in members
        )
        lines.append("    end")
        grouped.update(members)
    lines.extend(
        f'    {identifiers[path]}["{mermaid_label(path)}"]'
        for path in paths
        if path not in grouped
    )
    edges = sorted(
        (edge.source, edge.target)
        for edge in graph.edges
        if edge.source in identifiers and edge.target in identifiers
    )[:max_edges]
    lines.extend(
        f"    {identifiers[source]} --> {identifiers[target]}"
        for source, target in edges
    )
    return MermaidDiagram(
        code="\n".join(lines),
        omitted_nodes=len(graph.nodes) - len(paths),
        omitted_edges=len(graph.edges) - len(edges),
    )
