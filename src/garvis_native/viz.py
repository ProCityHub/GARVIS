"""Native graph viz — DOT text generation, stdlib replacement for graphviz.

Sole ownership: Adrien D. Thomas / ProCityHub. Fresh code, stdlib only.
Rendering DOT to PNG needs the graphviz binary; emitting DOT does not.
"""

from __future__ import annotations

from collections.abc import Iterable


def _q(value: object) -> str:
    return '"' + str(value).replace('"', '\\"') + '"'


def dot_graph(
    title: object,
    nodes: Iterable[object],
    edges: Iterable[tuple[object, object]],
) -> str:
    lines = [f"digraph {_q(title)} {{"]
    for node in nodes:
        lines.append(f"  {_q(node)};")
    for source, target in edges:
        lines.append(f"  {_q(source)} -> {_q(target)};")
    lines.append("}")
    return "\n".join(lines) + "\n"
