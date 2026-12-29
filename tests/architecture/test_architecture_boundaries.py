"""Structural architecture gates for the CanonArc Layers 0-3 refactoring.

These tests parse the package with :mod:`ast` (no imports executed) and assert:

* zero package-level import cycles;
* the strict 4-layer DAG (Layer 2 never imports Layer 3 toolkits);
* the specific one-way edges that the refactoring depends on
  (``engine -> epistemics`` only, ``store`` knows nothing above it).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "canonarc"


def _module_name(path: Path) -> str:
    rel = path.relative_to(_PACKAGE_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return "canonarc" + ("." + ".".join(parts) if parts else "")


def _resolve_import(
    module: str | None,
    level: int,
    current: str,
    *,
    is_package: bool,
) -> str:
    if level == 0:
        return module or ""
    base = current.split(".") if is_package else current.split(".")[:-1]
    for _ in range(level - 1):
        base = base[:-1] if base else base
    if not module:
        return ".".join(base)
    return ".".join([*base, module])


def _module_imports(
    path: Path,
    module: str,
    known_modules: set[str],
    *,
    is_package: bool,
) -> set[str]:
    found: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = _resolve_import(node.module, node.level, module, is_package=is_package)
            found.add(base)
            if node.module is None:
                for alias in node.names:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    if candidate in known_modules:
                        found.add(candidate)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
    return {item for item in found if item in known_modules}


def _build_import_graph() -> dict[str, set[str]]:
    modules = {_module_name(path): path for path in _PACKAGE_ROOT.rglob("*.py")}
    known = set(modules)
    return {
        module: _module_imports(path, module, known, is_package=path.name == "__init__.py")
        for module, path in modules.items()
    }


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan SCC-based cycle detection over the whole package."""
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def _strong_connect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in graph.get(node, set()):
            if neighbor not in graph:
                continue
            if neighbor not in indices:
                _strong_connect(neighbor)
                lowlinks[node] = min(lowlinks[node], lowlinks[neighbor])
            elif neighbor in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[neighbor])

        if lowlinks[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or component[0] in graph.get(component[0], set()):
                components.append(sorted(component))

    for node in sorted(graph):
        if node not in indices:
            _strong_connect(node)
    return components


# --- Layer classification -------------------------------------------------

_LAYER0 = (
    "canonarc.models",
    "canonarc.policy",
    "canonarc.keys",
    "canonarc.observability",
    "canonarc.hooks",
    "canonarc.text_masking",
    "canonarc.text_units",
    "canonarc.json_utils",
)
_LAYER1 = (
    "canonarc.store",
    "canonarc.embedders",
    "canonarc.extractors",
    "canonarc._http_json",
)
_LAYER2 = (
    "canonarc.engine",
    "canonarc.epistemics",
    "canonarc.voice",
    "canonarc.episodic",
    "canonarc.lexical",
)
_LAYER3 = (
    "canonarc.workflows",
    "canonarc.presets",
    "canonarc.verify",
    "canonarc.bible",
    "canonarc.tom",
    "canonarc.cli",
)

_LAYER_PREFIXES = {
    0: _LAYER0,
    1: _LAYER1,
    2: _LAYER2,
    3: _LAYER3,
}


def _layer_of(module: str) -> int | None:
    for layer, prefixes in _LAYER_PREFIXES.items():
        for prefix in prefixes:
            if module == prefix or module.startswith(prefix + "."):
                return layer
    return None


def _assert_no_upward_imports(graph: dict[str, set[str]], source_layer: int) -> None:
    violations: list[str] = []
    for module, deps in graph.items():
        if _layer_of(module) != source_layer:
            continue
        for dep in deps:
            dep_layer = _layer_of(dep)
            if dep_layer is not None and dep_layer > source_layer:
                violations.append(f"{module} (L{source_layer}) -> {dep} (L{dep_layer})")
    assert not violations, "Upward layer imports:\n" + "\n".join(sorted(violations))


# --- Tests -----------------------------------------------------------------


def test_package_has_zero_import_cycles() -> None:
    assert _find_cycles(_build_import_graph()) == []


def test_subpackage_dependency_graph_has_zero_cycles() -> None:
    """Enforces a strict DAG at the top-level subpackage boundary (no bidirectional packages)."""
    graph = _build_import_graph()

    def _top_pkg(module: str) -> str:
        parts = module.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else module

    pkg_graph: dict[str, set[str]] = {}
    for module, deps in graph.items():
        if module == "canonarc":
            continue
        src_pkg = _top_pkg(module)
        pkg_graph.setdefault(src_pkg, set())
        for dep in deps:
            if dep == "canonarc":
                continue
            dst_pkg = _top_pkg(dep)
            if dst_pkg != src_pkg:
                pkg_graph[src_pkg].add(dst_pkg)
    assert _find_cycles(pkg_graph) == []


def test_zero_cross_subpackage_private_symbol_imports() -> None:
    """Forbids importing ``_*`` private names or private submodules across top-level subpackages."""
    modules = {_module_name(path): path for path in _PACKAGE_ROOT.rglob("*.py")}

    def _top_pkg(module: str) -> str:
        parts = module.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else module

    violations: list[str] = []
    for module, path in sorted(modules.items()):
        src_pkg = _top_pkg(module)
        if src_pkg == "canonarc":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    if not target.startswith("canonarc."):
                        continue
                    dst_pkg = _top_pkg(target)
                    if dst_pkg == src_pkg:
                        continue
                    if any(seg.startswith("_") for seg in target.split(".")[2:]):
                        violations.append(
                            f"{module}:{node.lineno} imports private submodule {target}"
                        )
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _resolve_import(
                node.module, node.level, module, is_package=path.name == "__init__.py"
            )
            if not target.startswith("canonarc."):
                continue
            dst_pkg = _top_pkg(target)
            if dst_pkg == src_pkg:
                continue
            if any(seg.startswith("_") for seg in target.split(".")[2:]):
                violations.append(
                    f"{module}:{node.lineno} imports private submodule {target}"
                )
            for alias in node.names:
                if alias.name.startswith("_"):
                    violations.append(
                        f"{module}:{node.lineno} imports private {target}.{alias.name}"
                    )
    assert violations == [], "Cross-subpackage private imports:\n" + "\n".join(violations)


def test_every_module_is_layer_classified() -> None:
    """Every module must belong to a layer, so the DAG gate cannot be bypassed by new files."""
    graph = _build_import_graph()
    unclassified = sorted(m for m in graph if m != "canonarc" and _layer_of(m) is None)
    assert unclassified == [], (
        "Unclassified modules (add them to _LAYER0.._LAYER3):\n" + "\n".join(unclassified)
    )


def test_layer0_depends_on_nothing_above_it() -> None:
    _assert_no_upward_imports(_build_import_graph(), 0)


def test_layer1_depends_only_on_layer0() -> None:
    _assert_no_upward_imports(_build_import_graph(), 1)


def test_layer2_never_imports_layer3_toolkits() -> None:
    graph = _build_import_graph()
    forbidden = ("canonarc.workflows", "canonarc.presets", "canonarc.verify", "canonarc.bible", "canonarc.tom")
    violations: list[str] = []
    for module, deps in graph.items():
        if _layer_of(module) != 2:
            continue
        for dep in deps:
            if any(dep == f or dep.startswith(f + ".") for f in forbidden):
                violations.append(f"{module} -> {dep}")
    assert not violations, "Layer 2 imported Layer 3:\n" + "\n".join(sorted(violations))


def test_engine_never_imports_extractors_or_layer3() -> None:
    graph = _build_import_graph()
    forbidden = (
        "canonarc.extractors",
        "canonarc.workflows",
        "canonarc.presets",
        "canonarc.verify",
        "canonarc.bible",
        "canonarc.tom",
    )
    violations: list[str] = []
    for module, deps in graph.items():
        if not (module == "canonarc.engine" or module.startswith("canonarc.engine.")):
            continue
        for dep in deps:
            if any(dep == f or dep.startswith(f + ".") for f in forbidden):
                violations.append(f"{module} -> {dep}")
    assert not violations, "engine imported a forbidden package:\n" + "\n".join(sorted(violations))


def _transitive_deps(graph: dict[str, set[str]], module: str) -> set[str]:
    seen: set[str] = set()
    stack = list(graph.get(module, ()))
    while stack:
        dep = stack.pop()
        if dep in seen:
            continue
        seen.add(dep)
        stack.extend(graph.get(dep, ()))
    return seen


def test_layer2_transitive_closure_never_reaches_extractors_or_layer3() -> None:
    graph = _build_import_graph()
    forbidden = (
        "canonarc.extractors",
        "canonarc.workflows",
        "canonarc.presets",
        "canonarc.verify",
        "canonarc.bible",
        "canonarc.tom",
    )
    violations: list[str] = []
    for module in graph:
        if _layer_of(module) != 2:
            continue
        for dep in _transitive_deps(graph, module):
            if any(dep == f or dep.startswith(f + ".") for f in forbidden):
                violations.append(f"{module} ->* {dep}")
    assert not violations, "Layer 2 transitively reached a forbidden package:\n" + "\n".join(
        sorted(violations)
    )


def test_epistemics_never_imports_engine() -> None:
    graph = _build_import_graph()
    violations = [
        f"{module} -> {dep}"
        for module, deps in graph.items()
        if module == "canonarc.epistemics" or module.startswith("canonarc.epistemics.")
        for dep in deps
        if dep == "canonarc.engine" or dep.startswith("canonarc.engine.")
    ]
    assert not violations, "epistemics imported engine:\n" + "\n".join(sorted(violations))


def test_store_never_imports_engine_or_epistemics() -> None:
    graph = _build_import_graph()
    forbidden = ("canonarc.engine", "canonarc.epistemics")
    violations = [
        f"{module} -> {dep}"
        for module, deps in graph.items()
        if module == "canonarc.store" or module.startswith("canonarc.store.")
        for dep in deps
        if any(dep == f or dep.startswith(f + ".") for f in forbidden)
    ]
    assert not violations, "store imported engine/epistemics:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize("module", ["canonarc.policy", "canonarc.models"])
def test_layer0_modules_have_no_layer1_plus_imports(module: str) -> None:
    graph = _build_import_graph()
    assert graph[module] <= {
        m for m in graph if _layer_of(m) == 0
    }, f"{module} imports outside Layer 0: {graph[module]}"


def test_layer3_never_accesses_timeline_or_world_store() -> None:
    """Layer 3 must go through ``TimelineSnapshot``/services instead of ``.store``."""
    violations: list[str] = []
    for path in _PACKAGE_ROOT.rglob("*.py"):
        if _layer_of(_module_name(path)) != 3:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "store":
                violations.append(f"{_module_name(path)}:{node.lineno}")
    assert not violations, (
        "Layer 3 modules accessed a `.store` backend; use TimelineSnapshot, "
        "Timeline.metadata, or Timeline services instead:\n"
        + "\n".join(sorted(violations))
    )
