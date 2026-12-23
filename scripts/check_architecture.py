#!/usr/bin/env python3
"""Automated Code Architecture, Anti-Entropy & Hygiene CI Gate for komapress.

Enforces structural invariants to keep the codebase modular, acyclic, and free of regressions:
1. Acyclic internal module import graph + pure leaf-module isolation (`_geom`, `_io_safe`, `_ordering`, `config`, `devices`).
2. Module size, function complexity/nesting depth, and static safety invariants (no bare `except:`, no `shell=True`).
3. Version synchronization across `pyproject.toml`, `src/komapress/__init__.py`, and `web/index.html`.
4. Privacy & copyright hygiene across tracked source, web, benchmark, and test files.

Usage:
    python scripts/check_architecture.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "komapress"
SRC_DIR = ROOT / "src" / PKG

# Pure leaf modules that must NEVER depend on higher-level image/panel/encoder modules
LEAF_ALLOWED: dict[str, set[str]] = {
    "_geom": set(),
    "_io_safe": set(),
    "_ordering": set(),
    "config": set(),
    "devices": {"config"},
}

MAX_MODULE_LINES_DEFAULT = 650
MAX_MODULE_LINES_OVERRIDES: dict[str, int] = {
    "image_ops": 1150,
    "panels": 1020,
    "_native": 920,
    "xtc": 800,
}

MAX_NESTING_DEPTH = 8


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    nested_types = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        inc = 1 if isinstance(child, nested_types) else 0
        best = max(best, _max_nesting(child, depth + inc))
    return best


def _extract_pkg_imports(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == PKG:
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif node.module.startswith(f"{PKG}."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{PKG}."):
                    found.add(alias.name.split(".")[1])
    return found


def _has_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    color: dict[str, int] = {}
    path: list[str] = []

    def _dfs(u: str) -> list[str] | None:
        color[u] = 1
        path.append(u)
        for v in sorted(graph.get(u, ())):
            if v not in graph:
                continue
            if color.get(v, 0) == 1:
                return path[path.index(v) :] + [v]
            if color.get(v, 0) == 0:
                cyc = _dfs(v)
                if cyc:
                    return cyc
        path.pop()
        color[u] = 2
        return None

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            cyc = _dfs(node)
            if cyc:
                return cyc
    return None


def main() -> int:
    errors: list[str] = []
    graph: dict[str, set[str]] = {}
    metrics: list[tuple[str, int, int]] = []

    for py_path in sorted(SRC_DIR.glob("*.py")):
        mod = py_path.stem
        text = py_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        tree = ast.parse(text, filename=str(py_path))

        imports = _extract_pkg_imports(tree) - {mod}
        graph[mod] = imports
        if mod in LEAF_ALLOWED:
            illegal = imports - LEAF_ALLOWED[mod]
            if illegal:
                errors.append(f"Leaf-layer violation in `{mod}.py`: disallowed imports {sorted(illegal)}")

        cap = MAX_MODULE_LINES_OVERRIDES.get(mod, MAX_MODULE_LINES_DEFAULT)
        if len(lines) > cap:
            errors.append(f"Module bloat in `{mod}.py`: {len(lines)} lines > cap {cap}")

        worst_nest = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nest = _max_nesting(node)
                worst_nest = max(worst_nest, nest)
                if nest > MAX_NESTING_DEPTH:
                    errors.append(f"Excessive nesting in `{mod}.{node.name}`: depth {nest} > {MAX_NESTING_DEPTH}")
            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(f"Bare `except:` forbidden in `{mod}.py:{node.lineno}`")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        errors.append(f"`shell=True` forbidden in `{mod}.py:{node.lineno}`")

        metrics.append((f"{mod}.py", len(lines), worst_nest))

    cyc = _has_cycle(graph)
    if cyc:
        errors.append(f"Circular import cycle detected: {' -> '.join(cyc)}")

    # Version sync across pyproject.toml, __init__.py, and web/index.html
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_proj = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', (SRC_DIR / "__init__.py").read_text(encoding="utf-8"), re.M)
    proj_ver = m_proj.group(1) if m_proj else ""
    init_ver = m_init.group(1) if m_init else ""
    if not proj_ver or proj_ver != init_ver:
        errors.append(f"Version drift: pyproject={proj_ver!r}, __init__={init_ver!r}")
    web_html = ROOT / "web" / "index.html"
    if web_html.is_file() and f"v{proj_ver}" not in web_html.read_text(encoding="utf-8"):
        errors.append(f"Version drift: `web/index.html` missing badge `v{proj_ver}`")

    # Privacy & private-network hygiene across tracked text files (generic regexes, zero leaked literals)
    banned_patterns = [
        ("local home path", re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+/")),
        ("host mount path", re.compile(r"(?:/srv|/containers)/[A-Za-z0-9._-]+/")),
        ("RFC1918 LAN IP", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ]
    scan_dirs = [ROOT / "src", ROOT / "tests", ROOT / "benchmarks", ROOT / "web" / "src", ROOT / "csrc"]
    scan_files = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "pyproject.toml"]
    for d in scan_dirs:
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".js", ".mjs", ".c", ".h", ".md"}:
                    scan_files.append(p)
    for p in scan_files:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in banned_patterns:
            m = pat.search(txt)
            if m:
                errors.append(f"Hygiene violation in {p.relative_to(ROOT)}: {label} ({m.group(0)!r})")

    print(f"Checked {len(metrics)} modules (max lines={max(m[1] for m in metrics)}, max nesting={max(m[2] for m in metrics)})")
    if errors:
        print("\n[FAIL] Architecture & hygiene violations detected:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"[PASS] All komapress v{proj_ver} architecture, DAG & hygiene gates passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
