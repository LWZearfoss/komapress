#!/usr/bin/env python3
"""Automated Code Architecture, C11 Layering, Freestanding Purity & Hygiene CI Gate for komapress.

Enforces structural invariants rather than arbitrary line caps:
1. Python acyclic internal import DAG + pure leaf-module isolation + nesting depth + safety guards.
2. C11 freestanding purity (no hosted libc headers in `csrc/kp_*.c` or `csrc/wasm_runtime.c`).
3. C11 7-layer acyclic cross-unit call DAG across `csrc/kp_*.c` (strictly downward L6 -> ... -> L1).
4. Build & ABI sync: `Makefile:C_SRCS == setup.py:C_SOURCES == sorted(csrc/kp_*.c)` and every
   WASM export in `Makefile` corresponds to a real `KP_API` symbol in `csrc/include/komapress.h`.
5. Version synchronization across `pyproject.toml`, `src/komapress/__init__.py`,
   `csrc/include/komapress.h`, `web/index.html`, and `web/src/wasm.js`.
6. Anti-duplication boundary guards (pruned Python/JS modules must not reappear).
7. Privacy & copyright hygiene across tracked source, web, benchmark, C11, and test files.

Usage:
    python3 scripts/check_architecture.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "komapress"
SRC_DIR = ROOT / "src" / PKG
CSRC_DIR = ROOT / "csrc"

# Pure leaf modules in Python that must NEVER depend on higher-level image/panel/encoder modules
LEAF_ALLOWED: dict[str, set[str]] = {
    "_capi": set(),
    "_io_safe": set(),
    "config": set(),
    "devices": {"config"},
}

MAX_NESTING_DEPTH = 8

# Canonical C11 7-layer architecture (L1 bottom -> L6 top; L0 is kp_internal.h / wasm_runtime.c)
C11_LAYERS: dict[str, int] = {
    "kp_vision": 1,
    "kp_geom": 1,
    "kp_image": 2,
    "kp_preprocess": 2,
    "kp_veto": 3,
    "kp_masking": 3,
    "kp_panels": 4,
    "kp_pack": 5,
    "kp_dither": 5,
    "kp_xtc": 5,
    "kp_pipeline": 6,
    "kp_audit": 6,
}

# Explicit allowed same-layer dependencies (acyclic within a layer)
C11_SAME_LAYER_ALLOWED: dict[str, set[str]] = {
    "kp_geom": {"kp_vision"},
    "kp_preprocess": {"kp_image"},
    "kp_masking": {"kp_veto"},
    "kp_pack": {"kp_dither"},
    "kp_xtc": {"kp_dither"},
    "kp_audit": {"kp_pipeline"},
}

# Hosted C headers forbidden inside freestanding library translation units (`csrc/kp_*.c`, `wasm_runtime.c`)
BANNED_FREESTANDING_HEADERS = {
    "stdio.h",
    "math.h",
    "ctype.h",
    "time.h",
    "pthread.h",
    "unistd.h",
    "errno.h",
    "assert.h",
    "signal.h",
    "fcntl.h",
    "sys/types.h",
    "sys/stat.h",
}

# Modules pruned into C11 that must not silently reappear (populated progressively as phases delete them)
PRUNED_FILES: list[str] = [
    "src/komapress/_veto.py",
    "src/komapress/_masking.py",
    "src/komapress/_diagonal.py",
    "src/komapress/_geom.py",
    "src/komapress/_audit_metrics.py",
    "web/src/panels.js",
]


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


def _strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def _check_c11_architecture(errors: list[str]) -> tuple[list[tuple[str, int, int]], set[str]]:
    c_units = sorted(p for p in CSRC_DIR.glob("kp_*.c"))
    c_metrics: list[tuple[str, int, int]] = []

    # 1. Freestanding purity check (kp_*.c and wasm_runtime.c)
    freestanding_files = list(c_units)
    wasm_rt = CSRC_DIR / "wasm_runtime.c"
    if wasm_rt.is_file():
        freestanding_files.append(wasm_rt)
    for cpath in freestanding_files:
        raw = cpath.read_text(encoding="utf-8")
        for m in re.finditer(r'^\s*#\s*include\s*<([^>]+)>', raw, re.M):
            hdr = m.group(1).strip()
            if hdr in BANNED_FREESTANDING_HEADERS:
                errors.append(
                    f"Freestanding purity violation in `{cpath.relative_to(ROOT)}`: forbidden `#include <{hdr}>`"
                )

    # 2. Extract public/non-static function definitions per kp_*.c unit to verify cross-unit call DAG
    sym_owner: dict[str, str] = {}
    unit_clean_src: dict[str, str] = {}
    def_pat = re.compile(
        r"^(?:KP_API\s+)?(?:const\s+)?(?:unsigned\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.M,
    )
    for cpath in c_units:
        unit = cpath.stem
        raw = cpath.read_text(encoding="utf-8")
        clean = _strip_c_comments(raw)
        unit_clean_src[unit] = clean
        layer = C11_LAYERS.get(unit, -1)
        if layer < 0:
            errors.append(f"Unregistered C11 library unit `{cpath.name}`: assign its layer in C11_LAYERS")
        c_metrics.append((cpath.name, len(raw.splitlines()), layer))
        for m in def_pat.finditer(clean):
            line_start = clean.rfind("\n", 0, m.start()) + 1
            prefix = clean[line_start : m.start()]
            if "static" in prefix or "typedef" in prefix or "extern" in prefix:
                continue
            sym = m.group(1)
            if sym in {"if", "for", "while", "switch", "return", "sizeof"}:
                continue
            # Ensure this is a definition (followed eventually by '{' before ';')
            close_paren = clean.find(")", m.end())
            if close_paren == -1:
                continue
            after = clean[close_paren + 1 : close_paren + 40].lstrip()
            if after.startswith("{"):
                sym_owner[sym] = unit

    # 3. Check cross-unit call graph respects strict 7-layer DAG
    c_graph: dict[str, set[str]] = {u.stem: set() for u in c_units}
    call_pat = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    for unit, clean in unit_clean_src.items():
        u_layer = C11_LAYERS.get(unit, 0)
        for m in call_pat.finditer(clean):
            callee_sym = m.group(1)
            owner = sym_owner.get(callee_sym)
            if not owner or owner == unit:
                continue
            c_graph[unit].add(owner)
            o_layer = C11_LAYERS.get(owner, 0)
            if o_layer > u_layer:
                errors.append(
                    f"C11 layer violation: `{unit}.c` (L{u_layer}) calls `{callee_sym}()` from `{owner}.c` (L{o_layer})"
                )
            elif o_layer == u_layer and owner not in C11_SAME_LAYER_ALLOWED.get(unit, set()):
                errors.append(
                    f"C11 same-layer violation: `{unit}.c` (L{u_layer}) calls `{callee_sym}()` from `{owner}.c` (L{o_layer})"
                )

    c_cyc = _has_cycle(c_graph)
    if c_cyc:
        errors.append(f"Circular C11 call cycle detected: {' -> '.join(c_cyc)}")

    # 4. Build sync: Makefile C_SRCS == setup.py C_SOURCES == sorted(csrc/kp_*.c)
    expected_c_srcs = sorted(f"csrc/{p.name}" for p in c_units)
    makefile_txt = (ROOT / "Makefile").read_text(encoding="utf-8")
    m_mk = re.search(r"^C_SRCS\s*:?=\s*(.+)$", makefile_txt, re.M)
    mk_srcs = sorted(m_mk.group(1).split()) if m_mk else []
    if mk_srcs != expected_c_srcs:
        errors.append(f"Makefile C_SRCS drift: {mk_srcs} != {expected_c_srcs}")

    setup_txt = (ROOT / "setup.py").read_text(encoding="utf-8")
    m_su = re.search(r"C_SOURCES\s*=\s*\[(.*?)\]", setup_txt, re.S)
    su_srcs = sorted(re.findall(r'"([^"]+)"', m_su.group(1))) if m_su else []
    if su_srcs != expected_c_srcs:
        errors.append(f"setup.py C_SOURCES drift: {su_srcs} != {expected_c_srcs}")

    # 5. Public ABI header & WASM export sync
    hdr_path = CSRC_DIR / "include" / "komapress.h"
    if not hdr_path.is_file():
        errors.append("Missing canonical public header `csrc/include/komapress.h`")
        hdr_syms: set[str] = set()
    else:
        hdr_clean = _strip_c_comments(hdr_path.read_text(encoding="utf-8"))
        hdr_syms = set(
            re.findall(
                r"KP_API\s+(?:const\s+)?(?:unsigned\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                hdr_clean,
            )
        )
        for sym in sorted(hdr_syms):
            if sym not in sym_owner:
                errors.append(f"Public ABI symbol `{sym}` declared in `komapress.h` has no definition in `csrc/kp_*.c`")
        wasm_exports = set(re.findall(r"-Wl,--export=([A-Za-z_][A-Za-z0-9_]*)", makefile_txt))
        for exp in sorted(wasm_exports):
            if exp not in hdr_syms:
                errors.append(f"Makefile WASM export `{exp}` is not declared as KP_API in `csrc/include/komapress.h`")

    return c_metrics, hdr_syms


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
        errors.append(f"Circular Python import cycle detected: {' -> '.join(cyc)}")

    c_metrics, hdr_syms = _check_c11_architecture(errors)

    # Anti-duplication gate: deleted modules must not reappear
    for rel in PRUNED_FILES:
        if (ROOT / rel).exists():
            errors.append(f"Anti-duplication violation: pruned module `{rel}` has reappeared")

    # Version sync across pyproject.toml, __init__.py, komapress.h, web/index.html, and web/src/wasm.js
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_proj = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', (SRC_DIR / "__init__.py").read_text(encoding="utf-8"), re.M)
    proj_ver = m_proj.group(1) if m_proj else ""
    init_ver = m_init.group(1) if m_init else ""
    if not proj_ver or proj_ver != init_ver:
        errors.append(f"Version drift: pyproject={proj_ver!r}, __init__={init_ver!r}")
    hdr_path = CSRC_DIR / "include" / "komapress.h"
    if hdr_path.is_file():
        m_hdr = re.search(r'#define\s+KOMAPRESS_VERSION_STRING\s+"([^"]+)"', hdr_path.read_text(encoding="utf-8"))
        hdr_ver = m_hdr.group(1) if m_hdr else ""
        if hdr_ver != proj_ver:
            errors.append(f"Version drift: komapress.h={hdr_ver!r} != pyproject={proj_ver!r}")
    web_html = ROOT / "web" / "index.html"
    if web_html.is_file() and f"v{proj_ver}" not in web_html.read_text(encoding="utf-8"):
        errors.append(f"Version drift: `web/index.html` missing badge `v{proj_ver}`")
    web_wasm = ROOT / "web" / "src" / "wasm.js"
    if web_wasm.is_file():
        m_w = re.search(r'WASM_CACHE_VER\s*=\s*"([^"]+)"', web_wasm.read_text(encoding="utf-8"))
        w_ver = m_w.group(1) if m_w else ""
        if w_ver != proj_ver:
            errors.append(f"Version drift: web/src/wasm.js={w_ver!r} != pyproject={proj_ver!r}")

    # Privacy & private-network hygiene across tracked text files (generic regexes, zero leaked literals)
    banned_patterns = [
        ("local home path", re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+/")),
        ("host mount path", re.compile(r"(?:/srv|/containers)/[A-Za-z0-9._-]+/")),
        (
            "RFC1918 LAN IP",
            re.compile(
                r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
            ),
        ),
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

    py_total = sum(m[1] for m in metrics)
    c_total = sum(m[1] for m in c_metrics)
    print(
        f"Python: {len(metrics)} modules ({py_total} LOC, max nesting={max(m[2] for m in metrics)}) | "
        f"C11: {len(c_metrics)} units ({c_total} LOC, {len(hdr_syms)} public KP_API symbols)"
    )
    if errors:
        print("\n[FAIL] Architecture & hygiene violations detected:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"[PASS] All komapress v{proj_ver} C11/Python architecture, DAG, freestanding & hygiene gates passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
