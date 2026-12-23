"""Setuptools build script that compiles the optional C11 native accelerator for komapress."""

from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalCBuildExt(build_ext):
    """Compile C11 shared library via ctypes-compatible extension, with graceful fallback."""

    def get_ext_filename(self, ext_name: str) -> str:
        # Produce a stable ctypes-friendly shared library name (e.g. komapress/_eink_fast.so)
        base = ext_name.replace(".", os.sep)
        if sys.platform == "win32":
            return base + ".dll"
        if sys.platform == "darwin":
            return base + ".dylib"
        return base + ".so"

    def get_export_symbols(self, ext: Extension) -> list[str]:
        # Pure C ctypes library; do not expect a PyInit_* Python C-API symbol.
        return []

    def run(self) -> None:
        require_native = os.environ.get("KOMAPRESS_REQUIRE_NATIVE", "0") == "1"
        try:
            super().run()
        except Exception as exc:
            if require_native:
                raise
            warnings.warn(
                f"Could not compile optional C11 accelerator ({exc}); falling back to pure-NumPy mode.",
                stacklevel=2,
            )


extra_compile_args = (
    ["/O2", "/W4"]
    if sys.platform == "win32"
    else ["-O3", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-fPIC"]
)

ext_modules = [
    Extension(
        name="komapress._eink_fast",
        sources=["csrc/eink_fast.c"],
        depends=["csrc/eink_fast.h"],
        include_dirs=["csrc"],
        extra_compile_args=extra_compile_args,
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalCBuildExt},
)
