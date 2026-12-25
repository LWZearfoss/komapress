"""Setuptools build script that compiles the mandatory C11 native accelerator for komapress."""

from __future__ import annotations

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class C11BuildExt(build_ext):
    """Compile the mandatory C11 shared library as a ctypes-compatible extension."""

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
        try:
            super().run()
        except Exception as exc:
            raise RuntimeError(
                "komapress requires a C11 compiler (gcc, clang, or MSVC) when building from source, "
                "or install a prebuilt binary wheel."
            ) from exc


extra_compile_args = (
    ["/O2", "/W4", "/std:c11"]
    if sys.platform == "win32"
    else ["-O3", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-fPIC"]
)

C_SOURCES = [
    "csrc/kp_audit.c",
    "csrc/kp_dither.c",
    "csrc/kp_geom.c",
    "csrc/kp_image.c",
    "csrc/kp_masking.c",
    "csrc/kp_pack.c",
    "csrc/kp_panels.c",
    "csrc/kp_pipeline.c",
    "csrc/kp_preprocess.c",
    "csrc/kp_veto.c",
    "csrc/kp_vision.c",
    "csrc/kp_xtc.c",
]

ext_modules = [
    Extension(
        name="komapress._eink_fast",
        sources=C_SOURCES,
        depends=["csrc/include/komapress.h", "csrc/eink_fast.h", "csrc/kp_internal.h"],
        include_dirs=["csrc", "csrc/include"],
        libraries=[] if sys.platform == "win32" else ["m"],
        extra_compile_args=extra_compile_args,
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": C11BuildExt},
)
