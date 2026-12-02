"""Programmatic dependent launch (PDL) for the forward's small kernels at few rows.

A 1-4-user step runs ~300 kernels of a few microseconds each, and every boundary costs a drain, a launch and a ramp. A kernel
launched with PDL is scheduled as soon as its predecessor signals, and waits for the predecessor's results with ``gdc_wait``
before touching memory; each kernel signals its own dependents only after that wait, so a chain of them never runs ahead of
a kernel that has not finished. The gain needs the GEMMs to take part, which ``small_gemm``'s quack GEMMs do and cuBLAS's do
not: between two cuBLAS GEMMs a PDL kernel only crowds the earlier GEMM's tail (k=4, 8 users: +22 us a step). So PDL covers
exactly the rows ``small_gemm`` covers, and inductor's kernels (the fused residual add and RMS norm) get it through a compile
range of their own that ends there.

``PLM_PDL=0`` turns it off, and so does ``PLM_SMALL_GEMM=0``.
"""

from __future__ import annotations

import os
from typing import Any

from . import small_gemm
from .small_gemm import MAX_ROWS

ENV = "PLM_PDL"


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0" and small_gemm.enabled()


def use_pdl(rows: int) -> bool:
    return rows <= MAX_ROWS and enabled()


def enable_inductor_pdl(compilation_config: Any) -> None:
    """Split inductor's compile ranges at ``MAX_ROWS`` and compile the lower range's kernels with PDL."""
    if not enabled():
        return
    compilation_config.compile_ranges_endpoints = sorted(set(compilation_config.compile_ranges_endpoints or []) | {MAX_ROWS})
    import vllm.compilation.compiler_interface as compiler_interface

    original = compiler_interface.set_inductor_config
    if getattr(original, "_ptp_patched", False):
        return

    def set_inductor_config(config: dict[str, Any], compile_range: Any) -> None:
        original(config, compile_range)
        if compile_range.end <= MAX_ROWS:
            config["triton.enable_pdl"] = True

    set_inductor_config._ptp_patched = True  # type: ignore[attr-defined]
    compiler_interface.set_inductor_config = set_inductor_config
