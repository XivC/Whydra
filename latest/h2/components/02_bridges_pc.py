"""Компонент 2: «Мосты» — EM-glasso, PC на Σ̂, ориентации голосованием.

Эталон: nir_reference/kernel_merge.bridge_pc, nir_reference/run_h10.graphs,
        nir_reference/bridges2.reorient.

Для C1 используется glasso λ=0.01 (не max-det). Ядро H2 строится отдельно (компонент 1+3).
"""
from __future__ import annotations

import os
import sys

_REF = os.path.join(os.path.dirname(__file__), "..", "nir_reference")
sys.path.insert(0, os.path.abspath(_REF))

import bridges2 as _b2  # noqa: E402
import kernel_merge as _km  # noqa: E402
import run_h10 as _h10  # noqa: E402


def bridges_graph(Ds, Vs, p):
    """Граф «Мостов» с ориентациями от голосования PC (как в C1)."""
    co, _Dn, mv, _mvn = _h10.graphs(Ds, Vs, p)
    return co, mv


bridge_pc = _km.bridge_pc
reorient = _b2.reorient

__all__ = ["bridges_graph", "bridge_pc", "reorient"]