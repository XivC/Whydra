"""Компонент 6: полный фасад bridges-H2 (рекомендованные режимы ionc / chain)."""
from __future__ import annotations

import os
import sys

_REF = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nir_reference"))
sys.path.insert(0, _REF)
os.chdir(_REF)

import best_c1_h2  # noqa: E402


def run_h2(pr, design: str = "ionc", seed: int = 0, stages=None):
    """
    pr — bench_gen.Problem (атрибуты p, data, views).
    design: "ionc" (этапы) или "chain" (станции).
    """
    co, _mv, c1g = best_c1_h2.c1(pr, seed)
    kernel = best_c1_h2.grasp_maxdet(pr)
    if design == "chain":
        ep, base = best_c1_h2.h2_best(c1g, co, design, views=pr.views, kernel=kernel)
    else:
        if stages is None:
            raise ValueError("для ionc нужен массив stages")
        ep, base = best_c1_h2.h2_best(c1g, co, design, stages=stages, kernel=kernel)
    return dict(graph=ep, basis=base, co=co, c1=c1g, kernel=kernel)


grasp_maxdet = best_c1_h2.grasp_maxdet
c1 = best_c1_h2.c1
h2_best = best_c1_h2.h2_best

__all__ = ["run_h2", "grasp_maxdet", "c1", "h2_best"]