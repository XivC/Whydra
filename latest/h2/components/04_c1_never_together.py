"""Компонент 4: C1 «Мосты+++» — логистика на парах «никогда вместе».

Эталон: nir_reference/run_h23.c1_parts, nir_reference/run_h13, run_h10.add.
Модель: nir_reference/результаты этапа 13/models.pkl (ключ "C1").

В Whydra: встроить joblib/pickle модели или переобучить с теми же признаками.
"""
from __future__ import annotations

import os
import sys

_REF = os.path.join(os.path.dirname(__file__), "..", "nir_reference")
sys.path.insert(0, os.path.abspath(_REF))
os.chdir(os.path.abspath(_REF))

import best_c1_h2 as _h2  # noqa: E402
import run_h23 as _h23  # noqa: E402

C1_THRESHOLD = _h2.C1_THR


def c1_graph_from_problem(pr, seed: int = 0):
    """Возвращает (co, bridges_graph, c1_graph) для bench_gen.Problem."""
    return _h2.c1(pr, seed)


c1_parts = _h23.c1_parts

__all__ = ["c1_graph_from_problem", "c1_parts", "C1_THRESHOLD"]