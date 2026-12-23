"""Компонент 5: ярусы, отсев, выбор ядра, Meek.

Эталон: nir_reference/best_c1_h2.py — чистый numpy, без тяжёлых зависимостей.

Этот файл можно почти копировать в whydra как есть (адаптировать только тип графа).
"""
from __future__ import annotations

import os
import sys

_REF = os.path.join(os.path.dirname(__file__), "..", "nir_reference")
sys.path.insert(0, os.path.abspath(_REF))

import best_c1_h2 as _h2  # noqa: E402

TAU = _h2.TAU
meek = _h2.meek
tiers_station = _h2.tiers_station
never_share = _h2.never_share
h2 = _h2.h2
h2_best = _h2.h2_best

__all__ = ["TAU", "meek", "tiers_station", "never_share", "h2", "h2_best"]