"""Компонент 3: GRaSP (SEM-BIC) по готовой ковариации.

Эталон: nir_reference/bridges19.grasp_cov, boss_cov.

Требует JVM causal-cmd 7.6.10 (см. tetrad_new.LIB, TETRAD_LIB / TETRAD_JAVA).
В Whydra: заменить на чистую Python/Java-библиотеку с тем же score на ковариации.
"""
from __future__ import annotations

import os
import sys

_REF = os.path.join(os.path.dirname(__file__), "..", "nir_reference")
sys.path.insert(0, os.path.abspath(_REF))

import bridges19 as _b19  # noqa: E402
import bridges18 as _b18  # noqa: E402


def grasp_maxdet_from_data(Ds, Vs, p, n_eff=None, iters=200):
    """EM max-det → GRaSP SEM-BIC (полный путь как в best_c1_h2.grasp_maxdet)."""
    n_eff = n_eff or min(len(D) for D in Ds)
    C, _it, _fail = _b19.em_cov(Ds, Vs, p, "maxdet")
    return _b19.grasp_cov(C, n_eff)


def grasp_from_covariance(C, n_eff, seed=0):
    """GRaSP только по матрице (для unit-тестов whydra против Tetrad)."""
    return _b19.grasp_cov(C, n_eff, seed=seed)


em_cov = _b19.em_cov

__all__ = ["grasp_maxdet_from_data", "grasp_from_covariance", "em_cov"]