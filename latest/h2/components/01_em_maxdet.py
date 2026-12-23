"""Компонент 1: EM по блокам пропусков + M-шаг max-det (IPS).

Эталон: nir_reference/bridges18.py (em_trace, ips), nir_reference/kernel_merge.py (_nearest_pd).

Порт в Whydra: оценка общей ковариации/корреляции над объединением переменных при K датасетах
с разными наборами колонок. Режим max-det обязателен для ядра GRaSP H2.
"""
from __future__ import annotations

import os
import sys

_REF = os.path.join(os.path.dirname(__file__), "..", "nir_reference")
sys.path.insert(0, os.path.abspath(_REF))

import bridges18 as _b18  # noqa: E402

em_cov = _b18.em_trace  # signature: (Ds, Vs, p, ..., mstep="maxdet") -> (C_corr, log, snaps, iters)
ips_maxdet = _b18.ips


def estimate_correlation_maxdet(Ds, Vs, p, iters=200, tol=1e-4):
    """Удобная обёртка: только корреляция после EM+max-det."""
    C, _log, _snaps, _it = em_cov(Ds, Vs, p, lam=0.0, iters=iters, tol=tol, mstep="maxdet")
    return C


__all__ = ["estimate_correlation_maxdet", "em_cov", "ips_maxdet"]