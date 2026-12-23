"""Лучшие версии C1 и bridges-H2 по итогам этапов 13–25 (30.11.2026) — одна точка входа для итогового ноутбука.
Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение.

C1 «Мосты+++ (признаки)» (этап 13; этап 23 — переобучение не помогло, оставлена старая модель):
  1) «Мосты»: EM по блокам пропусков → ковариация над всеми переменными → PC (run_h10.graphs);
  2) признаки пар «никогда вместе» (run_h10.features10 + признаки H3v2 run_h12.pair_features2);
  3) логистическая модель этапа 13 (обучена на bench_gen, seed 1006–1017), ребро добавляется при p ≥ 0.30.
  Код шагов 1–2 большой и живёт в run_h10 / run_h12 (не дублируется); здесь — сборка и проверка.

H2 (этапы 21–25) — постобработка C1, весь код ниже, без зависимостей от прочих модулей проекта:
  - ярусы → отсев невозможных рёбер «никогда вместе» → ориентации «ранний → поздний» → правила Мика R1–R3
    [ИСТ: Spirtes, Glymour, Scheines 2000, гл. 5 — tiers; Meek 1995];
  - основа графа — GRaSP max-det, если допущение даёт Ω = 0 у пар «никогда вместе» [этапы 18–19], иначе C1;
  - режим «этапы» — мягкое правило этапа 25: основа GRaSP, если доля пар «никогда вместе» с известными
    несоседними этапами ≥ τ = 0.6 [НАШЕ; τ выбран на seed 0–9, проверен на 10–19];
  - режим «станции» — ярус = первая станция, где переменная измерена; все рёбра «никогда вместе» удаляются;
    основа всегда GRaSP max-det [НАШЕ; этап 21].
  Рекомендация (этапы 23–25): схема ionc — «этапы»; схема chain — «станции», если порядок станций точно известен.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TAU = 0.6
C1_THR = 0.30


# --------------------------------------------------------------------------- C1
def c1(pr, seed):
    """C1 на задаче pr (bench_gen.Problem). Возвращает (co, граф «Мостов», граф C1). Метки ребра: i → j —
    ep[i, j] = 1, ep[j, i] = −1; ненаправленное — ep[i, j] = ep[j, i] = −1."""
    import run_h10 as h10
    import run_h13 as h13
    import c1_parts_only as c1p
    co, mv, F = c1p.c1_parts(pr, seed)
    if not len(F):
        return co, mv, mv.copy()
    model = h13.load_models()[0]["C1"]
    p = model.predict_proba(h13.X1(F))[:, 1]
    return co, mv, h10.add(mv, F, p >= C1_THR)


def grasp_maxdet(pr, n=None):
    """GRaSP по ковариации max-det (этап 19): EM с M-шагом max-det → GRaSP (Tetrad 7.6.10, sem-bic)."""
    import bridges19 as b19
    n = n or pr.data[0].shape[0]
    return b19.grasp_cov(b19.em_cov(pr.data, pr.views, pr.p, "maxdet")[0], n)


# --------------------------------------------------------------------------- H2: граф и правила Мика
def _adj(ep, a, b):
    return ep[a, b] != 0


def _dir(ep, a, b):
    return ep[a, b] == 1 and ep[b, a] == -1


def _und(ep, a, b):
    return ep[a, b] == -1 and ep[b, a] == -1


def _orient(ep, a, b):
    ep[a, b], ep[b, a] = 1, -1


def meek(ep, max_iter=50):
    """Правила Мика R1–R3 [ИСТ: Meek 1995]."""
    ep = ep.copy()
    p = len(ep)
    for _ in range(max_iter):
        changed = False
        for x in range(p):
            for y in range(p):
                if x == y or not _und(ep, x, y):
                    continue
                r1 = any(_dir(ep, z, x) and not _adj(ep, z, y) and z != y for z in range(p))
                r2 = any(_dir(ep, x, z) and _dir(ep, z, y) for z in range(p))
                r3 = False
                if not (r1 or r2):
                    cand = [z for z in range(p) if z not in (x, y) and _und(ep, x, z) and _dir(ep, z, y)]
                    r3 = any(not _adj(ep, a, b) for k, a in enumerate(cand) for b in cand[k + 1:])
                if r1 or r2 or r3:
                    _orient(ep, x, y)
                    changed = True
        if not changed:
            break
    return ep


# --------------------------------------------------------------------------- H2: ярусы
def tiers_station(views, p):
    """Режим «станции»: ярус переменной — номер первой станции (сайта), где она измерена."""
    t = np.full(p, len(views), int)
    for k, V in enumerate(views):
        for v in V:
            t[v] = min(t[v], k)
    return t


def never_share(tiers, co):
    """Доля пар «никогда вместе» с известными (≥ 0) и несоседними (|Δ| > 1) этапами."""
    I, J = np.nonzero(np.triu(~co, 1))
    if not len(I):
        return 0.0
    t = np.asarray(tiers)
    return float(((t[I] >= 0) & (t[J] >= 0) & (np.abs(t[I] - t[J]) > 1)).mean())


# --------------------------------------------------------------------------- H2
def h2(c1_graph, co, tiers, kernel=None, mode="stage", tau=TAU, prune=True):
    """bridges-H2. c1_graph — граф C1; co — матрица «пара измерена вместе хотя бы в одном сайте»; tiers — этапы
    (−1 — неизвестен) или ярусы станций; kernel — граф GRaSP max-det. mode: "stage" | "station".
    Возвращает (граф, имя основы)."""
    t = np.asarray(tiers)
    station = mode == "station"
    use = kernel is not None and prune and (station or never_share(t, co) >= tau)
    ep = (kernel if use else c1_graph).copy()
    p = len(ep)
    for i in range(p):
        for j in range(i + 1, p):
            if ep[i, j] == 0 and ep[j, i] == 0:
                continue
            if t[i] < 0 or t[j] < 0:
                continue
            if prune and not co[i, j] and (station or abs(t[i] - t[j]) > 1):
                ep[i, j] = ep[j, i] = 0
            elif t[i] < t[j]:
                _orient(ep, i, j)
            elif t[j] < t[i]:
                _orient(ep, j, i)
    return meek(ep), ("GRaSP max-det" if use else "C1")


def h2_best(c1_graph, co, design, stages=None, views=None, kernel=None):
    """Рекомендованный режим: ionc — «этапы» (stages обязательны), chain — «станции» (views обязательны)."""
    if design == "chain":
        return h2(c1_graph, co, tiers_station(views, len(co)), kernel, mode="station")
    return h2(c1_graph, co, stages, kernel, mode="stage")
