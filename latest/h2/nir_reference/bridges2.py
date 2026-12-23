"""Этап 4 НИР (10.11.2026): улучшения «Мостов» (kernel_merge.bridge_pc).

H2.1-lite «расщепление» — вместо joint glasso (Danaher, Wang, Witten 2014, JRSS-B; готовой реализации с блоками
  пропусков в окружении нет): общая переменная, у которой связь с соседями заметно различается между датасетами,
  считается разными переменными в разных датасетах (копия на датасет). Тогда «мост» через неё не переносит
  зависимость, а рёбра копий потом сливаются. Идея проверки механизма — сравнение условных распределений по
  датасетам [ИСТ: CD-NOD — Huang et al. 2020, JMLR; ORION — Mian et al. 2023]; способ (разница корреляций с общими
  соседями, порог по величине эффекта) — [НАШЕ].
H2.3 «ориентации от голосования» — скелет «Мостов», метки рёбер — от голосования локальных PC, где оно ребро
  ориентировало; затем правила Мика [НАШЕ; ориентации голосования лучше IOD-lite — этап 2].
H2.2 «бутстрэп» — частота ребра по бутстрэп-выборкам строк каждого датасета [ИСТ: Friedman, Goldszmidt, Wyner 1999,
  bootstrap для байесовских сетей; stability selection — Meinshausen, Bühlmann 2010].

Методам передаются только Ds, Vs.
"""
from __future__ import annotations

import numpy as np

import baseline_bench as bb
import kernel_merge as km


# ---------------------------------------------------------------------------
#  H2.1-lite: расщепление общих переменных с разным механизмом
# ---------------------------------------------------------------------------

def heterogeneous_vars(Ds, Vs, p, tau=0.25, min_common=2):
    """Переменная v, видимая в датасетах k и l, — «неоднородная», если max |r_k(v, u) − r_l(v, u)| по общим
    переменным u (видимым и в k, и в l) больше tau. Порог по величине эффекта, а не по p-значению: с ростом n
    иначе помечалось бы всё. Возвращает {v: max_diff} для помеченных."""
    Cs = [np.corrcoef(bb.standardize(D), rowvar=False) for D in Ds]
    loc = [{v: i for i, v in enumerate(V)} for V in Vs]
    out = {}
    for v in range(p):
        ks = [k for k in range(len(Vs)) if v in loc[k]]
        best = 0.0
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                k, l = ks[a], ks[b]
                common = [u for u in Vs[k] if u != v and u in loc[l]]
                if len(common) < min_common:
                    continue
                rk = np.array([Cs[k][loc[k][v], loc[k][u]] for u in common])
                rl = np.array([Cs[l][loc[l][v], loc[l][u]] for u in common])
                best = max(best, float(np.max(np.abs(rk - rl))))
        if best > tau:
            out[v] = best
    return out


def split_bridge_pc(Ds, Vs, p, lam=0.01, tau=0.25, alpha=0.01, return_info=False):
    """«Мосты» на расширенном наборе переменных: каждая неоднородная переменная заменена копией на датасет."""
    het = heterogeneous_vars(Ds, Vs, p, tau)
    # отображение: расширенный индекс → исходный; новые колонки для копий
    orig = list(range(p))
    Vs2 = [list(V) for V in Vs]
    for v in sorted(het):
        ks = [k for k, V in enumerate(Vs) if v in V]
        for k in ks[1:]:                       # первая копия — сам v (в первом датасете), остальные — новые индексы
            idx = len(orig)
            orig.append(v)
            Vs2[k] = [idx if u == v else u for u in Vs2[k]]
    p2 = len(orig)
    # датасеты: порядок колонок не меняется, меняются только номера переменных
    ep2 = km.bridge_pc(Ds, Vs2, p2, lam=lam, alpha=alpha)
    E2 = (ep2 != 0) | (ep2.T != 0)
    ep = np.zeros((p, p), int)
    conflict = np.zeros((p, p), bool)
    for i in range(p2):
        for j in range(p2):
            if i == j or not E2[i, j]:
                continue
            a, b = orig[i], orig[j]
            if a == b:                          # ребро между копиями одной переменной — отбрасываем
                continue
            if ep[a, b] == 0:
                ep[a, b] = ep2[i, j]
            elif ep[a, b] != ep2[i, j]:
                conflict[a, b] = True
    for a in range(p):
        for b in range(a + 1, p):
            if ep[a, b] or ep[b, a]:
                if conflict[a, b] or conflict[b, a] or (ep[a, b] == 0) != (ep[b, a] == 0):
                    ep[a, b] = ep[b, a] = -1
    ep = bb.meek(ep)
    return (ep, het) if return_info else ep


# ---------------------------------------------------------------------------
#  H2.3: ориентации от голосования на скелете «Мостов»
# ---------------------------------------------------------------------------

def reorient(ep_skel, ep_marks, keep_own=True):
    """Скелет из ep_skel; где ep_marks ориентировал то же ребро (i → j), берём его метки; иначе — свои метки
    (keep_own) или ненаправленно. Затем правила Мика."""
    p = ep_skel.shape[0]
    E = (ep_skel != 0) | (ep_skel.T != 0)
    out = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if not E[i, j]:
                continue
            mi, mj = ep_marks[j, i], ep_marks[i, j]          # метка у i, метка у j
            if (mi, mj) in ((-1, 1), (1, -1)):
                out[j, i], out[i, j] = mi, mj
            elif keep_own and (ep_skel[j, i], ep_skel[i, j]) in ((-1, 1), (1, -1)):
                out[j, i], out[i, j] = ep_skel[j, i], ep_skel[i, j]
            else:
                out[i, j] = out[j, i] = -1
    return bb.meek(out)


# ---------------------------------------------------------------------------
#  H2.2: бутстрэп частот рёбер
# ---------------------------------------------------------------------------

def bootstrap_freq(fn, Ds, Vs, p, B=20, seed=0):
    """Доля бутстрэп-выборок (строки каждого датасета с возвращением), в которых метод fn(Ds, Vs, p) нашёл ребро."""
    rng = np.random.default_rng(seed)
    F = np.zeros((p, p))
    for _ in range(B):
        Db = [D[rng.integers(0, len(D), len(D))] for D in Ds]
        ep = fn(Db, Vs, p)
        F += ((ep != 0) | (ep.T != 0))
    return F / B


def threshold_graph(F, ep_ref, thr=0.5):
    """Скелет — рёбра с частотой ≥ thr; метки — из ep_ref, где ребро там есть, иначе ненаправленно; правила Мика."""
    p = F.shape[0]
    out = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if F[i, j] >= thr:
                if ep_ref[i, j] or ep_ref[j, i]:
                    out[i, j], out[j, i] = ep_ref[i, j], ep_ref[j, i]
                else:
                    out[i, j] = out[j, i] = -1
    return bb.meek(out)
