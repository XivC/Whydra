"""Этап 5 НИР (11.11.2026): признаки неоднородности общих переменных, «расщепление» с ними, joint glasso, ориентации.

Признаки (оценка «механизм общей переменной v различается между датасетами k и l»):
  corr  — max |r_k(v,u) − r_l(v,u)| по общим u (этап 4; чувствителен к масштабу шума);
  reg   — регрессия v на общие переменные в исходных единицах (центрирование без нормировки): max разница
          коэффициентов, делённая на её стандартную ошибку (Вальд), с порогом по величине. Коэффициенты на родителях
          не зависят от масштаба шума самой v [ИСТ: инвариантность механизма — ICP, Peters et al. 2016; сравнение
          регрессий по средам — CD-NOD, Huang et al. 2020]; на детях и «супругах» зависят — это ограничение [НАШЕ];
  jgl   — частные корреляции из group graphical lasso с разными наборами колонок (GGLasso 0.3.1, MIT; Schaipp,
          Vlasovets, Müller 2021, JOSS; метод — Danaher, Wang, Witten 2014, JRSS-B): max |pcor_k − pcor_l|.
Методам передаются только Ds, Vs.
"""
from __future__ import annotations

import numpy as np

import baseline_bench as bb
import bridges2 as b2
import kernel_merge as km


def _pairs_of_datasets(Vs, v):
    ks = [k for k, V in enumerate(Vs) if v in V]
    return [(ks[a], ks[b]) for a in range(len(ks)) for b in range(a + 1, len(ks))]


def score_corr(Ds, Vs, p):
    Cs = [np.corrcoef(bb.standardize(D), rowvar=False) for D in Ds]
    loc = [{v: i for i, v in enumerate(V)} for V in Vs]
    out = {}
    for v in range(p):
        for k, l in _pairs_of_datasets(Vs, v):
            common = [u for u in Vs[k] if u != v and u in loc[l]]
            if len(common) < 2:
                continue
            rk = np.array([Cs[k][loc[k][v], loc[k][u]] for u in common])
            rl = np.array([Cs[l][loc[l][v], loc[l][u]] for u in common])
            out[(v, k, l)] = float(np.max(np.abs(rk - rl)))
    return out


def score_reg(Ds, Vs, p, ridge=1e-3):
    """Для пары датасетов: OLS v ~ общие u (центрированные исходные единицы); статистика — max_u |Δβ_u| / se(Δβ_u)
    и сама величина max |Δβ|. Возвращает {(v,k,l): (z, delta)}."""
    loc = [{v: i for i, v in enumerate(V)} for V in Vs]
    Xc = [D - D.mean(0) for D in Ds]
    out = {}
    for v in range(p):
        for k, l in _pairs_of_datasets(Vs, v):
            common = [u for u in Vs[k] if u != v and u in loc[l]]
            if len(common) < 1:
                continue
            res = []
            for kk in (k, l):
                X = Xc[kk][:, [loc[kk][u] for u in common]]
                y = Xc[kk][:, loc[kk][v]]
                XtX = X.T @ X + ridge * np.eye(len(common))
                beta = np.linalg.solve(XtX, X.T @ y)
                s2 = float(((y - X @ beta) ** 2).sum() / max(len(y) - len(common), 1))
                res.append((beta, s2 * np.diag(np.linalg.inv(XtX))))
            d = res[0][0] - res[1][0]
            se = np.sqrt(res[0][1] + res[1][1]) + 1e-12
            z = np.abs(d) / se
            j = int(np.argmax(z))
            out[(v, k, l)] = (float(z[j]), float(np.max(np.abs(d))))
    return out


def jgl_precisions(Ds, Vs, lam1=0.05, lam2=0.05):
    """Group GL с разными наборами колонок (GGLasso). Возвращает список Θ_k на корреляциях каждого датасета."""
    import contextlib, io
    import pandas as pd
    from gglasso.helper.ext_admm_helper import construct_indexer, create_group_array
    from gglasso.problem import glasso_problem
    samples = [pd.DataFrame(bb.standardize(D).T, index=V) for D, V in zip(Ds, Vs)]
    with contextlib.redirect_stdout(io.StringIO()):
        ix_exist, ix_location = construct_indexer(samples)
        G = create_group_array(ix_exist, ix_location, min_inst=2)
        S = [np.corrcoef(s.values) for s in samples]
        P = glasso_problem(S, np.array([len(D) for D in Ds]), reg="GGL", reg_params={"lambda1": lam1, "lambda2": lam2},
                           G=G, do_scaling=False)
        P.solve(verbose=False)
    Th = P.solution.precision_
    return [Th[k] for k in sorted(Th)] if isinstance(Th, dict) else list(Th)


def score_jgl(Ds, Vs, p, Thetas=None):
    Th = Thetas if Thetas is not None else jgl_precisions(Ds, Vs)
    loc = [{v: i for i, v in enumerate(V)} for V in Vs]
    pc = []
    for T in Th:
        d = np.sqrt(np.diag(T))
        pc.append(-T / np.outer(d, d))
    out = {}
    for v in range(p):
        for k, l in _pairs_of_datasets(Vs, v):
            common = [u for u in Vs[k] if u != v and u in loc[l]]
            if not common:
                continue
            a = np.array([pc[k][loc[k][v], loc[k][u]] for u in common])
            b = np.array([pc[l][loc[l][v], loc[l][u]] for u in common])
            out[(v, k, l)] = float(np.max(np.abs(a - b)))
    return out


def flagged(scores, thr, kind):
    """Множество переменных, у которых хоть одна пара датасетов превысила порог."""
    if kind == "reg":
        zt, dt = thr
        return {v for (v, k, l), (z, d) in scores.items() if z > zt and d > dt}
    return {v for (v, k, l), s in scores.items() if s > thr}


def split_with(Ds, Vs, p, het, lam=0.01, alpha=0.01):
    """«Мосты»-расщепление с заданным множеством неоднородных переменных (логика — bridges2.split_bridge_pc)."""
    orig = list(range(p))
    Vs2 = [list(V) for V in Vs]
    for v in sorted(het):
        ks = [k for k, V in enumerate(Vs) if v in V]
        for k in ks[1:]:
            idx = len(orig)
            orig.append(v)
            Vs2[k] = [idx if u == v else u for u in Vs2[k]]
    p2 = len(orig)
    ep2 = km.bridge_pc(Ds, Vs2, p2, lam=lam, alpha=alpha)
    E2 = (ep2 != 0) | (ep2.T != 0)
    ep = np.zeros((p, p), int)
    conflict = np.zeros((p, p), bool)
    for i in range(p2):
        for j in range(p2):
            if i == j or not E2[i, j]:
                continue
            a, b = orig[i], orig[j]
            if a == b:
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
    return bb.meek(ep)


def never_orient(T_ep, ep, co):
    """Ориентации на найденных истинных рёбрах «никогда вместе»: сколько ориентировано в истине (направленных
    рёбер), из них — сколько ориентировано методом и сколько верно."""
    p = T_ep.shape[0]
    n_dir = n_or = n_ok = 0
    for i in range(p):
        for j in range(i + 1, p):
            if co[i, j]:
                continue
            t = (T_ep[i, j], T_ep[j, i])
            e = (ep[i, j], ep[j, i])
            if t == (0, 0) or e == (0, 0):
                continue
            if t in ((1, -1), (-1, 1)):
                n_dir += 1
                if e in ((1, -1), (-1, 1)):
                    n_or += 1
                    n_ok += int(e == t)
    return dict(never_tp_directed=n_dir, never_oriented=n_or, never_orient_ok=n_ok)


def jgl_graph(Ds, Vs, p, lam1=0.05, lam2=0.05, ep_marks=None):
    """[LITE] Граф из joint glasso (GGLasso, разные наборы колонок): ребро u–v, если |pcor| > 1e-4 хотя бы в одном
    датасете, где пара видна; рёбер «никогда вместе» нет по построению. Метки — из ep_marks (голосование), иначе
    ненаправленно; затем правила Мика. Это граф условных независимостей (моральный граф), а не CPDAG [НАШЕ]."""
    Th = jgl_precisions(Ds, Vs, lam1, lam2)
    A = np.zeros((p, p), bool)
    for T, V in zip(Th, Vs):
        d = np.sqrt(np.diag(T))
        pc = np.abs(T / np.outer(d, d))
        np.fill_diagonal(pc, 0)
        A[np.ix_(V, V)] |= pc > 1e-4
    ep = np.where(A | A.T, -1, 0)
    if ep_marks is not None:
        return b2.reorient(ep, ep_marks, keep_own=False)
    return ep
