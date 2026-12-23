"""Этап 17 НИР (21.11.2026): проверка класса графа, причинные эффекты, блочная и слоистая структура.

Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение. Метки рёбер ep[i, j] — метка у j: −1 хвост, 1 стрелка, 2 кружок.
"""
from __future__ import annotations

import itertools

import numpy as np

import nir_merge as nm


def skel(ep):
    ep = np.asarray(ep)
    return (ep != 0) | (ep.T != 0)


def directed(ep):
    """D[i, j] = 1, если i → j (хвост у i, стрелка у j)."""
    ep = np.asarray(ep)
    return ((ep == 1) & (ep.T == -1)).astype(int)


def has_directed_cycle(D):
    D = np.asarray(D, int)
    indeg = D.sum(0)
    stack = [i for i in range(len(D)) if indeg[i] == 0]
    seen = 0
    while stack:
        u = stack.pop()
        seen += 1
        for v in np.flatnonzero(D[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(int(v))
    return seen < len(D)


def v_structures(ep):
    """Незащищённые коллайдеры a *→ c ←* b, a и b несмежны [ИСТ: Verma, Pearl 1990]."""
    ep = np.asarray(ep)
    S = skel(ep)
    out = set()
    p = len(ep)
    for c in range(p):
        par = [a for a in np.flatnonzero(S[:, c]) if ep[a, c] == 1]
        for a, b in itertools.combinations(par, 2):
            if not S[a, b]:
                out.add((min(a, b), c, max(a, b)))
    return out


def kind_of(ep):
    ep = np.asarray(ep)
    if (ep == 2).any():
        return "PAG"
    sk = skel(ep)
    und = sk & (ep == -1) & (ep.T == -1)
    return "CPDAG" if und.any() else "DAG"


def class_check(ep, A_true):
    """Проверка класса выхода [НАШЕ: набор проверок; критерии — по источникам]:
    - acyclic: нет направленного цикла среди направленных рёбер;
    - valid: DAG — ацикличен; CPDAG/PDAG — имеет согласованное расширение до DAG и совпадает с CPDAG этого
      расширения [ИСТ: Dor, Tarsi 1992; Chickering 2002]; PAG — метки из {хвост, стрелка, кружок}, нет направленного
      и почти направленного цикла (a → … → b и a ↔ b) [ИСТ: Zhang 2008, «ancestral graph» — необходимые условия];
    - same_mec: тот же скелет и те же незащищённые коллайдеры, что у истинного DAG [ИСТ: Verma, Pearl 1990];
    - same_class: same_mec и метки совпадают с истинным CPDAG (для PAG — кружки на месте ненаправленных рёбер CPDAG).
    """
    from whydra.algorithms.score_based.pdag import dag_to_cpdag, pdag_to_dag
    import bench_eval as be
    ep = np.asarray(ep)
    T = be.cpdag_ep(A_true)
    kind = kind_of(ep)
    D = directed(ep)
    acyclic = not has_directed_cycle(D)
    if kind == "DAG":
        valid = acyclic
    elif kind == "CPDAG":
        C = nm.ep_to_pdag(ep)
        ext = pdag_to_dag(C)
        valid = ext is not None and np.array_equal(np.asarray(dag_to_cpdag(np.asarray(ext, np.int8))), C)
    else:
        bidir = (ep == 1) & (ep.T == 1)
        valid = acyclic
        if valid and bidir.any():
            R = D.astype(bool).copy()
            for k in range(len(D)):                     # транзитивное замыкание направленных путей
                R |= R[:, [k]] & R[[k], :]
            valid = not (bidir & (R | R.T)).any()
    same_skel = np.array_equal(skel(ep), skel(T))
    same_mec = same_skel and v_structures(ep) == v_structures(T)
    if kind == "PAG":
        Tp = np.where((T == -1) & (T.T == -1), 2, T)
        same_class = np.array_equal(ep, Tp)
    else:
        same_class = np.array_equal(ep, T)
    return dict(out_kind=kind, acyclic=int(acyclic), valid=int(valid), same_skel=int(same_skel),
                same_mec=int(same_mec), same_class=int(same_class))


def structure_check(ep, meta):
    """Блочная и слоистая структура [НАШЕ]: доля найденных рёбер между блоками (у истины задаётся генератором);
    для слоёв — доля найденных рёбер внутри слоя или через слой (у истины 0) и доля направленных «назад»."""
    out = {}
    S = np.triu(skel(ep), 1)
    i, j = np.nonzero(S)
    if meta.get("blocks") is not None and len(i):
        b = np.asarray(meta["blocks"])
        out["between_blocks_share"] = float(np.mean(b[i] != b[j]))
    if meta.get("layers") is not None and len(i):
        L = np.asarray(meta["layers"])
        gap = np.abs(L[i] - L[j])
        out["layer_violation_share"] = float(np.mean(gap != 1))
        D = directed(ep)
        di, dj = np.nonzero(D)
        out["layer_backward_share"] = float(np.mean(L[di] > L[dj])) if len(di) else np.nan
    return out


def _coef(R, j, X):
    """Коэффициент регрессии j на X (по корреляционной матрице R) — вектор."""
    X = list(X)
    return np.linalg.pinv(R[np.ix_(X, X)]) @ R[X, j]


def effects(ep, R, pairs, max_amb=3):
    """Оценка полного эффекта i на j по найденному графу — поправкой на родителей i [ИСТ: Pearl 2009, теорема 3.2.2
    — родители i удовлетворяют критерию закрытых путей]; если у i есть ненаправленные (или кружковые) рёбра —
    локальный IDA: перебор допустимых наборов родителей среди неориентированных соседей (наборы, не образующие новых
    коллайдеров — соседи из набора попарно смежны) [ИСТ: Maathuis, Kalisch, Bühlmann 2009, IDA].
    Если j — родитель i по графу, эффект оценивается как 0 [ИСТ: там же]. Возвращает (оценки, идентифицируем)."""
    ep = np.asarray(ep)
    S = skel(ep)
    est, ident = [], []
    for i, j in pairs:
        par = [u for u in np.flatnonzero(S[:, i]) if ep[u, i] == 1 and ep[i, u] == -1]
        amb = [u for u in np.flatnonzero(S[:, i]) if u not in par and not (ep[i, u] == 1 and ep[u, i] == -1)]
        sets = []
        if not amb:
            sets = [par]
        else:
            for r in range(0, min(len(amb), max_amb) + 1):
                for sub in itertools.combinations(amb, r):
                    if all(S[a, b] for a, b in itertools.combinations(sub, 2)):
                        sets.append(par + list(sub))
        vals = []
        for P in sets:
            if j in P:
                vals.append(0.0)
                continue
            vals.append(float(_coef(R, j, [i] + [u for u in P if u != j])[0]))
        est.append(vals)
        ident.append(len(set(np.round(vals, 12))) == 1)
    return est, ident


def effect_metrics(ep, R, T_std, rng, n_pairs=40, n_zero=20):
    """[НАШЕ] пары: до n_pairs с ненулевым истинным эффектом и до n_zero с нулевым (i не предок j); стандартизованная
    шкала. ate_mae_ident — MAE на парах, где эффект однозначен по найденному графу; ate_mae_all — MAE среднего IDA
    по всем парам; ate_ident_share — доля однозначных пар; ate_cover — доля пар, где истина в [min, max] IDA."""
    d = len(T_std)
    nz = [(i, j) for i in range(d) for j in range(d) if i != j and abs(T_std[i, j]) > 1e-9]
    z = [(i, j) for i in range(d) for j in range(d) if i != j and abs(T_std[i, j]) <= 1e-9]
    pick = lambda L, k: [L[t] for t in rng.choice(len(L), size=min(k, len(L)), replace=False)] if L else []
    pairs = pick(nz, n_pairs) + pick(z, n_zero)
    if not pairs:
        return {}
    est, ident = effects(ep, R, pairs)
    tru = np.array([T_std[i, j] for i, j in pairs])
    mean = np.array([np.mean(v) for v in est])
    lo = np.array([min(v) for v in est]) - 1e-9
    hi = np.array([max(v) for v in est]) + 1e-9
    idm = np.array(ident)
    nzm = np.abs(tru) > 1e-9
    out = dict(ate_pairs=len(pairs), ate_ident_share=float(idm.mean()),
               ate_mae_all=float(np.mean(np.abs(mean - tru))),
               ate_mae_nonzero=float(np.mean(np.abs(mean - tru)[nzm])) if nzm.any() else np.nan,
               ate_cover=float(np.mean((tru >= lo) & (tru <= hi))))
    if idm.any():
        out["ate_mae_ident"] = float(np.mean(np.abs(mean - tru)[idm]))
    if (nzm & idm).sum() >= 3:
        out["ate_sign_ok"] = float(np.mean(np.sign(mean[nzm & idm]) == np.sign(tru[nzm & idm])))
    return out
