"""Оценка на бенчмарке НИР (10.11.2026): истинный граф, метрики, диагностика, статистика.

Пометки как в bench_gen.py: [ИСТ: …] — из статьи, [НАШЕ] — наше решение.
Соглашение о метках рёбер (как в nir_merge): ep[i, j] — метка у j на ребре i–j: −1 хвост, 1 стрелка, 2 кружок.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
#  Истинный граф
# ---------------------------------------------------------------------------

def cpdag_ep(A):
    """CPDAG DAG A в метках (whydra)."""
    from whydra.evaluation import dag_adj_to_cpdag_endpoint_matrix
    return np.asarray(dag_adj_to_cpdag_endpoint_matrix(A), int)


# Оракульный PAG через causal-learn dag2pag не используем: на проверке 10.11 (p = 10, 2 латентных) он выдал рёбра,
# противоречащие DAG (6→4 как 4↔6, лишнее 8→1 при общем латентном), а на 53 узлах не уложился в 8 мин.


def mag_ep(A, latent):
    """MAG над наблюдаемыми переменными. Наблюдаемые i, j смежны ⇔ не d-разделены множеством своих наблюдаемых
    предков (An({i,j}) ∩ O) \\ {i,j} [ИСТ: Richardson & Spirtes 2002, Ancestral Graph Markov Models — m-разделимость
    достаточно проверить на этом множестве]. Метки: стрелка у j, если j не предок i; иначе хвост.
    [НАШЕ: MAG вместо оракульного PAG (Li 2026) — см. комментарий выше про dag2pag;
    PAG = класс MAG, поэтому скелет совпадает, а метки MAG строже меток PAG.]"""
    import networkx as nx
    m = A.shape[0]
    obs = [v for v in range(m) if v not in set(latent)]
    G = nx.DiGraph()
    G.add_nodes_from(range(m))
    G.add_edges_from(zip(*np.nonzero(A)))
    anc = {v: nx.ancestors(G, v) for v in range(m)}
    ep = np.zeros((len(obs), len(obs)), int)
    for a, b in itertools.combinations(range(len(obs)), 2):
        i, j = obs[a], obs[b]
        Z = ((anc[i] | anc[j]) - {i, j}) - set(latent)
        if not nx.is_d_separator(G, {i}, {j}, Z):
            ep[a, b] = -1 if j in anc[i] else 1          # метка у j
            ep[b, a] = -1 if i in anc[j] else 1          # метка у i
    return ep


def truth(prob):
    """Без латентных — CPDAG общего DAG [НАШЕ: все переменные видны хотя бы в одном датасете, поэтому
    истина — класс эквивалентности DAG над объединением; так же у IOD]; с латентными — MAG (см. mag_ep)."""
    if prob.latent:
        return mag_ep(prob.adj, prob.latent), True
    return cpdag_ep(prob.adj[:prob.p, :prob.p]), False


# ---------------------------------------------------------------------------
#  Метрики графа
# ---------------------------------------------------------------------------

def _prf(tp, n_pred, n_true):
    pr = tp / n_pred if n_pred else (1.0 if n_true == 0 else 0.0)
    rc = tp / n_true if n_true else 1.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def graph_metrics(true_ep, est_ep, co=None):
    """Скелет P/R/F1; F1 наконечников и хвостов по меткам на верно найденных рёбрах [ИСТ: LinADMG прил. F —
    F1 скелета, наконечников и хвостов в PAG]; SHD = рёбра лишние + пропущенные + рёбра с неверными метками
    [ИСТ: SHD по PAG — fedCI-IOD табл. III; определение «по меткам» — НАШЕ упрощение].
    co — маска пар, наблюдавшихся вместе: метрики считаются и отдельно по парам «вместе» / «никогда вместе»
    [ИСТ: I-CAM-UV — пары, не наблюдавшиеся совместно, учитываются отдельно (прил. B)]."""
    p = true_ep.shape[0]
    est = np.asarray(est_ep)[:p, :p]
    T = (true_ep != 0) | (true_ep.T != 0)
    E = (est != 0) | (est.T != 0)
    iu = np.triu_indices(p, 1)
    out = {}
    masks = {"": np.ones((p, p), bool)}
    if co is not None:
        masks["_co"] = co
        masks["_never"] = ~co
    for suf, M in masks.items():
        m = M[iu]
        t, e = T[iu][m], E[iu][m]
        pr, rc, f1 = _prf(int((t & e).sum()), int(e.sum()), int(t.sum()))
        out[f"adj_precision{suf}"], out[f"adj_recall{suf}"], out[f"adj_f1{suf}"] = pr, rc, f1
        out[f"true_edges{suf}"] = int(t.sum())
    # метки на концах: по всем упорядоченным парам (i, j) с ребром в истине или оценке
    both = T & E
    for mark, name in ((1, "arrow"), (-1, "tail")):
        tp = int(((true_ep == mark) & (est == mark) & both).sum())
        n_pred = int(((est == mark) & E).sum())
        n_true = int(((true_ep == mark) & T).sum())
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = _prf(tp, n_pred, n_true)
    wrong_marks = int((((true_ep != est) | (true_ep.T != est.T)) & both)[iu].sum())
    out["SHD"] = int((T != E)[iu].sum()) + wrong_marks
    out["est_edges"] = int(E[iu].sum())
    return out


def changed_metrics(true_changed, pred_changed, evaluable=None):
    """P/R/F1 обнаружения изменённых модулей (узел × датасет) [ИСТ: CD-NOD табл. 2]."""
    t = np.asarray(true_changed, bool)
    pr_ = np.asarray(pred_changed, bool)
    if evaluable is not None:
        t, pr_ = t[evaluable], pr_[evaluable]
    pr, rc, f1 = _prf(int((t & pr_).sum()), int(pr_.sum()), int(t.sum()))
    return dict(chg_precision=pr, chg_recall=rc, chg_f1=f1)


# ---------------------------------------------------------------------------
#  Диагностика синтетики [ИСТ: Reisach et al. 2021 — varsortability; Reisach et al. 2023 — R²-sortability]
# ---------------------------------------------------------------------------

def _sortability(A, score):
    """Доля пар (i ⇝ j) с направленным путём, у которых score[i] < score[j] (ничья — 0.5) [ИСТ: Reisach 2021, опр. 3.1
    — по всем путям; здесь — по парам «предок–потомок», что равносильно для этого определения]."""
    m = A.shape[0]
    R = A.astype(bool).copy()
    for k in range(m):                               # транзитивное замыкание
        R |= R[:, [k]] & R[[k], :]
    i, j = np.nonzero(R)
    if len(i) == 0:
        return np.nan
    d = score[j] - score[i]
    return float(np.mean(np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))))


def varsortability(A, X):
    return _sortability(A, X.var(0))


def r2_sortability(A, X):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    C = np.corrcoef(Z, rowvar=False)
    P = np.linalg.pinv(C)
    r2 = 1 - 1 / np.diag(P)                          # R² каждой переменной на все остальные
    return _sortability(A, r2)


# ---------------------------------------------------------------------------
#  Статистика [ИСТ: Li et al. 2026 — парный Wilcoxon по одинаковым seed + поправка Holm]
# ---------------------------------------------------------------------------

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, k in enumerate(order):
        run = max(run, (len(p) - r) * p[k])
        adj[k] = min(1.0, run)
    return adj


def paired_tests(df, pairs, metric, by=("scenario",)):
    """Для каждой группы by и каждой пары (A, B): средняя разница, p Wilcoxon, p после Holm внутри группы."""
    import pandas as pd
    rows = []
    for key, g in df.groupby(list(by)):
        P = g.pivot_table(index="seed", columns="method", values=metric)
        block = []
        for a, b in pairs:
            if a not in P or b not in P:
                continue
            x = P[[a, b]].dropna()
            if len(x) < 6:
                continue
            d = x[a] - x[b]
            pv = stats.wilcoxon(x[a], x[b]).pvalue if (d != 0).any() else 1.0
            block.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), A=a, B=b, metric=metric, n=len(x),
                              diff=float(d.mean()), p=float(pv)))
        if block:
            for r, ph in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(ph)
            rows += block
    return pd.DataFrame(rows)
