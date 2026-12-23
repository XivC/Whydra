"""Этап 3 НИР (10.11.2026): гипотеза 1 владельца «ядро → граф ядра → достраивание» и гипотеза 2 — восстановление
ковариаций пар «никогда вместе» через общие переменные (мосты).

Методы получают только данные датасетов и их колонки (Ds, Vs) — истинный граф, полные данные и метки изменений
им не передаются (проверяется в run_h1.py: run_one зовёт методы только с pr.data и pr.views).

Пометки: [ИСТ: …] — элемент из статьи; [НАШЕ] — наше решение; [LITE] — облегчённая реализация.
Соглашение о метках рёбер как в nir_merge: ep[i, j] — метка у j: −1 хвост, 1 стрелка.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats

import baseline_bench as bb
import nir_merge as nm


# ---------------------------------------------------------------------------
#  Шаг 1. Ядро и «кластеры» по числу датасетов
# ---------------------------------------------------------------------------

def kernel(Vs):
    """Ядро — переменные, которые есть во всех датасетах [гипотеза владельца]."""
    return sorted(set.intersection(*[set(V) for V in Vs]))


def coverage(Vs, p):
    """Сколько датасетов видят каждую переменную."""
    c = np.zeros(p, int)
    for V in Vs:
        c[V] += 1
    return c


# ---------------------------------------------------------------------------
#  Шаг 2. Граф ядра — три способа, устойчивых к сдвигам строк
# ---------------------------------------------------------------------------

def kernel_graph(Ds, Vs, p, how="pool", alpha=0.01):
    """Граф только на ядре (p×p, вне ядра нули).
    pool — PC по склейке ядра, каждый датасет стандартизован отдельно: снимает сдвиг средних и масштаба сайта
           [ИСТ: стандартизация по сайту — fedCI-IOD моделирует сайт как переменную; здесь проще — НАШЕ];
    iod  — PC с тестом Фишера по датасетам (IOD-lite на ядре) [ИСТ: Tillman, Spirtes 2011];
    vote — голосование локальных PC на ядре [ИСТ: Learn & Vote, Andrews et al.]."""
    K = kernel(Vs)
    ep = np.zeros((p, p), int)
    if len(K) < 2:
        return ep, K
    sub = [D[:, [V.index(k) for k in K]] for D, V in zip(Ds, Vs)]
    if how == "pool":
        loc = nm.pc(np.vstack([bb.standardize(s) for s in sub]), alpha)
    elif how == "iod":
        loc = bb.iod_lite(sub, [list(range(len(K)))] * len(sub), len(K), alpha)[0]
    elif how == "vote":
        eps = [nm.pc(s, alpha) for s in sub]
        loc = bb.vote_graphs(eps, [list(range(len(K)))] * len(sub), len(K))
    else:
        raise ValueError(how)
    ep[np.ix_(K, K)] = loc
    return ep, K


# ---------------------------------------------------------------------------
#  Шаг 3. Достраивание вокруг ядра
# ---------------------------------------------------------------------------

def extend_vote(Ds, Vs, p, kep, K, eps=None, alpha=0.01):
    """E1 «голосование + ядро»: вне ядра — голосование локальных PC, внутри ядра — граф ядра [НАШЕ]."""
    eps = eps if eps is not None else bb.local_pcs(Ds, Vs, p, alpha)
    ep = bb.vote_graphs(eps, Vs, p)
    if len(K) >= 2:
        ep[np.ix_(K, K)] = kep[np.ix_(K, K)]
    return ep


def extend_tiers(Ds, Vs, p, kep, K, alpha=0.01, max_depth=3):
    """E2 «подключение кластерами» [идея владельца; реализация — НАШЕ]: переменные добавляются ярусами по числу
    датасетов, которые их видят (ядро → видимые в K−1 → … → видимые в одном). Рёбра ядра заморожены; новые
    пары проверяются PC-stable с многодатасетным тестом (как IOD-lite), условия — из уже построенных соседей.
    Затем коллайдеры по разделяющим множествам и правила Мика."""
    ci = bb.MultiCI(Ds, Vs)
    co = bb.co_observed(Vs, p)
    cov = coverage(Vs, p)
    adj = co.copy()
    if len(K) >= 2:
        adj[np.ix_(K, K)] = (kep[np.ix_(K, K)] != 0) | (kep[np.ix_(K, K)].T != 0)
    frozen = np.zeros((p, p), bool)
    if len(K) >= 2:
        frozen[np.ix_(K, K)] = True
    inc = np.zeros(p, bool)
    inc[K] = True
    sep = {}
    for t in sorted(set(cov[cov < len(Vs)]), reverse=True):
        inc |= cov == t
        for d in range(max_depth + 1):
            act = adj & inc[:, None] & inc[None, :]
            nbrs = [set(np.flatnonzero(act[v])) for v in range(p)]
            removed = []
            for x in range(p):
                for y in range(x + 1, p):
                    if not act[x, y] or frozen[x, y]:
                        continue
                    done = False
                    for base in (nbrs[x] - {y}, nbrs[y] - {x}):
                        if len(base) < d:
                            continue
                        for S in itertools.combinations(sorted(base), d):
                            pv = ci.pval(x, y, S)
                            if pv is not None and pv > alpha:
                                removed.append((x, y))
                                sep[(x, y)] = sep[(y, x)] = set(S)
                                done = True
                                break
                        if done:
                            break
            for x, y in removed:
                adj[x, y] = adj[y, x] = False
        frozen |= inc[:, None] & inc[None, :]          # ярус построен — его рёбра больше не трогаем
    return _orient(adj, sep, p)


def _orient(adj, sep, p):
    ep = np.where(adj, -1, 0)
    for (x, y), S in sep.items():
        if x > y:
            continue
        for z in np.flatnonzero(adj[x] & adj[y]):
            if z not in S:
                ep[x, z], ep[y, z] = 1, 1
    for i in range(p):
        for j in range(i + 1, p):
            if ep[i, j] == 1 and ep[j, i] == 1:
                ep[i, j] = ep[j, i] = -1
    return bb.meek(ep)


# ---------------------------------------------------------------------------
#  Гипотеза 2. Пары «никогда вместе»: восстановить ковариацию через общие переменные и разреженность
# ---------------------------------------------------------------------------

def _nearest_pd(S, eps=1e-3):
    w, U = np.linalg.eigh((S + S.T) / 2)
    return (U * np.maximum(w, eps)) @ U.T


def em_complete(Ds, Vs, p, lam=0.05, iters=40, tol=1e-4):
    """EM для гауссовой модели с блоками пропусков + штраф L1 на обратную ковариацию (graphical lasso в M-шаге)
    [ИСТ: Städler, Bühlmann 2012, «Missing values: sparse inverse covariance estimation…» (MissGLasso), Stat.
    Comput. 22:219–235]. Работаем на корреляциях: каждый датасет стандартизован отдельно (сдвиг сайта) — НАШЕ.
    Смысл для пар «никогда вместе» [НАШЕ]: правдоподобие не зависит от Σ_xy напрямую, его выбирает штраф —
    если зависимость Y от нескольких соседей X проще объяснить одним ребром X–Y, чем многими рёбрами к соседям,
    разреженная модель предпочтёт ребро X–Y. При lam = 0 штрафа нет — получаем «максимальную энтропию»
    (условная независимость при общих переменных, как CIA в статистическом сопоставлении)."""
    from sklearn.covariance import graphical_lasso
    Cs = [np.corrcoef(bb.standardize(D), rowvar=False) for D in Ds]
    ns = np.array([len(D) for D in Ds], float)
    S0 = np.zeros((p, p))
    W = np.zeros((p, p))
    for C, n, V in zip(Cs, ns, Vs):
        S0[np.ix_(V, V)] += n * C
        W[np.ix_(V, V)] += n
    Sig = _nearest_pd(np.where(W > 0, S0 / np.maximum(W, 1), 0.0) + np.eye(p) * 0)
    np.fill_diagonal(Sig, 1.0)
    Sig = _nearest_pd(Sig)
    for _ in range(iters):
        T = np.zeros((p, p))
        for C, n, V in zip(Cs, ns, Vs):
            o = list(V)
            m = [v for v in range(p) if v not in set(V)]
            full = np.zeros((p, p))
            full[np.ix_(o, o)] = C
            if m:
                B = Sig[np.ix_(m, o)] @ np.linalg.pinv(Sig[np.ix_(o, o)])
                cond = Sig[np.ix_(m, m)] - B @ Sig[np.ix_(o, m)]
                full[np.ix_(m, o)] = B @ C
                full[np.ix_(o, m)] = (B @ C).T
                full[np.ix_(m, m)] = B @ C @ B.T + cond
            T += n * full
        if not np.isfinite(T).all():
            break
        S = _nearest_pd(T / ns.sum())
        if not np.isfinite(S).all():
            break
        if lam > 0:
            try:
                new, _ = graphical_lasso(S, alpha=lam, max_iter=200, tol=1e-3)
            except Exception:                                  # noqa: BLE001  не сошёлся — без штрафа
                new = S
        else:
            new = S
        if not np.isfinite(new).all():
            new = Sig
        delta = np.abs(new - Sig).max()
        Sig = new
        if delta < tol:
            break
    d = np.sqrt(np.diag(Sig))
    return Sig / np.outer(d, d)


def pc_corr(C, nmat, alpha=0.01, max_depth=3, alpha_never=None, co=None):
    """PC-stable на готовой корреляционной матрице: тест Фишера по частной корреляции, n — своё для пары
    [ИСТ: PC, Spirtes et al. 2000; n по паре — НАШЕ]. alpha_never — отдельный уровень для пар «никогда вместе»."""
    p = C.shape[0]
    adj = ~np.eye(p, dtype=bool)
    sep = {}

    def pval(x, y, S):
        idx = [x, y, *S]
        P = np.linalg.pinv(C[np.ix_(idx, idx)])
        r = np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999)
        z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(nmat[x, y] - len(S) - 3, 1))
        return 2 * stats.norm.sf(abs(z))

    for d in range(max_depth + 1):
        nbrs = [set(np.flatnonzero(adj[v])) for v in range(p)]
        removed = []
        for x in range(p):
            for y in range(x + 1, p):
                if not adj[x, y]:
                    continue
                a = alpha if (alpha_never is None or co is None or co[x, y]) else alpha_never
                done = False
                for base in (nbrs[x] - {y}, nbrs[y] - {x}):
                    if len(base) < d:
                        continue
                    for S in itertools.combinations(sorted(base), d):
                        if pval(x, y, S) > a:
                            removed.append((x, y))
                            sep[(x, y)] = sep[(y, x)] = set(S)
                            done = True
                            break
                    if done:
                        break
        for x, y in removed:
            adj[x, y] = adj[y, x] = False
    return _orient(adj, sep, p)


def bridge_pc(Ds, Vs, p, lam=0.05, alpha=0.01, alpha_never=None, n_never="min"):
    """Гипотеза 2 «мосты» [НАШЕ]: восстановленная EM-glasso корреляция → PC по всем парам, включая «никогда
    вместе». n для пары — сумма n датасетов, где пара видна; для «никогда вместе» — n наименьшего датасета."""
    co = bb.co_observed(Vs, p)
    C = em_complete(Ds, Vs, p, lam)
    nmat = np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        nmat[np.ix_(V, V)] += len(D)
    nn = min(len(D) for D in Ds)
    nmat[~co] = nn
    return pc_corr(C, nmat, alpha, alpha_never=alpha_never, co=co)


def hybrid(ep_co, ep_all, Vs, p):
    """Скелет: на парах «вместе» — из ep_co (IOD-lite), на парах «никогда вместе» — из ep_all (мосты); метки
    рёбер берутся из того же источника, затем правила Мика [НАШЕ]."""
    co = bb.co_observed(Vs, p)
    ep = np.where(co, ep_co, ep_all)
    for i in range(p):                                   # согласовать пару меток, если источники разошлись
        for j in range(i + 1, p):
            if (ep[i, j] != 0) != (ep[j, i] != 0):
                ep[i, j] = ep[j, i] = -1
    return bb.meek(ep)
