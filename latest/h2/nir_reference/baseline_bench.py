"""Стенд baseline для НИР: слияние причинных графов при гетерогенности по строкам и колонкам, p ≥ 50.

Постановка (одна конфигурация = один истинный граф и K датасетов):
* истинный DAG на p узлах — по правилам генератора Whydra v4 (``nir_merge.make_sem``, density='sparse',
  1–3 родителя) или [ОБВЯЗКА] «средняя плотность» — то же, но 1–5 родителей (в v4 такого режима нет);
* колонки: каждый датасет видит случайные round(f·p) колонок, вместе — все (``random_views``);
* строки: у каждого датасета свой «сайт» (сдвиги средних и масштаба шума, сила s) и свои изменения
  механизмов — доля m рёбер в датасете пропадает / меняет знак / удваивается (``mechanism_envs``);
* истина для метрик — общий DAG (каркас) ``sem.adj``.

Методы помечены: [WHYDRA] — алгоритм whydra; [TETRAD] — Tetrad 7.6.8 через causal-cmd (Java);
[LITE] — наша облегчённая реализация по статье. Все методы получают только данные и списки колонок.
"""
from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import tempfile
import time
import tracemalloc

import numpy as np
import pandas as pd
from scipy import stats

import nir_merge as nm
from whydra.algorithms.score_based.pdag import meek_rules

TOOLS = os.environ.get("NIR_TOOLS", "/tools")            # JRE и causal-cmd.jar (в контейнере)
JAVA = os.path.join(TOOLS, "jdk-21.0.13+9-jre", "bin", "java")
CAUSAL_CMD = os.path.join(TOOLS, "causal-cmd.jar")

DEFAULT = dict(p=60, K=4, f=0.7, n=1000, s=0.5, m=0.1, density="sparse")


# ---------------------------------------------------------------------------
#  Генерация
# ---------------------------------------------------------------------------

def make_sem_density(p, seed, density):
    """sparse — ровно v4 (make_sem); medium — [ОБВЯЗКА] 1–5 родителей, остальное как в v4."""
    if density == "sparse":
        return nm.make_sem(p, seed)
    rng = np.random.RandomState(seed)
    A = np.zeros((p, p), int)
    W = np.zeros((p, p))
    for i in range(1, p):
        k = min(i, rng.randint(1, 6))
        for par in rng.choice(range(i), size=k, replace=False):
            A[par, i] = 1
            W[par, i] = rng.uniform(0.3, 0.9) * rng.choice([-1, 1])
    perm = np.random.RandomState(seed + 10_000).permutation(p)
    inv = np.argsort(perm)
    A2, W2 = A[np.ix_(perm, perm)], W[np.ix_(perm, perm)]
    order = [int(inv[t]) for t in range(p)]
    sem = nm.SEM([f"X{c}" for c in range(p)], A2, W2, {(int(i), int(j)): None for i, j in zip(*np.nonzero(A2))},
                 order, scale=np.ones(p))
    ref = np.zeros((20_000, p))
    r = np.random.default_rng(seed + 20_000)
    for j in order:
        node = r.normal(0, 1, 20_000) + ref @ W2[:, j]
        sem.scale[j] = np.std(node) + 1e-5
        ref[:, j] = node / sem.scale[j]
    return sem


def make_problem(seed, p, K, f, n, s, m, density):
    """Истинный SEM, K датасетов (с колонками Vs) и полные данные (для оракула)."""
    sem = make_sem_density(p, seed, density)
    rng = np.random.default_rng(90_000 + seed)
    Vs = nm.random_views(p, K, f, rng)
    sites = nm.site_envs(sem, K, s, rng)
    mechs = nm.mechanism_envs(sem, K, m, rng)
    envs = []
    for a, b in zip(sites, mechs):
        a.weight_mult = b.weight_mult
        envs.append(a)
    full = [sem.sample(n, rng, e) for e in envs]
    Ds = [F[:, V] for F, V in zip(full, Vs)]
    targets = np.zeros((K, p), bool)                 # узлы, у которых в датасете изменён механизм
    for k, e in enumerate(envs):
        for (_, j) in e.weight_mult:
            targets[k, j] = True
    return sem, Vs, Ds, full, targets


# ---------------------------------------------------------------------------
#  Общие утилиты
# ---------------------------------------------------------------------------

def standardize(D):
    return (D - D.mean(0)) / (D.std(0) + 1e-12)


def embed(ep_loc, V, p):
    ep = np.zeros((p, p), int)
    ep[np.ix_(V, V)] = ep_loc
    return ep


def co_observed(Vs, p):
    co = np.zeros((p, p), bool)
    for V in Vs:
        co[np.ix_(V, V)] = True
    np.fill_diagonal(co, False)
    return co


def meek(ep):
    """Ориентация по правилам Мика R1–R4 (whydra.pdag.meek_rules) поверх скелета с коллайдерами."""
    C = nm.ep_to_pdag(np.where(ep == 2, -1, ep)).astype(np.int8)
    C = meek_rules(C)
    p = C.shape[0]
    out = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if C[i, j] and C[j, i]:
                out[i, j] = out[j, i] = -1
            elif C[i, j]:
                out[i, j], out[j, i] = 1, -1
            elif C[j, i]:
                out[j, i], out[i, j] = 1, -1
    return out


# ---------------------------------------------------------------------------
#  (а) Простые baseline
# ---------------------------------------------------------------------------

def local_pcs(Ds, Vs, p, alpha=0.01):
    """[WHYDRA] PC-stable на каждом датасете, вложенный в p×p."""
    return [embed(nm.pc(D, alpha), V, p) for D, V in zip(Ds, Vs)]


def union_graphs(eps, Vs, p):
    """Объединение рёбер локальных графов; ориентация — большинством среди графов с ребром."""
    adj = np.any([nm.ep_skeleton(e) for e in eps], axis=0)
    D, _ = nm.vote(eps)
    return nm.dir_to_ep(D, 1e-9, adj=adj.astype(float))


def vote_graphs(eps, Vs, p, thr=0.5):
    """Голосование: ребро, если его нашли ≥ thr датасетов среди тех, где пара наблюдалась вместе."""
    cnt = np.zeros((p, p))
    for V in Vs:
        cnt[np.ix_(V, V)] += 1
    np.fill_diagonal(cnt, 0)
    hits = sum(nm.ep_skeleton(e).astype(float) for e in eps)
    adj = (cnt > 0) & (hits / np.maximum(cnt, 1) >= thr)
    D = sum(nm.ep_to_dir(e) for e in eps) / np.maximum(cnt, 1)
    return nm.dir_to_ep(D, 1e-9, adj=adj.astype(float))


def consensus_lang(eps, Vs, p, thr=0.5):
    """[LITE] Consensus (Lang, …, Calissano, Balelli): гомогенизация типов рёбер, среднее по графам,
    где пара наблюдалась; ребро при весе ≥ thr, ориентация по большинству; затем ремонт циклов."""
    cnt = np.zeros((p, p))
    for V in Vs:
        cnt[np.ix_(V, V)] += 1
    H = np.zeros((p, p))
    for e in eps:
        for i, j in zip(*np.nonzero(np.triu(nm.ep_skeleton(e)))):
            a, b = e[i, j], e[j, i]
            if a == 1 and b in (-1, 2):
                H[i, j] += 1
            elif b == 1 and a in (-1, 2):
                H[j, i] += 1
            else:
                H[i, j] += 1
                H[j, i] += 1
    M = H / np.maximum(cnt, 1)
    ep = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if max(M[i, j], M[j, i]) < thr:
                continue
            if M[i, j] > M[j, i]:
                ep[i, j], ep[j, i] = 1, -1
            elif M[j, i] > M[i, j]:
                ep[j, i], ep[i, j] = 1, -1
            else:
                ep[i, j] = ep[j, i] = -1
    return nm.repair_cycles(ep, M)


def pool_pairwise(Ds, Vs, p, seed=0, standardize_each=True):
    """Склейка с пропусками: корреляции по парам, где обе колонки есть (после стандартизации
    каждого датасета), пары без совместных наблюдений — 0; дальше [WHYDRA] PC."""
    n_tot = sum(len(D) for D in Ds)
    S = np.zeros((p, p))
    N = np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        Z = standardize(D) if standardize_each else D - D.mean(0)
        C = Z.T @ Z
        S[np.ix_(V, V)] += C
        N[np.ix_(V, V)] += len(D)
    d = np.sqrt(np.diag(S) / np.maximum(np.diag(N), 1))
    C = np.where(N > 0, S / np.maximum(N, 1), 0) / np.outer(d, d)
    np.fill_diagonal(C, 1)
    n_eff = int(np.median([len(D) for D in Ds]))
    return nm.pc(nm.data_with_corr(C, n_eff, seed))


# ---------------------------------------------------------------------------
#  (б) Перекрывающиеся переменные: IOD-lite (два способа объединить тесты)
# ---------------------------------------------------------------------------

class MultiCI:
    """Тест X ⊥ Y | S по всем датасетам, где наблюдаются {X, Y} ∪ S (как IndTestIod в Tetrad).

    combine='fisher' — метод Фишера по p-значениям (Tillman, Spirtes 2011);
    combine='stouffer' — [LITE] сумма z-статистик Фишера с весом √(n−|S|−3) (объединяем статистики,
    а не p-значения — идея, близкая к fedCI-IOD, но не их тест отношения правдоподобия).
    """

    def __init__(self, Ds, Vs, combine="fisher"):
        self.C = [np.corrcoef(standardize(D), rowvar=False) for D in Ds]
        self.n = [len(D) for D in Ds]
        self.loc = [{v: i for i, v in enumerate(V)} for V in Vs]
        self.combine = combine
        self.calls = 0

    def pval(self, x, y, S):
        zs, ws, ps = [], [], []
        for C, n, l in zip(self.C, self.n, self.loc):
            if x not in l or y not in l or any(s not in l for s in S):
                continue
            idx = [l[x], l[y]] + [l[s] for s in S]
            P = np.linalg.pinv(C[np.ix_(idx, idx)])
            r = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
            r = np.clip(r, -0.999999, 0.999999)
            z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(n - len(S) - 3, 1))   # ~ N(0, 1) при H0
            zs.append(z)
            ws.append(np.sqrt(n))
            ps.append(2 * stats.norm.sf(abs(z)))
        if not zs:
            return None
        self.calls += 1
        if self.combine == "fisher":
            return float(stats.chi2.sf(-2 * np.sum(np.log(np.clip(ps, 1e-300, 1))), 2 * len(ps)))
        zbar = np.dot(ws, zs) / np.sqrt(np.dot(ws, ws))      # взвешенный Стауффер, веса √n
        return float(2 * stats.norm.sf(abs(zbar)))


def iod_lite(Ds, Vs, p, alpha=0.01, max_depth=3, combine="fisher"):
    """[LITE] Первая стадия IOD (Tillman, Spirtes 2011): PC-stable по объединению переменных с
    многодатасетным тестом; пары, не наблюдавшиеся вместе, начинаются как несмежные (данных о них нет);
    коллайдеры по разделяющим множествам, затем правила Мика. Вторая стадия IOD (перебор удалений
    рёбер и проверка маргиналов) не делается. Это же — поведение FCI-IOD без PAG-ориентации."""
    ci = MultiCI(Ds, Vs, combine)
    adj = co_observed(Vs, p)
    sep = {}
    for d in range(max_depth + 1):
        nbrs = [set(np.flatnonzero(adj[v])) for v in range(p)]       # stable: соседи на начало уровня
        removed = []
        for x in range(p):
            for y in range(x + 1, p):
                if not adj[x, y]:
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
    ep = np.where(adj, -1, 0)
    for (x, y), S in sep.items():
        if x > y:
            continue
        for z in np.flatnonzero(adj[x] & adj[y]):
            if z not in S:                               # коллайдер x → z ← y (метка у z — стрелка)
                ep[x, z], ep[y, z] = 1, 1
    for i in range(p):                                   # двойные стрелки от конфликтов → ненаправленно
        for j in range(i + 1, p):
            if ep[i, j] == 1 and ep[j, i] == 1:
                ep[i, j] = ep[j, i] = -1
    return meek(ep), ci.calls


# ---------------------------------------------------------------------------
#  (а) IMaGES: суммарный BIC — своя версия для разных колонок и Tetrad на общих колонках
# ---------------------------------------------------------------------------

class _OverlapBIC(nm._MultiDatasetCache):
    """[LITE] Локальный score семьи (child, parents) = среднее BIC по датасетам, где наблюдается вся
    семья; семья, которой нет ни в одном датасете, запрещена (−∞). Для одинаковых колонок совпадает с
    IMaGES (Ramsey et al. 2010)."""
    views = None

    def score(self, child, parents):
        key = (int(child), frozenset(int(q) for q in parents))
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        fam = {key[0], *key[1]}
        vals = []
        for D, l in zip(self.datasets, self.views):
            if not fam <= l.keys():
                continue
            n = D.shape[0]
            pa = [l[q] for q in sorted(key[1])]
            raw = nm.local_parent_score(D, l[key[0]], pa, "local_score_BIC")
            vals.append(raw / n)                         # на одно наблюдение: датасеты разного состава сравнимы
        v = float(np.mean(vals)) * 1000 if vals else -1e12
        self._cache[key] = v
        return v


def images_overlap(Ds, Vs, p, max_parents=None):
    Ds = [standardize(D) for D in Ds]
    _OverlapBIC.datasets = Ds
    _OverlapBIC.views = [{v: i for i, v in enumerate(V)} for V in Vs]
    orig = nm._ges_mod.LocalScoreCache
    nm._ges_mod.LocalScoreCache = _OverlapBIC
    try:
        with nm.quiet():
            g, _ = nm.ges_search(np.zeros((5, p)), "local_score_BIC", [f"X{i}" for i in range(p)],
                                 max_parents=max_parents)
    finally:
        nm._ges_mod.LocalScoreCache = orig
    return nm.result_to_endpoint_matrix(g, [f"X{i}" for i in range(p)])


def tetrad_available():
    return os.path.exists(JAVA) and os.path.exists(CAUSAL_CMD)


def tetrad_run(Ds, Vs, p, algorithm, extra, timeout=600):
    """[TETRAD] causal-cmd 7.6.8: датасеты во временные файлы, граф из текстового вывода."""
    tmp = tempfile.mkdtemp(prefix="tetrad_")
    try:
        files = []
        for k, (D, V) in enumerate(zip(Ds, Vs)):
            fn = os.path.join(tmp, f"d{k}.txt")
            np.savetxt(fn, D, delimiter="\t", header="\t".join(f"X{v}" for v in V), comments="", fmt="%.6f")
            files.append(fn)
        cmd = [JAVA, "-Xmx700m", "-jar", CAUSAL_CMD, "--algorithm", algorithm, *extra,
               "--data-type", "continuous", "--delimiter", "tab", "--dataset", ",".join(files),
               "--out", tmp, "--prefix", "g", "--skip-validation"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = os.path.join(tmp, "g_out.txt")
        txt = open(out).read() if os.path.exists(out) else ""
        if "Graph Edges:" not in txt:
            err = (r.stdout + r.stderr).strip().splitlines()
            raise RuntimeError(next((s for s in err if "Exception" in s), err[-1] if err else "нет вывода"))
        ep = np.zeros((p, p), int)
        block = txt.split("Graph Edges:")[1].split("\n\n")[0]
        for line in block.strip().splitlines():
            parts = line.split(". ", 1)[-1].split()
            if len(parts) < 3:
                continue
            a, e, b = int(parts[0][1:]), parts[1], int(parts[2][1:])
            left, right = e[0], e[-1]
            mark = {"-": -1, ">": 1, "<": 1, "o": 2}
            ep[a, b] = mark[right]
            ep[b, a] = mark[left]
        return ep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def tetrad_images_common(Ds, Vs, p):
    """[TETRAD] IMaGES (sem-bic) на колонках, общих для всех датасетов: Tetrad требует одинаковых
    переменных (на разных колонках берёт переменные первого датасета — проверено 09.11)."""
    common = sorted(set.intersection(*[set(V) for V in Vs]))
    if len(common) < 2:
        return np.zeros((p, p), int), common
    sub = [D[:, [V.index(c) for c in common]] for D, V in zip(Ds, Vs)]
    ep = tetrad_run([standardize(s) for s in sub], [common] * len(Ds), p, "images", ["--score", "sem-bic-score"])
    return ep, common


# ---------------------------------------------------------------------------
#  (в) Среды: ICP для целевых узлов и ORION-lite для поиска изменённых механизмов
# ---------------------------------------------------------------------------

def icp_targets(Ds, Vs, p, targets, alpha=0.05, max_cand=8):
    """[LITE] ICP (Peters et al. 2016, метод II) для заданных узлов на колонках, общих для всех датасетов;
    кандидаты — max_cand переменных с наибольшей |корреляцией| (предотбор, как в статье для больших p).
    Возвращает {узел: множество предсказанных родителей}."""
    common = sorted(set.intersection(*[set(V) for V in Vs]))
    out = {}
    if len(common) < 2:                      # общих колонок нет или одна — ICP неприменим
        return out
    for y in targets:
        if y not in common:
            continue
        Xs = [D[:, [V.index(c) for c in common]] for D, V in zip(Ds, Vs)]
        yi = common.index(y)
        pool = np.vstack(Xs)
        cor = np.abs(np.corrcoef(pool, rowvar=False)[yi])
        cor[yi] = -1
        cand = list(np.argsort(-cor)[:max_cand])
        accepted = []
        for r in range(len(cand) + 1):
            for S in itertools.combinations(cand, r):
                Z = np.c_[np.ones(len(pool)), pool[:, list(S)]]
                b = np.linalg.lstsq(Z, pool[:, yi], rcond=None)[0]
                res = [X[:, yi] - np.c_[np.ones(len(X)), X[:, list(S)]] @ b for X in Xs]
                pm = min(1.0, len(res) * min(stats.ttest_ind(rk, np.concatenate([q for j, q in enumerate(res) if j != k]),
                                                             equal_var=False).pvalue for k, rk in enumerate(res)))
                pv = min(1.0, len(res) * min(_ftest(rk, np.concatenate([q for j, q in enumerate(res) if j != k]))
                                              for k, rk in enumerate(res)))
                if min(pm, pv) * 2 > alpha:
                    accepted.append({common[c] for c in S})
        out[y] = set.intersection(*accepted) if accepted else set()
    return out


def _ftest(a, b):
    f = np.var(a, ddof=1) / np.var(b, ddof=1)
    return 2 * min(stats.f.cdf(f, len(a) - 1, len(b) - 1), stats.f.sf(f, len(a) - 1, len(b) - 1))


def orion_lite(Ds, Vs, p, dag):
    """[LITE] ORION (Mian, Kamp, Vreeken 2023), только шаг «где изменился механизм»: для узла j в датасете k
    (если наблюдаются j и все его родители по общему графу) — MDL-сравнение общего (по всем датасетам,
    где семья наблюдается) и локального линейного механизма. Возвращает флаги (K × p) и маску оценённых."""
    K = len(Ds)
    flags = np.zeros((K, p), bool)
    evaluable = np.zeros((K, p), bool)
    Zs = [standardize(D) for D in Ds]
    loc = [{v: i for i, v in enumerate(V)} for V in Vs]
    for j in range(p):
        pa = list(np.flatnonzero(dag[:, j]))
        ks = [k for k in range(K) if j in loc[k] and all(q in loc[k] for q in pa)]
        if len(ks) < 2:
            continue
        rows_X = [np.c_[np.ones(len(Zs[k])), Zs[k][:, [loc[k][q] for q in pa]]] for k in ks]
        rows_y = [Zs[k][:, loc[k][j]] for k in ks]
        beta = np.linalg.lstsq(np.vstack(rows_X), np.concatenate(rows_y), rcond=None)[0]
        for k, Zk, yk in zip(ks, rows_X, rows_y):
            nk = len(yk)
            rs = yk - Zk @ beta
            rl = yk - Zk @ np.linalg.lstsq(Zk, yk, rcond=None)[0]
            L_sh = nk / 2 * np.log2(rs @ rs / nk)
            L_lo = nk / 2 * np.log2(rl @ rl / nk) + (len(pa) + 2) / 2 * np.log2(nk) + np.log2(p)
            flags[k, j] = L_lo < L_sh
            evaluable[k, j] = True
    return flags, evaluable


def diff_local(eps, merged):
    """Антипаттерн-baseline «разница локальных графов»: узел изменён в датасете, если его локальная
    окрестность отличается от окрестности в общем графе (на наблюдаемых в датасете переменных)."""
    S = nm.ep_skeleton(merged)
    out = []
    for e in eps:
        Se = nm.ep_skeleton(e)
        obs = np.any(e != 0, axis=0) | np.any(e != 0, axis=1)
        out.append(np.array([obs[j] and set(np.flatnonzero(Se[j])) != set(np.flatnonzero(S[j] & obs))
                             for j in range(e.shape[0])]))
    return np.array(out)


# ---------------------------------------------------------------------------
#  Метрики и прогон
# ---------------------------------------------------------------------------

def evaluate(sem, ep, co):
    r = nm.metrics(sem.adj, ep)
    rc = nm.metrics(sem.adj, ep, mask=co)
    r["adj_f1_co"] = rc["adj_f1"]
    r["SHD_co"] = rc["SHD"]
    r["arrow_f1_co"] = rc["arrow_f1"]
    return r


def timed(fn, *a, **kw):
    """Время метода; пиковая память (tracemalloc) — только при NIR_TRACEMEM=1: трассировка замедляет
    чистый Python в разы, поэтому в основном прогоне память меряется отдельно (run_baseline.py scale)."""
    trace = os.environ.get("NIR_TRACEMEM") == "1"
    if trace:
        tracemalloc.start()
    t0 = time.time()
    try:
        out = fn(*a, **kw)
        err = None
    except Exception as e:                       # noqa: BLE001 — сбой метода фиксируем, не роняем прогон
        out, err = None, f"{type(e).__name__}: {e}"[:300]
    dt = time.time() - t0
    peak = None
    if trace:
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return out, dt, peak, err


def run_one(seed, cfg, methods=None, with_tetrad=True, with_envs=True, skip=()):
    """Один повтор: все методы на одной задаче. Возвращает (строки метрик, строки задачи мишеней)."""
    p, K = cfg["p"], cfg["K"]
    sem, Vs, Ds, full, targets = make_problem(seed, **cfg)
    co = co_observed(Vs, p)
    T = (sem.adj + sem.adj.T) > 0
    never = ~co & ~np.eye(p, dtype=bool)
    base = dict(seed=seed, **cfg, true_edges=int(sem.adj.sum()),
                share_true_never=float((T & never).sum() / max(T.sum(), 1)),
                pairs_never=int(never.sum() // 2),
                common_cols=len(set.intersection(*[set(V) for V in Vs])))
    rows = []

    def add(name, level, impl, fn, *a, **kw):
        if (methods and name not in methods) or name in skip:
            return None
        out, dt, mem, err = timed(fn, *a, **kw)
        ep = out[0] if isinstance(out, tuple) else out
        rec = dict(base, method=name, level=level, impl=impl, time_s=round(dt, 2), mem_mb=None if mem is None else round(mem, 1), error=err)
        if ep is not None:
            rec.update(evaluate(sem, ep, co))
        rows.append(rec)
        return out

    t0 = time.time()
    eps = local_pcs(Ds, Vs, p)                   # общие для (а): PC на каждом датасете
    base["time_local_pc_s"] = round(time.time() - t0, 2)
    add("✘ объединение графов", "а", "LITE", union_graphs, eps, Vs, p)
    add("голосование", "а", "LITE", vote_graphs, eps, Vs, p)
    add("consensus (Lang)", "а", "LITE", consensus_lang, eps, Vs, p)
    add("✘ склейка с пропусками", "а", "LITE+WHYDRA PC", pool_pairwise, Ds, Vs, p, seed)
    img = add("IMaGES-ov (суммарный BIC)", "а", "LITE+WHYDRA GES", images_overlap, Ds, Vs, p, 4)
    if with_tetrad and tetrad_available():
        add("IMaGES Tetrad (общие колонки)", "а", "TETRAD", lambda: tetrad_images_common(Ds, Vs, p)[0])
    iod = add("IOD-lite (Фишер)", "б", "LITE", iod_lite, Ds, Vs, p, combine="fisher")
    add("IOD-lite (Стауффер)", "б", "LITE", iod_lite, Ds, Vs, p, combine="stouffer")
    # границы
    singles = [nm.metrics(sem.adj, e) for e in eps]
    best = int(np.argmax([s["adj_f1"] for s in singles]))
    rows.append(dict(base, method="нижняя: лучший одиночный датасет", level="г", impl="WHYDRA PC",
                     time_s=None, mem_mb=None, error=None, **evaluate(sem, eps[best], co)))
    add("oracle: PC на полных данных", "г", "WHYDRA PC", lambda: nm.pc(np.vstack([standardize(F) for F in full])))

    trows = []
    if with_envs and iod is not None:
        dag = nm.extend_to_dag(iod[0])
        fl, ev = orion_lite(Ds, Vs, p, dag)
        fl_true, ev_true = orion_lite(Ds, Vs, p, sem.adj)
        dl = diff_local(eps, iod[0])
        for name, f, e in [("ORION-lite (граф IOD-lite)", fl, ev), ("ORION-lite (истинный граф)", fl_true, ev_true),
                           ("✘ разница локальных графов", dl, np.ones_like(dl))]:
            obs = np.zeros_like(targets)
            for k, V in enumerate(Vs):
                obs[k, V] = True
            tt, pp = targets & obs, f & obs
            tp = int((tt & pp).sum())
            prec = tp / pp.sum() if pp.sum() else 0.0
            rec = tp / tt.sum() if tt.sum() else 1.0
            trows.append(dict(base, method=name, level="в", F1_targets=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                              precision=prec, recall=rec, evaluable_share=float((e & obs).sum() / obs.sum())))
        rng = np.random.default_rng(seed + 77)
        common = sorted(set.intersection(*[set(V) for V in Vs]))
        tg = list(rng.choice(common, size=min(5, len(common)), replace=False)) if common else []
        t0 = time.time()
        icp = icp_targets(Ds, Vs, p, tg)
        dt = time.time() - t0
        for y, S in icp.items():
            par = set(np.flatnonzero(sem.adj[:, y]))
            trows.append(dict(base, method="ICP (общие колонки)", level="в", target=int(y), n_pred=len(S),
                              false_parent=bool(S - par), recall=len(S & par) / max(len(par), 1),
                              parents_observed=len(par & set(common)) / max(len(par), 1), time_s=dt / max(len(icp), 1)))
    return rows, trows


# ---------------------------------------------------------------------------
#  (а) Склейка с индексом датасета: CD-NOD (causal-learn, MIT) с тестом mv_fisherz
# ---------------------------------------------------------------------------

def cdnod_pool(Ds, Vs, p, alpha=0.01):
    """[CAUSAL-LEARN] CD-NOD (Huang et al., JMLR 2020) на склейке: каждый датасет стандартизован, чужие
    колонки — NaN, индекс датасета — отдельная переменная C; тест mv_fisherz (попарное удаление строк,
    MVPC-поправки выключены). Пары, ни разу не наблюдавшиеся вместе, запрещены фоновым знанием
    (данных о них нет); тест для тройки, которую не видел вместе ни один датасет, считается «зависимы»."""
    from causallearn.search.ConstraintBased.CDNOD import cdnod
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    from causallearn.graph.GraphNode import GraphNode
    X = np.full((sum(len(D) for D in Ds), p), np.nan)
    c = np.zeros((X.shape[0], 1))
    r0 = 0
    for k, (D, V) in enumerate(zip(Ds, Vs)):
        X[r0:r0 + len(D), V] = standardize(D)
        c[r0:r0 + len(D), 0] = k
        r0 += len(D)
    co = co_observed(Vs, p)
    nodes = [GraphNode(f"X{i + 1}") for i in range(p + 1)]
    bk = BackgroundKnowledge()
    for i in range(p):
        for j in range(p):
            if i != j and not co[i, j]:
                bk.add_forbidden_by_node(nodes[i], nodes[j])
    from causallearn.utils import cit as _cit
    orig_call = _cit.MV_FisherZ.__call__

    def safe_call(self, X_, Y_, condition_set=None):
        # тройку (X, Y, S) не видел вместе ни один датасет — тест не определён; «зависимы» (p = 0),
        # чтобы такое S не удаляло ребро (как пропуск теста в IOD-lite)
        try:
            return orig_call(self, X_, Y_, condition_set)
        except AssertionError:
            return 0.0
    _cit.MV_FisherZ.__call__ = safe_call
    try:
        with nm.quiet():
            cg = cdnod(X, c, alpha, indep_test="mv_fisherz", mvcdnod=False, background_knowledge=bk,
                       show_progress=False)
    finally:
        _cit.MV_FisherZ.__call__ = orig_call
    G = np.asarray(cg.G.graph)[:p, :p]
    return G.T.astype(int)                    # causal-learn: G[i, j] — метка у i; у нас ep[i, j] — метка у j
