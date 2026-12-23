"""Обвязка экспериментов НИР «Объединение причинно-следственных графов».

Что здесь своё, а что из Whydra — помечено в каждой функции:

* [WHYDRA]   — вызов кода пакета whydra (PyPI) или генератора из репозитория
               sb-ai-lab/Whydra (playground/sber_synth_data/data_generator_v4.py).
* [ОБВЯЗКА]  — наш код поверх Whydra: разделение «граф/выборка», среды, перекрытие
               колонок, метрики поверх метрик whydra, графики.

Почему обвязка нужна. В пакете whydra 0.1.1 генератора синтетики нет (есть алгоритмы,
метрики и загрузчики бенчмарков). Генератор есть только в репозитории как скрипт
``generate_v4_data(...)``: он сразу пишет parquet на диск и не умеет среды/вмешательства.
Поэтому структурные правила v4 (случайный DAG «sparse»: 1–3 родителя, веса
U(0.3, 0.9)·(±1), шум N(0, 1), нормировка узла, зоопарк нелинейностей) берём из него,
а «одна структура — много выборок/сред/подмножеств колонок» добавляем здесь.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import os
import urllib.request
import warnings
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

import whydra
from whydra.algorithms.graph_core.independence_tests import CIT
from whydra.algorithms.score_based import ges as _ges_mod
from whydra.algorithms.score_based import ges_search, local_parent_score
from whydra.algorithms.score_based.scores import LocalScoreCache
from whydra.evaluation import (compute_metrics_from_dag_and_result,
                               dag_adj_to_cpdag_endpoint_matrix,
                               result_to_endpoint_matrix)

WHYDRA_REPO = "https://github.com/sb-ai-lab/Whydra"
WHYDRA_COMMIT = "a17fef4"          # main на 25.10.2026, последний коммит на момент сборки
V4_PATH = "playground/sber_synth_data/data_generator_v4.py"
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
#  [WHYDRA] генератор v4 из репозитория, закреплённый на коммите
# ---------------------------------------------------------------------------

def load_v4():
    """[WHYDRA] Скачать (один раз) и импортировать data_generator_v4.py на коммите WHYDRA_COMMIT."""
    local = os.path.join(HERE, "whydra_playground", f"data_generator_v4_{WHYDRA_COMMIT}.py")
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        url = f"https://raw.githubusercontent.com/sb-ai-lab/Whydra/{WHYDRA_COMMIT}/{V4_PATH}"
        with urllib.request.urlopen(url, timeout=30) as r, open(local, "wb") as f:
            f.write(r.read())
    spec = importlib.util.spec_from_file_location("whydra_v4", local)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V4 = load_v4()

# ---------------------------------------------------------------------------
#  [ОБВЯЗКА] SEM по правилам v4: структура отдельно от выборки
# ---------------------------------------------------------------------------

@dataclass
class SEM:
    """Линейная/квази-линейная SEM с DAG по правилам ``generate_v4_data`` (density='sparse').

    adj[i, j] = 1  ⇔  i → j. Колонки перемешаны, чтобы порядок колонок не выдавал
    топологический порядок (в v4 он совпадает с порядком колонок).
    """
    names: list
    adj: np.ndarray
    weight: np.ndarray            # weight[i, j] — вес ребра i → j
    nl: dict                      # (i, j) -> имя нелинейности v4 или None (линейно)
    order: list                   # топологический порядок (индексы колонок)
    scale: np.ndarray = None      # нормировка узла (как деление на std в v4), по эталонной среде

    @property
    def p(self):
        return len(self.names)

    def parents(self, j):
        return list(np.flatnonzero(self.adj[:, j]))

    def sample(self, n, rng, env=None):
        """Выборка из среды ``env`` (см. :class:`Env`). Без env — эталонная среда."""
        env = env or Env()
        X = np.zeros((n, self.p))
        for j in self.order:
            if j in env.hard:
                mu, sd = env.hard[j]
                X[:, j] = rng.normal(mu, sd, n)
                continue
            node = rng.normal(0, 1, n) * env.noise_scale.get(j, 1.0)
            for i in self.parents(j):
                w = self.weight[i, j] * env.weight_mult.get((i, j), 1.0)
                if w == 0:
                    continue
                kind = self.nl.get((i, j))
                node += w * X[:, i] if kind is None else V4.NONLINEAR_FUNCTIONS[kind](X[:, i], w)
            for (i, jj), w in env.new_edges.items():
                if jj == j:
                    node += w * X[:, i]
            X[:, j] = node / self.scale[j] + env.mean_shift.get(j, 0.0)
        return X

    def frame(self, X):
        return pd.DataFrame(X, columns=self.names)

    def true_adj(self, env=None):
        """Истинный DAG в среде env (с учётом удалённых/добавленных рёбер и hard-вмешательств)."""
        env = env or Env()
        A = self.adj.copy()
        for (i, j), m in env.weight_mult.items():
            if m == 0:
                A[i, j] = 0
        for (i, j) in env.new_edges:
            A[i, j] = 1
        for j in env.hard:
            A[:, j] = 0
        return A


@dataclass
class Env:
    """[ОБВЯЗКА] Среда (сегмент/период/сайт): сдвиги относительно эталона."""
    mean_shift: dict = field(default_factory=dict)    # j -> сдвиг среднего (после нормировки)
    noise_scale: dict = field(default_factory=dict)   # j -> множитель шума (soft-вмешательство)
    weight_mult: dict = field(default_factory=dict)   # (i, j) -> множитель веса (0 = ребро пропало)
    new_edges: dict = field(default_factory=dict)     # (i, j) -> вес ребра, которого нет в эталоне
    hard: dict = field(default_factory=dict)          # j -> (mu, sd): do(X_j ~ N(mu, sd))
    name: str = ""

    @property
    def targets(self):
        t = set(self.noise_scale) | set(self.hard) | {j for (_, j) in self.weight_mult} \
            | {j for (_, j) in self.new_edges}
        return t


def make_sem(p, seed, nonlinearity="linear", nl_types=("mixed",), density="sparse", v4_rows=20_000):
    """[ОБВЯЗКА поверх WHYDRA v4] Случайный DAG и веса ровно по правилам generate_v4_data.

    Правила v4: узел i (в топологическом порядке) берёт n_parents = min(i, randint(1, 4))
    родителей из предыдущих (sparse) или randint(5, 16) (dense); вес U(0.3, 0.9)·(±1);
    нелинейность ребра — с вероятностью 0.15 (quasi) / 0.70 (nonlinear) из NONLINEAR_FUNCTIONS.
    Имена — первые p из key_cols + REAL_FEATURE_NAMES генератора v4.

    Последовательность случайных чисел повторяет v4 (включая шум узла длины v4_rows), поэтому
    при тех же (n_features, seed, n_rows) граф и веса совпадают с generate_v4_data один в один.
    """
    rng = np.random.RandomState(seed)          # как в v4
    if "mixed" in nl_types or "all" in nl_types:
        nl_pool = list(V4.NONLINEAR_FUNCTIONS)
    else:
        nl_pool = [t for t in nl_types if t in V4.NONLINEAR_FUNCTIONS]
    key_cols = ["comm_fl", "sale_fl", "sdo_pass_5m"]
    bg = list(V4.REAL_FEATURE_NAMES)
    while len(bg) + len(key_cols) < p:
        bg.append(f"extra_feature_{len(bg)}")
    names_topo = key_cols + bg[:p - len(key_cols)]
    names_topo = names_topo[:p]
    A = np.zeros((p, p), int)
    W = np.zeros((p, p))
    NL = {}
    for i in range(p):
        rng.normal(0, 1, v4_rows)              # v4: node_data = rng.normal(0, 1, n_rows)
        if i == 0:
            continue
        k = min(i, rng.randint(1, 4)) if density == "sparse" else min(i, rng.randint(5, 16))
        for par in rng.choice(range(i), size=k, replace=False):
            A[par, i] = 1
            W[par, i] = rng.uniform(0.3, 0.9) * rng.choice([-1, 1])
            NL[(par, i)] = None
            if nonlinearity != "linear":       # v4.apply_structural_equation: choice, затем rand
                kind = rng.choice(nl_pool)
                prob = {"quasi": 0.15, "nonlinear": 0.70}[nonlinearity]
                NL[(par, i)] = str(kind) if rng.rand() < prob else None
    perm = np.random.RandomState(seed + 10_000).permutation(p)   # колонка c ← топо-узел perm[c]
    inv = np.argsort(perm)
    A2 = A[np.ix_(perm, perm)]
    W2 = W[np.ix_(perm, perm)]
    NL2 = {(int(inv[i]), int(inv[j])): v for (i, j), v in NL.items()}
    names = [names_topo[t] for t in perm]
    order = [int(inv[t]) for t in range(p)]
    sem = SEM(names, A2, W2, NL2, order, scale=np.ones(p))
    # нормировка как в v4 (деление на std узла), но один раз — по эталонной среде
    ref = np.zeros((20_000, p))
    r = np.random.default_rng(seed + 20_000)
    for j in order:
        node = r.normal(0, 1, 20_000)
        for i in sem.parents(j):
            kind = NL2.get((i, j))
            node += W2[i, j] * ref[:, i] if kind is None else V4.NONLINEAR_FUNCTIONS[kind](ref[:, i], W2[i, j])
        sem.scale[j] = np.std(node) + 1e-5
        ref[:, j] = node / sem.scale[j]
    return sem


# --- генераторы сред -------------------------------------------------------

def site_envs(sem, K, strength, rng):
    """[ОБВЯЗКА] «Сайты»: у каждой выборки свои средние и масштаб шума у всех переменных
    (как разные субъекты/сканеры в fMRI у Ramsey et al.). Структура общая."""
    envs = []
    for k in range(K):
        envs.append(Env(mean_shift={j: rng.normal(0, strength) for j in range(sem.p)},
                        noise_scale={j: float(np.exp(rng.normal(0, strength / 3))) for j in range(sem.p)}
                        if strength > 0 else {},
                        name=f"site{k}"))
    return envs


def intervention_envs(sem, K, n_targets, rng, kind="hard", strength=2.0, observational_first=True):
    """[ОБВЯЗКА] Среды с вмешательствами в случайные узлы (цели неизвестны алгоритму)."""
    envs = [Env(name="obs")] if observational_first else []
    while len(envs) < K:
        t = rng.choice(sem.p, size=n_targets, replace=False)
        if kind == "hard":
            e = Env(hard={int(j): (rng.choice([-1, 1]) * strength, 1.0) for j in t})
        elif kind == "shift":
            e = Env(mean_shift={int(j): rng.choice([-1, 1]) * strength for j in t},
                    noise_scale={int(j): 1.0 + strength / 2 for j in t})
        else:
            raise ValueError(kind)
        e.name = f"do{sorted(int(x) for x in t)}"
        envs.append(e)
    return envs


def mechanism_envs(sem, K, frac_edges, rng):
    """[ОБВЯЗКА] «Общий каркас + локальные дельты»: в каждой среде доля рёбер пропадает
    или меняет знак/силу, иногда появляется локальное ребро — мягкие противоречия."""
    edges = list(zip(*np.nonzero(sem.adj)))
    envs = []
    for k in range(K):
        e = Env(name=f"seg{k}")
        m = int(round(frac_edges * len(edges)))
        for idx in rng.choice(len(edges), size=m, replace=False):
            i, j = edges[idx]
            e.weight_mult[(int(i), int(j))] = float(rng.choice([0.0, -1.0, 2.0]))
        envs.append(e)
    return envs


def random_views(p, k, frac, rng, max_tries=1000):
    """[ОБВЯЗКА] k источников, каждый видит случайные round(frac·p) колонок; вместе — все колонки.
    В отличие от overlap_split («ядро + свои хвосты»), пары колонок здесь наблюдаются вместе
    в разном числе источников и в разном окружении — как при постепенном расширении метрик."""
    m = max(3, int(round(frac * p)))
    for _ in range(max_tries):
        views = [sorted(int(v) for v in rng.choice(p, m, replace=False)) for _ in range(k)]
        if len(set().union(*views)) == p:
            return views
    raise RuntimeError("не удалось покрыть все колонки")


def sample_envs(sem, envs, n, rng):
    if np.isscalar(n):
        n = [n] * len(envs)
    return [sem.sample(int(nk), rng, e) for nk, e in zip(n, envs)]


def overlap_split(p, k, overlap, rng):
    """[ОБВЯЗКА] k наборов колонок: общее ядро ≈ overlap·p, остальное делится между наборами."""
    perm = rng.permutation(p)
    n_core = max(2, int(round(overlap * p)))
    core, rest = list(perm[:n_core]), list(perm[n_core:])
    parts = [list(x) for x in np.array_split(rest, k)]
    return [sorted(int(v) for v in core + part) for part in parts]


# ---------------------------------------------------------------------------
#  [WHYDRA] алгоритмы — тихие обёртки
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stderr(io.StringIO()):
            yield


def pc(X, alpha=0.01, bk=None):
    """[WHYDRA] PC-stable (Fisher-Z) → endpoint-матрица (TAIL=-1, ARROW=1)."""
    with quiet():
        g = whydra.StandalonePCStable(alpha=alpha, n_jobs=1).run(
            np.asarray(X, float), show_progress=False, background_knowledge=bk)
    return result_to_endpoint_matrix(g, [f"X{i}" for i in range(X.shape[1])])


def fci(X, alpha=0.01):
    """[WHYDRA] FCI-stable → PAG endpoint-матрица (CIRCLE=2)."""
    with quiet():
        g = whydra.StandaloneFCIStable(alpha=alpha, n_jobs=1).run(np.asarray(X, float))
    return result_to_endpoint_matrix(g, [f"X{i}" for i in range(X.shape[1])])


def ges(X, max_parents=None):
    """[WHYDRA] GES (Chickering 2002) с BIC → CPDAG endpoint-матрица."""
    X = np.asarray(X, float)
    with quiet():
        g, _ = ges_search(X, "local_score_BIC", [f"X{i}" for i in range(X.shape[1])],
                          max_parents=max_parents)
    return result_to_endpoint_matrix(g, [f"X{i}" for i in range(X.shape[1])])


class _MultiDatasetCache(LocalScoreCache):
    """[ОБВЯЗКА] Локальный score = среднее BIC по датасетам (IMaGES, Ramsey et al. 2010)."""
    datasets = None
    penalty = 1.0

    def score(self, child, parents):
        key = (int(child), frozenset(int(q) for q in parents))
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        vals = []
        for D in self.datasets:
            n = D.shape[0]
            pa = sorted(key[1])
            raw = local_parent_score(D, key[0], pa, "local_score_BIC")
            # local_parent_score = -n·log(rss/n) − k·log n; штраф масштабируем отдельно
            k = len(pa) + 1
            vals.append(raw + k * np.log(n) - self.penalty * k * np.log(n))
        v = float(np.mean(vals))
        self._cache[key] = v
        return v


def images(datasets, penalty=1.0, max_parents=None):
    """[ОБВЯЗКА поверх WHYDRA GES] IMaGES: GES whydra, где score графа — среднее BIC по датасетам.

    Подмена кэша локальных score внутри модуля whydra.algorithms.score_based.ges на время вызова.
    """
    datasets = [np.asarray(D, float) for D in datasets]
    p = datasets[0].shape[1]
    _MultiDatasetCache.datasets = datasets
    _MultiDatasetCache.penalty = penalty
    orig = _ges_mod.LocalScoreCache
    _ges_mod.LocalScoreCache = _MultiDatasetCache
    try:
        with quiet():
            g, _ = ges_search(datasets[0], "local_score_BIC", [f"X{i}" for i in range(p)],
                              max_parents=max_parents)
    finally:
        _ges_mod.LocalScoreCache = orig
    return result_to_endpoint_matrix(g, [f"X{i}" for i in range(p)])


# ---------------------------------------------------------------------------
#  [ОБВЯЗКА] представления графа: endpoint ↔ матрица вероятностей ребра
# ---------------------------------------------------------------------------

def ep_to_dir(ep):
    """Endpoint-матрица → D[i, j] ∈ {0, .5, 1}: «вес» направления i → j.

    i → j  → D[i,j]=1;  i — j (CPDAG) → по 0.5 в обе стороны;
    PAG: i o→ j → D[i,j]=1 (стрелка у j есть, хвост не известен) — консервативно 0.5..1 не делим;
    i o-o j → 0.5/0.5;  i ↔ j → 0/0 (смежность, но не причинность; учитываем в skeleton).
    Это гомогенизация разных типов рёбер в общую матрицу (идея Calissano et al.).
    """
    p = ep.shape[0]
    D = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            a, b = ep[i, j], ep[j, i]          # a — знак у j, b — знак у i
            if a == 0 and b == 0:
                continue
            if a == 1 and b == -1:
                D[i, j] = 1
            elif a == -1 and b == 1:
                D[j, i] = 1
            elif a == 1 and b == 2:            # i o→ j
                D[i, j] = 1
            elif a == 2 and b == 1:
                D[j, i] = 1
            elif a == 1 and b == 1:            # i ↔ j
                pass
            else:                              # — , o-o, o—
                D[i, j] = D[j, i] = 0.5
    return D


def ep_skeleton(ep):
    S = (ep != 0) | (ep != 0).T
    np.fill_diagonal(S, False)
    return S


def dir_to_ep(D, thr=0.5, margin=0.2, adj=None):
    """Матрица голосов D (среднее ep_to_dir по графам) → endpoint-матрица.

    Смежность: adj[i,j] (доля графов, где пара смежна; по умолчанию D[i,j]+D[j,i]) ≥ thr.
    Ориентация i → j, если D[i,j] − D[j,i] ≥ margin·(D[i,j]+D[j,i]); иначе ненаправленное.
    """
    p = D.shape[0]
    A = D + D.T if adj is None else adj
    ep = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if A[i, j] < thr or A[i, j] == 0:
                continue
            s, d = D[i, j] + D[j, i], D[i, j] - D[j, i]
            if s > 0 and d >= margin * s:
                ep[i, j], ep[j, i] = 1, -1
            elif s > 0 and -d >= margin * s:
                ep[j, i], ep[i, j] = 1, -1
            else:
                ep[i, j] = ep[j, i] = -1
    return ep


def vote(eps, weights=None):
    """Голосование: D — взвешенное среднее ep_to_dir, A — взвешенная доля смежности."""
    w = np.ones(len(eps)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    D = sum(wk * ep_to_dir(e) for wk, e in zip(w, eps))
    A = sum(wk * ep_skeleton(e) for wk, e in zip(w, eps))
    return D, A


def directed_edges(ep):
    return [(i, j) for i, j in zip(*np.nonzero(ep == 1)) if ep[j, i] == -1]


def count_cycles(ep, limit=1000):
    G = nx.DiGraph(directed_edges(ep))
    return sum(1 for _ in itertools.islice(nx.simple_cycles(G), limit))


def repair_cycles(ep, strength):
    """Разрыв циклов: пока есть направленный цикл, у самого слабого ребра цикла
    (по strength[i, j]) снимается ориентация — ребро становится ненаправленным.
    Так делает CauTion (удаление/переориентация слабейшего ребра цикла); мы — мягче."""
    ep = ep.copy()
    while True:
        G = nx.DiGraph(directed_edges(ep))
        try:
            cyc = nx.find_cycle(G)
        except nx.NetworkXNoCycle:
            return ep
        i, j = min(((u, v) for u, v in cyc), key=lambda e: strength[e[0], e[1]])
        ep[i, j] = ep[j, i] = -1


# ---------------------------------------------------------------------------
#  [ОБВЯЗКА поверх WHYDRA] метрики
# ---------------------------------------------------------------------------

def metrics(true_adj, ep, is_pag=None, mask=None):
    """Метрики whydra (SHD, adj_f1, arrow_f1) против CPDAG истинного DAG.

    mask — булева матрица пар, по которым считаем (например, только пары, наблюдавшиеся
    вместе). Вне маски обе матрицы обнуляются.
    """
    if is_pag is None:
        is_pag = bool(np.any(ep == 2))
    ep = np.asarray(ep).copy()
    if mask is not None:
        true_ep = dag_adj_to_cpdag_endpoint_matrix(true_adj)
        m = mask | mask.T
        ep[~m] = 0
        true_ep[~m] = 0
        from whydra.evaluation import (compute_metrics_from_endpoint_matrices,
                                       convert_pag_to_cpdag_proxy)
        est = convert_pag_to_cpdag_proxy(ep) if is_pag else ep
        r = compute_metrics_from_endpoint_matrices(true_ep, est)
    else:
        r = compute_metrics_from_dag_and_result(true_adj, ep, is_pag=is_pag)
    r["cycles"] = count_cycles(ep)
    r["n_true"] = int(true_adj.sum())
    # доля верно ориентированных среди ориентированных рёбер, которые есть в истинном DAG
    # (не зависит от того, CPDAG или DAG на выходе)
    de = [(i, j) for (i, j) in directed_edges(ep) if true_adj[i, j] or true_adj[j, i]]
    if mask is not None:
        m = mask | mask.T
        de = [(i, j) for (i, j) in de if m[i, j]]
    r["orient_acc"] = float(np.mean([true_adj[i, j] == 1 for i, j in de])) if de else np.nan
    return {k: r[k] for k in ("SHD", "adj_f1", "arrow_f1", "orient_acc", "adj_precision",
                              "adj_recall", "false_edges_share", "n_edges", "cycles", "n_true")}


def ep_to_pdag(ep):
    """endpoint → матрица смежности PDAG whydra (C[i,j]=1,C[j,i]=0 — i→j; обе 1 — i—j)."""
    C = (ep != 0).astype(np.int8)
    for i, j in directed_edges(ep):
        C[i, j], C[j, i] = 1, 0
    return C


def dag_to_ep(A):
    ep = np.zeros(A.shape, int)
    for i, j in zip(*np.nonzero(A)):
        ep[i, j], ep[j, i] = 1, -1
    return ep


def extend_to_dag(ep, rng=None):
    """[WHYDRA pdag_to_dag] CPDAG/PAG → один DAG его класса (Dor & Tarsi). Если расширения нет
    (CPDAG из PC бывает несогласованным), ненаправленные рёбра ориентируются по случайному
    порядку без создания циклов — помечено в выводе как fallback."""
    from whydra.algorithms.score_based.pdag import pdag_to_dag
    C = ep_to_pdag(np.where(ep == 2, -1, ep))
    dag = pdag_to_dag(C)
    if dag is not None:
        return np.asarray(dag, int)
    rng = rng or np.random.default_rng(0)
    order = {v: k for k, v in enumerate(rng.permutation(ep.shape[0]))}
    A = np.zeros(ep.shape, int)
    G = nx.DiGraph()
    G.add_nodes_from(range(ep.shape[0]))
    for i, j in directed_edges(ep):
        G.add_edge(i, j)
        if not nx.is_directed_acyclic_graph(G):
            G.remove_edge(i, j)
    S = ep_skeleton(ep)
    for i in range(ep.shape[0]):
        for j in range(i + 1, ep.shape[0]):
            if S[i, j] and not G.has_edge(i, j) and not G.has_edge(j, i):
                a, b = (i, j) if order[i] < order[j] else (j, i)
                G.add_edge(a, b)
                if not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(a, b)
                    G.add_edge(b, a)
                    if not nx.is_directed_acyclic_graph(G):
                        G.remove_edge(b, a)
    for i, j in G.edges:
        A[i, j] = 1
    return A


def summarize(df, by, cols=("SHD", "adj_f1", "arrow_f1")):
    """Среднее ± стандартное отклонение по повторам (seed)."""
    g = df.groupby(by)[list(cols)]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    out["повторов"] = df.groupby(by).size()
    return out


# ---------------------------------------------------------------------------
#  [ОБВЯЗКА] графики — matplotlib, палитра скилла dataviz (категориальная, фикс. порядок)
# ---------------------------------------------------------------------------

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
        "font.family": "DejaVu Sans",
    })


def line_plot(ax, df, x, y, hue, order=None, title="", xlabel="", ylabel="", ylim=None, logx=False, band=True):
    """Средняя по seed линия ± 1 sd (полоса) для каждого метода; цвета — фиксированный порядок.
    band=False — без полосы (для долей прогонов, где sd бинарной величины ничего не говорит)."""
    order = order or list(dict.fromkeys(df[hue]))
    for k, h in enumerate(order):
        d = df[df[hue] == h].groupby(x)[y].agg(["mean", "std"]).reset_index()
        c = PALETTE[k % len(PALETTE)]
        ax.plot(d[x], d["mean"], marker="o", color=c, label=h)
        if band:
            ax.fill_between(d[x], d["mean"] - d["std"].fillna(0), d["mean"] + d["std"].fillna(0),
                            color=c, alpha=0.12, linewidth=0)
    if logx:
        ax.set_xscale("log")
        xs = sorted(df[x].dropna().unique())
        ax.set_xticks(xs, [f"{v:g}" for v in xs])
        ax.minorticks_off()
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="best")


def bar_plot(ax, df, cat, y, title="", ylabel="", order=None, highlight=None):
    """Горизонтальные столбцы среднее ± sd, подпись значения справа. Один цвет; highlight —
    методы-антипаттерны подсвечиваются вторым цветом (с подписью в легенде)."""
    order = order or list(dict.fromkeys(df[cat]))
    agg = df.groupby(cat)[y].agg(["mean", "std"]).reindex(order)
    cols = [PALETTE[1] if highlight and c in highlight else PALETTE[0] for c in order]
    ax.barh(range(len(order)), agg["mean"], xerr=agg["std"].fillna(0), color=cols, height=0.6,
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    for k, v in enumerate(agg["mean"]):
        ax.text(v, k, f"  {v:.2f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_title(title, loc="left")
    ax.set_xlabel(ylabel or y)
    ax.grid(axis="y", visible=False)
    if highlight:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=PALETTE[0], label="паттерн / базовая линия"),
                           Patch(color=PALETTE[1], label="антипаттерн")], loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=2)


# ---------------------------------------------------------------------------
#  [ОБВЯЗКА] ION-C-lite: полный перебор DAG на 5 узлах и таблица d-разделений
# ---------------------------------------------------------------------------

def _all_dags(p):
    """Все DAG на p узлах (p ≤ 5): список масок родителей par[v] (bitmask)."""
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    out = []
    for code in itertools.product((0, 1, 2), repeat=len(pairs)):
        par = [0] * p
        for (i, j), c in zip(pairs, code):
            if c == 1:
                par[j] |= 1 << i
            elif c == 2:
                par[i] |= 1 << j
        # ацикличность: снимаем истоки
        left, ok = (1 << p) - 1, True
        while left:
            src = [v for v in range(p) if left >> v & 1 and not (par[v] & left)]
            if not src:
                ok = False
                break
            for v in src:
                left &= ~(1 << v)
        if ok:
            out.append(tuple(par))
    return out


def dsep_statements(p):
    """Список утверждений (x, y, S) — все пары и все S из остальных узлов."""
    st = []
    for x in range(p):
        for y in range(x + 1, p):
            others = [v for v in range(p) if v not in (x, y)]
            for r in range(len(others) + 1):
                for S in itertools.combinations(others, r):
                    st.append((x, y, S))
    return st


def _dsep_row(par, p, statements):
    row = np.zeros(len(statements), bool)
    for k, (x, y, S) in enumerate(statements):
        W = (1 << x) | (1 << y)
        for s in S:
            W |= 1 << s
        an = W                                   # предки W
        frontier = W
        while frontier:
            new = 0
            for v in range(p):
                if frontier >> v & 1:
                    new |= par[v]
            new &= ~an
            an |= new
            frontier = new
        nb = [0] * p                             # моральный граф на An(W)
        for v in range(p):
            if an >> v & 1:
                pv = par[v] & an
                for u in range(p):
                    if pv >> u & 1:
                        nb[u] |= 1 << v
                        nb[v] |= 1 << u
                        nb[u] |= pv & ~(1 << u)  # «женим» родителей
        Smask = W & ~((1 << x) | (1 << y))
        seen, frontier = 1 << x, 1 << x
        while frontier:
            new = 0
            for v in range(p):
                if frontier >> v & 1:
                    new |= nb[v]
            new &= an & ~Smask & ~seen
            seen |= new
            frontier = new
        row[k] = not (seen >> y & 1)             # True — d-разделены
    return row


def dsep_table(p=5, cache_dir=None):
    """[ОБВЯЗКА] Для всех DAG на p узлах — таблица d-разделений (DAG × утверждения). Кэш в npz."""
    cache_dir = cache_dir or os.path.join(HERE, "кэш")
    path = os.path.join(cache_dir, f"dsep_table_p{p}.npz")
    st = dsep_statements(p)
    if os.path.exists(path):
        z = np.load(path)
        return [tuple(r) for r in z["dags"]], st, z["table"]
    dags = _all_dags(p)
    table = np.array([_dsep_row(par, p, st) for par in dags])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path, dags=np.array(dags), table=table)
    return dags, st, table


def par_to_adj(par, p):
    A = np.zeros((p, p), int)
    for v in range(p):
        for u in range(p):
            if par[v] >> u & 1:
                A[u, v] = 1
    return A


def data_with_corr(C, n, seed=0):
    """[ОБВЯЗКА] Таблица n×p, у которой выборочная корреляция ровно C (C приводится к PSD).
    Нужна, чтобы прогнать PC whydra по корреляциям «pairwise-complete» без своей реализации PC."""
    C = (C + C.T) / 2
    w, V = np.linalg.eigh(C)
    C = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    Z = np.random.default_rng(seed).normal(size=(n, C.shape[0]))
    Z -= Z.mean(0)
    Q, _ = np.linalg.qr(Z)
    return Q @ np.linalg.cholesky(C).T * np.sqrt(n)
