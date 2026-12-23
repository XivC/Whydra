"""Генератор бенчмарка НИР (10.11.2026): несколько датасетов с разными колонками и разными распределениями.

Каждый параметр помечен источником: [ИСТ: статья, раздел] — взято из статьи; [НАШЕ] — наше решение без прямой
опоры на статью (с причиной). Сводка источников — «учёба/нир/2026-11-10 бенчмарк для НИР.md».

Воспроизводимость: всё случайное идёт от np.random.default_rng(seed) задачи; один seed → одинаковые граф, колонки,
среды и данные на любой машине (numpy >= 1.17).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
#  Конфигурация сценария
# ---------------------------------------------------------------------------

BASE = dict(
    p=50,                 # [ИСТ: JCI §5.6 — 100 узлов; наша нижняя планка 50 — требование владельца]
    graph="er",           # [ИСТ: ICP §7.1, ION-C §4 — ER через ожидаемую степень]
    degree=2.0,           # [ИСТ: ICP §7.1, k ∈ {1,2,3,4}; JCI §5.6: p=100, ε=0.02 → степень ≈ 2]
    func="linear",        # linear | nonlinear   [ИСТ: JCI §5.2 / CD-NOD §8.1.1]
    noise="gauss",        # gauss | nongauss     [ИСТ: JCI §5.2 / LinADMG §7]
    K=3,                  # число датасетов = частей S [ИСТ: ION-C §4, S ∈ {2,3,4}]
    split="ionc",         # ionc | core           [ИСТ: ION-C §4 / fedCI-IOD §IV-A, Li 2026]
    overlap=0.5,          # p_overlap [ИСТ: ION-C §4, {0.25, 0.5, 0.75}]
    core=0.5,             # доля общих переменных для split=core [ИСТ: Li 2026 — общая половина]
    latent=0,             # число глобальных скрытых конфаундеров [ИСТ: fedCI-IOD §IV-A — есть латентные]
    n=1000,               # строк на датасет [ИСТ: I-CAM-UV прил. B — 1000; JCI 500; LinADMG 5000]
    site_shift=0.5,       # сдвиг средних по сайту [ИСТ: fedCI-IOD §IV-A — «сайт» родитель всех]
    noise_scale=True,     # масштаб шума по датасету [ИСТ: LinADMG §7, Montagna §3–5]
    mech_frac=0.1,        # доля узлов с изменённым механизмом в датасете [ИСТ: CD-NOD §8.1.1 (меняются модули);
                          #   доля 0.1 — НАШЕ: CD-NOD меняет 4–6 из 6, для 50 узлов это было бы почти все]
    mech_prob=1 / 3,      # у изменённого узла каждый входящий коэффициент меняется с вер. 1/3 [ИСТ: ICP §7.1]
    perfect=0,            # число идеальных интервенций на датасет (кроме первого) [ИСТ: JCI §5.2 — 1 мишень]
    cohort_edges=0,       # рёбер, свойственных одному датасету [ИСТ: Li 2026 — k когортных рёбер]
)


@dataclass
class Problem:
    p: int                         # число наблюдаемых переменных (латентные не входят)
    adj: np.ndarray                # истинный общий DAG над наблюдаемыми + латентными (p+L)×(p+L), adj[i,j]=1: i→j
    latent: list                   # индексы латентных узлов в adj (последние L)
    views: list                    # для каждого датасета — индексы наблюдаемых колонок (0..p-1)
    data: list                     # для каждого датасета — массив n×|view|
    full: list                     # те же строки со всеми p наблюдаемыми колонками (для оракула)
    changed: np.ndarray            # K×p: узел с изменённым механизмом / интервенцией в датасете
    cohort_adj: list = field(default_factory=list)  # для каждого датасета — его DAG (с когортными рёбрами)
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
#  Граф
# ---------------------------------------------------------------------------

def random_dag(m, kind, degree, rng):
    """ER: ребро между узлами в случайном порядке с вероятностью degree/(m−1) [ИСТ: ICP §7.1].
    SF: предпочтительное присоединение, новый узел — родитель degree/2 прежних (рёбра «новый → старый», хабы
    собирают много родителей, как Barabási directed в simulate_dag NOTEARS) [ИСТ: Reisach 2021 — SF-графы;
    параметризация через степень — НАШЕ, чтобы средняя степень совпадала с ER].
    Исправлено 10.11: было «старый → новый» — при degree = 2 у каждого узла ровно один родитель, граф-дерево
    без v-структур, CPDAG без стрелок (arrow F1 у всех методов 0)."""
    order = rng.permutation(m)
    A = np.zeros((m, m), int)
    if kind == "er":
        pr = degree / (m - 1)
        for a in range(m):
            for b in range(a + 1, m):
                if rng.random() < pr:
                    A[order[a], order[b]] = 1
    elif kind == "sf":
        k = max(1, int(round(degree / 2)))
        deg = np.ones(m)
        for a in range(1, m):
            prev = order[:a]
            w = deg[prev] / deg[prev].sum()
            par = rng.choice(prev, size=min(k, a), replace=False, p=w)
            for q in par:
                A[order[a], q] = 1
                deg[q] += 1
            deg[order[a]] += len(par)
        order = order[::-1].copy()             # топологический порядок: позже добавленные — раньше
    else:
        raise ValueError(kind)
    return A, order


def draw_weights(A, rng):
    """Веса U(±[0.5, 1.5]) [ИСТ: JCI §5.2]."""
    W = rng.uniform(0.5, 1.5, A.shape) * rng.choice([-1, 1], A.shape)
    return W * A


NONLIN = {  # [ИСТ: CD-NOD §8.1.1 — линейная, кубическая, tanh, sinc]
    "lin": lambda x: x,
    "cube": lambda x: x ** 3 / 3,      # деление на 3 — НАШЕ: чтобы куб не уводил масштаб на порядки
    "tanh": np.tanh,
    "sinc": lambda x: np.sinc(x / np.pi),
}


# ---------------------------------------------------------------------------
#  Модель и выборка
# ---------------------------------------------------------------------------

class SCM:
    def __init__(self, A, order, W, funcs, noise, rng):
        self.A, self.order, self.W, self.funcs, self.noise = A, order, W, funcs, noise
        self.m = A.shape[0]
        self.scale = np.ones(self.m)
        # нормировка к единичной дисперсии в эталонной (наблюдательной) среде [ИСТ: JCI §5.2; так же Whydra v4]:
        # масштаб узла считается по уже нормированным родителям, в топологическом порядке (fit_scale=True)
        self.sample(20_000, np.random.default_rng(int(rng.integers(2**31))), Env(), fit_scale=True)

    def _noise(self, n, j, rng, scale):
        if self.noise == "gauss":                                     # [ИСТ: JCI §5.2]
            e = rng.normal(0, 1, n)
        else:                                                         # [ИСТ: LinADMG §7 — эксп. и Гумбель]
            e = (rng.exponential(1, n) - 1) if j % 2 == 0 else (rng.gumbel(0, 1, n) - 0.5772) / 1.2825
        return e * scale

    def sample(self, n, rng, env, fit_scale=False):
        X = np.zeros((n, self.m))
        for j in self.order:
            if j in env.hard:                                         # идеальная интервенция [ИСТ: JCI §5.2]
                X[:, j] = rng.normal(env.hard[j], 1.0, n)
                continue
            x = self._noise(n, j, rng, env.noise_scale.get(j, 1.0))
            for i in np.flatnonzero(self.A[:, j]):
                w = env.weights.get((i, j), self.W[i, j])
                x += self.funcs.get((i, j), NONLIN["lin"])(w * X[:, i])
            for (i, jj), w in env.extra.items():                      # когортное ребро [ИСТ: Li 2026]
                if jj == j:
                    x += w * X[:, i]
            if fit_scale:
                self.scale[j] = x.std() + 1e-9
            x = x / self.scale[j]
            X[:, j] = x + env.mean_shift.get(j, 0.0)
        return X


@dataclass
class Env:
    mean_shift: dict = field(default_factory=dict)
    noise_scale: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    hard: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
#  Колонки
# ---------------------------------------------------------------------------

def split_columns(p, K, mode, overlap, core, rng):
    """ionc: узлы делятся поровну на K частей, в каждую добавляется round(overlap·|часть|) узлов из других частей
    [ИСТ: ION-C §4]. core: общая доля core видна всем, остальное делится между датасетами
    [ИСТ: fedCI-IOD §IV-A «общие + свои»; Li 2026 — общая половина]."""
    perm = rng.permutation(p)
    if mode == "ionc":
        parts = [list(x) for x in np.array_split(perm, K)]
        views = []
        for k, part in enumerate(parts):
            others = [v for j, pt in enumerate(parts) if j != k for v in pt]
            add = rng.choice(others, size=min(len(others), int(round(overlap * len(part)))), replace=False)
            views.append(sorted(int(v) for v in list(part) + list(add)))
    elif mode == "core":
        nc = max(1, int(round(core * p)))
        c, rest = list(perm[:nc]), perm[nc:]
        views = [sorted(int(v) for v in c + list(r)) for r in np.array_split(rest, K)]
    else:
        raise ValueError(mode)
    # хотя бы одна переменная общая у каждой пары датасетов [ИСТ: I-CAM-UV прил. B — ≥1 общая]; если нет — добавляем
    for a in range(K):
        for b in range(a + 1, K):
            if not set(views[a]) & set(views[b]):
                v = int(rng.choice(views[b]))
                views[a] = sorted(set(views[a]) | {v})
    return views


# ---------------------------------------------------------------------------
#  Сборка задачи
# ---------------------------------------------------------------------------

def make_problem(seed, cfg=None, **over):
    cfg = dict(BASE, **(cfg or {}), **over)
    rng = np.random.default_rng(seed)
    p, L = cfg["p"], cfg["latent"]
    m = p + L
    A, order = random_dag(m, cfg["graph"], cfg["degree"], rng)
    latent = []
    if L:
        # латентные — узлы минимум с двумя детьми (иначе не конфаундеры) [ИСТ: fedCI-IOD — латентные конфаундеры;
        # отбор по числу детей — НАШЕ]
        cand = [int(v) for v in np.argsort(-A.sum(1)) if A[v].sum() >= 2][:L]
        latent = cand
        if len(latent) < L:
            raise RuntimeError("не хватило узлов с двумя детьми для латентных")
        # латентные — в конец нумерации
        perm = [v for v in range(m) if v not in latent] + latent
        inv = np.argsort(perm)
        A = A[np.ix_(perm, perm)]
        order = np.array([inv[v] for v in order])
        latent = list(range(p, m))
    W = draw_weights(A, rng)
    funcs = {}
    if cfg["func"] == "nonlinear":
        keys = list(NONLIN)
        for i, j in zip(*np.nonzero(A)):
            funcs[(int(i), int(j))] = NONLIN[keys[int(rng.integers(len(keys)))]]
    scm = SCM(A, order, W, funcs, cfg["noise"], rng)

    K = cfg["K"]
    views = split_columns(p, K, cfg["split"], cfg["overlap"], cfg["core"], rng)
    changed = np.zeros((K, p), bool)
    envs, cohort_adj = [], []
    for k in range(K):
        e = Env()
        if cfg["site_shift"]:
            e.mean_shift = {j: float(rng.normal(0, cfg["site_shift"])) for j in range(m)}
        if cfg["noise_scale"]:
            # масштаб шума U(0.5, 1.5) [ИСТ: LinADMG §7 — масштабы шума по доменам; диапазон — НАШЕ, около
            # U(1, 1.5) у Montagna §5 с захватом уменьшения]
            e.noise_scale = {j: float(rng.uniform(0.5, 1.5)) for j in range(m)}
        if k > 0 or K == 1:
            obs_nodes = [v for v in range(p) if A[:, v].any()]
            nt = int(round(cfg["mech_frac"] * p))
            for j in rng.choice(obs_nodes, size=min(nt, len(obs_nodes)), replace=False):
                pa = np.flatnonzero(A[:, j])
                hit = [i for i in pa if rng.random() < cfg["mech_prob"]] or [int(rng.choice(pa))]
                for i in hit:
                    e.weights[(int(i), int(j))] = float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
                changed[k, j] = True
            for j in rng.choice(p, size=cfg["perfect"], replace=False) if cfg["perfect"] else []:
                e.hard[int(j)] = float(rng.choice([-1, 1]) * 2.0)   # значение ±2 — НАШЕ (в JCI §5.2 — perfect)
                changed[k, j] = True
            Ak = A.copy()
            for _ in range(cfg["cohort_edges"]):
                V = views[k]
                for _try in range(100):
                    i, j = (int(x) for x in rng.choice(V, 2, replace=False))
                    if not Ak[i, j] and not Ak[j, i] and np.where(order == i)[0][0] < np.where(order == j)[0][0]:
                        Ak[i, j] = 1
                        e.extra[(i, j)] = float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
                        changed[k, j] = True
                        break
            cohort_adj.append(Ak)
        else:
            cohort_adj.append(A.copy())
        envs.append(e)
    full = [scm.sample(cfg["n"], rng, e)[:, :p] for e in envs]
    data = [F[:, V] for F, V in zip(full, views)]
    return Problem(p=p, adj=A, latent=latent, views=views, data=data, full=full, changed=changed,
                   cohort_adj=cohort_adj, meta=dict(cfg=cfg, seed=seed))
