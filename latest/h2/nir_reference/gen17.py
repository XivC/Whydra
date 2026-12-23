"""Этап 17 НИР (21.11.2026): группы графов из scmgen 0.11.0 и истина для весов и причинных эффектов.

Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение.

Генератор — scmgen 0.11.0 (Causal-Fin-AI, PyPI; копия — vendor/scmgen-0.11.0-py3-none-any.whl). Берутся только
ковариаты X и их DAG (T, Y — стоки, их отбрасывание не создаёт скрытых конфаундеров; как в scm_bridge.py).
Структуры X–X scmgen (graph.py, `_STRUCTURES`): er | scale_free | blocks | layered | copying — все пять групп.
Механизм — линейный: x_i = Σ_j w_ji x_j + ε_i, ε_i ~ N(0, 1), веса w ~ N(0, 1/|pa|) (scmgen mechanisms.py).
Шум X одной дисперсии и узлы не нормируются — это постановка «равных дисперсий» (EV) в сырой шкале.

Плотность [НАШЕ]: средняя степень ≈ 2 в каждой группе (число рёбер ≈ d), чтобы группы различались устройством,
а не плотностью. blocks: 3 блока, 85% рёбер внутри блоков; layered: 4 слоя, рёбра только между соседними
слоями; copying: доля клонов 0.5 (по умолчанию scmgen); scale_free: γ = 2.5 (по умолчанию).

Истина:
- B[i, j] — вес ребра i → j (сырая шкала); стандартизованный вес β_ij = B_ij · sd_i / sd_j (path coefficient,
  Wright 1921), sd — популяционные: Σ = (I − B)⁻ᵀ (I − B)⁻¹ при ε ~ N(0, I);
- полный причинный эффект i на j (ATE на единицу x_i): [(I − B)⁻¹]_ij в сырой шкале [ИСТ: линейная SEM, Wright
  1934; Pearl 2009 §3.3], в стандартизованной — умножить на sd_i / sd_j.
"""
from __future__ import annotations

import numpy as np

import bench_gen as bg

GROUPS = ["er", "scale_free", "blocks", "layered", "copying"]
SIZES = [20, 50]


def graph_config(structure, d):
    from scmgen import GraphConfig
    # роли: 2 конфаундера + 2 предиктора + остальное — upstream (только X–X); все активны в X–X
    roles = dict(n_confounders=2, n_modifiers=0, n_predictors=2, n_noise=0, n_upstream=d - 4)
    pairs = d * (d - 1) / 2
    if structure == "blocks":
        k = 3
        within = k * (d / k) * (d / k - 1) / 2
        between = pairs - within
        return GraphConfig(**roles, xx_structure="blocks", xx_density=0.1, blocks_k=k,
                           p_in=min(1.0, 0.85 * d / within), p_out=0.15 * d / between)
    if structure == "layered":
        L = 4
        adjacent = (L - 1) * (d / L) ** 2
        return GraphConfig(**roles, xx_structure="layered", xx_density=min(1.0, d / adjacent), layers_l=L)
    if structure == "copying":
        return GraphConfig(**roles, xx_structure="copying", xx_density=min(1.0, 2 * d / pairs))
    return GraphConfig(**roles, xx_structure=structure, xx_density=min(1.0, d / pairs))


def make_scm(structure, d, seed, mech="linear"):
    from scmgen import ScenarioConfig, sample_scm
    from scmgen.config import MechanismConfig
    cfg = ScenarioConfig(name=f"nir17-{structure}-{d}", graph=graph_config(structure, d),
                         mechanism=MechanismConfig(kind=mech))
    return sample_scm(cfg, model_seed=170_000 + 1000 * d + seed)


def truth(scm):
    """A (смежность X–X), B (сырые веса), beta (станд. веса), T_raw, T_std (полные эффекты), sd, meta."""
    G = scm.graph
    d = G.d
    A = np.asarray(G.xx_edges, int)
    B = np.zeros((d, d))
    for i in range(d):
        w = scm.params["xx_w"][i]
        if w is not None:
            B[np.flatnonzero(A[:, i]), i] = w
    IB = np.linalg.inv(np.eye(d) - B)            # (I − B)⁻¹: X = E (I − B)⁻¹ в строчной записи
    Sigma = IB.T @ IB
    sd = np.sqrt(np.diag(Sigma))
    beta = B * sd[:, None] / sd[None, :]
    T_std = IB * sd[:, None] / sd[None, :]
    np.fill_diagonal(T_std, 0.0)
    meta = dict(blocks=list(G.blocks) if G.blocks is not None else None,
                layers=list(G.layers) if G.layers is not None else None)
    return dict(A=A, B=B, beta=beta, T_raw=IB - np.eye(d), T_std=T_std, sd=sd, Sigma=Sigma, meta=meta)


def sample(scm, n, seed):
    ds = scm.sample(n, sample_seed=seed)
    cols = [f"x{i}" for i in range(scm.graph.d)]
    return ds.x[cols].to_numpy(float)


def problem(structure, d, seed, n=1000, K=1, overlap=0.5):
    """K = 1 — один датасет со всеми колонками; K > 1 — K сайтов одной SCM с частично общими колонками
    (bench_gen.split_columns, ION-C §4), как в scm_bridge.py."""
    scm = make_scm(structure, d, seed)
    tr = truth(scm)
    full = [sample(scm, n, 171_000 + 100 * seed + k) for k in range(K)]
    if K == 1:
        views = [list(range(d))]
    else:
        views = bg.split_columns(d, K, "ionc", overlap, 0.5, np.random.default_rng(172_000 + seed))
    data = [F[:, V] for F, V in zip(full, views)]
    pr = bg.Problem(p=d, adj=tr["A"], latent=[], views=views, data=data, full=full,
                    changed=np.zeros((K, d), bool),
                    meta=dict(generator="scmgen 0.11.0", structure=structure, seed=seed, n=n, K=K))
    return pr, tr
