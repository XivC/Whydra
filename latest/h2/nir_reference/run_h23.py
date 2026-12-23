"""Этап 23 НИР (30.11.2026): слабые места этапа 22. Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение.
Метод H2 (bridges_h2.h2), оценка (bench_eval.graph_metrics) и данные этапа 22 (run_h22.make) не меняются.

(а) добор этапа 22 до 20 seed — run_h22.py --run data --seeds 20 (только недостающие графы); оценка 20 seed
    пишется сюда («результаты этапа 23/метрики h22 20 seed.csv»), «результаты этапа 22/метрики.csv» не трогается.
(б) переобучение C1. C1 = граф «Мостов» + пары «никогда вместе», которые логистическая модель этапа 13
    (run_h13.X1: 12 признаков «Мостов++» + признаки H3v2) относит к рёбрам с вероятностью ≥ 0.30 (run_demo.leader).
    Обучаемая часть — только эта модель; «Мосты» (EM-glasso + PC) не обучаются. Старая модель обучена на бенчмарке
    bench_gen (seed 1006–1017, линейные данные). Новые [НАШЕ]:
      - «C1 · scmgen линейный» — те же признаки, обучение на scmgen, только линейный гауссов тип (отделяет эффект
        генератора от эффекта типа данных);
      - «C1 · scmgen все типы» — обучение на всех 7 типах этапа 22.
    Обучение — seed 100–102 (все 5 классов × 7 типов × 2 схемы = 210 задач), оценка — seed 0–9 этапа 22:
    seed не пересекаются. Порог 0.30 не перевыбирается (как в C1).
(в) другие размеры и гетероскедастичность: d 30 и 100, n 500 и 2000, K 2 и 5 (только ionc: в chain число сайтов
    задаётся числом ярусов), гетероскедастичный шум; 5 классов × 5 seed (0–4) × 2 схемы. Методы: C1 (старый и новый),
    GRaSP max-det, IOD-lite, H2. BOSS по сайтам не считается (время) [НАШЕ].

    python run_h23.py --run eval22 | train | fit | evalc1 | grid [--workers 3]
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline_bench as bb        # noqa: E402
import bench_eval as be            # noqa: E402
import bench_gen as bg             # noqa: E402
import bridges18 as b18            # noqa: E402
import bridges19 as b19            # noqa: E402
import bridges_h2 as bh            # noqa: E402
import gen17 as g17                # noqa: E402
import run_h22 as h22              # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 23")
GR = os.path.join(OUT, "графы")
TYPES = ["lin_gauss"] + h22.TYPES                      # 7 типов этапа 22
TRAIN = [100, 101, 102]
EVAL = list(range(10))
THR = 0.30
C1M = {"old": "C1 · старая модель", "lin": "C1 · scmgen линейный", "all": "C1 · scmgen все типы"}
GRID = {"d30": dict(d=30), "d100": dict(d=100), "n500": dict(n=500), "n2000": dict(n=2000),
        "K2": dict(K=2), "K5": dict(K=5), "hetero": dict(dtype="hetero")}
GRID_SEEDS = list(range(5))


# --------------------------------------------------------------------------- данные
def hetero_sample(B, n, rng):
    """Гетероскедастичный шум [НАШЕ]: X_j = Σ B_ij X_i + s_j ε_j, s_j² = 0.2 + 0.8 u², u — стандартизованная
    линейная часть (E s² = 1); корни — обычный N(0, 1)."""
    d = len(B)
    A = B != 0
    indeg = A.sum(0).copy()
    st, order = [i for i in range(d) if indeg[i] == 0], []
    while st:
        u = st.pop()
        order.append(u)
        for v in np.flatnonzero(A[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                st.append(int(v))
    X = np.zeros((n, d))
    E = rng.standard_normal((n, d))
    for j in order:
        lin = X @ B[:, j]
        if A[:, j].any() and lin.std() > 0:
            u = (lin - lin.mean()) / lin.std()
            X[:, j] = lin + np.sqrt(0.2 + 0.8 * u ** 2) * E[:, j]
        else:
            X[:, j] = lin + E[:, j]
    return X


def make_gen(structure, design, gs, dtype, d=50, n=1000, K=3):
    """Как run_h22.make, но с параметрами d, n, K и типами lin_gauss / hetero; свой поток случайных чисел."""
    tr = b18.make_truth(structure, d, gs)
    t = bh.tiers_true(structure, tr)
    if design == "ionc":
        Vs = bg.split_columns(d, K, "ionc", 0.5, 0.5, np.random.default_rng(172_000 + gs))
    else:
        Vs = b18.views_for("chain", d, K, 0.5, gs, t)
    code = (TYPES + ["hetero"]).index(dtype)
    rng = np.random.default_rng(233_000 + 1000 * gs + 17 * code + (design == "chain") + 7 * d + n % 991 + 101 * K)
    scm = g17.make_scm(structure, d, gs, "nonlinear") if dtype == "nonlinear" else None
    Ds = []
    for k, V in enumerate(Vs):
        if dtype == "hetero":
            x = hetero_sample(tr["B"], n, rng)
        else:
            eps = h22.noise(dtype, rng, (n, d))
            if scm is not None:
                x = scm.x_from_noise(eps)
                x = x[0] if isinstance(x, tuple) else x
            else:
                B = tr["B"].copy()
                if dtype == "shift" and k > 0:
                    e = np.argwhere(B != 0)
                    for i, j in e[rng.random(len(e)) < h22.SHIFT]:
                        B[i, j] = rng.normal(0, 1 / np.sqrt((tr["B"][:, j] != 0).sum()))
                x = eps @ np.linalg.inv(np.eye(d) - B)
        Ds.append(np.asarray(x)[:, V])
    pr = bg.Problem(p=d, adj=tr["A"], latent=[], views=Vs, data=Ds, full=None, changed=np.zeros((len(Vs), d), bool))
    return pr, tr, t


def make22(structure, design, gs, dtype):
    """Ровно те данные, на которых считался этап 22 (и сохранённые графы лидеров)."""
    if dtype == "lin_gauss":
        if design == "ionc":
            import run_h21 as h21
            pr, tr = h21.make(structure, "ionc", gs, gs, 1000)
            return pr, tr, bh.tiers_true(structure, tr)
        return bh.make_chain(structure, gs)
    return h22.make(structure, design, gs, dtype)


def stored22(structure, design, gs, dtype):
    if dtype == "lin_gauss":
        if design == "ionc":
            return os.path.join(bh.REP, f"{structure}__ionc__{gs}__{gs}__1000__base.npz")
        return os.path.join(bh.GR, f"{structure}__chain__{gs}.npz")
    return h22.fname(dtype, design, structure, gs)


# --------------------------------------------------------------------------- C1 с разными моделями
def c1_parts(pr, seed):
    """Шаги run_demo.leader до модели C1: co, граф «Мостов», признаки пар «никогда вместе» (X1)."""
    import run_h10 as h10
    import run_h11 as h11
    import run_h12 as h12
    import run_h13 as h13
    p, Ds, Vs = pr.p, pr.data, pr.views
    co, Dn, mv, _ = h10.graphs(Ds, Vs, p)
    F = h10.features10(Ds, Vs, p, mv, Dn, seed)
    if len(F):
        G = h12.pair_features2(h11.Ctx(Ds, Vs, p))
        G = G[["i", "j"] + h13.H12F].rename(columns={c: "h_" + c for c in h13.H12F})
        F = F.merge(G, on=["i", "j"], how="left")
    return co, mv, F


def load_c1_models():
    import run_h13 as h13
    m = {"old": h13.load_models()[0]["C1"]}
    f = os.path.join(OUT, "c1_models.pkl")
    if os.path.exists(f):
        m.update(pickle.load(open(f, "rb")))
    return m


def c1_graphs(mv, F, models):
    import run_h10 as h10
    import run_h13 as h13
    if not len(F):
        return {k: mv.copy() for k in models}
    X = h13.X1(F)
    return {k: h10.add(mv, F, m.predict_proba(X)[:, 1] >= THR) for k, m in models.items()}


# --------------------------------------------------------------------------- (б) обучение
def train_job(args):
    dtype, design, structure, gs = args
    try:
        import exp8_features as xf
        pr, tr, t = make_gen(structure, design, gs, dtype)
        T, _ = be.truth(pr)
        co, mv, F = c1_parts(pr, gs)
        if not len(F):
            return [], None
        F["true"] = xf.skel(T)[F.i.values, F.j.values].astype(int)
        F = F.assign(dtype=dtype, design=design, structure=structure, seed=gs)
        return [F], None
    except Exception:                                    # noqa: BLE001
        return [], f"{args}: " + traceback.format_exc()[-1500:]


def run_train(workers):
    import run_h11 as h11
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "обучение C1.csv")
    done = h11.done_keys(f, ("dtype", "design", "structure", "seed"))
    jobs = [(dt, de, g, s) for s in TRAIN for dt in TYPES for de in ("ionc", "chain") for g in bh.GROUPS
            if (dt, de, g, s) not in done]
    print(f"обучение C1: задач {len(jobs)}", flush=True)
    h11.pool_loop(train_job, jobs, lambda res: [h11.append(f, x) for x in res], workers, "train")


def fit():
    import run_h13 as h13
    F = pd.read_csv(os.path.join(OUT, "обучение C1.csv"))
    assert not set(F.seed) & set(EVAL)
    models = {"lin": h13.logit().fit(h13.X1(F[F.dtype == "lin_gauss"]), F[F.dtype == "lin_gauss"].true.values),
              "all": h13.logit().fit(h13.X1(F), F.true.values)}
    pickle.dump(models, open(os.path.join(OUT, "c1_models.pkl"), "wb"))
    n = F.groupby("dtype")[["structure", "seed", "design"]].apply(lambda x: len(x.drop_duplicates()))
    print("обучено: задач по типам", n.to_dict(), "пар", len(F), "доля рёбер", round(F.true.mean(), 4), flush=True)


# --------------------------------------------------------------------------- оценка
def h2_rows(T, co, t, station, c1s, ker, base):
    """H2 с каждым C1: ionc — этапы и этапы без отсева; chain — этапы, станции."""
    rows = []
    for k, c1 in c1s.items():
        out = {f"c1_{k}": c1,
               f"h2_stage_{k}": bh.h2(c1, co, t, kernel=ker)[0],
               f"h2_orient_{k}": bh.h2(c1, co, t, prune=False)[0]}
        if station is not None:
            out[f"h2_station_{k}"] = bh.h2(c1, co, station, station=True, kernel=ker)[0]
        for m, ep in out.items():
            r = dict(base, method=m)
            r.update({x: v for x, v in be.graph_metrics(T, ep, co).items() if x in bh.METRICS})
            r.update(bh.extra(T, ep, co))
            rows.append(r)
    return rows


def evalc1_job(args):
    dtype, design, structure, gs = args
    try:
        pr, tr, t = make22(structure, design, gs, dtype)
        co, mv, F = c1_parts(pr, gs)
        c1s = c1_graphs(mv, F, load_c1_models())
        z = np.load(stored22(structure, design, gs, dtype))
        T = z["T"]
        base = dict(dtype=dtype, design=design, structure=structure, seed=gs,
                    c1_same=bool((c1s["old"] == z["c1"]).all()))
        ker = z["grasp_maxdet"] if "grasp_maxdet" in z.files else None
        st = z["station"] if design == "chain" else None
        rows = h2_rows(T, co, t, st, c1s, ker, base)
        for m in ("grasp_maxdet", "boss_vote", "iod", "br"):
            if m in z.files:
                r = dict(base, method=m)
                r.update({x: v for x, v in be.graph_metrics(T, z[m], co).items() if x in bh.METRICS})
                r.update(bh.extra(T, z[m], co))
                rows.append(r)
        os.makedirs(os.path.join(GR, "c1"), exist_ok=True)
        np.savez_compressed(os.path.join(GR, "c1", f"{dtype}__{design}__{structure}__{gs}.npz"),
                            **{f"c1_{k}": v for k, v in c1s.items()})
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{args}: " + traceback.format_exc()[-1500:]


def run_evalc1(workers):
    import run_h11 as h11
    f = os.path.join(OUT, "метрики C1.csv")
    done = h11.done_keys(f, ("dtype", "design", "structure", "seed"))
    jobs = [(dt, de, g, s) for s in EVAL for dt in TYPES for de in ("ionc", "chain") for g in bh.GROUPS
            if (dt, de, g, s) not in done]
    print(f"оценка C1: задач {len(jobs)}", flush=True)
    h11.pool_loop(evalc1_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows)), workers, "evalc1")


def grid_job(args):
    cond, design, structure, gs = args
    try:
        kw = dict(dtype="lin_gauss", d=50, n=1000, K=3)
        kw.update(GRID[cond])
        pr, tr, t = make_gen(structure, design, gs, **kw)
        Ds, Vs, p = pr.data, pr.views, pr.p
        T = be.cpdag_ep(tr["A"])
        tm = {}
        t0 = time.time()
        co, mv, F = c1_parts(pr, gs)
        c1s = c1_graphs(mv, F, load_c1_models())
        tm["c1"] = time.time() - t0
        t0 = time.time()
        ker = b19.grasp_cov(b19.em_cov(Ds, Vs, p, "maxdet")[0], kw["n"])
        tm["grasp_maxdet"] = time.time() - t0
        t0 = time.time()
        iod = bb.iod_lite(Ds, Vs, p)[0]
        tm["iod"] = time.time() - t0
        base = dict(cond=cond, design=design, structure=structure, seed=gs, d=kw["d"], n=kw["n"], K=len(Vs),
                    never_true=int(np.triu(((T != 0) | (T.T != 0)) & ~co, 1).sum()),
                    **{f"time_{k}": round(v, 1) for k, v in tm.items()})
        st = bh.tiers_station(Vs, p) if design == "chain" else None
        rows = h2_rows(T, co, t, st, c1s, ker, base)
        for m, ep in (("grasp_maxdet", ker), ("iod", iod), ("br", mv)):
            r = dict(base, method=m)
            r.update({x: v for x, v in be.graph_metrics(T, ep, co).items() if x in bh.METRICS})
            r.update(bh.extra(T, ep, co))
            rows.append(r)
        os.makedirs(os.path.join(GR, "сетка"), exist_ok=True)
        np.savez_compressed(os.path.join(GR, "сетка", f"{cond}__{design}__{structure}__{gs}.npz"), T=T, co=co,
                            tiers=t, grasp_maxdet=ker, iod=iod, br=mv, **{f"c1_{k}": v for k, v in c1s.items()})
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{args}: " + traceback.format_exc()[-1500:]


def run_grid(workers):
    import run_h11 as h11
    f = os.path.join(OUT, "метрики сетки.csv")
    done = h11.done_keys(f, ("cond", "design", "structure", "seed"))
    jobs = [(c, de, g, s) for s in GRID_SEEDS for c in GRID for de in ("ionc", "chain") for g in bh.GROUPS
            if not (de == "chain" and c in ("K2", "K5")) and (c, de, g, s) not in done]
    print(f"сетка: задач {len(jobs)}", flush=True)
    h11.pool_loop(grid_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows)), workers, "grid")


def eval22():
    os.makedirs(OUT, exist_ok=True)
    M = h22.evaluate()
    M.to_csv(os.path.join(OUT, "метрики h22 20 seed.csv"), index=False)
    print(M.groupby(["dtype", "design"]).seed.nunique().to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["eval22", "train", "fit", "evalc1", "grid"], required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    {"eval22": eval22, "train": lambda: run_train(a.workers), "fit": fit,
     "evalc1": lambda: run_evalc1(a.workers), "grid": lambda: run_grid(a.workers)}[a.run]()
