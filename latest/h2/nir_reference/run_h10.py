"""Этап 10 НИР (17.11.2026): новые источники сигнала для рёбер «никогда вместе» и стекинг.

Идеи (все — до прогона; ссылки проверены):
  А. «Мосты-NPN» — нонпаранормальная (ранговая) замена данных перед EM-glasso и PC: Liu, Lafferty, Wasserman 2009
     (JMLR 10, «The nonparanormal»); PC на ранговых корреляциях — Harris & Drton 2013 (JMLR 14, «PC algorithm for
     nonparanormal graphical models»). Проверяем и как граф целиком, и как признак пары (npn — |pcor| NPN-EM).
  Б. Низкоранговое восстановление общей корреляционной матрицы (пропущенные блоки «никогда вместе») — soft/hard-impute
     [ИСТ: Candès & Recht 2009, «Exact matrix completion via convex optimization»; Mazumder, Hastie, Tibshirani 2010,
     JMLR 11, «Spectral regularization algorithms…»]. Признаки lr5, lr10 — |pcor| восстановленной матрицы ранга 5/10.
  В. Признаки путей и априор IOD-lite [НАШЕ]: path2 — max_c |r_ic r_cj| по общим переменным c (двухшаговая связь,
     для линейной модели — вклад трека через c: Sullivant, Talaska, Draisma 2010, «Trek separation»); cn_iod — число
     общих соседей пары в графе IOD-lite (Tillman & Spirtes 2011).
  Г. Стекинг: калиброванная модель P(ребро | все признаки) — логистическая регрессия (Platt 1999) и градиентный бустинг
     с изотонической калибровкой (Zadrozny & Elkan 2002); добавление при p ≥ F̂/2 (Lipton et al. 2014), как этап 9.
  LLM-ориентации не применимы: переменные синтетики без смысла (имена X1…Xp) — не проверяем.

Стадии:
    python run_h10.py --stage tune    # признаки на seed подбора 1000–1005 → tune_base.csv, tune_pairs.csv
    python run_h10.py --stage fit     # модели, LOSO по seed подбора, выбор по правилу ниже → models.pkl, choice.json
    python run_h10.py --stage main    # тестовые seed → graph.csv
    python run_h10.py --stage fp      # ложные рёбра (seed 2000–2019) → fp.csv
    python run_h10.py --stage semi    # полусинтетика этапа 6 → semi.csv
Правило выбора «Мостов++» (до прогона): из моделей M2 (логистическая, все признаки) и M3 (бустинг + изотоника)
берётся та, у которой больше средний по 18 сценариям Δ never (LOSO), при условии: число сценариев с Δ adj F1 < 0
не больше, чем у M1 (= «Мосты+ (калибр.)» этапа 9), и средний Δ adj F1 не ниже, чем у M1. Если ни одна — «Мосты++»
не вводится (остаётся M1).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import baseline_bench as bb       # noqa: E402
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import bridges2 as b2             # noqa: E402
import bridges3 as b3             # noqa: E402
import exp8_features as xf        # noqa: E402
import kernel_merge as km         # noqa: E402
from exp7_diag import pcor        # noqa: E402
from exp9_calib import evaluate as eval9, prob as prob9, design as design9  # noqa: E402
from run_bench import SCENARIOS   # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 10")
CAL9 = json.load(open(os.path.join(HERE, "результаты этапа 9", "calib.json")))
BASE = "мосты + ориентации голосования"
F8 = ["pc1", "bag", "freq", "cn", "het", "deg"]
FNEW = ["npn", "lr5", "lr10", "path2", "path2sum", "cn_iod"]
GM = list(be.graph_metrics(np.zeros((3, 3), int), np.zeros((3, 3), int), np.ones((3, 3), bool)).keys())
COLS = ["scenario", "seed", "p", "method", "added", "added_true"] + GM + [
    "never_tp_directed", "never_oriented", "never_orient_ok"]


# --------------------------------------------------------------------------- признаки
def npn(Ds):
    """Нонпаранормальное преобразование: нормальные метки рангов по каждой колонке каждого датасета."""
    out = []
    for D in Ds:
        n = len(D)
        out.append(norm.ppf(np.apply_along_axis(rankdata, 0, D) / (n + 1)))
    return out


def pooled_corr(Ds, Vs, p):
    C, W = np.zeros((p, p)), np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        C[np.ix_(V, V)] += len(D) * np.corrcoef(bb.standardize(D), rowvar=False)
        W[np.ix_(V, V)] += len(D)
    M = W > 0
    R = np.where(M, C / np.maximum(W, 1), 0.0)
    np.fill_diagonal(R, 1.0)
    return R, M


def lowrank_complete(R, M, r, iters=200):
    """Hard-impute: пропуски заполняются проекцией на ранг r по собственным числам [Mazumder et al. 2010]."""
    X = R.copy()
    for _ in range(iters):
        w, U = np.linalg.eigh(X)
        idx = np.argsort(-np.abs(w))[:r]
        L = (U[:, idx] * w[idx]) @ U[:, idx].T
        Xn = np.where(M, R, L)
        if np.abs(Xn - X).max() < 1e-6:
            X = Xn
            break
        X = Xn
    w, U = np.linalg.eigh((X + X.T) / 2)
    X = (U * np.maximum(w, 1e-3)) @ U.T
    d = np.sqrt(np.diag(X))
    return X / np.outer(d, d)


def graphs(Ds, Vs, p):
    co = bb.co_observed(Vs, p)
    nmat = np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        nmat[np.ix_(V, V)] += len(D)
    nmat[~co] = min(len(D) for D in Ds)
    vote = bb.vote_graphs(bb.local_pcs(Ds, Vs, p), Vs, p)
    br = km.pc_corr(km.em_complete(Ds, Vs, p, xf.LAM), nmat, xf.ALPHA, co=co)
    Dn = npn(Ds)
    br_n = km.pc_corr(km.em_complete(Dn, Vs, p, xf.LAM), nmat, xf.ALPHA, co=co)
    return co, Dn, b2.reorient(br, vote), b2.reorient(br_n, vote)


def features10(Ds, Vs, p, mv, Dn, seed):
    F = xf.features(Ds, Vs, p, mv, seed)
    if not len(F):
        return F
    Rn = np.abs(pcor(km.em_complete(Dn, Vs, p, xf.LAM_NEVER)))
    R, M = pooled_corr(Ds, Vs, p)
    L5 = np.abs(pcor(lowrank_complete(R, M, 5)))
    L10 = np.abs(pcor(lowrank_complete(R, M, min(10, p - 1))))
    A = np.abs(R) * M
    iod = xf.skel(bb.iod_lite(Ds, Vs, p)[0]).astype(int)
    CNI = iod @ iod
    i, j = F.i.values, F.j.values
    P2 = A[i] * A[j]                                   # |r_ic r_cj| по всем c (0, если пара c не наблюдалась)
    F["npn"] = np.maximum(Rn[i, j], Rn[j, i])
    F["lr5"], F["lr10"] = L5[i, j], L10[i, j]
    F["path2"], F["path2sum"] = P2.max(1), P2.sum(1)
    F["cn_iod"] = CNI[i, j]
    F["freq"] = np.round(F.freq * 10) / 10
    return F


# --------------------------------------------------------------------------- модели
def X_all(F):
    X = F[F8 + FNEW].astype(float).copy()
    for c in ("pc1", "bag", "npn", "lr5", "lr10", "path2", "path2sum"):
        X[c] = np.log10(X[c] + 1e-5)
    X["cn"], X["cn_iod"] = np.log1p(X.cn), np.log1p(X.cn_iod)
    return X.values


def make_model(kind):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "M2":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    return CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                                 min_samples_leaf=50, random_state=0),
                                  method="isotonic", cv=3)


def predict(models, F):
    out = {"M1": prob9(F, CAL9)}
    if len(F):
        for k in ("M2", "M3"):
            out[k] = models[k].predict_proba(X_all(F))[:, 1]
    else:
        out.update(M2=np.zeros(0), M3=np.zeros(0))
    return out


def stage_fit():
    base = pd.read_csv(os.path.join(OUT, "tune_base.csv"))
    F = pd.read_csv(os.path.join(OUT, "tune_pairs.csv"))
    y = F.true.values
    P = {"M1": prob9(F, CAL9), "M2": np.zeros(len(F)), "M3": np.zeros(len(F))}
    for s in sorted(F.seed.unique()):                     # LOSO по seed подбора
        tr, te = (F.seed != s).values, (F.seed == s).values
        for k in ("M2", "M3"):
            m = make_model(k).fit(X_all(F[tr]), y[tr])
            P[k][te] = m.predict_proba(X_all(F[te]))[:, 1]
    rows = []
    for k, p in P.items():
        d = eval9(base, F, p, CAL9["thr"])
        s = d.groupby("scenario")[["d_f1", "d_never", "d_shd", "n_add"]].mean()
        from sklearn.metrics import roc_auc_score, average_precision_score
        rows.append(dict(model=k, auc=roc_auc_score(y, p), ap=average_precision_score(y, p), brier=np.mean((p - y) ** 2),
                         d_never=s.d_never.mean(), d_f1=s.d_f1.mean(), n_f1_neg=int((s.d_f1 < 0).sum()),
                         min_d_f1=s.d_f1.min(), d_shd=s.d_shd.mean(), n_add=s.n_add.mean()))
    T = pd.DataFrame(rows).set_index("model")
    T.to_csv(os.path.join(OUT, "fit_loso.csv"))
    print(T.round(4).to_string())
    ok = [k for k in ("M2", "M3") if T.loc[k, "n_f1_neg"] <= T.loc["M1", "n_f1_neg"] and T.loc[k, "d_f1"] >= T.loc["M1", "d_f1"]]
    choice = max(ok, key=lambda k: T.loc[k, "d_never"]) if ok else None
    models = {k: make_model(k).fit(X_all(F), y) for k in ("M2", "M3")}
    pickle.dump(models, open(os.path.join(OUT, "models.pkl"), "wb"))
    json.dump({"choice": choice, "thr": CAL9["thr"]}, open(os.path.join(OUT, "choice.json"), "w"), ensure_ascii=False)
    print("выбор «Мостов++»:", choice)


# --------------------------------------------------------------------------- прогоны
def add(mv, F, mask):
    ep = mv.copy()
    for i, j in zip(F.i.values[mask], F.j.values[mask]):
        ep[i, j] = ep[j, i] = -1
    return ep


def evaluate(T, co, mv, mvn, F, models, meta):
    Ts = xf.skel(T)
    rows = []

    def put(m, ep, mask=None):
        r = dict(meta, method=m, added=int(mask.sum()) if mask is not None else 0,
                 added_true=int(sum(Ts[i, j] for i, j in zip(F.i.values[mask], F.j.values[mask]))) if mask is not None else 0)
        r.update(be.graph_metrics(T, ep, co)); r.update(b3.never_orient(T, ep, co)); rows.append(r)
    put(BASE, mv)
    put("мосты-NPN + ориентации голосования", mvn)
    P = predict(models, F)
    for k, name in (("M1", "мосты+ (калибр.)"), ("M2", "мосты++ (логит)"), ("M3", "мосты++ (бустинг)")):
        mask = P[k] >= CAL9["thr"]
        put(name, add(mv, F, mask), mask)
    return rows


def run_task(kind, args):
    try:
        if kind == "bench":
            name, seed = args
            pr = bg.make_problem(seed, **SCENARIOS[name][0])
        else:
            import run_h4 as h4
            name, seed = args
            pr = h4.problem(name, seed)
        p, Ds, Vs = pr.p, pr.data, pr.views
        T, _ = be.truth(pr)
        co, Dn, mv, mvn = graphs(Ds, Vs, p)
        F = features10(Ds, Vs, p, mv, Dn, seed).assign(scenario=name, seed=seed)
        return T, co, mv, mvn, F, dict(scenario=name, seed=seed, p=p), None
    except Exception:                                    # noqa: BLE001
        return (None,) * 6 + (f"{args}: " + traceback.format_exc()[-1500:],)


def job_tune(args):
    T, co, mv, mvn, F, meta, err = run_task("bench", args)
    if err:
        return None, err
    Ts, iu = xf.skel(T), np.triu_indices(meta["p"], 1)
    m = be.graph_metrics(T, mv, co)
    Es = xf.skel(mv)
    base = dict(meta, adj_f1=m["adj_f1"], adj_f1_never=m["adj_f1_never"], arrow_f1=m["arrow_f1"], SHD=m["SHD"],
                tp_all=int((Ts & Es)[iu].sum()), est_all=int(Es[iu].sum()), true_all=int(Ts[iu].sum()),
                tp_nev=int((Ts & Es & ~co)[iu].sum()), est_nev=int((Es & ~co)[iu].sum()), true_nev=int((Ts & ~co)[iu].sum()))
    F["true"] = [int(Ts[i, j]) for i, j in zip(F.i, F.j)]
    F["undirected"] = [int(T[i, j] == -1 and T[j, i] == -1) for i, j in zip(F.i, F.j)]
    mn = be.graph_metrics(T, mvn, co)
    base.update(npn_adj_f1=mn["adj_f1"], npn_never=mn["adj_f1_never"], npn_arrow=mn["arrow_f1"], npn_SHD=mn["SHD"])
    return (base, F), None


MODELS = None


def job_eval(args):
    kind, a = args
    global MODELS
    if MODELS is None:
        MODELS = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
    T, co, mv, mvn, F, meta, err = run_task(kind, a)
    if err:
        return [], err
    return evaluate(T, co, mv, mvn, F, MODELS, meta), None


def job_fp(args):
    import fp_bridges as fpb
    global MODELS
    if MODELS is None:
        MODELS = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
    mode, c, seed = args
    try:
        Ds, Vs, p, T, (iA, iS, iB) = fpb.make_pair(mode, c, 1000, seed)
        co, Dn, mv, mvn = graphs(Ds, Vs, p)
        F = features10(Ds, Vs, p, mv, Dn, seed).assign(scenario="fp", seed=seed)
        rows = [dict(mode=mode, c=c, seed=seed, method=BASE, **fpb.never_stats(mv, T, iA, iB, None, iS)),
                dict(mode=mode, c=c, seed=seed, method="мосты-NPN + ориентации голосования",
                     **fpb.never_stats(mvn, T, iA, iB, None, iS))]
        if len(F):
            P = predict(MODELS, F)
            for k, name in (("M1", "мосты+ (калибр.)"), ("M2", "мосты++ (логит)"), ("M3", "мосты++ (бустинг)")):
                rows.append(dict(mode=mode, c=c, seed=seed, method=name,
                                 **fpb.never_stats(add(mv, F, P[k] >= CAL9["thr"]), T, iA, iB, None, iS)))
        else:
            for name in ("мосты+ (калибр.)", "мосты++ (логит)", "мосты++ (бустинг)"):
                rows.append(dict(mode=mode, c=c, seed=seed, method=name, **fpb.never_stats(mv, T, iA, iB, None, iS)))
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{mode} c={c} seed={seed}: " + traceback.format_exc()[-1500:]


def pool_loop(fn, jobs, writer, workers, label):
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=5) as pool:
        for k, (res, err) in enumerate(pool.imap_unordered(fn, jobs), 1):
            if err:
                print("СБОЙ", err, flush=True)
                continue
            writer(res)
            if k % 10 == 0 or k == len(jobs):
                print(f"[{label} {k}/{len(jobs)}] {(time.time() - t0) / 60:.0f} мин", flush=True)


def done_keys(f, key):
    return set(zip(*[pd.read_csv(f)[c] for c in key])) if os.path.exists(f) else set()


def append(f, df, cols=None):
    (df.reindex(columns=cols) if cols else df).to_csv(f, mode="a", header=not os.path.exists(f), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "tune":
        fb, fpairs = os.path.join(OUT, "tune_base.csv"), os.path.join(OUT, "tune_pairs.csv")
        done = done_keys(fb, ("scenario", "seed"))
        jobs = [(n, s) for n in SCENARIOS for s in range(1000, 1006) if (n, s) not in done]
        print("tune: задач", len(jobs), flush=True)

        def w(res):
            b, F = res
            append(fpairs, F); append(fb, pd.DataFrame([b]))
        pool_loop(job_tune, jobs, w, a.workers, "tune")
    elif a.stage == "fit":
        stage_fit()
    elif a.stage in ("main", "semi"):
        f = os.path.join(OUT, "graph.csv" if a.stage == "main" else "semi.csv")
        done = done_keys(f, ("scenario", "seed"))
        if a.stage == "main":
            jobs = [("bench", (n, s)) for n in SCENARIOS for s in range(SCENARIOS[n][1]) if (n, s) not in done]
        else:
            import run_h4 as h4
            jobs = [("semi", (n, s)) for n in h4.SCEN for s in range(h4.SEEDS) if (n, s) not in done]
        print(a.stage, "задач", len(jobs), flush=True)
        pool_loop(job_eval, jobs, lambda rows: append(f, pd.DataFrame(rows), COLS), a.workers, a.stage)
    else:
        import fp_bridges as fpb
        f = os.path.join(OUT, "fp.csv")
        done = done_keys(f, ("mode", "c", "seed"))
        cols = ["mode", "c", "seed", "method", "never_pairs", "never_true", "never_est", "never_fp", "never_tp",
                "never_fpr", "never_recall", "fp_via_S_share"]
        jobs = [(m, c, 2000 + s) for m, c in fpb.SETTINGS for s in range(20) if (m, c, 2000 + s) not in done]
        print("fp: задач", len(jobs), flush=True)
        pool_loop(job_fp, jobs, lambda rows: append(f, pd.DataFrame(rows), cols), a.workers, "fp")


if __name__ == "__main__":
    main()
