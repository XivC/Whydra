"""Этап 12 НИР (18.11.2026): доучивание H3 этапа 11 — классификатор пар по статистикам датасетов (supervised causal
learning; Ke et al. 2023, ICLR; Lorch et al. 2022, AVICI), без «Мостов». Всё ниже записано ДО прогона.

Что меняется против H3 этапа 11 [НАШЕ]:
  1) обучение: seed 1006–1017 × 18 сценариев (216 задач) вместо 54;
  2) ранговые признаки (корреляции Спирмена по датасетам, glasso на ранговых корреляциях, двухшаговые связи по ним,
     разность |r_Спирмен| − |r_Пирсон| как признак нелинейности) [ИСТ: ранговые корреляции для нонпаранормальных
     моделей — Liu, Lafferty, Wasserman 2009; Harris & Drton 2013];
  3) признаки контекста задачи: число датасетов K, доля пар, наблюдавшихся вместе, p, log n — чтобы модель
     различала режимы (K = 2 и т. п.);
  4) две модели: логистическая регрессия и градиентный бустинг с изотонической калибровкой (Zadrozny & Elkan 2002);
  5) три способа ориентации скелета: O1 — метки голосования (как раньше); O2 — голосование, затем метки IOD-lite
     для рёбер, которые голосование не ориентировало; O3 — сначала IOD-lite, затем голосование; везде правила Мика.
Выбор (до прогона), на отдельных проверочных seed 1018–1020 × 18 сценариев (54 задачи):
  модель и порог (0.20–0.60, шаг 0.05) — максимум среднего по сценариям adj F1; ориентация — максимум среднего
  arrow F1 при выбранных модели и пороге. После выбора модель переобучается на seed 1006–1020.
Расширенный подбор (S2): 18 сценариев × seed 1000–1005 (те же 108 задач, что на этапе 11); эталоны (IOD-lite,
  голосование, «Мосты++ (логит)», H3 этапа 11) берутся из «результаты этапа 11/s2.csv» — тот же код и seed.
Порог перехода в тест — критерии этапа 11 (a) и (b), проходит при любом:
  (a) Δ F1 «никогда вместе» к лидеру: средний по сценариям > 0, > 0 в ≥ 10 из 18, и ни в одном сценарии средний
      Δ adj F1 к лидеру не ниже −0.02;
  (b) то же для Δ adj F1 (средний > 0, > 0 в ≥ 10 из 18, минимум ≥ −0.02).
Тест (S3, только при проходе): 380 задач бенчмарка, ложные рёбра (seed 2000–2019), полусинтетика этапа 6;
  лидер и «Мосты» берутся из результатов этапа 10 (те же seed), IOD-lite и голосование считаются заново.
Тестовые seed (0–49 / 0–19 / 0–9, 2000–2019) в обучении и выборе не участвуют.

    python run_h12.py --stage train|fit|val|s2|gate|s3main|s3fp|s3semi
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import run_h11 as h               # noqa: E402
import baseline_bench as bb       # noqa: E402
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import bridges2 as b2             # noqa: E402
from run_bench import SCENARIOS, timed   # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 12")
R11 = os.path.join(HERE, "результаты этапа 11")
TRAIN, VAL, S2_SEEDS = list(range(1006, 1018)), [1018, 1019, 1020], list(range(1000, 1006))
THRS = [round(x, 2) for x in np.arange(0.2, 0.61, 0.05)]
ORIENTS = ["O1", "O2", "O3"]
NAME = "H3v2"
LEADER = h.LEADER
RANK = ["absr_r", "pcmax_r", "pcmean_r", "p2c_r", "p2p_r", "nonlin"]
CTXF = ["K", "share_co", "p", "logn"]
FEATS = h.H3_FEATS + RANK + CTXF


def rank_ctx(ctx):
    """Корреляции Спирмена по датасетам и glasso на них — вложены в p×p."""
    from scipy.stats import rankdata
    from sklearn.covariance import graphical_lasso
    p = ctx.p
    Cr, GL = [], []
    for Z, V in zip(ctx.Z, ctx.Vs):
        Rk = np.apply_along_axis(rankdata, 0, Z)
        C = np.corrcoef(Rk, rowvar=False)
        Cr.append(C)
        try:
            _, P = graphical_lasso(C, alpha=0.05, max_iter=200)
        except Exception:                                # noqa: BLE001
            P = np.linalg.pinv(C)
        d = np.sqrt(np.abs(np.diag(P)))
        Rm = -P / np.outer(d, d)
        np.fill_diagonal(Rm, 0)
        M = np.zeros((p, p))
        M[np.ix_(V, V)] = Rm
        GL.append(M)
    S, W = np.zeros((p, p)), np.zeros((p, p))
    for C, V in zip(Cr, ctx.Vs):
        S[np.ix_(V, V)] += C
        W[np.ix_(V, V)] += 1
    MCr = np.where(W > 0, S / np.maximum(W, 1), 0.0)
    return MCr, GL


def pair_features2(ctx):
    F = h.pair_features(ctx)
    p = ctx.p
    MCr, GLr = rank_ctx(ctx)
    A = np.abs(MCr)
    pcr_max = np.max([np.abs(R) for R in GLr], axis=0)
    pcr_mean = sum(np.abs(R) for R in GLr) / np.maximum(ctx.cnt, 1)
    P2c, P2p = np.zeros((p, p)), np.zeros((p, p))
    for i in range(p):
        P2c[i] = (A[i][None, :] * A).max(1)
        P2p[i] = (pcr_max[i][None, :] * pcr_max).max(1)
    i, j = F.i.values, F.j.values
    F["absr_r"], F["pcmax_r"], F["pcmean_r"] = A[i, j], pcr_max[i, j], pcr_mean[i, j]
    F["p2c_r"], F["p2p_r"] = P2c[i, j], P2p[i, j]
    F["nonlin"] = F.absr_r - F.absr
    iu = np.triu_indices(p, 1)
    F["K"], F["share_co"], F["p"] = len(ctx.Vs), float(ctx.co[iu].mean()), p
    F["logn"] = float(np.log(np.mean([len(Z) for Z in ctx.Z])))
    return F


def orient(S, ctx, how):
    sk = h.sym_ep(S)
    if how == "O1":
        return b2.reorient(sk, ctx.vote)
    first, second = (ctx.vote, ctx.iod) if how == "O2" else (ctx.iod, ctx.vote)
    p = ctx.p
    out = np.zeros((p, p), int)
    for a in range(p):
        for b in range(a + 1, p):
            if not S[a, b]:
                continue
            for M in (first, second):
                m = (M[b, a], M[a, b])
                if m in ((-1, 1), (1, -1)):
                    out[b, a], out[a, b] = m
                    break
            else:
                out[a, b] = out[b, a] = -1
    return bb.meek(out)


def skeleton(F, prob, thr, p):
    S = np.zeros((p, p), bool)
    m = prob >= thr
    S[F.i.values[m], F.j.values[m]] = True
    return S | S.T


def make_model(kind):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                                 min_samples_leaf=100, random_state=0),
                                  method="isotonic", cv=3)


def X(F):
    return F[FEATS].astype(float).values


# --------------------------------------------------------------------------- задачи
def task(name, seed, kind="bench"):
    pr = h.problem(kind, name, seed)
    T, _ = be.truth(pr)
    ctx = h.Ctx(pr.data, pr.views, pr.p)
    return pr, T, ctx


def train_job(args):
    name, seed = args
    try:
        pr, T, ctx = task(name, seed)
        F = pair_features2(ctx)
        F["true"] = h.skel(T)[F.i.values, F.j.values].astype(int)
        F["scenario"], F["seed"] = name, seed
        return F, None
    except Exception:                                    # noqa: BLE001
        return None, f"{name} {seed}: " + traceback.format_exc()[-1500:]


def val_job(args):
    name, seed = args
    try:
        models = pickle.load(open(os.path.join(OUT, "models_val.pkl"), "rb"))
        pr, T, ctx = task(name, seed)
        F = pair_features2(ctx)
        rows = []
        for kind, m in models.items():
            prob = m.predict_proba(X(F))[:, 1]
            for thr in THRS:
                S = skeleton(F, prob, thr, ctx.p)
                for o in ORIENTS:
                    r = dict(scenario=name, seed=seed, model=kind, thr=thr, orient=o)
                    r.update(be.graph_metrics(T, orient(S, ctx, o), ctx.co))
                    rows.append(r)
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{name} {seed}: " + traceback.format_exc()[-1500:]


def method(ctx, cfg, model):
    F = pair_features2(ctx)
    S = skeleton(F, model.predict_proba(X(F))[:, 1], cfg["thr"], ctx.p)
    return orient(S, ctx, cfg["orient"])


def eval_job(args):
    stage, kind, name, seed, refs = args
    try:
        cfg = json.load(open(os.path.join(OUT, "choice.json")))
        model = pickle.load(open(os.path.join(OUT, "model_final.pkl"), "rb"))
        pr, T, ctx = task(name, seed, kind)
        rows = []

        def put(m, fn):
            out, status, dt = timed(fn, h.LIMIT)
            r = dict(stage=stage, scenario=name, seed=seed, p=pr.p, method=m, status=status, time_s=round(dt, 2))
            if out is not None:
                r.update(be.graph_metrics(T, out, ctx.co))
            rows.append(r)
        if "IOD-lite" in refs:
            put("IOD-lite", lambda: ctx.iod)
        if "голосование" in refs:
            put("голосование", lambda: ctx.vote)
        put(NAME, lambda: method(ctx, cfg, model))
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{name} {seed}: " + traceback.format_exc()[-1500:]


def fp_job(args):
    import fp_bridges as fpb
    mode, c, seed = args
    try:
        cfg = json.load(open(os.path.join(OUT, "choice.json")))
        model = pickle.load(open(os.path.join(OUT, "model_final.pkl"), "rb"))
        Ds, Vs, p, T, (iA, iS, iB) = fpb.make_pair(mode, c, 1000, seed)
        ctx = h.Ctx(Ds, Vs, p)
        return [dict(mode=mode, c=c, seed=seed, method="IOD-lite", **fpb.never_stats(ctx.iod, T, iA, iB, None, iS)),
                dict(mode=mode, c=c, seed=seed, method=NAME,
                     **fpb.never_stats(method(ctx, cfg, model), T, iA, iB, None, iS))], None
    except Exception:                                    # noqa: BLE001
        return [], f"{mode} {c} {seed}: " + traceback.format_exc()[-1500:]


# --------------------------------------------------------------------------- стадии
def stage_fit():
    F = pd.read_csv(os.path.join(OUT, "train.csv"))
    Ft = F[F.seed.isin(TRAIN)]
    models = {k: make_model(k).fit(X(Ft), Ft.true.values) for k in ("logit", "gb")}
    pickle.dump(models, open(os.path.join(OUT, "models_val.pkl"), "wb"))
    print("обучено на", Ft.groupby(["scenario", "seed"]).ngroups, "задачах", flush=True)


def stage_choose():
    V = pd.read_csv(os.path.join(OUT, "val.csv")).drop_duplicates(["scenario", "seed", "model", "thr", "orient"])
    g = V.groupby(["model", "thr", "orient", "scenario"])[["adj_f1", "adj_f1_never", "arrow_f1", "SHD"]].mean() \
         .groupby(["model", "thr", "orient"]).mean()
    g.to_csv(os.path.join(OUT, "val_grid.csv"))
    sk = g.xs("O1", level="orient")
    model, thr = sk.adj_f1.idxmax()
    o = g.loc[(model, thr)].arrow_f1.idxmax()
    choice = dict(model=model, thr=float(thr), orient=o,
                  val=dict(g.loc[(model, thr, o)].round(4)))
    json.dump(choice, open(os.path.join(OUT, "choice.json"), "w"), ensure_ascii=False, indent=1)
    F = pd.read_csv(os.path.join(OUT, "train.csv"))
    m = make_model(model).fit(X(F), F.true.values)
    pickle.dump(m, open(os.path.join(OUT, "model_final.pkl"), "wb"))
    print(g.sort_values("adj_f1", ascending=False).head(10).round(4).to_string(), "\nвыбор:", choice, flush=True)


def stage_gate():
    D = pd.read_csv(os.path.join(OUT, "s2.csv")).drop_duplicates(["scenario", "seed", "method"])
    R = pd.read_csv(os.path.join(R11, "s2.csv")).drop_duplicates(["scenario", "seed", "method"])
    A = pd.concat([D[D.method == NAME], R[R.method.isin(["IOD-lite", "голосование", LEADER, "H3"])]])
    m = A[A.status == "ok"].pivot_table(index=["scenario", "seed"], columns="method", values=["adj_f1_never", "adj_f1"])
    dn = (m["adj_f1_never"][NAME] - m["adj_f1_never"][LEADER]).groupby(level=0).mean()
    df = (m["adj_f1"][NAME] - m["adj_f1"][LEADER]).groupby(level=0).mean()
    ok_a = dn.mean() > 0 and (dn > 0).sum() >= 10 and df.min() >= -0.02
    ok_b = df.mean() > 0 and (df > 0).sum() >= 10 and df.min() >= -0.02
    out = dict(pass_s3=bool(ok_a or ok_b),
               a=f"Δ never средний {dn.mean():.4f}, >0 в {(dn > 0).sum()}/18",
               b=f"Δ adj F1 средний {df.mean():.4f}, >0 в {(df > 0).sum()}/18",
               min_d_adjf1=round(float(df.min()), 4), worst_scenario=str(df.idxmin()))
    json.dump(out, open(os.path.join(OUT, "gate.json"), "w"), ensure_ascii=False, indent=1)
    print(out, flush=True)


def passed():
    f = os.path.join(OUT, "gate.json")
    return os.path.exists(f) and json.load(open(f))["pass_s3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "train":
        f = os.path.join(OUT, "train.csv")
        done = h.done_keys(f, ("scenario", "seed"))
        jobs = [(n, s) for n in SCENARIOS for s in TRAIN + VAL if (n, s) not in done]
        print("train: задач", len(jobs), flush=True)
        h.pool_loop(train_job, jobs, lambda F: h.append(f, F), a.workers, "train")
    elif a.stage == "fit":
        stage_fit()
    elif a.stage == "val":
        f = os.path.join(OUT, "val.csv")
        done = h.done_keys(f, ("scenario", "seed"))
        jobs = [(n, s) for n in SCENARIOS for s in VAL if (n, s) not in done]
        h.pool_loop(val_job, jobs, lambda rows: h.append(f, pd.DataFrame(rows)), a.workers, "val")
        stage_choose()
    elif a.stage == "s2":
        f = os.path.join(OUT, "s2.csv")
        done = h.done_keys(f, ("scenario", "seed"))
        jobs = [("s2", "bench", n, s, []) for n in SCENARIOS for s in S2_SEEDS if (n, s) not in done]
        h.pool_loop(eval_job, jobs, lambda rows: h.append(f, pd.DataFrame(rows), h.COLS), a.workers, "s2")
    elif a.stage == "gate":
        stage_gate()
    elif a.stage in ("s3main", "s3semi") and passed():
        f = os.path.join(OUT, "s3.csv" if a.stage == "s3main" else "s3_semi.csv")
        done = h.done_keys(f, ("scenario", "seed"))
        if a.stage == "s3main":
            tasks = [("bench", n, s) for n in SCENARIOS for s in range(SCENARIOS[n][1])]
        else:
            import run_h4 as h4m
            tasks = [("semi", n, s) for n in h4m.SCEN for s in range(h4m.SEEDS)]
        jobs = [("s3", k, n, s, ["IOD-lite", "голосование"]) for k, n, s in tasks if (n, s) not in done]
        h.pool_loop(eval_job, jobs, lambda rows: h.append(f, pd.DataFrame(rows), h.COLS), a.workers, a.stage)
    elif a.stage == "s3fp" and passed():
        import fp_bridges as fpb
        f = os.path.join(OUT, "s3_fp.csv")
        done = h.done_keys(f, ("mode", "c", "seed"))
        jobs = [(m, c, 2000 + s) for m, c in fpb.SETTINGS for s in range(20) if (m, c, 2000 + s) not in done]
        h.pool_loop(fp_job, jobs, lambda rows: h.append(f, pd.DataFrame(rows)), a.workers, "fp")
    else:
        print(a.stage, ": пропуск (порог не пройден или неизвестная стадия)", flush=True)


if __name__ == "__main__":
    main()
