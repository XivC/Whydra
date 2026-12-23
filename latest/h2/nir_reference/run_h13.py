"""Этап 13 НИР (18.11.2026): «Мосты+++» — признаки классификатора пар H3v2 (этап 12) внутри «Мостов++ (логит)»
(этап 10). Согласие владельца на изменение лидера получено (вариант 3). Прежний код не меняется. Всё ниже — ДО прогона.

Способы объединения [НАШЕ]:
  C1 «Мосты+++ (признаки)»     — логистическая модель «Мостов++» (12 признаков пары «никогда вместе») + все признаки
                                 H3v2 (статистики датасетов H3, ранговые признаки, режим задачи K, доля пар вместе,
                                 p, log n); решение о добавлении пары — по порогу;
  C2 «Мосты+++ (вероятность)»  — та же модель «Мостов++» + один признак: вероятность ребра от H3v2 (бустинг этапа 12,
                                 обученный только на seed 1006–1017);
  C3 «Мосты+++ (сборка)»       — пары, наблюдавшиеся вместе, и их ориентации — из H3v2 (порог 0.30, ориентация O2,
                                 как выбрано на этапе 12); пары «никогда вместе» — из «Мостов++ (логит)» как есть
                                 (рёбра «Мостов» + добавленные моделью этапа 10);
  C4 «Мосты+++ (сборка, признаки)» — как C3, но пары «никогда вместе» добавляет модель C1.
  Источники: supervised causal learning — Ke et al. 2023, Lorch et al. 2022; калибровка/порог — Platt 1999,
  Lipton et al. 2014; ранговые признаки — Liu et al. 2009, Harris & Drton 2013.

Разделение seed: обучение C1/C2 — 1006–1017 (18 сценариев, 216 задач); выбор способа и порога — 1018–1020
(54 задачи); расширенный подбор — 1000–1005 (те же 108 задач, что на этапах 11–12); тест — 0–49 / 0–19 / 0–9 и
2000–2019, в обучении и выборе не участвуют. Пороги C1, C2, C4: 0.15–0.50, шаг 0.05.
Правило выбора (на seed 1018–1020, против лидера на тех же задачах):
  1) среди кандидатов, у которых средний по сценариям adj F1 не ниже лидера и ни в одном сценарии Δ adj F1 не ниже
     −0.02, — максимум среднего F1 «никогда вместе»;
  2) если таких нет — максимум среднего adj F1 среди кандидатов со средним F1 «никогда вместе» не ниже лидера;
  3) если нет и таких — максимум (adj F1 + F1 «никогда вместе»).
Порог перехода в тест (как на этапе 12), на seed 1000–1005 против лидера, проходит при любом:
  (a) средний Δ F1 «никогда вместе» > 0, > 0 в ≥ 10 из 18 сценариев, ни в одном сценарии Δ adj F1 < −0.02;
  (b) то же для Δ adj F1.
  Дополнительно: при n = 5000 Δ F1 «никогда вместе» к лидеру не ниже −0.05 — иначе оговорка (на переход не влияет).
Тест при проходе: 380 задач бенчмарка, ложные рёбра (seed 2000–2019), полусинтетика этапа 6; лидер — из
результатов этапа 10 на тех же seed.

    python run_h13.py --stage feat|fit|val|s2|gate|s3main|s3fp|s3semi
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
import run_h10 as h10              # noqa: E402
import run_h11 as h11              # noqa: E402
import run_h12 as h12              # noqa: E402
import bench_eval as be            # noqa: E402
import exp8_features as xf         # noqa: E402
from run_bench import SCENARIOS, timed  # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 13")
R10, R11, R12 = (os.path.join(HERE, f"результаты этапа {k}") for k in (10, 11, 12))
TRAIN, VAL, S2_SEEDS = list(range(1006, 1018)), [1018, 1019, 1020], list(range(1000, 1006))
THRS = [round(x, 2) for x in np.arange(0.15, 0.51, 0.05)]
LEADER = "мосты++ (логит)"
NAMES = {"C1": "мосты+++ (признаки)", "C2": "мосты+++ (вероятность)", "C3": "мосты+++ (сборка)",
         "C4": "мосты+++ (сборка, признаки)"}
H12F = h12.FEATS
LOGF = ["absr", "pcmax", "pcmean", "p2c", "p2p", "sim", "absr_r", "pcmax_r", "pcmean_r", "p2c_r", "p2p_r"]
COLS = h11.COLS


# --------------------------------------------------------------------------- признаки задачи
def prepare(kind, name, seed):
    """Всё, что нужно для всех способов: граф «Мостов», признаки «Мостов++», признаки и граф H3v2."""
    pr = h11.problem(kind, name, seed)
    p, Ds, Vs = pr.p, pr.data, pr.views
    T, _ = be.truth(pr)
    co, Dn, mv, _ = h10.graphs(Ds, Vs, p)
    F = h10.features10(Ds, Vs, p, mv, Dn, seed).assign(scenario=name, seed=seed)
    ctx = h11.Ctx(Ds, Vs, p)
    G = h12.pair_features2(ctx)
    gb = pickle.load(open(os.path.join(R12, "models_val.pkl"), "rb"))["gb"]   # обучен только на 1006–1017
    ph = gb.predict_proba(h12.X(G))[:, 1]
    S = h12.skeleton(G, ph, 0.30, p)
    eph = h12.orient(S, ctx, "O2")
    G = G.assign(p_h3=ph)[["i", "j", "p_h3"] + H12F].rename(columns={c: "h_" + c for c in H12F})
    if len(F):
        F = F.merge(G, on=["i", "j"], how="left")
    return pr, T, co, mv, F, eph


def X1(F):
    X = pd.DataFrame(h10.X_all(F), columns=h10.F8 + h10.FNEW)
    for c in H12F:
        v = F["h_" + c].astype(float).values
        X["h_" + c] = np.log10(v + 1e-5) if c in LOGF else v
    return X.values


def X2(F):
    return np.c_[h10.X_all(F), np.log10(F.p_h3.values + 1e-4)]


def logit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def leader_prob(F, models10):
    return h10.predict(models10, F)["M2"]


def assemble(eph, mv, co, F, mask):
    """Пары «вместе» — из H3v2; пары «никогда вместе» — рёбра «Мостов» + добавленные (ненаправленные)."""
    ep = eph.copy()
    ep[~co] = 0
    ep[~co] = mv[~co]
    for i, j in zip(F.i.values[mask], F.j.values[mask]):
        ep[i, j] = ep[j, i] = -1
    return ep


def candidates(pr, T, co, mv, F, eph, models, models10):
    """Все кандидаты (способ, порог) → граф."""
    out = {}
    if len(F):
        pl = leader_prob(F, models10)
        out[(LEADER, None)] = h10.add(mv, F, pl >= h10.CAL9["thr"])
        out[("C3", None)] = assemble(eph, mv, co, F, pl >= h10.CAL9["thr"])
        p1 = models["C1"].predict_proba(X1(F))[:, 1]
        p2 = models["C2"].predict_proba(X2(F))[:, 1]
        for t in THRS:
            out[("C1", t)] = h10.add(mv, F, p1 >= t)
            out[("C2", t)] = h10.add(mv, F, p2 >= t)
            out[("C4", t)] = assemble(eph, mv, co, F, p1 >= t)
    else:
        empty = np.zeros(0, bool)
        out[(LEADER, None)] = mv
        out[("C3", None)] = assemble(eph, mv, co, F, empty)
        for t in THRS:
            for k in ("C1", "C2"):
                out[(k, t)] = mv
            out[("C4", t)] = assemble(eph, mv, co, F, empty)
    return out


# --------------------------------------------------------------------------- задания
def feat_job(args):
    name, seed = args
    try:
        pr, T, co, mv, F, eph = prepare("bench", name, seed)
        if len(F):
            F["true"] = xf.skel(T)[F.i.values, F.j.values].astype(int)
        return F, None
    except Exception:                                    # noqa: BLE001
        return None, f"{name} {seed}: " + traceback.format_exc()[-1500:]


def load_models():
    return (pickle.load(open(os.path.join(OUT, "models.pkl"), "rb")),
            pickle.load(open(os.path.join(R10, "models.pkl"), "rb")))


def val_job(args):
    name, seed = args
    try:
        models, models10 = load_models()
        pr, T, co, mv, F, eph = prepare("bench", name, seed)
        rows = []
        for (m, t), ep in candidates(pr, T, co, mv, F, eph, models, models10).items():
            r = dict(scenario=name, seed=seed, method=m, thr=t if t is not None else -1)
            r.update(be.graph_metrics(T, ep, co))
            rows.append(r)
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{name} {seed}: " + traceback.format_exc()[-1500:]


def chosen_graph(pr, T, co, mv, F, eph):
    models, models10 = load_models()
    ch = json.load(open(os.path.join(OUT, "choice.json")))
    t = ch["thr"] if ch["thr"] >= 0 else None
    return candidates(pr, T, co, mv, F, eph, models, models10)[(ch["method"], t)], NAMES[ch["method"]]


def eval_job(args):
    stage, kind, name, seed = args
    try:
        def run():
            pr, T, co, mv, F, eph = prepare(kind, name, seed)
            ep, nm = chosen_graph(pr, T, co, mv, F, eph)
            return pr, T, co, ep, nm
        out, status, dt = timed(run, 900)
        r = dict(stage=stage, scenario=name, seed=seed, status=status, time_s=round(dt, 2))
        if out is not None:
            pr, T, co, ep, nm = out
            r.update(p=pr.p, method=nm, **be.graph_metrics(T, ep, co))
        return [r], None
    except Exception:                                    # noqa: BLE001
        return [], f"{name} {seed}: " + traceback.format_exc()[-1500:]


def fp_job(args):
    import fp_bridges as fpb
    mode, c, seed = args
    try:
        Ds, Vs, p, T, (iA, iS, iB) = fpb.make_pair(mode, c, 1000, seed)
        co, Dn, mv, _ = h10.graphs(Ds, Vs, p)
        F = h10.features10(Ds, Vs, p, mv, Dn, seed).assign(scenario="fp", seed=seed)
        ctx = h11.Ctx(Ds, Vs, p)
        G = h12.pair_features2(ctx)
        gb = pickle.load(open(os.path.join(R12, "models_val.pkl"), "rb"))["gb"]
        ph = gb.predict_proba(h12.X(G))[:, 1]
        eph = h12.orient(h12.skeleton(G, ph, 0.30, p), ctx, "O2")
        G = G.assign(p_h3=ph)[["i", "j", "p_h3"] + H12F].rename(columns={c_: "h_" + c_ for c_ in H12F})
        if len(F):
            F = F.merge(G, on=["i", "j"], how="left")
        ep, nm = chosen_graph(None, T, co, mv, F, eph)
        return [dict(mode=mode, c=c, seed=seed, method=nm, **fpb.never_stats(ep, T, iA, iB, None, iS))], None
    except Exception:                                    # noqa: BLE001
        return [], f"{mode} {c} {seed}: " + traceback.format_exc()[-1500:]


# --------------------------------------------------------------------------- стадии
def stage_fit():
    F = pd.read_csv(os.path.join(OUT, "feats.csv"))
    F = F[F.seed.isin(TRAIN)]
    models = {"C1": logit().fit(X1(F), F.true.values), "C2": logit().fit(X2(F), F.true.values)}
    pickle.dump(models, open(os.path.join(OUT, "models.pkl"), "wb"))
    print("обучено на", F.groupby(["scenario", "seed"]).ngroups, "задачах,", len(F), "пар", flush=True)


def stage_choose():
    V = pd.read_csv(os.path.join(OUT, "val.csv")).drop_duplicates(["scenario", "seed", "method", "thr"])
    sc = V.groupby(["method", "thr", "scenario"])[["adj_f1", "adj_f1_never", "arrow_f1", "SHD"]].mean()
    L = sc.xs((LEADER, -1), level=("method", "thr"))
    rows = []
    for (m, t), g in sc.groupby(level=["method", "thr"]):
        if m == LEADER:
            continue
        g = g.droplevel(["method", "thr"]).reindex(L.index)
        d = g - L
        rows.append(dict(method=m, thr=t, adj_f1=g.adj_f1.mean(), never=g.adj_f1_never.mean(), arrow=g.arrow_f1.mean(),
                         SHD=g.SHD.mean(), d_adj=d.adj_f1.mean(), d_never=d.adj_f1_never.mean(), min_d_adj=d.adj_f1.min()))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT, "val_grid.csv"), index=False)
    ok1 = C[(C.d_adj >= 0) & (C.min_d_adj >= -0.02)]
    ok2 = C[C.d_never >= 0]
    if len(ok1):
        best, rule = ok1.loc[ok1.never.idxmax()], 1
    elif len(ok2):
        best, rule = ok2.loc[ok2.adj_f1.idxmax()], 2
    else:
        best, rule = C.loc[(C.adj_f1 + C.never).idxmax()], 3
    ch = dict(method=best.method, thr=float(best.thr), rule=rule, name=NAMES[best.method],
              leader_val=dict(adj_f1=round(L.adj_f1.mean(), 4), never=round(L.adj_f1_never.mean(), 4)),
              val={k: round(float(best[k]), 4) for k in ("adj_f1", "never", "arrow", "SHD", "d_adj", "d_never", "min_d_adj")})
    json.dump(ch, open(os.path.join(OUT, "choice.json"), "w"), ensure_ascii=False, indent=1)
    print(C.sort_values("never", ascending=False).head(12).round(4).to_string(), "\nвыбор:", ch, flush=True)


def stage_gate():
    D = pd.read_csv(os.path.join(OUT, "s2.csv")).drop_duplicates(["scenario", "seed"])
    nm = json.load(open(os.path.join(OUT, "choice.json")))["name"]
    L = pd.read_csv(os.path.join(R11, "s2.csv")).drop_duplicates(["scenario", "seed", "method"])
    L = L[L.method == LEADER].set_index(["scenario", "seed"])
    D = D[D.status == "ok"].set_index(["scenario", "seed"])
    dn = (D.adj_f1_never - L.adj_f1_never).groupby(level=0).mean()
    df = (D.adj_f1 - L.adj_f1).groupby(level=0).mean()
    ok_a = dn.mean() > 0 and (dn > 0).sum() >= 10 and df.min() >= -0.02
    ok_b = df.mean() > 0 and (df > 0).sum() >= 10 and df.min() >= -0.02
    out = dict(method=nm, pass_s3=bool(ok_a or ok_b),
               a=f"Δ never средний {dn.mean():.4f}, >0 в {(dn > 0).sum()}/18",
               b=f"Δ adj F1 средний {df.mean():.4f}, >0 в {(df > 0).sum()}/18",
               min_d_adjf1=round(float(df.min()), 4), worst_scenario=str(df.idxmin()),
               n5000_d_never=round(float(dn.get("n=5000", np.nan)), 4),
               n5000_flag=bool(dn.get("n=5000", 0) < -0.05))
    json.dump(out, open(os.path.join(OUT, "gate.json"), "w"), ensure_ascii=False, indent=1)
    print(out, flush=True)


def passed():
    f = os.path.join(OUT, "gate.json")
    return os.path.exists(f) and json.load(open(f))["pass_s3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="feat")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "feat":
        f = os.path.join(OUT, "feats.csv")
        done = h11.done_keys(f, ("scenario", "seed"))
        jobs = [(n, s) for n in SCENARIOS for s in TRAIN if (n, s) not in done]
        print("feat: задач", len(jobs), flush=True)
        h11.pool_loop(feat_job, jobs, lambda F: h11.append(f, F) if F is not None and len(F) else None, a.workers, "feat")
    elif a.stage == "fit":
        stage_fit()
    elif a.stage == "val":
        f = os.path.join(OUT, "val.csv")
        done = h11.done_keys(f, ("scenario", "seed"))
        jobs = [(n, s) for n in SCENARIOS for s in VAL if (n, s) not in done]
        h11.pool_loop(val_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows)), a.workers, "val")
        stage_choose()
    elif a.stage == "s2":
        f = os.path.join(OUT, "s2.csv")
        done = h11.done_keys(f, ("scenario", "seed"))
        jobs = [("s2", "bench", n, s) for n in SCENARIOS for s in S2_SEEDS if (n, s) not in done]
        h11.pool_loop(eval_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows), COLS), a.workers, "s2")
    elif a.stage == "gate":
        stage_gate()
    elif a.stage in ("s3main", "s3semi") and passed():
        f = os.path.join(OUT, "s3.csv" if a.stage == "s3main" else "s3_semi.csv")
        done = h11.done_keys(f, ("scenario", "seed"))
        if a.stage == "s3main":
            tasks = [("bench", n, s) for n in SCENARIOS for s in range(SCENARIOS[n][1])]
        else:
            import run_h4 as h4m
            tasks = [("semi", n, s) for n in h4m.SCEN for s in range(h4m.SEEDS)]
        jobs = [("s3", k, n, s) for k, n, s in tasks if (n, s) not in done]
        h11.pool_loop(eval_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows), COLS), a.workers, a.stage)
    elif a.stage == "s3fp" and passed():
        import fp_bridges as fpb
        f = os.path.join(OUT, "s3_fp.csv")
        done = h11.done_keys(f, ("mode", "c", "seed"))
        jobs = [(m, c, 2000 + s) for m, c in fpb.SETTINGS for s in range(20) if (m, c, 2000 + s) not in done]
        h11.pool_loop(fp_job, jobs, lambda rows: h11.append(f, pd.DataFrame(rows)), a.workers, "fp")
    else:
        print(a.stage, ": пропуск (порог не пройден или неизвестная стадия)", flush=True)


if __name__ == "__main__":
    main()
