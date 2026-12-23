"""Этап 8 НИР (16.11.2026): признаки пар «никогда вместе» для правила «Мосты+» — только seed подбора (1000+, 3000+).

Идея «Мосты+» [НАШЕ]: граф «Мостов + ориентаций голосования» не меняется; к нему добавляются только уверенные пары
«никогда вместе», ненаправленными, без правил Мика (поэтому arrow F1 не меняется). Добавленное ребро повышает полный
F1, если его точность выше F1/2 [ИСТ: свойство F-меры, напр. Lipton, Elkan, Naryanaswamy 2014, «Optimal thresholding
of classifiers to maximize F1» — оптимальный порог по вероятности равен F*/2]. Для SHD добавленное истинное ребро
даёт 0 (−1 пропуск, +1 неверные метки) или −1 (если в CPDAG ребро ненаправлено), ложное — +1.

Для каждой задачи пишем: базовые счётчики «Мостов + ориентаций голосования» и по каждой паре «никогда вместе», которой
нет в их графе, признаки:
  pc1    — |частная корреляция| EM-glasso, λ = 0.02 (как «Мосты-F1 (порог)», этап 7);
  bag    — средняя |частная корреляция| по конечным из B = 10 бутстрэп-выборок строк (как «Мосты-F1 (бэггинг)»);
  freq   — доля конечных бутстрэп-выборок с |pcor| > 0.005 (стабильность, Meinshausen & Bühlmann 2010);
  cn     — число общих соседей пары в графе «Мостов» (мосты через наблюдаемые переменные) [НАШЕ];
  het    — есть общий сосед, помеченный как неоднородный (разница корреляций > 0.35, этап 4) [НАШЕ];
  deg    — сумма степеней концов в графе «Мостов».
Метка: true (ребро в истине), undirected (в CPDAG истины ребро ненаправлено).

    python exp8_features.py --stage bench --seeds 1000-1005 --workers 3
    python exp8_features.py --stage fp --seeds 3000-3009 --workers 3
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import baseline_bench as bb       # noqa: E402
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import bridges2 as b2             # noqa: E402
import kernel_merge as km         # noqa: E402
from exp7_diag import pcor        # noqa: E402
from run_bench import SCENARIOS   # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 8")
LAM, ALPHA, LAM_NEVER, B, TAU0, HET_TAU = 0.01, 0.01, 0.02, 10, 0.005, 0.35


def skel(ep):
    return (ep != 0) | (ep.T != 0)


def features(Ds, Vs, p, mv, seed):
    """Признаки пар «никогда вместе», которых нет в графе mv."""
    co = bb.co_observed(Vs, p)
    E = skel(mv)
    R1 = np.abs(pcor(km.em_complete(Ds, Vs, p, LAM_NEVER)))
    R1 = np.maximum(R1, R1.T)
    rng = np.random.default_rng(seed + 77)            # тот же генератор, что у «Мосты-F1 (бэггинг)» этапа 7
    Rb, Fq, Nb = np.zeros((p, p)), np.zeros((p, p)), np.zeros((p, p))
    for _ in range(B):
        Db = [D[rng.integers(0, len(D), len(D))] for D in Ds]
        R = np.abs(pcor(km.em_complete(Db, Vs, p, LAM_NEVER)))
        R = np.maximum(R, R.T)
        valid = np.isfinite(R)
        Rb[valid] += R[valid]
        Fq[valid] += R[valid] > TAU0
        Nb[valid] += 1
    Rb = np.divide(Rb, Nb, out=np.full_like(Rb, np.nan), where=Nb > 0)
    Fq = np.divide(Fq, Nb, out=np.full_like(Fq, np.nan), where=Nb > 0)
    het = set(b2.heterogeneous_vars(Ds, Vs, p, tau=HET_TAU))
    A = E.astype(int)
    CN = A @ A
    deg = A.sum(1)
    rows = []
    for i in range(p):
        for j in range(i + 1, p):
            if co[i, j] or E[i, j]:
                continue
            common = np.flatnonzero(E[i] & E[j])
            rows.append(dict(i=i, j=j, pc1=R1[i, j], bag=Rb[i, j], freq=Fq[i, j], cn=int(CN[i, j]),
                             het=int(any(c in het for c in common)), deg=int(deg[i] + deg[j])))
    return pd.DataFrame(rows)


def mv_graph(Ds, Vs, p):
    co = bb.co_observed(Vs, p)
    C = km.em_complete(Ds, Vs, p, LAM)
    nmat = np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        nmat[np.ix_(V, V)] += len(D)
    nmat[~co] = min(len(D) for D in Ds)
    br = km.pc_corr(C, nmat, ALPHA, co=co)
    eps = bb.local_pcs(Ds, Vs, p)
    return b2.reorient(br, bb.vote_graphs(eps, Vs, p))


def run_bench(args):
    name, seed = args
    try:
        pr = bg.make_problem(seed, **SCENARIOS[name][0])
        p, Ds, Vs = pr.p, pr.data, pr.views
        T, _ = be.truth(pr)
        co = bb.co_observed(Vs, p)
        mv = mv_graph(Ds, Vs, p)
        m = be.graph_metrics(T, mv, co)
        iu = np.triu_indices(p, 1)
        Ts, Es = skel(T), skel(mv)
        base = dict(scenario=name, seed=seed, p=p, adj_f1=m["adj_f1"], adj_f1_never=m["adj_f1_never"],
                    arrow_f1=m["arrow_f1"], SHD=m["SHD"], tp_all=int((Ts & Es)[iu].sum()), est_all=int(Es[iu].sum()),
                    true_all=int(Ts[iu].sum()), tp_nev=int((Ts & Es & ~co)[iu].sum()),
                    est_nev=int((Es & ~co)[iu].sum()), true_nev=int((Ts & ~co)[iu].sum()))
        F = features(Ds, Vs, p, mv, seed)
        F["true"] = [int(Ts[i, j]) for i, j in zip(F.i, F.j)]
        F["undirected"] = [int(T[i, j] == -1 and T[j, i] == -1) for i, j in zip(F.i, F.j)]
        F["scenario"], F["seed"] = name, seed
        return base, F, None
    except Exception:                                    # noqa: BLE001
        return None, None, f"{name} {seed}: " + traceback.format_exc()[-1000:]


def run_fp(args):
    import fp_bridges as fpb
    mode, c, seed = args
    try:
        Ds, Vs, p, T, (iA, iS, iB) = fpb.make_pair(mode, c, 1000, seed)
        mv = mv_graph(Ds, Vs, p)
        F = features(Ds, Vs, p, mv, seed)
        A, Bs = set(iA), set(iB)
        F = F[[(i in A and j in Bs) or (i in Bs and j in A) for i, j in zip(F.i, F.j)]].copy()
        Ts = skel(T) if T is not None else np.zeros((p, p), bool)
        F["true"] = [int(Ts[i, j]) for i, j in zip(F.i, F.j)]
        F["mode"], F["c"], F["seed"] = mode, c, seed
        base = dict(mode=mode, c=c, seed=seed, mv_fp=int((skel(mv)[np.ix_(iA, iB)] & ~Ts[np.ix_(iA, iB)]).sum()))
        return base, F, None
    except Exception:                                    # noqa: BLE001
        return None, None, f"{mode} {c} {seed}: " + traceback.format_exc()[-1000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="bench")
    ap.add_argument("--seeds", default="1000-1005")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scen", default="all")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.seeds.split("-"))
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "bench":
        scens = list(SCENARIOS) if a.scen == "all" else a.scen.split(",")
        jobs = [(n, s) for n in scens for s in range(s0, s1 + 1)]
        fn, fb, ff = run_bench, "tune_base.csv", "tune_pairs.csv"
    else:
        jobs = [(m, c, s) for m, c in (("s-both", 5), ("s-both", 10), ("control", 5), ("control", 10))
                for s in range(s0, s1 + 1)]
        fn, fb, ff = run_fp, "tune_fp_base.csv", "tune_fp_pairs.csv"
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=5) as pool:
        for k, (b, F, err) in enumerate(pool.imap_unordered(fn, jobs), 1):
            if err:
                print("СБОЙ", err, flush=True)
                continue
            for d, f in ((pd.DataFrame([b]), fb), (F, ff)):
                path = os.path.join(OUT, f)
                d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            print(f"[{k}/{len(jobs)}]", flush=True)


if __name__ == "__main__":
    main()
