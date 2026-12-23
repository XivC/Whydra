"""Этап 7 НИР (16.11.2026): диагностика потолка adj_f1_never на seed подбора (1000+), не на тестовых.

Для пар «никогда вместе» ранжируем пары по |частной корреляции| из восстановленной EM-glasso матрицы и считаем
лучший F1 по порогу (оптимистичная оценка: порог подобран по истине — только для диагностики потолка).
Сравниваем n = 1000 (как в бенчмарке) и n = 100 000 (почти популяция) и вариант без неоднородности строк.

    python exp7_diag.py --seeds 1000-1005
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline_bench as bb       # noqa: E402
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import kernel_merge as km         # noqa: E402


def pcor(S):
    P = np.linalg.pinv(S)
    d = np.sqrt(np.abs(np.diag(P)))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 0)
    return R


def best_f1(score, truth):
    """Лучший F1 по порогу на списке пар (score — чем больше, тем вероятнее ребро)."""
    o = np.argsort(-score)
    t = truth[o].astype(float)
    tp = np.cumsum(t)
    k = np.arange(1, len(t) + 1)
    pr, rc = tp / k, tp / max(t.sum(), 1)
    f1 = np.where(pr + rc > 0, 2 * pr * rc / (pr + rc + 1e-12), 0)
    i = int(np.argmax(f1))
    # средняя точность (AP)
    ap = float((pr * t).sum() / max(t.sum(), 1))
    return float(f1[i]), int(k[i]), float(pr[i]), float(rc[i]), ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1000-1003")
    ap.add_argument("--lams", default="0.0,0.01,0.03,0.1")
    ap.add_argument("--ns", default="1000,100000")
    ap.add_argument("--homog", type=int, default=0)
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.seeds.split("-"))
    lams = [float(x) for x in a.lams.split(",")]
    over = dict(site_shift=0, noise_scale=False, mech_frac=0) if a.homog else {}
    print("seed n lam | true_never pairs | bestF1 k prec rec AP | bridgesF1")
    for n in (int(x) for x in a.ns.split(",")):
        for seed in range(s0, s1 + 1):
            pr = bg.make_problem(seed, n=n, **over)
            p, Ds, Vs = pr.p, pr.data, pr.views
            T, _ = be.truth(pr)
            co = bb.co_observed(Vs, p)
            Tsk = (T != 0) | (T.T != 0)
            iu = np.triu_indices(p, 1)
            nev = ~co[iu]
            tr = Tsk[iu][nev]
            for lam in lams:
                t = time.time()
                C = km.em_complete(Ds, Vs, p, lam)
                R = np.abs(pcor(C))[iu][nev]
                f1, k, prc, rc, apv = best_f1(R, tr)
                br = ""
                if lam == 0.01 and n == 1000:
                    ep = km.bridge_pc(Ds, Vs, p, lam=lam)
                    br = round(be.graph_metrics(T, ep, co)["adj_f1_never"], 3)
                print(seed, n, lam, "|", int(tr.sum()), len(tr), "|", round(f1, 3), k, round(prc, 2), round(rc, 2),
                      round(apv, 3), "|", br, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
