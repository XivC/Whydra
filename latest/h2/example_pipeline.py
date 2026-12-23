#!/usr/bin/env python3
"""Дымовой тест: C1 + (опционально) GRaSP + H2 на маленькой синтетике."""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "nir_reference")
sys.path.insert(0, REF)
os.chdir(REF)

import bench_gen as bg  # noqa: E402
import best_c1_h2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-grasp", action="store_true", help="без Tetrad GRaSP (только C1+H2 на C1)")
    ap.add_argument("--design", choices=("ionc", "chain"), default="ionc")
    args = ap.parse_args()

    pr = bg.make_problem(
        0,
        p=15,
        n=400,
        K=3,
        overlap=0.5,
        split="ionc" if args.design == "ionc" else "ionc",
        graph="er",
    )
    co, mv, c1g = best_c1_h2.c1(pr, seed=0)
    n_edges = int(((c1g != 0) | (c1g.T != 0)).sum() // 2)
    print(f"C1: рёбер {n_edges}, co shape {co.shape}")

    kernel = None
    if not args.skip_grasp:
        try:
            kernel = best_c1_h2.grasp_maxdet(pr)
            print("GRaSP max-det: ok")
        except Exception as e:  # noqa: BLE001
            print("GRaSP пропущен (нет Tetrad?):", e)

    if args.design == "chain":
        ep, base = best_c1_h2.h2_best(c1g, co, args.design, views=pr.views, kernel=kernel)
    else:
        stages = (list(range(pr.p)) if hasattr(pr, "stages") and pr.stages is not None else None)
        if stages is None:
            import numpy as np
            stages = np.arange(pr.p) % 4
        ep, base = best_c1_h2.h2_best(c1g, co, args.design, stages=stages, kernel=kernel)
    print(f"H2 basis={base}, directed+undirected edges={int(((ep != 0) | (ep.T != 0)).sum() // 2)}")
    print("OK")


if __name__ == "__main__":
    main()