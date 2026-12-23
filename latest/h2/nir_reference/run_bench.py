"""Этап 2 НИР: прогон существующих методов на бенчмарке (bench_gen + bench_eval). Результаты дописываются в CSV,
готовые (сценарий, seed) при повторном запуске пропускаются. У каждого метода — лимит времени; не уложился —
строка со статусом «не уложился», метрик нет.

    python run_bench.py [--workers 2] [--only base,overlap=0.25]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import baseline_bench as bb       # noqa: E402  методы (lite, whydra, Tetrad, causal-learn)
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import nir_merge as nm            # noqa: E402

OUT = os.path.join(HERE, "результаты бенчмарка")

# Сценарии: основная точка (BASE в bench_gen) и отклонения по одному фактору. Источник каждого значения — в
# bench_gen.BASE и в «2026-11-10 бенчмарк для НИР.md». Повторы: 50 в основной точке [ИСТ: Li 2026 — 50 графов];
# 20 в вариациях [ИСТ: LinADMG — 20 сидов; меньше, чем 100 у CD-NOD/ION-C, — НАШЕ, из-за времени: ~1–2 мин на повтор];
# 10 при p = 100 [НАШЕ, по времени].
SCENARIOS = {
    "base": ({}, 50),
    "overlap=0.25": (dict(overlap=0.25), 20), "overlap=0.75": (dict(overlap=0.75), 20),     # ION-C §4
    "K=2": (dict(K=2), 20), "K=4": (dict(K=4), 20),                                          # ION-C §4 (S)
    "split=core": (dict(split="core"), 20),                                                  # fedCI-IOD, Li 2026
    "n=500": (dict(n=500), 20), "n=5000": (dict(n=5000), 20),                                # JCI / LinADMG
    "rows=shift-only": (dict(mech_frac=0.0), 20),                                            # fedCI-IOD, LinADMG
    "rows=mech0.3": (dict(mech_frac=0.3), 20),                                               # ICP / CD-NOD
    "rows=perfect": (dict(perfect=1), 20),                                                   # JCI §5.2
    "rows=cohort-edges": (dict(cohort_edges=5), 20),                                         # Li 2026
    "noise=nongauss": (dict(noise="nongauss"), 20),                                          # LinADMG §7
    "func=nonlinear": (dict(func="nonlinear"), 20),                                          # CD-NOD §8.1.1
    "degree=4": (dict(degree=4.0), 20),                                                      # ICP §7.1
    "graph=sf": (dict(graph="sf"), 20),                                                      # Reisach 2021
    "latent=3": (dict(latent=3), 20),                                                        # fedCI-IOD
    "p=100": (dict(p=100), 10),                                                              # JCI §5.6
}
LIMIT = 600            # с на метод [НАШЕ; ION-C §4 — 4 ч, но у нас 360 задач и 2 CPU]
CDNOD_SEEDS = 5        # CD-NOD только на 5 seed основной точки: при p = 60 не уложился в 30 мин (замер 10.11)


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def timed(fn, limit=LIMIT):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit)
    t0 = time.time()
    try:
        return fn(), "ok", time.time() - t0
    except Timeout:
        return None, f"не уложился в {limit} с", time.time() - t0
    except Exception as e:                                   # noqa: BLE001
        return None, f"сбой: {type(e).__name__}: {e}"[:200], time.time() - t0
    finally:
        signal.alarm(0)


def run_one(args):
    name, over, seed = args
    try:
        pr = bg.make_problem(seed, **over)
        p = pr.p
        T, is_mag = be.truth(pr)
        co = bb.co_observed(pr.views, p)
        diag = dict(scenario=name, seed=seed, p=p, K=len(pr.views), truth="MAG" if is_mag else "CPDAG",
                    true_edges=int((T != 0).sum() // 2), pairs_never=int(((~co).sum() - p) // 2),
                    varsort=be.varsortability(pr.adj[:p, :p], pr.full[0]),
                    r2sort=be.r2_sortability(pr.adj[:p, :p], pr.full[0]))
        rows, chg = [], []

        def add(method, impl, fn, limit=LIMIT, evaluate=True):
            out, status, dt = timed(fn, limit)
            ep = (out[0] if isinstance(out, tuple) else out) if evaluate else None
            r = dict(diag, method=method, impl=impl, status=status, time_s=round(dt, 2))
            if ep is not None:
                r.update(be.graph_metrics(T, np.asarray(ep), co))
            rows.append(r)
            return out

        eps = add("локальные PC (время)", "WHYDRA", lambda: bb.local_pcs(pr.data, pr.views, p), evaluate=False)
        add("oracle: PC на полных данных", "WHYDRA", lambda: nm.pc(np.vstack([bb.standardize(F) for F in pr.full])))
        if eps is not None:
            sc = [be.graph_metrics(T, e, co)["adj_f1"] for e in eps]
            best = int(np.argmax(sc))
            rows.append(dict(diag, method="нижняя: лучший одиночный датасет", impl="WHYDRA", status="ok", time_s=None,
                             **be.graph_metrics(T, eps[best], co)))
            add("✘ объединение графов", "LITE", lambda: bb.union_graphs(eps, pr.views, p))
            add("голосование", "LITE", lambda: bb.vote_graphs(eps, pr.views, p))
            add("consensus (Lang)", "LITE", lambda: bb.consensus_lang(eps, pr.views, p))
        add("✘ склейка с пропусками", "LITE+WHYDRA PC", lambda: bb.pool_pairwise(pr.data, pr.views, p, seed))
        iod = add("IOD-lite (Фишер)", "LITE", lambda: bb.iod_lite(pr.data, pr.views, p))
        add("IMaGES-ov (суммарный BIC)", "LITE+WHYDRA GES", lambda: bb.images_overlap(pr.data, pr.views, p, 4))
        if bb.tetrad_available():
            add("IMaGES Tetrad (общие колонки)", "TETRAD", lambda: bb.tetrad_images_common(pr.data, pr.views, p)[0])
        if name == "base" and seed < CDNOD_SEEDS:
            add("CD-NOD (склейка + индекс, mv_fisherz)", "CAUSAL-LEARN", lambda: bb.cdnod_pool(pr.data, pr.views, p))

        # изменённые механизмы [ИСТ: CD-NOD табл. 2 — P/R/F1 обнаружения изменённых модулей]
        if pr.changed.any() and iod is not None:
            dag = nm.extend_to_dag(iod[0])
            for mname, fn in [("ORION-lite (граф IOD-lite)", lambda: bb.orion_lite(pr.data, pr.views, p, dag)),
                              ("ORION-lite (истинный граф)", lambda: bb.orion_lite(pr.data, pr.views, p, pr.adj[:p, :p])),
                              ("✘ разница локальных графов", lambda: (bb.diff_local(eps, iod[0]), None))]:
                out, status, dt = timed(fn)
                r = dict(diag, method=mname, impl="LITE", status=status, time_s=round(dt, 2))
                if out is not None:
                    fl, ev = out
                    obs = np.zeros_like(pr.changed)
                    for k, V in enumerate(pr.views):
                        obs[k, V] = True
                    r.update(be.changed_metrics(pr.changed & obs, fl & obs, obs))
                    if ev is not None:
                        r["evaluable_share"] = float((ev & obs).sum() / obs.sum())
                chg.append(r)
        return name, seed, rows, chg, None
    except Exception:                                        # noqa: BLE001
        return name, seed, [], [], traceback.format_exc()[-1500:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    f_g, f_c = os.path.join(OUT, "graph.csv"), os.path.join(OUT, "changes.csv")
    done = set(zip(*[pd.read_csv(f_g)[c] for c in ("scenario", "seed")])) if os.path.exists(f_g) else set()
    names = [s for s in a.only.split(",") if s] or list(SCENARIOS)
    jobs = [(n, SCENARIOS[n][0], s) for n in names for s in range(SCENARIOS[n][1]) if (n, s) not in done]
    print(f"задач {len(jobs)}, готово {len(done)}, Tetrad: {bb.tetrad_available()}", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=5) as pool:
        for k, (name, seed, rows, chg, err) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            if err:
                print(f"СБОЙ {name} seed={seed}: {err}", flush=True)
                continue
            for f, rr in ((f_g, rows), (f_c, chg)):
                if rr:
                    pd.DataFrame(rr).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
            print(f"[{k}/{len(jobs)}] {name} seed={seed} — {(time.time() - t0) / 60:.0f} мин", flush=True)


if __name__ == "__main__":
    main()
