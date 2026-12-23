"""Этап 19 НИР (24.11.2026): «Мосты» на score-based поиске вместо PC.

Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение, [НЕ ПРОВЕРЕНО] — не сверено дословно.

Схема: ковариация по объединению переменных — EM по блокам пропусков (bridges18.em_trace; M-шаг glasso λ = 0.01, как в
«Мостах», или max-det — Ω = 0 у пар «никогда вместе», этап 18) → поиск по BIC на этой ковариации:
  - BOSS (Tetrad 7.6.10, sem-bic, вход — ковариационная матрица) [ИСТ: Andrews et al. 2023];
  - FGES и GRaSP (Tetrad 7.6.10) по той же ковариации; GES с разворотами (ges_fixed, этап 16) на псевдоданных с точно той же выборочной ковариацией [НАШЕ: приём;
    BIC гауссовой SEM зависит от данных только через ковариацию и n — Chickering 2002, Schwarz 1978].
Эффективный объём для BIC: n_eff = n одного сайта [НАШЕ: каждая переменная видна хотя бы в одном сайте; пары «вместе»
видны в 1–3 сайтах — берём консервативно наименьшее].
Многодатасетный score: IMaGES-ov (сумма BIC по датасетам, где видны узел и его родители; baseline_bench.images_overlap,
этап 2) [ИСТ: Ramsey et al. 2010 — IMaGES; разные колонки — НАШЕ, lite].
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

import bench_eval as be
import bridges18 as b18
import metrics17 as m17
import tetrad_new as tn


def em_cov(Ds, Vs, p, mstep="glasso", lam=b18.LAM0, iters=200, tol=1e-4):
    """Σ̂ (корреляция) по EM; до tol, не обрезая на 40 итерациях (вывод этапа 18)."""
    C, log, _, it = b18.em_trace(Ds, Vs, p, lam=0.0 if mstep == "maxdet" else lam, iters=iters, tol=tol, mstep=mstep)
    return C, it, int(sum(x["gl_fail"] for x in log))


def _to_cpdag(ep):
    """Выход BOSS — DAG; сравниваем с истинным CPDAG, поэтому берём CPDAG выданного DAG (как этап 17)."""
    D = m17.directed(ep)
    und = m17.skel(ep) & ~(D.astype(bool) | D.T.astype(bool))
    if not und.any() and not m17.has_directed_cycle(D):
        return be.cpdag_ep(D)
    return ep


def boss_cov(C, n_eff, seed=0, starts=1, timeout=600, algorithm="boss"):
    """BOSS Tetrad 7.6.10 по ковариационной матрице (--data-type covariance: первая строка — n, вторая — имена,
    далее полная матрица; нижний треугольник — тип lcovariance) [проверено запуском]."""
    p = C.shape[0]
    tmp = tempfile.mkdtemp(prefix="boss_cov_")
    try:
        fn = os.path.join(tmp, "cov.txt")
        with open(fn, "w") as f:
            f.write(f"{int(n_eff)}\n")
            f.write("\t".join(f"X{i}" for i in range(p)) + "\n")
            for i in range(p):
                f.write("\t".join(f"{C[i, j]:.10f}" for j in range(p)) + "\n")
        extra = ["--score", "sem-bic-score"]
        if algorithm in ("boss", "grasp"):
            extra += ["--seed", str(seed)]
        if algorithm == "grasp":
            extra += ["--test", "fisher-z-test"]       # GRaSP в causal-cmd требует тест (используется в части шагов)
        if algorithm == "boss":
            extra += ["--numThreads", "1"]
        if starts > 1:
            extra += ["--numStarts", str(starts)]
        cmd = [tn.JAVA, "-Xmx900m", "-cp", os.path.join(tn.LIB, "*"), tn.MAIN, "--algorithm", algorithm, *extra,
               "--data-type", "covariance", "--delimiter", "tab", "--dataset", fn, "--out", tmp, "--prefix", "g",
               "--skip-validation"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = os.path.join(tmp, "g_out.txt")
        txt = open(out).read() if os.path.exists(out) else ""
        if "Graph Edges:" not in txt:
            err = (r.stdout + r.stderr).strip().splitlines()
            raise RuntimeError(next((s for s in err if "Exception" in s), err[-1] if err else "нет вывода"))
        ep = np.zeros((p, p), int)
        mark = {"-": -1, ">": 1, "<": 1, "o": 2}
        for line in txt.split("Graph Edges:")[1].split("\n\n")[0].strip().splitlines():
            parts = line.split(". ", 1)[-1].split()
            if len(parts) < 3:
                continue
            a, e, b = int(parts[0][1:]), parts[1], int(parts[2][1:])
            ep[a, b] = mark[e[-1]]
            ep[b, a] = mark[e[0]]
        return _to_cpdag(ep)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fges_cov(C, n_eff, seed=0):
    """FGES Tetrad 7.6.10 (sem-bic) по ковариации [ИСТ: Ramsey et al. 2017, FGES — быстрая реализация GES Chickering 2002]."""
    return boss_cov(C, n_eff, seed, algorithm="fges")


def grasp_cov(C, n_eff, seed=0):
    """GRaSP Tetrad 7.6.10 (sem-bic) по ковариации [ИСТ: Lam, Andrews, Ramsey 2022]."""
    return boss_cov(C, n_eff, seed, algorithm="grasp")


def pseudo_data(C, n, seed=0):
    """Данные n×p с выборочной корреляцией ровно C (центрированные, sd = 1) [НАШЕ]."""
    p = C.shape[0]
    Z = np.random.default_rng(seed).standard_normal((n, p))
    Z -= Z.mean(0)
    Q, _ = np.linalg.qr(Z)                     # Qᵀ Q = I, столбцы ортогональны и центрированы
    L = np.linalg.cholesky(C + 1e-12 * np.eye(p))
    return Q * np.sqrt(n) @ L.T


def ges_cov(C, n_eff, seed=0):
    """GES с разворотами (этап 16) по BIC на псевдоданных с ковариацией C. Медленно: 116 с при n = 3000 и > 6 мин при
    n = 10 000 (score считается по строкам) — в прогоне этапа 19 вместо него FGES Tetrad по ковариации."""
    import ges_fixed as gf
    import nir_merge as nm
    X = pseudo_data(C, int(n_eff), seed)
    names = [f"X{i}" for i in range(C.shape[0])]
    with nm.quiet():
        g, _ = gf.ges_search_fixed(X, "local_score_BIC", names)
    return nm.result_to_endpoint_matrix(g, names)


def images_ov(Ds, Vs, p, max_parents=4):
    import baseline_bench as bb
    return bb.images_overlap(Ds, Vs, p, max_parents)
