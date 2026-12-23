"""Этап 16 НИР (21.11.2026): запуск Tetrad новее 7.6.8 (causal-cmd из Maven Central с зависимостями в tools/<папка>/lib).

Тот же разбор вывода, что baseline_bench.tetrad_run; отличие — запуск через -cp и главный класс CausalCmdApplication.
    TETRAD_LIB=/tools/causal-cmd-7.6.10/lib, TETRAD_JAVA=/tools/jdk-25.0.5.1+2-jre/bin/java  (по умолчанию)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

import baseline_bench as bb

LIB = os.environ.get("TETRAD_LIB", "/tools/causal-cmd-7.6.10/lib")
MAIN = "edu.pitt.dbmi.causal.cmd.CausalCmdApplication"
JAVA = os.environ.get("TETRAD_JAVA", "/tools/jdk-25.0.5.1+2-jre/bin/java")   # 7.6.10 собран под Java 25 (class 69)


def version():
    return os.path.basename(os.path.dirname(LIB))


def run(Ds, Vs, p, algorithm, extra, timeout=600, lib=None):
    lib = lib or LIB
    tmp = tempfile.mkdtemp(prefix="tetrad_")
    try:
        files = []
        for k, (D, V) in enumerate(zip(Ds, Vs)):
            fn = os.path.join(tmp, f"d{k}.txt")
            np.savetxt(fn, D, delimiter="\t", header="\t".join(f"X{v}" for v in V), comments="", fmt="%.6f")
            files.append(fn)
        cmd = [JAVA, "-Xmx900m", "-cp", os.path.join(lib, "*"), MAIN, "--algorithm", algorithm, *extra,
               "--data-type", "continuous", "--delimiter", "tab", "--dataset", ",".join(files),
               "--out", tmp, "--prefix", "g", "--skip-validation"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = os.path.join(tmp, "g_out.txt")
        txt = open(out).read() if os.path.exists(out) else ""
        if "Graph Edges:" not in txt:
            err = (r.stdout + r.stderr).strip().splitlines()
            raise RuntimeError(next((s for s in err if "Exception" in s), err[-1] if err else "нет вывода"))
        ep = np.zeros((p, p), int)
        block = txt.split("Graph Edges:")[1].split("\n\n")[0]
        mark = {"-": -1, ">": 1, "<": 1, "o": 2}
        for line in block.strip().splitlines():
            parts = line.split(". ", 1)[-1].split()
            if len(parts) < 3:
                continue
            a, e, b = int(parts[0][1:]), parts[1], int(parts[2][1:])
            ep[a, b] = mark[e[-1]]
            ep[b, a] = mark[e[0]]
        return ep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def boss_vote(Ds, Vs, p, seed, lib=None):
    """[ИСТ: BOSS — Andrews et al., NeurIPS 2023] по каждому датасету, sem-bic, затем голосование (как run_h16)."""
    eps = [bb.embed(run([bb.standardize(D)], [list(range(len(V)))], len(V), "boss",
                        ["--score", "sem-bic-score", "--seed", str(seed), "--numThreads", "1"], lib=lib), V, p)
           for D, V in zip(Ds, Vs)]
    return bb.vote_graphs(eps, Vs, p)


def fci_iod(Ds, Vs, p, lib=None):
    """[ИСТ: FCI-IOD — Tillman, Spirtes 2011; Tetrad] на всех датасетах сразу."""
    return run([bb.standardize(D) for D in Ds], Vs, p, "iod", ["--test", "fisher-z-test"], lib=lib)   # в 7.6.10 «fci-iod» переименован в «iod»


IOD8 = os.environ.get("TETRAD_IOD8", "/tools/iod-8.0.0")


def iod8(Ds, Vs, p, alpha=0.01, depth=-1, timeout=600):
    """[ИСТ: IOD — Tillman, Spirtes 2011; FciIod из tetrad-lib 8.0.0, тест Фишера] через tetrad_runner/IodRun.java
    (causal-cmd 8.0.0 в Maven Central нет; в 7.6.8 и 7.6.10 IOD падает — см. шапку IodRun.java)."""
    tmp = tempfile.mkdtemp(prefix="iod8_")
    try:
        files = []
        for k, (D, V) in enumerate(zip(Ds, Vs)):
            fn = os.path.join(tmp, f"d{k}.txt")
            np.savetxt(fn, bb.standardize(D), delimiter="\t", header="\t".join(f"X{v}" for v in V), comments="",
                       fmt="%.6f")
            files.append(fn)
        cmd = [JAVA, "-Xmx900m", "-cp", os.path.join(IOD8, "lib", "*") + ":" + os.path.join(IOD8, "classes"),
               "IodRun", str(alpha), str(depth), *files]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        txt = r.stdout
        if "Graph Edges:" not in txt:
            err = (r.stdout + r.stderr).strip().splitlines()
            raise RuntimeError(next((s for s in err if "Exception" in s), err[-1] if err else "нет вывода"))
        ep = np.zeros((p, p), int)
        block = txt.split("Graph Edges:")[1].split("\n\n")[0]
        mark = {"-": -1, ">": 1, "<": 1, "o": 2}
        for line in block.strip().splitlines():
            parts = line.split(". ", 1)[-1].split()
            if len(parts) < 3:
                continue
            a, e, b = int(parts[0][1:]), parts[1], int(parts[2][1:])
            ep[a, b] = mark[e[-1]]
            ep[b, a] = mark[e[0]]
        return ep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
