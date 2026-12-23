"""Этап 11 НИР (18.11.2026): совершенно другой подход — не «Мосты» (без EM-glasso по блокам пропусков + PC и без
признаков/стекинга поверх них). 11 гипотез, отбор «вытягиванием» (stage-gate). Всё ниже записано ДО прогона.

Гипотезы [источник; НАШЕ — своё решение]:
  H1  glasso по каждому датасету + голосование рёбер — Friedman, Hastie, Tibshirani 2008 (Biostatistics);
      соседство по датасетам — Meinshausen & Bühlmann 2006 (Ann. Stat.); голосование — Learn & Vote [НАШЕ: связка].
  H2  stability selection по подвыборкам строк каждого датасета, затем голосование — Meinshausen & Bühlmann 2010
      (JRSS B).
  H3  supervised causal learning: классификатор пар по статистикам датасетов (не «Мосты»), обучен на синтетике
      бенчмарка (seed обучения 1006+) — Ke et al. 2023 (ICLR, «Learning to induce causal structure»); идея
      амортизации — Lorch et al. 2022 (AVICI, NeurIPS). Модель — логистическая [НАШЕ: признаки и порог].
  H4  общий линейный SEM по блокам колонок со стартом из графа IOD-lite (план этапа 7, «не проверено») —
      NOTEARS (Zheng 2018) + GOLEM-NV (Ng 2020); старт из графа — НАШЕ.
  H5  локально-глобальное обучение: марковские одеяла по датасетам (glasso), тест X⊥Y | MB по всем датасетам —
      Gao & Ji 2017 (ICML, «Local-to-global Bayesian network structure learning»); Grow-Shrink — Margaritis &
      Thrun 1999.
  H6  ориентации по изменению механизмов (индекс домена как в CD-NOD, без склейки): узел с изменённым механизмом —
      ребёнок — Zhang et al. 2017 (IJCAI) / Huang et al. 2020 (JMLR, CD-NOD); поверх скелета IOD-lite.
  H7  ориентации по R²-сортировке — Reisach, Seiler, Weichwald 2023 (NeurIPS, «A scale-invariant sorting
      criterion…»). ВНИМАНИЕ: использует артефакт симуляции, проверка — для понимания стенда.
  H8  рёбра «никогда вместе» по сходству профилей корреляций через общие переменные (идея сопоставления
      структур, Gromov-Wasserstein — Mémoli 2011; Peyré, Cuturi, Solomon 2016 ICML) поверх IOD-lite [НАШЕ: правило].
  H9  нелинейный тест независимости RCIT (случайные признаки Фурье) в IOD-lite — Strobl, Zhang, Visweswaran 2019
      (J. Causal Inference).
  H10 множественная импутация + PC (правило Рубина) — Witte, Foraita, Didelez 2022 (Stat. Med., «Multiple
      imputation and test-wise deletion for causal discovery with incomplete cohort data»).
  H11 голосование локальных GES вместо локальных PC — GES: Chickering 2002 (JMLR); голосование — Learn & Vote.
  Не запускались (нет пакетов в образе: torch/jax, нет весов): AVICI как есть, DiBS/BCD-nets, TabPFN-CI.

Стадии и пороги перехода (зафиксированы до прогона; тестовые seed — 0–49 / 0–19 / 0–9 — в отборе не участвуют):
  S1  малый тест: сценарии base, rows=mech0.3, func=nonlinear × seed 1000–1002 (9 задач); эталоны на тех же
      задачах — IOD-lite, голосование, «Мосты++ (логит)» (лидер этапа 10). Лимит 300 с на метод.
      Потенциал (любое из):
        (a) средний Δ adj_f1_never к лидеру ≥ +0.01;
        (b) средний Δ adj F1 к лидеру ≥ +0.005;
        (c) для методов-ориентаций (H6, H7): средний Δ arrow F1 к своему скелету (IOD-lite) ≥ +0.02.
      Метод, не уложившийся в лимит хотя бы в 3 задачах из 9, отсекается как непрактичный.
  S2  расширенный подбор: 18 сценариев × seed 1000–1005 (108 задач). Переход в S3, если по тому же признаку, что
      дал потенциал: средний по сценариям Δ > 0, Δ > 0 в ≥ 10 из 18 сценариев и ни в одном сценарии средний Δ adj F1
      к лидеру не ниже −0.02 (для (a), (b)); для (c) — Δ arrow F1 к IOD-lite > +0.01 в ≥ 12 из 18 сценариев.
  S3  тест: 380 задач бенчмарка, ложные рёбра (seed 2000–2019), полусинтетика этапа 6; Уилкоксон + Холм.
  Модели H3 и порог H8 обучаются на seed 1006–1008 (S1-сценарии для S1, все 18 — перед S2).

    python run_h11.py --stage s1|gate1|train2|s2|gate2|s3main|s3fp|s3semi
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
import warnings

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
warnings.filterwarnings("ignore")
import baseline_bench as bb       # noqa: E402
import bench_eval as be           # noqa: E402
import bench_gen as bg            # noqa: E402
import bridges2 as b2             # noqa: E402
import nir_merge as nm            # noqa: E402
from run_bench import SCENARIOS, timed   # noqa: E402

OUT = os.path.join(HERE, "результаты этапа 11")
LIMIT = 300
S1_SCEN, S1_SEEDS, TRAIN_SEEDS = ["base", "rows=mech0.3", "func=nonlinear"], [1000, 1001, 1002], [1006, 1007, 1008]
S2_SEEDS = list(range(1000, 1006))
REFS = ["IOD-lite", "голосование", "мосты++ (логит)"]
LEADER = "мосты++ (логит)"
HYP = {"H1": "glasso по датасетам + голосование", "H2": "stability selection + голосование",
       "H3": "SCL — классификатор пар", "H4": "SEM по блокам, старт из IOD-lite",
       "H5": "локально-глобальное (MB-тесты)", "H6": "IOD-lite + ориентации по изменению механизмов",
       "H7": "IOD-lite + ориентации по R²-сортировке", "H8": "IOD-lite + рёбра по профилям корреляций",
       "H9": "IOD-lite с тестом RCIT", "H10": "множественная импутация + PC", "H11": "голосование локальных GES"}
ORIENT = {"H6", "H7"}
PC_THR = 0.08      # |частная r| glasso ≥ 0.08 ≈ критическое значение Фишера при n = 1000, α ≈ 0.01 [НАШЕ]
GM = list(be.graph_metrics(np.zeros((3, 3), int), np.zeros((3, 3), int), np.ones((3, 3), bool)).keys())
COLS = ["stage", "scenario", "seed", "p", "method", "status", "time_s"] + GM


def skel(ep):
    return (ep != 0) | (ep.T != 0)


def sym_ep(S):
    return np.where(S | S.T, -1, 0)


# --------------------------------------------------------------------------- общий контекст задачи
class Ctx:
    def __init__(self, Ds, Vs, p):
        self.Ds, self.Vs, self.p = Ds, Vs, p
        self.Z = [bb.standardize(D) for D in Ds]
        self.co = bb.co_observed(Vs, p)
        self.cnt = np.zeros((p, p))
        for V in Vs:
            self.cnt[np.ix_(V, V)] += 1
        np.fill_diagonal(self.cnt, 0)
        self.eps = bb.local_pcs(Ds, Vs, p)
        self.vote = bb.vote_graphs(self.eps, Vs, p)
        self.iod = bb.iod_lite(Ds, Vs, p)[0]
        self.C = [np.corrcoef(Z, rowvar=False) for Z in self.Z]
        self._gl = None

    def glasso(self):
        """Частные корреляции по каждому датасету (graphical lasso, α = 0.05) — вложены в p×p."""
        if self._gl is None:
            from sklearn.covariance import graphical_lasso
            out = []
            for C, V in zip(self.C, self.Vs):
                for a in (0.05, 0.1, 0.2):
                    try:
                        _, P = graphical_lasso(C, alpha=a, max_iter=200)
                        break
                    except Exception:                    # noqa: BLE001
                        P = np.linalg.pinv(C)
                d = np.sqrt(np.abs(np.diag(P)))
                R = -P / np.outer(d, d)
                np.fill_diagonal(R, 0)
                M = np.zeros((self.p, self.p))
                M[np.ix_(V, V)] = R
                out.append(M)
            self._gl = out
        return self._gl

    def mean_corr(self):
        S, W = np.zeros((self.p, self.p)), np.zeros((self.p, self.p))
        for C, V in zip(self.C, self.Vs):
            S[np.ix_(V, V)] += C
            W[np.ix_(V, V)] += 1
        return np.where(W > 0, S / np.maximum(W, 1), 0.0)


def vote_skel(edge_sets, ctx, thr=0.5):
    hits = sum(e.astype(float) for e in edge_sets)
    return (ctx.cnt > 0) & (hits / np.maximum(ctx.cnt, 1) >= thr)


def orient_vote(S, ctx):
    return b2.reorient(sym_ep(S), ctx.vote)


# --------------------------------------------------------------------------- гипотезы
def h1(ctx):
    return orient_vote(vote_skel([np.abs(R) > PC_THR for R in ctx.glasso()], ctx), ctx)


def h2(ctx, B=20, keep=0.7, seed=0):
    from sklearn.covariance import graphical_lasso
    rng = np.random.default_rng(seed)
    stable = []
    for Z, V in zip(ctx.Z, ctx.Vs):
        F = np.zeros((len(V), len(V)))
        for _ in range(B):
            idx = rng.choice(len(Z), len(Z) // 2, replace=False)
            C = np.corrcoef(Z[idx], rowvar=False)
            try:
                _, P = graphical_lasso(C, alpha=0.05, max_iter=100)
            except Exception:                            # noqa: BLE001
                continue
            d = np.sqrt(np.abs(np.diag(P)))
            F += (np.abs(P / np.outer(d, d)) > PC_THR) / B
        M = np.zeros((ctx.p, ctx.p), bool)
        M[np.ix_(V, V)] = F >= keep
        np.fill_diagonal(M, False)
        stable.append(M)
    return orient_vote(vote_skel(stable, ctx), ctx)


def pair_features(ctx):
    """Признаки пар для H3 (без «Мостов»): по датасетам — |r|, |частная r| glasso, голосование PC; IOD-lite;
    для любых пар — двухшаговые связи через общие переменные и общие соседи."""
    p = ctx.p
    GL = ctx.glasso()
    pc_max = np.max([np.abs(R) for R in GL], axis=0)
    pc_mean = sum(np.abs(R) for R in GL) / np.maximum(ctx.cnt, 1)
    MC = np.abs(ctx.mean_corr())
    vote_hits = sum(nm.ep_skeleton(e).astype(float) for e in ctx.eps) / np.maximum(ctx.cnt, 1)
    I = skel(ctx.iod).astype(int)
    Vt = skel(ctx.vote).astype(int)
    Gl = (pc_max > 1e-6).astype(int)
    iu = np.triu_indices(p, 1)
    P2c = np.zeros((p, p)); P2p = np.zeros((p, p))
    for i in range(p):
        P2c[i] = (MC[i][None, :] * MC).max(1)
        P2p[i] = (pc_max[i][None, :] * pc_max).max(1)
    F = pd.DataFrame(dict(i=iu[0], j=iu[1], co=ctx.co[iu].astype(int), nco=ctx.cnt[iu], absr=MC[iu],
                          pcmax=pc_max[iu], pcmean=pc_mean[iu], vote=vote_hits[iu], iod=I[iu], votee=Vt[iu],
                          p2c=P2c[iu], p2p=P2p[iu], cn_iod=(I @ I)[iu], cn_vote=(Vt @ Vt)[iu], cn_gl=(Gl @ Gl)[iu],
                          deg=(I.sum(1)[iu[0]] + I.sum(1)[iu[1]]), sim=profile_sim(ctx)[iu]))
    return F


H3_FEATS = ["co", "nco", "absr", "pcmax", "pcmean", "vote", "iod", "votee", "p2c", "p2p", "cn_iod", "cn_vote", "cn_gl",
            "deg", "sim"]


def h3(ctx, model):
    F = pair_features(ctx)
    pr = model["clf"].predict_proba(F[H3_FEATS].values)[:, 1]
    S = np.zeros((ctx.p, ctx.p), bool)
    m = pr >= model["thr"]
    S[F.i.values[m], F.j.values[m]] = True
    return orient_vote(S | S.T, ctx)


def h4(ctx):
    import sem_merge as sm
    W0 = np.zeros((ctx.p, ctx.p))
    MC = ctx.mean_corr()
    for i in range(ctx.p):
        for j in range(ctx.p):
            if ctx.iod[i, j] == 1 and ctx.iod[j, i] == -1:          # i → j
                W0[i, j] = 0.3 * np.sign(MC[i, j] or 1)
            elif ctx.iod[i, j] == -1 and ctx.iod[j, i] == -1 and i < j:
                W0[i, j] = 0.3 * np.sign(MC[i, j] or 1)
    _, Wt, _ = sm.fit(ctx.Ds, ctx.Vs, ctx.p, lam=0.02, w_thr=0.3, max_outer=8, W0=W0)
    return sm.dag_ep(Wt)


def h5(ctx, alpha=0.01):
    GL = ctx.glasso()
    p = ctx.p
    MB = [[set(np.flatnonzero(np.abs(R[v]) > PC_THR)) for v in range(p)] for R in GL]
    S = np.zeros((p, p), bool)
    for x in range(p):
        for y in range(x + 1, p):
            if not ctx.co[x, y]:
                continue
            ps = []
            for k, (C, V) in enumerate(zip(ctx.C, ctx.Vs)):
                loc = {v: a for a, v in enumerate(V)}
                if x not in loc or y not in loc:
                    continue
                cond = sorted((MB[k][x] | MB[k][y]) - {x, y})
                idx = [loc[x], loc[y]] + [loc[c] for c in cond]
                P = np.linalg.pinv(C[np.ix_(idx, idx)])
                r = np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999)
                n = len(ctx.Z[k])
                z = np.arctanh(r) * np.sqrt(max(n - len(cond) - 3, 1))
                ps.append(2 * stats.norm.sf(abs(z)))
            if ps and stats.chi2.sf(-2 * np.sum(np.log(np.clip(ps, 1e-300, 1))), 2 * len(ps)) < alpha:
                S[x, y] = S[y, x] = True
    return orient_vote(S, ctx)


def mech_change(ctx, nbrs, j):
    """p-значение изменения механизма j по парам датасетов: регрессия j на общих соседях, сравнение
    коэффициентов и остаточной дисперсии (Chow) — минимум с поправкой Бонферрони."""
    ps = []
    K = len(ctx.Vs)
    for a in range(K):
        for b in range(a + 1, K):
            Va, Vb = ctx.Vs[a], ctx.Vs[b]
            if j not in Va or j not in Vb:
                continue
            S = [v for v in nbrs if v in Va and v in Vb]
            la, lb = {v: i for i, v in enumerate(Va)}, {v: i for i, v in enumerate(Vb)}
            Xa = np.c_[np.ones(len(ctx.Z[a])), ctx.Z[a][:, [la[v] for v in S]]]
            Xb = np.c_[np.ones(len(ctx.Z[b])), ctx.Z[b][:, [lb[v] for v in S]]]
            ya, yb = ctx.Z[a][:, la[j]], ctx.Z[b][:, lb[j]]
            X, y = np.r_[Xa, Xb], np.r_[ya, yb]
            rss_p = np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)
            rss_s = sum(np.sum((yy - XX @ np.linalg.lstsq(XX, yy, rcond=None)[0]) ** 2) for XX, yy in ((Xa, ya), (Xb, yb)))
            k, n = X.shape[1], len(y)
            Fst = ((rss_p - rss_s) / k) / (rss_s / (n - 2 * k))
            ps.append(stats.f.sf(Fst, k, n - 2 * k))
    return min(1.0, min(ps) * len(ps)) if ps else 1.0


def h6(ctx):
    ep = ctx.iod.copy()
    E = skel(ep)
    pv = np.array([mech_change(ctx, list(np.flatnonzero(E[j])), j) for j in range(ctx.p)])
    for i in range(ctx.p):
        for j in range(i + 1, ctx.p):
            if ep[i, j] == -1 and ep[j, i] == -1:
                if pv[j] < 0.01 and pv[i] > 0.2:
                    ep[i, j], ep[j, i] = 1, -1                 # i → j (метка у j — стрелка)
                elif pv[i] < 0.01 and pv[j] > 0.2:
                    ep[j, i], ep[i, j] = 1, -1
    return bb.meek(ep)


def r2(ctx):
    S, W = np.zeros(ctx.p), np.zeros(ctx.p)
    for C, V in zip(ctx.C, ctx.Vs):
        P = np.linalg.pinv(C)
        S[V] += 1 - 1 / np.diag(P)
        W[V] += 1
    return S / np.maximum(W, 1)


def h7(ctx):
    ep = ctx.iod.copy()
    R2 = r2(ctx)
    for i in range(ctx.p):
        for j in range(i + 1, ctx.p):
            if ep[i, j] == -1 and ep[j, i] == -1:
                a, b = (i, j) if R2[i] < R2[j] else (j, i)
                ep[a, b], ep[b, a] = 1, -1                     # a → b
    return bb.meek(ep)


def profile_sim(ctx, min_common=3):
    MC = ctx.mean_corr()
    co = ctx.co
    p = ctx.p
    out = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            if co[i, j]:
                continue
            c = np.flatnonzero(co[i] & co[j])
            c = c[(c != i) & (c != j)]
            if len(c) < min_common:
                continue
            a, b = MC[i, c], MC[j, c]
            den = np.linalg.norm(a) * np.linalg.norm(b)
            out[i, j] = out[j, i] = abs(a @ b) / den if den > 0 else 0
    return out


def h8(ctx, tau):
    ep = ctx.iod.copy()
    S = profile_sim(ctx) >= tau
    ep[S & (ep == 0) & (ep.T == 0)] = -1
    return ep


class RCIT(bb.MultiCI):
    """Тест X⊥Y|S по случайным признакам Фурье (RCIT, Strobl et al. 2019, упрощённо): остатки RFF(X) и RFF(Y)
    после регрессии на [1, S, RFF(S)], статистика n·Σ r² ~ χ²(dx·dy); p-значения датасетов — Фишером."""
    def __init__(self, Ds, Vs, dx=5, ds=20, seed=0):
        super().__init__(Ds, Vs, "fisher")
        self.Z = [bb.standardize(D) for D in Ds]
        rng = np.random.default_rng(seed)
        self.wx, self.bx = rng.normal(size=dx), rng.uniform(0, 2 * np.pi, dx)
        self.ds, self.rng = ds, rng
        self._ws = {}

    def _rff1(self, v):
        return np.sqrt(2) * np.cos(np.outer(v, self.wx) + self.bx)

    def pval(self, x, y, S):
        ps = []
        for Z, l in zip(self.Z, self.loc):
            if x not in l or y not in l or any(s not in l for s in S):
                continue
            n = len(Z)
            fx, fy = self._rff1(Z[:, l[x]]), self._rff1(Z[:, l[y]])
            if S:
                Xs = Z[:, [l[s] for s in S]]
                key = len(S)
                if key not in self._ws:
                    self._ws[key] = (self.rng.normal(size=(key, self.ds)), self.rng.uniform(0, 2 * np.pi, self.ds))
                Wm, bm = self._ws[key]
                H = np.c_[np.ones(n), Xs, np.sqrt(2) * np.cos(Xs @ Wm + bm)]
                beta = np.linalg.lstsq(H, np.c_[fx, fy], rcond=None)[0]
                R = np.c_[fx, fy] - H @ beta
                fx, fy = R[:, :fx.shape[1]], R[:, fx.shape[1]:]
            fx = (fx - fx.mean(0)) / (fx.std(0) + 1e-12)
            fy = (fy - fy.mean(0)) / (fy.std(0) + 1e-12)
            r = (fx.T @ fy) / n
            ps.append(stats.chi2.sf(n * np.sum(r ** 2), r.size))
        if not ps:
            return None
        self.calls += 1
        return float(stats.chi2.sf(-2 * np.sum(np.log(np.clip(ps, 1e-300, 1))), 2 * len(ps)))


def h9(ctx):
    orig = bb.MultiCI
    try:
        bb.MultiCI = lambda Ds, Vs, combine="fisher": RCIT(Ds, Vs)
        return bb.iod_lite(ctx.Ds, ctx.Vs, ctx.p)[0]
    finally:
        bb.MultiCI = orig


class RubinCI(bb.MultiCI):
    """Тест по M импутированным полным выборкам: z-статистики Фишера усредняются (правило Рубина без
    межимпутационной дисперсии — упрощение, тест чуть либеральнее)."""
    def pval(self, x, y, S):
        zs = []
        for C, n, l in zip(self.C, self.n, self.loc):
            idx = [l[x], l[y]] + [l[s] for s in S]
            P = np.linalg.pinv(C[np.ix_(idx, idx)])
            r = np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999)
            zs.append(np.arctanh(r) * np.sqrt(max(n - len(S) - 3, 1)))
        self.calls += 1
        return float(2 * stats.norm.sf(abs(np.mean(zs))))


def h10(ctx, M=5):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    p = ctx.p
    X = np.full((sum(len(Z) for Z in ctx.Z), p), np.nan)
    r = 0
    for Z, V in zip(ctx.Z, ctx.Vs):
        X[r:r + len(Z), V] = Z
        r += len(Z)
    imps = [IterativeImputer(sample_posterior=True, max_iter=5, random_state=m).fit_transform(X) for m in range(M)]
    allV = [np.arange(p)] * M
    orig = bb.MultiCI
    try:
        bb.MultiCI = lambda Ds, Vs, combine="fisher": RubinCI(Ds, Vs)
        return bb.iod_lite(imps, allV, p)[0]
    finally:
        bb.MultiCI = orig


def h11(ctx):
    eps = [bb.embed(nm.ges(D), V, ctx.p) for D, V in zip(ctx.Ds, ctx.Vs)]
    return bb.vote_graphs(eps, ctx.Vs, ctx.p)


# --------------------------------------------------------------------------- лидер этапа 10
def leader(Ds, Vs, p, seed, name):
    import run_h10 as h10m
    co, Dn, mv, mvn = h10m.graphs(Ds, Vs, p)
    F = h10m.features10(Ds, Vs, p, mv, Dn, seed).assign(scenario=name, seed=seed)
    if not len(F):
        return mv
    models = pickle.load(open(os.path.join(HERE, "результаты этапа 10", "models.pkl"), "rb"))
    P = h10m.predict(models, F)
    return h10m.add(mv, F, P["M2"] >= h10m.CAL9["thr"])


# --------------------------------------------------------------------------- прогон задач
def load_aux():
    aux = {}
    f = os.path.join(OUT, "aux.pkl")
    if os.path.exists(f):
        aux = pickle.load(open(f, "rb"))
    return aux


def methods_for(hyps, aux):
    fns = {"H1": h1, "H2": h2, "H4": h4, "H5": h5, "H6": h6, "H7": h7, "H9": h9, "H10": h10, "H11": h11}
    if "H3" in aux:
        fns["H3"] = lambda c: h3(c, aux["H3"])
    if "H8" in aux:
        fns["H8"] = lambda c: h8(c, aux["H8"])
    return {h: fns[h] for h in hyps if h in fns}


def problem(kind, name, seed):
    if kind == "bench":
        return bg.make_problem(seed, **SCENARIOS[name][0])
    import run_h4 as h4m
    return h4m.problem(name, seed)


def job(args):
    stage, kind, name, seed, hyps, refs = args
    try:
        aux = load_aux()
        pr = problem(kind, name, seed)
        p, Ds, Vs = pr.p, pr.data, pr.views
        T, _ = be.truth(pr)
        ctx = Ctx(Ds, Vs, p)
        rows = []

        def put(m, fn):
            out, status, dt = timed(fn, LIMIT)
            r = dict(stage=stage, scenario=name, seed=seed, p=p, method=m, status=status, time_s=round(dt, 1))
            if out is not None:
                r.update(be.graph_metrics(T, out, ctx.co))
            rows.append(r)
        if "IOD-lite" in refs:
            put("IOD-lite", lambda: ctx.iod)
        if "голосование" in refs:
            put("голосование", lambda: ctx.vote)
        if LEADER in refs:
            put(LEADER, lambda: leader(Ds, Vs, p, seed, name))
        for h, fn in methods_for(hyps, aux).items():
            put(h, lambda fn=fn: fn(ctx))
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{name} {seed}: " + traceback.format_exc()[-1500:]


def train_job(args):
    """Признаки H3 и сходства H8 на seed обучения."""
    name, seed = args
    try:
        pr = bg.make_problem(seed, **SCENARIOS[name][0])
        p, Ds, Vs = pr.p, pr.data, pr.views
        T, _ = be.truth(pr)
        ctx = Ctx(Ds, Vs, p)
        F = pair_features(ctx)
        Ts = skel(T)
        F["true"] = Ts[F.i.values, F.j.values].astype(int)
        F["scenario"], F["seed"] = name, seed
        return F, None
    except Exception:                                    # noqa: BLE001
        return None, f"{name} {seed}: " + traceback.format_exc()[-1500:]


def f1(tp, e, t):
    pr = tp / e if e else (1.0 if t == 0 else 0.0)
    rc = tp / t if t else 1.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def fit_aux(F):
    """H3: логистическая модель, порог — максимум среднего adj F1 по задачам обучения; H8: порог сходства —
    максимум среднего F1 «никогда вместе» при добавлении к IOD-lite (по задачам обучения)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(F[H3_FEATS].values, F.true.values)
    pr = clf.predict_proba(F[H3_FEATS].values)[:, 1]
    best = (-1, 0.5)
    for thr in np.arange(0.1, 0.71, 0.05):
        s = F.assign(pred=pr >= thr).groupby(["scenario", "seed"]).apply(
            lambda g: f1(int((g.pred & (g.true == 1)).sum()), int(g.pred.sum()), int(g.true.sum()))).mean()
        best = max(best, (s, float(thr)))
    nev = F[F.co == 0]
    best8 = (-1, 0.99)
    for tau in np.arange(0.5, 1.0, 0.02):
        s = nev.assign(pred=nev.sim >= tau).groupby(["scenario", "seed"]).apply(
            lambda g: f1(int((g.pred & (g.true == 1)).sum()), int(g.pred.sum()), int(g.true.sum()))).mean()
        best8 = max(best8, (s, float(tau)))
    return {"H3": {"clf": clf, "thr": best[1], "train_f1": best[0]}, "H8": best8[1], "H8_train_never_f1": best8[0]}


# --------------------------------------------------------------------------- отбор
def deltas(D):
    piv = D[D.status == "ok"].pivot_table(index=["scenario", "seed"], columns="method",
                                          values=["adj_f1_never", "adj_f1", "arrow_f1"])
    return piv


def gate1():
    D = pd.read_csv(os.path.join(OUT, "s1.csv"))
    out = {}
    for h in HYP:
        g = D[D.method == h]
        if g.empty:
            out[h] = dict(potential=False, why="не запускалась"); continue
        n_to = int((g.status != "ok").sum())
        m = D[D.status == "ok"].pivot_table(index=["scenario", "seed"], columns="method",
                                             values=["adj_f1_never", "adj_f1", "arrow_f1"])
        dn = (m["adj_f1_never"][h] - m["adj_f1_never"][LEADER]).mean()
        df = (m["adj_f1"][h] - m["adj_f1"][LEADER]).mean()
        da = (m["arrow_f1"][h] - m["arrow_f1"]["IOD-lite"]).mean()
        crit = []
        if dn >= 0.01: crit.append("a")
        if df >= 0.005: crit.append("b")
        if h in ORIENT and da >= 0.02: crit.append("c")
        pot = bool(crit) and n_to < 3
        out[h] = dict(potential=pot, crit=crit, d_never_vs_leader=round(float(dn), 4), d_adjf1_vs_leader=round(float(df), 4),
                      d_arrow_vs_iod=round(float(da), 4), timeouts=n_to,
                      time_s=round(float(g.time_s.mean()), 1),
                      why=("потенциал: " + ",".join(crit)) if pot else (f"не уложился в лимит в {n_to} задачах" if n_to >= 3 else "нет потенциала по (a)–(c)"))
    json.dump(out, open(os.path.join(OUT, "gate1.json"), "w"), ensure_ascii=False, indent=1)
    print(pd.DataFrame(out).T.to_string())


def gate2():
    D = pd.read_csv(os.path.join(OUT, "s2.csv"))
    g1 = json.load(open(os.path.join(OUT, "gate1.json")))
    m = D[D.status == "ok"].pivot_table(index=["scenario", "seed"], columns="method",
                                         values=["adj_f1_never", "adj_f1", "arrow_f1"])
    out = {}
    for h, info in g1.items():
        if not info["potential"] or h not in m["adj_f1"].columns:
            continue
        sc = lambda met, ref: (m[met][h] - m[met][ref]).groupby(level=0).mean()  # noqa: E731
        dfs = sc("adj_f1", LEADER)
        ok, why = False, []
        for c in info["crit"]:
            if c == "a":
                d = sc("adj_f1_never", LEADER)
            elif c == "b":
                d = dfs
            else:
                d = sc("arrow_f1", "IOD-lite")
            if c in ("a", "b"):
                good = d.mean() > 0 and (d > 0).sum() >= 10 and dfs.min() >= -0.02
            else:
                good = (d > 0.01).sum() >= 12
            why.append(f"{c}: средний Δ {d.mean():.4f}, Δ>0 в {(d > 0).sum()}/18, мин Δ adj F1 к лидеру {dfs.min():.4f}")
            ok = ok or good
        out[h] = dict(pass_s3=bool(ok), why="; ".join(why))
    json.dump(out, open(os.path.join(OUT, "gate2.json"), "w"), ensure_ascii=False, indent=1)
    print(pd.DataFrame(out).T.to_string())


def passed(fname, key):
    f = os.path.join(OUT, fname)
    if not os.path.exists(f):
        return []
    return [h for h, v in json.load(open(f)).items() if v.get(key)]


def pool_loop(fn, jobs, writer, workers, label):
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=3) as pool:
        for k, (res, err) in enumerate(pool.imap_unordered(fn, jobs), 1):
            if err:
                print("СБОЙ", err, flush=True)
                continue
            writer(res)
            if k % 5 == 0 or k == len(jobs):
                print(f"[{label} {k}/{len(jobs)}] {(time.time() - t0) / 60:.0f} мин", flush=True)


def append(f, df, cols=None):
    (df.reindex(columns=cols) if cols else df).to_csv(f, mode="a", header=not os.path.exists(f), index=False)


def done_keys(f, key):
    return set(zip(*[pd.read_csv(f)[c] for c in key])) if os.path.exists(f) else set()


def run_tasks(fname, stage, kind, tasks, hyps, refs, workers):
    f = os.path.join(OUT, fname)
    done = done_keys(f, ("scenario", "seed"))
    jobs = [(stage, kind, n, s, hyps, refs) for n, s in tasks if (n, s) not in done]
    print(f"{stage}: задач {len(jobs)}, гипотезы {hyps}", flush=True)
    pool_loop(job, jobs, lambda rows: append(f, pd.DataFrame(rows), COLS), workers, stage)


def train(scens, fname):
    f = os.path.join(OUT, fname)
    done = done_keys(f, ("scenario", "seed"))
    jobs = [(n, s) for n in scens for s in TRAIN_SEEDS if (n, s) not in done]
    pool_loop(train_job, jobs, lambda F: append(f, F), 3, "train")
    aux = fit_aux(pd.read_csv(f))
    pickle.dump(aux, open(os.path.join(OUT, "aux.pkl"), "wb"))
    print("H3 порог", aux["H3"]["thr"], "F1 обучения", round(aux["H3"]["train_f1"], 3), "| H8 τ", aux["H8"],
          "never F1 обучения", round(aux["H8_train_never_f1"], 3), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s1")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "s1":
        if not os.path.exists(os.path.join(OUT, "aux.pkl")):
            train(S1_SCEN, "train_s1.csv")
        run_tasks("s1.csv", "s1", "bench", [(n, s) for n in S1_SCEN for s in S1_SEEDS], list(HYP), REFS, a.workers)
    elif a.stage == "gate1":
        gate1()
    elif a.stage == "train2":
        if any(h in passed("gate1.json", "potential") for h in ("H3", "H8")):
            train(list(SCENARIOS), "train_s2.csv")
    elif a.stage == "s2":
        hyps = passed("gate1.json", "potential")
        if hyps:
            run_tasks("s2.csv", "s2", "bench", [(n, s) for n in SCENARIOS for s in S2_SEEDS], hyps, REFS, a.workers)
        else:
            print("s2: ни одна гипотеза не прошла малый тест", flush=True)
    elif a.stage == "gate2":
        if os.path.exists(os.path.join(OUT, "s2.csv")):
            gate2()
    elif a.stage == "s3main":
        hyps = passed("gate2.json", "pass_s3")
        if hyps:
            run_tasks("s3.csv", "s3", "bench", [(n, s) for n in SCENARIOS for s in range(SCENARIOS[n][1])], hyps, REFS, a.workers)
    elif a.stage == "s3semi":
        hyps = passed("gate2.json", "pass_s3")
        if hyps:
            import run_h4 as h4m
            run_tasks("s3_semi.csv", "s3semi", "semi", [(n, s) for n in h4m.SCEN for s in range(h4m.SEEDS)], hyps,
                      ["IOD-lite", "голосование", LEADER], a.workers)
    elif a.stage == "s3fp":
        hyps = passed("gate2.json", "pass_s3")
        if hyps:
            fp_stage(hyps, a.workers)


def fp_job(args):
    mode, c, seed, hyps = args
    import fp_bridges as fpb
    try:
        Ds, Vs, p, T, (iA, iS, iB) = fpb.make_pair(mode, c, 1000, seed)
        ctx = Ctx(Ds, Vs, p)
        aux = load_aux()
        rows = [dict(mode=mode, c=c, seed=seed, method="IOD-lite", **fpb.never_stats(ctx.iod, T, iA, iB, None, iS)),
                dict(mode=mode, c=c, seed=seed, method=LEADER,
                     **fpb.never_stats(leader(Ds, Vs, p, seed, "fp"), T, iA, iB, None, iS))]
        for h, fn in methods_for(hyps, aux).items():
            out, status, _ = timed(lambda fn=fn: fn(ctx), LIMIT)
            if out is not None:
                rows.append(dict(mode=mode, c=c, seed=seed, method=h, **fpb.never_stats(out, T, iA, iB, None, iS)))
        return rows, None
    except Exception:                                    # noqa: BLE001
        return [], f"{mode} {c} {seed}: " + traceback.format_exc()[-1500:]


def fp_stage(hyps, workers):
    import fp_bridges as fpb
    f = os.path.join(OUT, "s3_fp.csv")
    done = done_keys(f, ("mode", "c", "seed"))
    jobs = [(m, c, 2000 + s, hyps) for m, c in fpb.SETTINGS for s in range(20) if (m, c, 2000 + s) not in done]
    pool_loop(fp_job, jobs, lambda rows: append(f, pd.DataFrame(rows)), workers, "fp")


if __name__ == "__main__":
    main()
