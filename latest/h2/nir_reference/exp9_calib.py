"""Этап 9 НИР (16.11.2026): калиброванная вероятность ребра для пар «никогда вместе» — только seed подбора.

Модель [НАШЕ]: логистическая регрессия P(ребро | признаки пары) по признакам этапа 8 (exp8_features.py: pc1, bag,
freq, cn, het, deg) [ИСТ: калибровка вероятностей — Platt 1999; проверка — Brier, ECE, Niculescu-Mizil & Caruana 2005].
Правило добавления [ИСТ: Lipton, Elkan, Naryanaswamy 2014 — F1-оптимальный порог по калиброванной вероятности
равен F*/2]: ребро добавляется, если p ≥ F̂/2, где F̂ — средний adj F1 «Мостов + ориентаций голосования» на seed
подбора (на задаче F1 неизвестен — берём оценку по подбору, НАШЕ упрощение).
Проверка до прогона — leave-one-seed-out по seed подбора 1000–1005 (обучение на 5 seed, оценка на шестом).
Обученная на всех seed подбора модель сохраняется в «результаты этапа 9/calib.json» и в прогоне не меняется.

    python exp9_calib.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
R8 = os.path.join(HERE, "результаты этапа 8")
OUT = os.path.join(HERE, "результаты этапа 9")
FEATS = ["pc1", "bag", "freq", "cn", "het", "deg"]


def design(F):
    X = F[FEATS].astype(float).copy()
    X["pc1"], X["bag"] = np.log10(X.pc1 + 1e-5), np.log10(X.bag + 1e-5)
    X["cn"] = np.log1p(X.cn)
    X["freq"] = np.round(X.freq * 10) / 10                 # k/10 (CSV хранит 0.7999… — этап 8)
    return X.values


def fit(F):
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(design(F), F.true.values)
    return m


def to_json(m):
    return dict(feats=FEATS, coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def prob(F, js):
    z = design(F) @ np.array(js["coef"]) + js["intercept"]
    return 1 / (1 + np.exp(-z))


def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())


def f1(tp, e, t):
    pr = tp / e if e else (1.0 if t == 0 else 0.0)
    rc = tp / t if t else 1.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def evaluate(base, F, p, thr):
    S = F[p >= thr]
    g = S.groupby(["scenario", "seed"]).agg(n_add=("true", "size"), add_tp=("true", "sum"),
                                            add_und=("undirected", "sum")).reset_index()
    d = base.merge(g, on=["scenario", "seed"], how="left").fillna(0)
    d["d_f1"] = [f1(a + b, c + e, t) for a, b, c, e, t in zip(d.tp_all, d.add_tp, d.est_all, d.n_add, d.true_all)] - d.adj_f1
    d["d_never"] = [f1(a + b, c + e, t) for a, b, c, e, t in zip(d.tp_nev, d.add_tp, d.est_nev, d.n_add, d.true_nev)] - d.adj_f1_never
    d["d_shd"] = (d.n_add - d.add_tp) - d.add_und
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(os.path.join(R8, "tune_base.csv"))
    F = pd.read_csv(os.path.join(R8, "tune_pairs.csv"))
    fhat = base.adj_f1.mean()
    thr = fhat / 2
    print(f"F̂ = {fhat:.3f}, порог p ≥ {thr:.3f}; пар {len(F)}, истинных {F.true.sum()}")
    P = np.zeros(len(F))
    for s in sorted(F.seed.unique()):
        tr, te = F.seed != s, F.seed == s
        m = fit(F[tr])
        P[te.values] = m.predict_proba(design(F[te]))[:, 1]
    y = F.true.values
    print(f"LOSO: Brier {np.mean((P - y) ** 2):.4f}, ECE {ece(P, y):.4f}; у freq как вероятности: "
          f"Brier {np.mean((F.freq - y) ** 2):.4f}, ECE {ece(F.freq.values, y):.4f}")
    rows = []
    for k in (0.5, 0.75, 1.0, 1.25, 1.5):
        d = evaluate(base, F, P, thr * k)
        s = d.groupby("scenario")[["d_f1", "d_never", "d_shd", "n_add"]].mean()
        rows.append(dict(mult=k, thr=thr * k, d_never=s.d_never.mean(), d_f1=s.d_f1.mean(), min_d_f1=s.d_f1.min(),
                         n_f1_neg=int((s.d_f1 < 0).sum()), d_shd=s.d_shd.mean(), n_add=s.n_add.mean()))
    T = pd.DataFrame(rows)
    print("LOSO, порог = множитель × F̂/2 (рабочий — 1.0, остальные для чувствительности):\n", T.round(4).to_string())
    T.to_csv(os.path.join(OUT, "calib_loso.csv"), index=False)
    js = dict(to_json(fit(F)), fhat=fhat, thr=thr)
    json.dump(js, open(os.path.join(OUT, "calib.json"), "w"), ensure_ascii=False, indent=1)
    print(js)


if __name__ == "__main__":
    main()
