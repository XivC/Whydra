"""Этап 18 НИР (23.11.2026): «Мосты» с прозрачным EM — журнал итераций, политики λ и α, оракулы для проверки
условий сходимости. Пометки: [ИСТ: …] — источник, [НАШЕ] — наше решение.

«Мосты» (этап 3, run_h10.graphs): Σ̂ = EM-glasso по блокам пропусков (kernel_merge.em_complete, λ = 0.01,
40 итераций, tol 1e-4) → PC-stable на Σ̂ (kernel_merge.pc_corr, α = 0.01, n пары — сумма n датасетов, где пара
видна; для пары «никогда вместе» — n наименьшего датасета) → ориентации голосования PC по датасетам
(bridges2.reorient). Здесь та же схема, но EM переписан с журналом (em_trace), чтобы видеть итерации.

Данные — линейная гауссова SEM по графу и весам scmgen (gen17), выборка X = E (I − B)⁻¹ напрямую [НАШЕ: тот же
механизм, что у scmgen linear, но позволяет менять силу рёбер, шум, нелинейность и механизмы по сайтам].
"""
from __future__ import annotations

import numpy as np

import baseline_bench as bb
import bench_eval as be
import bench_gen as bg
import bridges2 as b2
import gen17 as g17
import kernel_merge as km
import metrics17 as m17

LAM0, ALPHA0 = 0.01, 0.01          # как в «Мостах» (exp8_features.LAM, ALPHA)


# --------------------------------------------------------------------------- данные
def make_truth(structure, d, seed, scale=1.0):
    scm = g17.make_scm(structure, d, seed)
    tr = g17.truth(scm)
    B = tr["B"] * scale
    IB = np.linalg.inv(np.eye(d) - B)
    Sig = IB.T @ IB
    sd = np.sqrt(np.diag(Sig))
    tr.update(B=B, Sigma=Sig, sd=sd, R=Sig / np.outer(sd, sd), beta=B * sd[:, None] / sd[None, :])
    return tr


def sample(B, n, rng, noise="gauss", nonlin=False):
    """X_j = Σ_i B_ij g(X_i) + ε_j в топологическом порядке; g = tanh(1.5·u)/tanh(1.5) при nonlin [НАШЕ]."""
    d = len(B)
    if noise == "gauss":
        E = rng.standard_normal((n, d))
    elif noise == "laplace":
        E = rng.laplace(0, 1 / np.sqrt(2), (n, d))
    elif noise == "exp":
        E = rng.exponential(1.0, (n, d)) - 1.0
    else:
        raise ValueError(noise)
    if not nonlin:
        return E @ np.linalg.inv(np.eye(d) - B)
    A = B != 0
    order = []
    indeg = A.sum(0).copy()
    st = [i for i in range(d) if indeg[i] == 0]
    while st:
        u = st.pop()
        order.append(u)
        for v in np.flatnonzero(A[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                st.append(int(v))
    X = np.zeros((n, d))
    for j in order:
        X[:, j] = (np.tanh(1.5 * X) / np.tanh(1.5)) @ B[:, j] + E[:, j] if A[:, j].any() else E[:, j]
    return X


def views_for(design, d, K, overlap, seed, layers=None):
    """ionc — как этапы 7–17 [ИСТ: ION-C §4]; chain — слои подряд (L1∪L2, L2∪L3, …): при рёбрах только между
    соседними слоями у пар «никогда вместе» Ω = 0 [НАШЕ — условие идентифицируемости, раздел теории]."""
    if design == "ionc":
        return bg.split_columns(d, K, "ionc", overlap, 0.5, np.random.default_rng(172_000 + seed))
    L = np.asarray(layers)
    ls = sorted(set(L))
    return [sorted(np.flatnonzero((L == a) | (L == b)).tolist()) for a, b in zip(ls[:-1], ls[1:])]


def make_task(structure="er", d=50, seed=0, n=3000, K=3, overlap=0.5, design="ionc", scale=1.0, noise="gauss",
              nonlin=False, shift=0.0):
    """shift — доля рёбер, у которых в сайтах 2..K вес заменён на независимый N(0, 1/|pa|) [ИСТ: изменённые
    механизмы — как bench_gen mech; ICP, Peters et al. 2016]."""
    tr = make_truth(structure, d, seed, scale)
    Vs = views_for(design, d, K, overlap, seed, tr["meta"]["layers"])
    K = len(Vs)
    Ds, Bs = [], []
    rng = np.random.default_rng(181_000 + 1000 * seed + n % 997)
    for k in range(K):
        B = tr["B"].copy()
        if shift > 0 and k > 0:
            e = np.argwhere(B != 0)
            pick = e[rng.random(len(e)) < shift]
            for i, j in pick:
                B[i, j] = rng.normal(0, 1 / np.sqrt((tr["B"][:, j] != 0).sum())) * scale
        Bs.append(B)
        Ds.append(sample(B, n, rng, noise, nonlin)[:, Vs[k]])
    return dict(tr=tr, Ds=Ds, Vs=Vs, p=d, K=K)


# --------------------------------------------------------------------------- EM с журналом
def obs_loglik(Sig, Cs, ns, Vs, lam):
    """Штрафованное наблюдаемое правдоподобие на одно наблюдение [ИСТ: Städler, Bühlmann 2012, ур. (2.2) — НЕ
    ПРОВЕРЕНО дословно]: (1/N) Σ_k n_k·[−½ log det Σ_oo − ½ tr(Σ_oo⁻¹ C_k)] − ½·λ·‖Ω‖₁ (вне диагонали)."""
    N = ns.sum()
    ll = 0.0
    for C, n, V in zip(Cs, ns, Vs):
        S = Sig[np.ix_(V, V)]
        sgn, ld = np.linalg.slogdet(S)
        ll += n * (-0.5 * ld - 0.5 * np.trace(np.linalg.solve(S, C)))
    Om = np.linalg.inv(Sig)
    return ll / N - 0.5 * lam * (np.abs(Om).sum() - np.abs(np.diag(Om)).sum())


def em_trace(Ds, Vs, p, lam=LAM0, iters=40, tol=1e-4, gl_tol=1e-3, gl_iter=200, checkpoints=(), Cs=None, ns=None,
             mstep="glasso", on_fail="unpen"):
    """Тот же EM, что kernel_merge.em_complete (E-шаг — ожидаемые достаточные статистики по блокам, M-шаг —
    graphical lasso [ИСТ: Dempster, Laird, Rubin 1977; Städler, Bühlmann 2012]), плюс журнал: правдоподобие,
    шаг ‖ΔΣ‖, снимки Σ на checkpoints. Cs/ns можно передать готовыми (популяционные блоки — оракул).
    mstep = "maxdet" — M-шаг без штрафа, но в модели Ω_ij = 0 для пар «никогда вместе» (выбор ковариации,
    [ИСТ: Dempster 1972]; решается IPS по блокам сайтов [ИСТ: Speed, Kiiveri 1986, Ann. Stat. 14]) — [НАШЕ: вариант].
    on_fail: если graphical_lasso падает (при малых λ — «Non SPD result»), «unpen» — как в методе, шаг без штрафа;
    «retry» — повтор с λ×2 до успеха [НАШЕ]. В журнал пишутся gl_fail и lam_eff."""
    from sklearn.covariance import graphical_lasso
    if Cs is None:
        Cs = [np.corrcoef(bb.standardize(D), rowvar=False) for D in Ds]
        ns = np.array([len(D) for D in Ds], float)
    S0, W = np.zeros((p, p)), np.zeros((p, p))
    for C, n, V in zip(Cs, ns, Vs):
        S0[np.ix_(V, V)] += n * C
        W[np.ix_(V, V)] += n
    Sig = km._nearest_pd(np.where(W > 0, S0 / np.maximum(W, 1), 0.0))
    np.fill_diagonal(Sig, 1.0)
    Sig = km._nearest_pd(Sig)
    log, snaps, it_done = [], {}, 0
    for it in range(1, iters + 1):
        T = np.zeros((p, p))
        for C, n, V in zip(Cs, ns, Vs):
            o = list(V)
            m = [v for v in range(p) if v not in set(V)]
            full = np.zeros((p, p))
            full[np.ix_(o, o)] = C
            if m:
                Bm = Sig[np.ix_(m, o)] @ np.linalg.pinv(Sig[np.ix_(o, o)])
                cond = Sig[np.ix_(m, m)] - Bm @ Sig[np.ix_(o, m)]
                full[np.ix_(m, o)] = Bm @ C
                full[np.ix_(o, m)] = (Bm @ C).T
                full[np.ix_(m, m)] = Bm @ C @ Bm.T + cond
            T += n * full
        S = km._nearest_pd(T / ns.sum())
        new, fail, le = S, 0, lam
        if mstep == "maxdet":
            new = ips(S, Vs, p)
        elif lam > 0:
            while True:
                try:
                    new, _ = graphical_lasso(S, alpha=le, max_iter=gl_iter, tol=gl_tol)
                    break
                except Exception:                              # noqa: BLE001  как в em_complete
                    fail = 1
                    if on_fail == "retry" and le < 1.0:
                        le *= 2
                        continue
                    new, le = S, 0.0
                    break
        delta = float(np.abs(new - Sig).max())
        Sig = new
        it_done = it
        log.append(dict(it=it, delta=delta, ll=float(obs_loglik(Sig, Cs, ns, Vs, 0.0 if mstep == "maxdet" else lam)),
                        gl_fail=fail, lam_eff=le))
        if it in checkpoints:
            snaps[it] = Sig.copy()
        if tol > 0 and delta < tol:
            break
    d = np.sqrt(np.diag(Sig))
    return Sig / np.outer(d, d), log, snaps, it_done


def ips(S, Vs, p, sweeps=100, tol=1e-9):
    """Дополнение с максимальным определителем: Σ_VV = S_VV для каждого сайта V, Ω = 0 вне блоков сайтов
    [ИСТ: Dempster 1972; единственность и нули Ω — Grone et al. 1984, НЕ ПРОВЕРЕНО дословно; алгоритм IPS —
    Speed, Kiiveri 1986]. Ω ← Ω + (S_VV⁻¹ − Σ_VV⁻¹) по сайтам до сходимости."""
    Om = np.eye(p)
    for _ in range(sweeps):
        step = 0.0
        for V in Vs:
            Sig = np.linalg.inv(Om)
            U = np.linalg.inv(S[np.ix_(V, V)]) - np.linalg.inv(Sig[np.ix_(V, V)])
            Om[np.ix_(V, V)] += U
            step = max(step, float(np.abs(U).max()))
        if step < tol:
            break
    Sig = np.linalg.inv(Om)
    return (Sig + Sig.T) / 2


def to_corr(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def nmat_for(Ds, Vs, p):
    co = bb.co_observed(Vs, p)
    nm_ = np.zeros((p, p))
    for D, V in zip(Ds, Vs):
        nm_[np.ix_(V, V)] += len(D)
    nm_[~co] = min(len(D) for D in Ds)
    return co, nm_


def vote(Ds, Vs, p, alpha=ALPHA0):
    """Голосование PC по датасетам [ИСТ: Learn & Vote, Heinze-Deml et al. 2018 — как этап 2]."""
    return bb.vote_graphs([bb.embed(_pc_local(D, alpha), V, p) for D, V in zip(Ds, Vs)], Vs, p)


def _pc_local(D, alpha):
    import nir_merge as nm
    return nm.pc(bb.standardize(D), alpha=alpha)


def bridges_from_corr(C, Ds, Vs, p, alpha=ALPHA0, vote_ep=None):
    co, nm_ = nmat_for(Ds, Vs, p)
    ep = km.pc_corr(C, nm_, alpha, co=co)
    return b2.reorient(ep, vote_ep) if vote_ep is not None else ep


def lam_n(n, p, c=0.16):
    """λ_n = c·√(log p / n) [ИСТ: порядок λ для glasso — Ravikumar et al. 2011, EJS 5; c подобран так, чтобы при
    n = 1000, p = 50 λ ≈ 0.01, как в «Мостах» — НАШЕ]."""
    return c * np.sqrt(np.log(p) / n)


def alpha_n(n):
    """α_n = 0.01·1000/n — убывает с n [ИСТ: условие α_n → 0, Kalisch, Bühlmann 2007; вид — НАШЕ, как этап 17]."""
    return min(0.01, 10.0 / n)


# --------------------------------------------------------------------------- оценка
def limit_graph(tr, Vs, p):
    """Предел при n → ∞ для варианта «maxdet»: дополнение с максимальным определителем истинной корреляции по
    блокам сайтов (IPS). Совпадает с истиной, если у пар «никогда вместе» Ω = 0 [ИСТ: Dempster 1972; Grone et al.
    1984 — НЕ ПРОВЕРЕНО дословно]. Оракул: на вход идёт истинная корреляция."""
    return ips(tr["R"], Vs, p, sweeps=2000), 0


def omega_never(tr, Vs, p, eps=1e-8):
    co = bb.co_observed(Vs, p)
    Om = np.linalg.inv(tr["R"])
    nv = np.triu(~co, 1)
    A = tr["A"].astype(bool)
    return dict(never_pairs=int(nv.sum()), never_omega_nz=int((np.abs(Om)[nv] > eps).sum()),
                never_true_edges=int((A | A.T)[nv].sum()))


def evaluate(ep, tr, Vs, p, C=None, ref=None):
    T = be.cpdag_ep(tr["A"])
    co = bb.co_observed(Vs, p)
    r = be.graph_metrics(T, ep, co)
    cc = m17.class_check(ep, tr["A"])
    r.update(valid=cc["valid"], acyclic=cc["acyclic"], same_skel=cc["same_skel"], same_mec=cc["same_mec"])
    S = m17.skel(ep)
    St = m17.skel(T)
    up = np.triu(np.ones((p, p), bool), 1)
    r["fp_co"] = int((S & ~St & co & up).sum())
    r["fp_never"] = int((S & ~St & ~co & up).sum())
    r["fn_co"] = int((~S & St & co & up).sum())
    if C is not None:
        E = np.abs(C - tr["R"])
        r["sig_err_fro"] = float(np.linalg.norm(C - tr["R"]))
        r["sig_err_co"] = float(E[co & up].mean())
        r["sig_err_never"] = float(E[~co & up].mean()) if (~co & up).any() else np.nan
    if ref is not None:                                   # SHD скелета до предельного графа
        r["skel_diff_limit"] = int((np.triu(S, 1) != np.triu(m17.skel(ref), 1)).sum())
    return r
