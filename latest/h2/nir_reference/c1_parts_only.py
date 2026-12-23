"""Сборка C1 без импорта всего run_h23 (урезано для экспорта в Whydra)."""
from __future__ import annotations


def c1_parts(pr, seed):
    """co, граф «Мостов», признаки пар «никогда вместе» (для X1)."""
    import run_h10 as h10
    import run_h11 as h11
    import run_h12 as h12
    import run_h13 as h13

    p, Ds, Vs = pr.p, pr.data, pr.views
    co, Dn, mv, _ = h10.graphs(Ds, Vs, p)
    F = h10.features10(Ds, Vs, p, mv, Dn, seed)
    if len(F):
        G = h12.pair_features2(h11.Ctx(Ds, Vs, p))
        G = G[["i", "j"] + h13.H12F].rename(columns={c: "h_" + c for c in h13.H12F})
        F = F.merge(G, on=["i", "j"], how="left")
    return co, mv, F