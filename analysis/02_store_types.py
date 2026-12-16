"""02 - Cooling at risk (CoaR) against carbon at risk (CaR) for four store types, on the same simulated paths.

Loss shares (coar_core.shares): mass, forward contract (Lee et al. 2026: contracted stock at T minus stock at T);
cooling (RP(7) Eqs. 2-8: contracted minus realised cooling of the stock path, as a share of contracted cooling).
For gradual-uptake afforestation also the registry (ex-post) mass share used in the CDR article: stock released at
the reversal, A(T_m), over the stock credited at T, A(T).
Stores and models:
  intact forest   Lee et al. dynamics (EFFIS resampling, gamma 0.5%/yr, regrowth r), stock complete at t = 0;
                  California, Mato Grosso, Papua; N = 5000
  afforestation   (a) Lee dynamics on the growth curve A(s) = 1 - exp(-s/28): stock A(s) U_s; California, Mato Grosso
                  (b) pilot portfolio of the CDR article: 1,803 cells, uniform, main engine t(0, sigma) of script 131
                      (out/wu/engine_t_phi0.npz, K = 4000), stand-replacing reversal, no regrowth; T = 100 only
  soil carbon     illustrative, maintained store: while the practice is kept the stock relaxes to the new
                  equilibrium (1) with time constant 20/3 yr (95% in 20 yr, the IPCC Tier 1 transition period);
                  drought adds the loss rate theta (m_d(t) M e^eta_t - 1)_+ / 25 (the drought attrition of the CDR
                  article: theta = 1, m_d = pilot-mean drought multiplier path SSP3-7.0, M shared lognormal sigma 0.44,
                  eta_t iid N(-0.045, 0.3^2)); practice reversal at hazard 0, 1 or 2 %/yr, after which the stock
                  relaxes to 0 with the same time constant. Contract = the practice kept without drought loss.
  geological      Storage Security Calculator (Alcalde et al. 2018) as run by Lee et al.: well-regulated offshore,
                  poorly regulated onshore; contract = injected (30-yr ramp), stock = injected - cumulative leakage
Output: out/02_store_types.txt, .npz
"""
import os
import numpy as np
import coar_core as cc

N, SEED, TAU_G, TAU_S = 5000, 2026, 28.0, 25.0
HOR = (30, 100, 200)
TMAX = max(HOR)


def row(name, T, m, c, extra=""):
    em, qm, sm = cc.risk(m)
    ec, qc, sc = cc.risk(c)
    gt = float(np.mean(c > m + 1e-12))
    return (f"{name:34s} {T:4d} | {100 * em:6.2f} {100 * qm:6.2f} {100 * sm:6.2f} | {100 * ec:6.2f} {100 * qc:6.2f} "
            f"{100 * sc:6.2f} | {qc / qm if qm > 0 else np.nan:6.3f} {100 * (qm - em):6.2f} {100 * (qc - ec):6.2f} "
            f"{100 * gt:5.1f}{extra}"), dict(store=name, T=T, Em=em, CaR=qm, CVaRm=sm, Ec=ec, CoaR=qc, CoES=sc, gt=gt)


def main():
    rng = np.random.default_rng(SEED)
    psi = cc.psi_grid(TMAX)
    s = np.arange(1, TMAX + 1, dtype=float)
    Acurve = 1 - np.exp(-s / TAU_G)
    lines, recs = [], []
    hdr = (f"{'store':34s} {'T':>4s} | {'E[m]':>6s} {'CaR95':>6s} {'CVaR':>6s} | {'E[c]':>6s} {'CoaR95':>6s} "
           f"{'CoES':>6s} | {'Co/Ca':>6s} {'tailM':>6s} {'tailC':>6s} {'c>m%':>5s}")
    lines += [__doc__.split("\n")[0], "", "all values in % of the contracted quantity (mass) or cooling; tail = VaR minus "
              "mean (points); c>m% = share of paths whose cooling share exceeds the mass share", "", hdr]

    for reg in ("California", "Mato Grosso", "Papua"):
        bf, r = cc.lee_burn_fractions(reg)
        U = cc.lee_intact(bf, r, TMAX, N, rng)
        for T in HOR:
            m, c = cc.shares(np.ones(TMAX), U, psi, T)
            l, d = row(f"intact forest, {reg}", T, m, c)
            lines.append(l); recs.append(d)
        if reg != "Papua":
            for T in HOR:
                m, c = cc.shares(Acurve, Acurve[:, None] * U, psi, T)
                l, d = row(f"afforestation (Lee), {reg}", T, m, c)
                lines.append(l); recs.append(d)

    # pilot portfolio, main engine of the CDR article
    md, m90, m131 = cc.pilot()
    H = md.Hf.shape[0]
    Tm = np.load("out/wu/engine_t_phi0.npz")["T"]
    hit = Tm < H
    A_mid = 1 - np.exp(-(np.arange(H) + 0.5) / TAU_G)
    fwd = hit.mean(1)                                                   # forward: whole credited stock A(H) lost
    reg_ = np.where(hit, A_mid[np.minimum(Tm, H - 1)], 0).mean(1) / A_mid[-1]
    cool = np.where(hit, md.dl[np.minimum(Tm, H - 1)], 0).mean(1) / md.binf
    l, d = row("afforestation (pilot), forward", H, fwd, cool)
    lines.append(l); recs.append(d)
    l, d = row("afforestation (pilot), registry", H, reg_, cool)
    lines.append(l); recs.append(d)

    # soil carbon (illustrative)
    on, of = m90.mult_other(md.c, "ssp370")
    ym = 2021 + np.arange(TMAX) + 0.5
    mpath = np.interp(ym, [2011, 2035, 2085], [1.0, float(np.mean(on)), float(np.mean(of))])
    mpath[ym > 2085] = float(np.mean(of))
    sig_o, th, se = md.sig_o, 1.0, 0.3
    ta = 20 / 3                                            # relaxation time: 95% of the new equilibrium in 20 yr
    Mo = np.exp(sig_o * rng.standard_normal(N) - sig_o ** 2 / 2)
    eta = se * rng.standard_normal((TMAX, N)) - se ** 2 / 2
    e = th * np.maximum(mpath[:, None] * Mo[None, :] * np.exp(eta) - 1, 0) / TAU_S   # drought-driven extra loss
    Cs = 1 - (1 - 1 / ta) ** s                             # contract: practice kept, no extra loss
    for hp, lab in ((0.0, "soil carbon, drought"), (0.01, "soil carbon, drought + reversal 1%"),
                    (0.02, "soil carbon, drought + reversal 2%")):
        on_ = np.ones(N, bool)
        S_ = np.zeros(N)
        Ss = np.empty((TMAX, N))
        for t in range(TMAX):
            if hp > 0:
                on_ &= rng.random(N) >= hp
            S_ = np.clip(S_ + (on_ - S_) / ta - e[t] * S_, 0, 1)
            Ss[t] = S_
        for T in HOR:
            m, c = cc.shares(Cs, Ss, psi, T)
            l, d = row(lab, T, m, c)
            lines.append(l); recs.append(d)

    # geological storage (SSC)
    for scen in ("offshore", "onshore"):
        p = cc.ssc_params(rng, N, scen)
        inj, cum, tr = cc.ssc_paths(p, TMAX)
        for T in HOR:
            m, c = cc.shares(inj, inj - cum, psi, T)
            l, d = row(f"geological, {scen}", T, m, c, f"   (trunc {100 * tr:.1f}%)" if T == HOR[0] else "")
            lines.append(l); recs.append(d)

    lines += ["", "Lee et al. (2026) reported CaR95: California 47.5/64.9/73.1, Mato Grosso 36.1/50.6/58.7, Papua "
              "2.3/4.9/7.4 at 30/100/200 yr; SSC 200 yr offshore 0.15, onshore 16.96."]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(cc.OUT, "02_store_types.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.save(os.path.join(cc.OUT, "02_store_types.npy"), np.array(recs, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
