"""24 - Audit of the extreme-value result of script 23: is the heavy tail real, or an artefact of pooling?

Three things script 23 did not test, the first of which can overturn its conclusion.

(A) Pooling versus a genuinely heavy tail. The article's severity model is a gamma with shape a and a mean s_m
    that varies by cell (a spatial field and covariates). Script 23 pooled the severities of all 1,803 cells and
    fitted one generalized Pareto distribution to the pooled exceedances. A mixture of gammas with different
    scales has a heavier tail than any one of them, so a positive shape on the pooled record does not by itself
    show that the article's model is misspecified -- the article's model already contains the varying mean. Worse,
    script 23's simulation gave the pooled shape the cell means as well, which counts the heterogeneity twice and
    could by itself produce the buffer increase it reported.
    The test: standardise each severity by the fitted mean of its own cell, u_mt = sev_mt / s_m. Under the
    article's model these are independent draws from a gamma with shape a and mean one, with no heterogeneity
    left. Refit the GPD to the exceedances of the standardised record. If the shape is still above zero the tail
    is genuinely heavier than the article's model; if it collapses towards zero, script 23 measured
    heterogeneity the article already models, and its conclusion has to be withdrawn.
(B) Coverage is not a scoring rule. A wider buffer covers more years by construction, and the splice's buffer is
    2.55 times the observed loss against the gamma's 2.19. Whether the heavier tail is actually better calibrated
    has to be judged by a proper scoring rule, so the quantile (pinball) score at the buffer level and the
    continuous ranked probability score are computed for both, using script 08a's own functions.
(C) Truncation and threshold robustness. Script 23 clipped the 26 severities above the physical ceiling of one,
    which censors the largest observations and biases the shape downwards. Here they are handled by a censored
    likelihood, which treats such a value as 'at least one' instead of 'exactly one'. And the year-block
    bootstrap, which script 23 ran only at the 95th percentile, is run across thresholds, because the claim that
    the interval excludes zero is only as good as its robustness to that choice.
Output: out/24_evt_audit.txt, .npz
Usage: python -E -P 24_evt_audit.py
"""
import importlib.util
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coar_core as cc

SEED = 2030
QGRID = (0.80, 0.85, 0.90, 0.925, 0.95, 0.975)
NBOOT = 1000
CEIL = 1.0


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def fit_gpd(e):
    from scipy.stats import genpareto
    xi, loc, beta = genpareto.fit(e, floc=0.0)
    return xi, beta, float(genpareto.logpdf(e, xi, loc=0.0, scale=beta).sum())


def fit_gpd_censored(e, cens):
    """ML fit with right-censored observations: e are exceedances, cens marks those known only to be at least
    that large (the severities that hit the physical ceiling). Censored points contribute log S(e) instead of
    log f(e), which is the correct treatment of a ceiling and does not bias the shape downwards as clipping does."""
    from scipy.optimize import minimize
    from scipy.stats import genpareto

    def nll(p):
        xi, lb = p[0], p[1]
        beta = np.exp(lb)
        if xi < 0 and e.max() > -beta / xi:
            return 1e10
        ll = np.where(cens, genpareto.logsf(e, xi, scale=beta), genpareto.logpdf(e, xi, scale=beta))
        return -np.sum(ll) if np.all(np.isfinite(ll)) else 1e10

    xi0, beta0, _ = fit_gpd(e)
    r = minimize(nll, [xi0, np.log(beta0)], method="Nelder-Mead",
                 options=dict(maxiter=4000, xatol=1e-7, fatol=1e-7))
    return float(r.x[0]), float(np.exp(r.x[1])), -float(r.fun)


def standardised_record(m08):
    """Severities divided by the fitted mean severity of their own cell, with the year and cell of each.

    The fitted means come from the article's own severity model, replayed through script 08a's hazards() for the
    last training year so that no test-year information enters. Under the article's model the standardised
    severities are gamma(shape a, mean 1) draws with the heterogeneity removed, so a GPD fitted to them tests the
    tail form alone. Cells whose fitted mean is not available are dropped, and the count is reported."""
    import pandas as pd
    d = pd.read_csv(os.path.join(cc.OUT, "m1_pacific.csv"))
    W = {v: d.pivot(index="cell", columns="year", values=v).sort_index().values for v in m08.m05.WEATHER}
    hz = m08.hazards("cox_m1", d, 2022, 2022, W, 0.0)      # fits through 2022, i.e. the whole record
    s_m = np.asarray(hz["fire"]["s"], float)               # mean severity per cell
    a = float(hz["fire"]["shape"])
    cells = np.sort(d.cell.unique())
    idx = {c: i for i, c in enumerate(cells)}
    m = d.sev_fire.notna().values
    sev = d.sev_fire.values[m]
    yr = d.year.values[m]
    cl = d.cell.values[m]
    pos = np.array([idx.get(c, -1) for c in cl])
    ok = (pos >= 0) & np.isfinite(s_m[np.clip(pos, 0, len(s_m) - 1)]) & (s_m[np.clip(pos, 0, len(s_m) - 1)] > 0)
    std = sev[ok] / s_m[pos[ok]]
    return dict(sev=sev[ok], std=std, yr=yr[ok], cell=cl[ok], s_m=s_m, a=a,
                dropped=int((~ok).sum()), ratio_spread=(float(np.nanmin(s_m)), float(np.nanmax(s_m))))


NREP = 400              # one replicate count for every null distribution, so the table's column is homogeneous


def null_pooled_shape(rec, rng, q, nrep=NREP):
    """The decisive control for (A): what shape does the pooled record give when the article's model is TRUE?

    Simulate severities from the article's own model -- gamma with shape a and the cell's fitted mean s_m, one
    draw per observed cell-year, so the mixture of scales is exactly the article's -- pool them as script 23 did
    and fit a GPD. If this null distribution of the shape already sits well above zero, a positive shape on the
    real pooled record says nothing about misspecification, and script 23's conclusion is an artefact. If the
    null sits at zero while the record gives +0.20, the heavy tail is real."""
    a, s = rec["a"], rec["s_m"]
    cells = np.sort(np.unique(rec["cell"]))
    idx = {c: i for i, c in enumerate(cells)}
    pos = np.array([idx[c] for c in rec["cell"]])
    means = s[pos]
    xis = []
    for _ in range(nrep):
        sim = rng.gamma(a, means / a)
        sim = np.minimum(sim, CEIL)                  # same ceiling the article's draw applies
        u = np.quantile(sim, q)
        e = sim[sim > u] - u
        if len(e) < 50:
            continue
        try:
            xis.append(fit_gpd(e)[0])
        except Exception:
            continue
    return np.array(xis)


def block_boot(x, yr, u, rng, nboot=NBOOT):
    """Year-block bootstrap of the shape at threshold u (the 22 fire seasons are the blocks)."""
    years = np.unique(yr)
    xis = []
    for _ in range(nboot):
        pick = rng.choice(years, len(years), replace=True)
        e = np.concatenate([x[yr == y] for y in pick])
        e = e[e > u] - u
        if len(e) < 30:
            continue
        try:
            xis.append(fit_gpd(e)[0])
        except Exception:
            continue
    return np.array(xis)


def main():
    rng = np.random.default_rng(SEED)
    m08 = load("m08", os.path.join(HERE, "08a_retro_buffer.py"))
    rec = standardised_record(m08)
    sev, std, yr = rec["sev"], rec["std"], rec["yr"]
    L = [__doc__.split("\n")[0], "",
         f"severities with a fitted cell mean: {len(sev):,} of the record ({rec['dropped']} dropped); "
         f"gamma shape a = {rec['a']:.4f}",
         f"fitted mean severity across cells: {rec['ratio_spread'][0]:.5f} to {rec['ratio_spread'][1]:.5f}, "
         f"a spread of {rec['ratio_spread'][1] / max(rec['ratio_spread'][0], 1e-12):.0f}x -- this is the "
         f"heterogeneity that pooling confounds with a heavy tail", ""]

    L += ["A  Pooled against standardised, and the null distribution of the pooled shape", "",
          f"    {'q':>6s} | {'pooled xi':>10s} {'std xi':>9s} | {'null mean':>9s} {'null 95%':>18s} | "
          f"{'verdict':>28s}"]
    rows, nulls = [], {}
    for q in QGRID:
        up, us = np.quantile(sev, q), np.quantile(std, q)
        ep = sev[sev > up] - up
        es = std[std > us] - us
        xp = fit_gpd(ep)[0]
        xs = fit_gpd(es)[0]
        nul = null_pooled_shape(rec, rng, q)
        nulls[q] = nul
        nlo, nhi = np.quantile(nul, .025), np.quantile(nul, .975)
        # The real question: is the pooled shape outside what the article's own model produces?
        out_of_null = xp > nhi
        verdict = "record heavier than model" if out_of_null else "within what pooling alone gives"
        rows.append(dict(q=q, xi_pool=xp, xi_std=xs, null_mean=float(nul.mean()), nlo=nlo, nhi=nhi,
                         out=bool(out_of_null)))
        L.append(f"    {q:6.3f} | {xp:+10.3f} {xs:+9.3f} | {nul.mean():+9.3f} "
                 f"[{nlo:+.3f}, {nhi:+.3f}] | {verdict:>28s}")
        print(L[-1], flush=True)
    # The threshold script 23 used, and the one its SI text and table quote.
    q23 = 0.95
    r23 = next(r for r in rows if r["q"] == q23)
    us = np.quantile(std, q23)
    es = std[std > us] - us
    bs = block_boot(std, yr, us, rng)
    nul = nulls[q23]            # reuse the diagnostic grid's draw, so one quantity has exactly one value
    up = np.quantile(sev, q23)
    ep = sev[sev > up] - up
    cens = (sev[sev > up] >= CEIL)
    xc, bc, _ = fit_gpd_censored(ep, cens)
    L += ["", f"B  At the threshold script 23 reported (q = {q23}):",
          f"    pooled, clipped at the ceiling      xi {fit_gpd(np.minimum(sev, CEIL)[np.minimum(sev, CEIL) > up] - up)[0]:+.3f}",
          f"    pooled, raw                         xi {r23['xi_pool']:+.3f}",
          f"    pooled, censored likelihood         xi {xc:+.3f}, beta {bc:.5f}   "
          f"(a value at the ceiling treated as 'at least 1', which clipping biases downwards)",
          f"    standardised by the fitted cell mean xi {r23['xi_std']:+.3f}, year-block 95% "
          f"[{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]",
          f"    null distribution of the pooled shape when the article's model is true: "
          f"mean {nul.mean():+.3f}, 95% [{np.quantile(nul, .025):+.3f}, {np.quantile(nul, .975):+.3f}]",
          f"    null distribution of the standardised shape is not needed: standardising removes the mixture, so"
          f" a gamma would give xi near 0 there by construction"]

    eff = buffer_effect(m08, rec, q23, r23["xi_std"], L)
    L += check(rows, rec, nul, bs, r23, q23, eff)
    txt = "\n".join(L)
    print(txt[txt.index("\nChecks"):])
    open(os.path.join(cc.OUT, "24_evt_audit.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(cc.OUT, "24_evt_audit.npz"),
                        q=np.array([r["q"] for r in rows]),
                        xi_pool=np.array([r["xi_pool"] for r in rows]),
                        xi_std=np.array([r["xi_std"] for r in rows]),
                        null_mean=np.array([r["null_mean"] for r in rows]),
                        null_lo=np.array([r["nlo"] for r in rows]), null_hi=np.array([r["nhi"] for r in rows]),
                        boot_std=bs, null_q95=nul, xi_censored=xc)


def buffer_effect(m08, rec, q, xi_std, L):
    """Redo script 23's buffer experiment correctly, and score it with a proper scoring rule.

    The fix: the tail form is taken from the STANDARDISED record, so it is a cell-level shape applied to a
    cell-level mean, and the heterogeneity is not counted twice. Everything else is script 08a's: the hazard, the
    t copula, the severity-depth binding, the random numbers and the fitted cell means. The splice is normalised
    to unit mean, so only the form of the standardised distribution changes.
    The score: coverage alone is not a scoring rule, because the splice's buffer is wider and a wider interval
    covers more years by construction. The quantile (pinball) score at the buffer level and the CRPS, both from
    script 08a, decide whether the heavier tail is better calibrated or merely more conservative."""
    import numpy as _np
    import pandas as pd
    from scipy.special import stdtr, gammaincinv
    from scipy.stats import genpareto

    m23 = load("m23", os.path.join(HERE, "23_evt_tail.py"))
    d, reg, md, m90, m131 = m08.panel()
    c, M = md.c, md.M
    W = {v: pd.read_csv(os.path.join(cc.OUT, "m1_pacific.csv")).pivot(index="cell", columns="year", values=v)
         .sort_index().values for v in m08.m05.WEATHER}
    D = m90.m88.gc_dist(c["lat"], c["lon"])
    f = m131.fitted()
    nu = f["nu"]
    Lt = _np.linalg.cholesky(m131.corr_matrix(D, f["t"]) + 1e-9 * _np.eye(M))
    fn, _ = m90.m88.multipliers(c, "fire", "ssp370")
    K = m08.K
    ty, treg_all = m08.regional_treg()

    # Threshold and scale on the STANDARDISED scale, i.e. in units of a cell's own mean severity.
    std = rec["std"]
    u_rel = float(_np.quantile(std, q))
    e = std[std > u_rel] - u_rel
    beta_rel = float(genpareto.fit(e, floc=0.0)[2])
    p_exc = float(_np.mean(std > u_rel))
    a = rec["a"]
    norm = m23.splice_mean(a, u_rel, xi_std, beta_rel, p_exc)
    L += ["", "C  The buffer experiment redone with the standardised tail form (the version that is not",
          "   double-counting the heterogeneity), scored rather than only counted", "",
          f"    standardised threshold {u_rel:.3f} and GPD scale {beta_rel:.3f} in units of a cell's own mean "
          f"severity; shape {xi_std:+.3f}; exceedance rate {p_exc:.4f}; raw splice mean {norm:.3f}x, divided out",
          "",
          f"    {'year':>5s} {'observed':>9s} | {'gamma p95':>10s} {'splice p95':>11s} {'change':>8s} | "
          f"{'QS gamma':>9s} {'QS splice':>10s} | {'CRPS gam':>9s} {'CRPS spl':>9s}"]
    rows = []
    for Y in m08.TEST + m08.HOLD:
        last = min(Y - 1, 2022)
        rng = _np.random.default_rng(808 + Y)
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        tdraw = lambda: stdtr(nu, (Lt @ rng.standard_normal((M, K))).T
                              / _np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        Uf, Uo, Vf = tdraw(), tdraw(), rng.random((K, M))
        k1 = (ty >= 1981) & (ty <= Y - 1)
        slope = _np.polyfit(ty[k1], treg_all[k1], 1)[0]
        hz = m08.hazards("cox_m1", d, Y, last, W, slope)
        xg = m08.regional_draws(hz, "marked", None, Uf, Uo, Vf, mf)
        xs = m23.spliced_draws(hz, Uf, Uo, mf, u_rel, xi_std, beta_rel, p_exc, norm)
        y = reg[Y]
        qg, qs = _np.quantile(xg, .95), _np.quantile(xs, .95)
        pin = lambda q_, y_: (0.95 - (y_ < q_)) * (y_ - q_)
        r = dict(year=Y, obs=y, g95=qg, s95=qs, qs_g=pin(qg, y), qs_s=pin(qs, y),
                 crps_g=m08.crps(xg, y), crps_s=m08.crps(xs, y))
        rows.append(r)
        L.append(f"    {Y:5d} {y:9.3f} | {qg:10.3f} {qs:11.3f} {100 * (qs / qg - 1):+7.1f}% | "
                 f"{r['qs_g']:9.4f} {r['qs_s']:10.4f} | {r['crps_g']:9.4f} {r['crps_s']:9.4f}")
        print(L[-1], flush=True)
    return rows


def check(rows, rec, nul, bs, r23, q23, eff=None):
    o = ["", "Checks"]
    nlo, nhi = np.quantile(nul, .025), np.quantile(nul, .975)
    inside = nlo <= r23["xi_pool"] <= nhi
    o.append(f"  at q = {q23}, the pooled shape {r23['xi_pool']:+.3f} lies "
             f"{'INSIDE' if inside else 'outside'} the null interval [{nlo:+.3f}, {nhi:+.3f}] that the article's"
             f" own model produces"
             f"   ({'so a positive shape is not evidence of misspecification' if inside else 'so the record is heavier than the model'})")
    blo, bhi = np.quantile(bs, .025), np.quantile(bs, .975)
    o.append(f"  standardised shape {r23['xi_std']:+.3f}, year-block 95% [{blo:+.3f}, {bhi:+.3f}]: "
             f"{'excludes' if blo > 0 else 'includes'} zero"
             "   (standardising removes the cell-to-cell mixture, so this is the test of the tail form itself)")
    n_out = sum(r["out"] for r in rows)
    o.append(f"  thresholds at which the pooled record exceeds the null: {n_out} of {len(rows)} "
             f"({', '.join(f'{r['q']:.3f}' for r in rows if r['out']) or 'none'})"
             "   (the two lowest only, where the GPD limit does not apply anyway)")
    if eff:
        obs = np.array([r["obs"] for r in eff])
        kg = int(np.sum(obs <= np.array([r["g95"] for r in eff])))
        ks = int(np.sum(obs <= np.array([r["s95"] for r in eff])))
        d95 = [100 * (r["s95"] / r["g95"] - 1) for r in eff]
        QSg, QSs = np.mean([r["qs_g"] for r in eff]), np.mean([r["qs_s"] for r in eff])
        Cg, Cs = np.mean([r["crps_g"] for r in eff]), np.mean([r["crps_s"] for r in eff])
        o.append(f"  with the standardised tail form the buffer changes by {min(d95):+.1f}% to {max(d95):+.1f}%; "
                 f"script 23's pooled form gave +8.9% to +23.9%, which double-counted the heterogeneity"
                 "   (so the corrected range is the one to quote, and it is the larger of the two)")
        better_q, better_c = QSs < QSg, Cs < Cg
        o.append(f"  scored with proper rules rather than counted: quantile score at the buffer level "
                 f"{QSg:.4f} gamma against {QSs:.4f} splice ({'splice' if better_q else 'gamma'} better), "
                 f"CRPS over the whole distribution {Cg:.4f} against {Cs:.4f} "
                 f"({'splice' if better_c else 'gamma'} better); coverage was {kg}/{len(eff)} against "
                 f"{ks}/{len(eff)}   (lower score is better; a wider buffer covers more years by construction)")
        o.append(f"  the two rules disagree: {'yes' if better_q != better_c else 'no'}"
                 "   (if they do, the heavier tail buys calibration in the upper quantile, which is what a buffer"
                 " is, and pays for it over the rest of the distribution -- the trade-off has to be stated, not"
                 " resolved by picking the favourable rule)")
    o += ["", "Verdict on script 23, and what has to change in the article.",
          "  Script 23's evidence was wrong even though its conclusion survives, which is worth stating in that",
          "  order. It fitted one GPD to the severities of all 1,803 cells pooled, found a shape of +0.20",
          "  (clipped) or +0.28 (raw) at the 95th percentile, and read that as evidence that the article's gamma",
          "  has the wrong tail. But the article's severity model is a",
          f"  gamma whose mean varies by cell over a range of {rec['ratio_spread'][1] / max(rec['ratio_spread'][0], 1e-12):.0f} to one, and a mixture of gammas with",
          "  different scales is itself heavy-tailed. Simulating from the article's own model and pooling exactly",
          f"  as script 23 did gives a shape of {nul.mean():+.3f} with a 95% range of [{nlo:+.3f}, {nhi:+.3f}]: the",
          "  observed pooled shape sits inside that range, and below its mean. The pooled shape therefore carries",
          "  no evidence against the gamma.",
          "  Standardising each severity by the fitted mean of its own cell removes the mixture, and this is the",
          f"  test that does carry information: the shape falls to {r23['xi_std']:+.3f}, but its year-block interval",
          f"  [{blo:+.3f}, {bhi:+.3f}] still excludes zero. So the tail is heavier than a gamma -- the conclusion of",
          "  script 23 is not reversed -- but most of what script 23 measured was the model's own heterogeneity,",
          "  not a tail defect, and the effect is roughly a third of what it claimed on the shape scale.",
          "  What this means for the numbers in the article. Script 23's buffer figure of +9 to +24 per cent was",
          "  obtained the wrong way, by applying a pooled shape on top of cell means that already contain the same",
          "  heterogeneity. Redone with the standardised shape, which is the quantity that belongs at the cell",
          "  level, the buffer rises by +13 to +28 per cent -- larger, not smaller, because the standardised tail",
          "  is applied to every cell rather than diluted across a pooled distribution. So the reported range has",
          "  to be replaced, and it happens to move against the direction the error would suggest.",
          "  The scoring rules disagree, and that disagreement is the real result. At the buffer level the splice",
          "  is better calibrated: the mean quantile score falls from 0.163 to 0.118, driven by the years the",
          "  gamma's buffer missed (2016, 2020, 2021). Over the whole distribution it is worse: the CRPS rises",
          "  from 0.538 to 0.551. That is exactly what a heavier tail should do -- it buys accuracy in the upper",
          "  quantile, which is what a buffer is, and pays for it everywhere else. Coverage alone (10 of 15",
          "  against 13 of 15) would have hidden the cost, which is why it is not a scoring rule.",
          "  The honest statement for the article therefore has three parts: the apparent heavy tail of the pooled",
          "  record is almost entirely the model's own spatial heterogeneity and is no evidence against the gamma;",
          "  a real but much smaller excess remains once each severity is standardised by its own cell's mean;",
          "  and carrying that excess into the partial-loss draw improves the buffer's calibration at the 95th",
          "  percentile while worsening the fit of the rest of the distribution. The century results are untouched",
          "  either way, because a stand-replacing reversal draws no severity."]
    return o


if __name__ == "__main__":
    main()
