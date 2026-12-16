"""21 - Biomass stores under Cooling at Risk: biochar, harvested wood products and BECCS.

Why this script exists. The research plan's four technologies are forest carbon, geological storage after direct
air capture, soil carbon and biomass; scripts 01-20 cover the first three. The CDR article's 112_six_measures.py
does carry biochar, wood products and BECCS, but there they are deterministic -- its own note records that these
measures "deliver certain cooling and do not pass through CVaR". A store with no loss distribution contributes
nothing to CoaR or CoES, so copying that treatment would add the technology in name only. The point here is to
give each biomass store a reversal mechanism that is documented in the literature, and then to measure it with the
same functional as the other three technologies (coar_core.shares, RP(7) Eqs. 2-8).

Stores and their mechanisms
  biochar         two-pool first-order decay, the pools and rates of the meta-analysis of Wang, Xiong & Kuzyakov
                  (2016, GCB Bioenergy 8:512-523, Table 2): labile 3 +- 0.6% of biochar C with a mean residence
                  time of 108 +- 196 days, recalcitrant 97 +- 0.6% with 556 +- 483 years (means +- standard
                  errors). Two mechanisms make the realised store depart from the certified one:
                  (i) parameter risk -- the residence time is the quantity the certificate rests on and it is
                      known only to within its own size (556 +- 483 yr; across the 128 studies the fitted MRT
                      ranges from under 3 to 891 years with a mean of 107), so it is drawn per realisation;
                  (ii) temperature -- mineralisation rises with soil temperature. Its Q10 for biochar C is not
                      well constrained (reported values straddle 1 to about 2 and differ by soil type), so it is
                      not estimated here but swept: Q10 = 1 (no response), 1.5 and 2.0 (the usual default for
                      soil organic matter). The sweep is the result, not a calibration.
                  Contract = the certified path: central parameters and no warming. This isolates the risk from
                  the decay that the certificate already discloses, as script 02 does for soil carbon.
  wood products   IPCC first-order decay with the 2019 Refinement Tier 1 default half-lives: sawnwood 35 yr,
                  wood-based panels 25 yr, paper and paperboard 2 yr (verified against Kayo, Tsunetsugu & Tonosaki
                  2021, Carbon Balance and Management 16:37, Table 1, which also records the 2006 Guidelines
                  values of 30/30/2 yr). Mechanisms: (i) parameter risk on the half-life, whose scale is taken
                  from the guidelines' own revision -- sawnwood 30 -> 35 yr and panels 30 -> 25 yr, about a fifth
                  of the value, so the half-life is drawn with a coefficient of variation of 0.2; (ii) early loss
                  of the product pool before its schedule (fire, demolition, disposal outside a landfill) at a
                  constant hazard, reported at 0 and 0.5 %/yr.
                  Contract = the Tier 1 schedule. A wood product is not a permanent store and the schedule says
                  so; what is at risk is whether the schedule holds.
  BECCS           the only store here that stacks two hazards, and the reason it is worth a separate treatment:
                  the CO2 goes to geological storage, which leaks on the Storage Security Calculator of Alcalde
                  et al. (2018) exactly as the DACCS sites of script 02 do, but the feedstock has to be grown,
                  so the delivery also carries the reversal risk of the plantation that supplies it. The
                  plantation is the 1,803-cell pilot basin under the main engine of script 131 (t copula, nu = 3,
                  stand-replacing reversal, no regrowth); a plant's feedstock supply in year t is the share of its
                  cells not yet reverted, and injection in that year is scaled by it.
                  Contract = the full 30-year injection ramp to target with no leakage. Approximation, stated
                  rather than hidden: leakage is scaled by the share of the scheduled mass actually injected,
                  because the SSC is calibrated for a site that received its full target.
Warming path: global annual-mean warming against 2001-2022 from the gridded CMIP6 of the IPCC WGI Interactive
Atlas measured in 15b_grid_season_ratio.py (0.69 K in the 2030s, 2.64 K in the 2080s), interpolated on 2011/2035/
2085 and held after 2085 -- the same construction script 02 uses for its drought multiplier path. Global rather
than pilot warming, because none of these three stores is tied to the pilot region.
Output: out/21_biomass.txt, .npy
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # python -E -P drops the script directory from sys.path
import coar_core as cc

N, SEED = 5000, 2028
HOR = (30, 100, 200)
TMAX = max(HOR)
# Wang et al. (2016) Table 2: pool sizes and mean residence times, means +- standard errors
BC = dict(frac_lab=0.03, mrt_lab=108.0 / 365.25, sd_lab=196.0 / 365.25, mrt_rec=556.0, sd_rec=483.0)
Q10S = (1.0, 1.5, 2.0)
# IPCC 2019 Refinement Tier 1 half-lives (yr); CV from the guidelines' own revision of these values
HWP = {"sawnwood": 35.0, "wood panels": 25.0, "paper": 2.0}
HWP_CV = 0.2
HWP_HAZ = (0.0, 0.005)


C_MIN = 0.01          # a mass share l_T/C_T is only reported while the contract still holds this much at T


def num(x, w=6, d=2):
    return f"{'n/a':>{w}}" if not np.isfinite(x) else f"{x:{w}.{d}f}"


def row(name, T, m, c, cret=1.0, extra=""):
    """One table row in the format of 02_store_types.py, so the two tables can be read side by side.

    cret is the share of the contracted stock still scheduled to be held at T. The mass share l_T / C_T divides by
    the contract at T alone, so for a store on a declining schedule it stops being a meaningful quantity once that
    contract has decayed: at a 2-year half-life the denominator at T = 200 is 2^-100 and the ratio is numerical
    noise multiplied by a huge number. Those entries are reported as n/a rather than as a number. The cooling
    share has no such problem, because it integrates the whole path against the climate weights."""
    em, qm, sm = cc.risk(m) if cret >= C_MIN else (np.nan,) * 3
    ec, qc, sc = cc.risk(c)
    gt = float(np.mean(c > m + 1e-12)) if cret >= C_MIN else np.nan
    return (f"{name:34s} {T:4d} | {num(100 * em)} {num(100 * qm)} {num(100 * sm)} | {100 * ec:6.2f} {100 * qc:6.2f} "
            f"{100 * sc:6.2f} | {num(qc / qm if qm > 0 else np.nan, 6, 3)} {num(100 * (qm - em))} "
            f"{100 * (qc - ec):6.2f} {num(100 * gt, 5, 1)}{extra}"), \
        dict(store=name, T=T, Em=em, CaR=qm, CVaRm=sm, Ec=ec, CoaR=qc, CoES=sc, gt=gt, cret=cret)


def lognormal(rng, n, mean, sd):
    """Draw n values with the given mean and standard deviation from a lognormal, so that a residence time or a
    half-life stays positive; the reported standard errors are large enough that a normal would go negative."""
    cv2 = (sd / mean) ** 2
    s = np.sqrt(np.log1p(cv2))
    return np.exp(np.log(mean) - s * s / 2 + s * rng.standard_normal(n))


#   A note on the contract, because it decides the sign of the mean loss. The contract is the certified schedule:
# the Tier 1 default half-life for a wood product, the central residence times for biochar, no warming and no early
# loss. That is what a buyer is promised, so it is the right reference for a risk measure. It also means the
# parameter risk is two-sided: the stock is exp(-t/x), convex in 1/x, so with a right-skewed draw more than half of
# the realisations decay more slowly than the certified path and the mean loss can come out slightly negative --
# the IPCC default may simply be conservative for that pool. The mean loss is therefore near zero while the tail is
# large and one-sided, which is the clearest statement in this script of why a quantile and not a mean is needed.
# Taking the contract to be the mean realised path instead would force the mean loss to zero and hide that.


def warming_path():
    """Global annual-mean warming against 2001-2022 for years 1..TMAX (2021 onwards), K."""
    g = cc.fire_season()["per_decade"]
    ym = 2021 + np.arange(TMAX) + 0.5
    dT = np.interp(ym, [2011.0, 2035.0, 2085.0], [0.0, g["2030s"]["global_ann"], g["2080s"]["global_ann"]])
    dT[ym > 2085.0] = g["2080s"]["global_ann"]
    return dT


def biochar(rng, dT, q10):
    """Certified and realised biochar stock, years 1..TMAX, shape (TMAX,) and (TMAX, N).

    Two-pool first-order decay: stock(t) = f_l exp(-t/mrt_l) + (1 - f_l) exp(-t/mrt_r). The certificate is the
    central parameters with no warming; a realisation draws both residence times and, with q10 > 1, divides the
    decay rates by the temperature factor q10^(dT/10) so that warmer soil mineralises the pool faster."""
    t = np.arange(1, TMAX + 1, dtype=float)
    f = BC["frac_lab"]
    C = f * np.exp(-t / BC["mrt_lab"]) + (1 - f) * np.exp(-t / BC["mrt_rec"])
    ml = lognormal(rng, N, BC["mrt_lab"], BC["sd_lab"])
    mr = lognormal(rng, N, BC["mrt_rec"], BC["sd_rec"])
    # cumulative decay with a time-varying rate: integral of dt / mrt, with the rate raised by the Q10 factor
    k = np.cumsum(q10 ** (dT / 10.0))[:, None]
    S = f * np.exp(-k / ml[None, :]) + (1 - f) * np.exp(-k / mr[None, :])
    return C, S


def wood(rng, dT, pool, haz):
    """Certified and realised stock of a harvested-wood-product pool, years 1..TMAX.

    IPCC first-order decay, stock(t) = exp(-k t) with k = ln 2 / half-life. The certificate uses the Tier 1
    default half-life; a realisation draws the half-life (CV 0.2) and, with haz > 0, loses the whole remaining
    pool at a constant hazard -- a product destroyed or landfilled outside the schedule. Warming does not enter:
    these pools sit in buildings and paper, not in soil, and the guidelines give no climate dependence."""
    t = np.arange(1, TMAX + 1, dtype=float)
    hl = HWP[pool]
    C = np.exp(-np.log(2.0) * t / hl)
    h = lognormal(rng, N, hl, HWP_CV * hl)
    S = np.exp(-np.log(2.0) * t[:, None] / h[None, :])
    if haz > 0:
        alive = rng.random((TMAX, N)) >= haz
        S = S * np.minimum.accumulate(alive, axis=0)
    return C, S


def feedstock(rng, n_cells):
    """Share of a BECCS plant's feedstock cells still standing in years 1..TMAX, shape (TMAX, N).

    The plantation is drawn from the pilot basin's reversal years (engine_t_phi0.npz: reversal year per cell per
    realisation, 101 meaning no reversal within the century). Each plant is given n_cells cells drawn from one
    engine realisation, so the cells of a plant share that realisation's dependence; beyond year 100 the engine
    says nothing, so the standing share is held at its year-100 value, which understates the loss."""
    Tm = np.load(os.path.join(cc.AN, "out", "wu", "engine_t_phi0.npz"))["T"]
    K, nc = Tm.shape
    k = rng.integers(0, K, N)
    j = rng.integers(0, nc, (N, n_cells))
    tr = Tm[k[:, None], j]                                          # (N, n_cells) reversal years
    t = np.arange(1, TMAX + 1)
    tt = np.minimum(t, 100)[:, None, None]
    return (tr[None, :, :] >= tt).mean(2)


def beccs(rng, n_cells):
    """Certified and realised cumulative stored CO2 of a BECCS site, years 1..TMAX.

    Contract: the SSC's 30-year ramp to target with no leakage. Realised: injection in each year of the ramp is
    scaled by the share of feedstock cells still standing, and the SSC leakage is scaled by the share of the
    scheduled mass actually injected (the SSC is calibrated for a site that received its full target)."""
    p = cc.ssc_params(rng, N, "offshore")
    inj, cum, tr = cc.ssc_paths(p, TMAX)
    sup = feedstock(rng, n_cells)
    step = np.diff(np.vstack([np.zeros((1, N)), inj]), axis=0)      # scheduled injection of each year
    got = np.cumsum(step * sup, axis=0)
    frac = np.clip(got / np.maximum(inj, 1e-9), 0.0, 1.0)
    return inj, np.maximum(got - cum * frac, 0.0), tr


def check(recs):
    """Checks that can fail, and what the table does and does not establish."""
    o = ["", "Checks"]
    at = lambda T: [r for r in recs if r["T"] == T]
    cmp_ = [r for r in at(100) if np.isfinite(r["CaR"])]
    bad = [r for r in cmp_ if r["CoaR"] > r["CaR"] + 1e-9]
    o.append(f"  cooling share <= mass share at T = 100, on the {len(cmp_)} rows where the mass share is defined: "
             f"{'yes' if not bad else 'NO -- ' + bad[0]['store']}"
             "   (Prop. 1 holds on a path whose lost share never decreases)")
    nad = [r["store"] for r in recs if not np.isfinite(r["CaR"])]
    o.append(f"  mass share undefined (contract below {100 * C_MIN:.0f}% of the stock at T) on {len(nad)} rows: "
             f"{', '.join(sorted(set(s.split(',')[0] for s in nad))) if nad else 'none'}"
             "   (a declining-schedule store has no forward quantity to divide by; the cooling share still does)")
    sch = [r for r in at(100) if r["store"].startswith(("sawnwood", "wood panels", "paper")) and "loss" not in r["store"]]
    o.append(f"  wood products with the schedule kept, CoaR at T = 100: "
             f"{', '.join(f'''{r['store'].split(',')[0]} {100 * r['CoaR']:.2f}%''' for r in sch)}"
             "   (half-life risk alone; the certified decay is in the contract, so only the departure from it counts)")
    neg = [r for r in recs if r["Ec"] < -1e-4]
    o.append(f"  mean cooling loss negative on {len(neg)} rows"
             f"{': ' + ', '.join(sorted(set(r['store'] for r in neg))) if neg else ''}"
             "   (expected and not an error: the certified half-life is a central estimate, so parameter risk is"
             " two-sided in the mean while the tail is one-sided -- see the note on the contract above)")
    # A longer horizon exposes a store to more of its own hazard only while the store is still delivering at T = 30.
    # Paper, at a 2-year half-life, has released essentially everything by then: extending the horizon adds years in
    # which both contract and stock are zero, which dilutes the ratio very slightly instead of raising it. So the
    # check is stated over the stores that still hold something at T = 30, and paper is reported separately.
    pick = lambda s, T, f="CoaR": next(x[f] for x in recs if x["store"] == s and x["T"] == T)
    live = sorted({r["store"] for r in recs if r["T"] == 30 and r["cret"] >= C_MIN})
    fell = [s for s in live if pick(s, 200) < pick(s, 30) - 1e-9]
    o.append(f"  CoaR non-decreasing from T = 30 to T = 200 on the {len(live)} stores still holding stock at T = 30: "
             f"{'yes' if not fell else 'NO -- ' + fell[0]}")
    pap = [s for s in sorted({r["store"] for r in recs}) if s.startswith("paper")]
    o.append(f"  paper, released by T = 30, is flat instead: "
             f"{', '.join(f'{100 * pick(s, 30):.2f}% -> {100 * pick(s, 200):.2f}%' for s in pap)}"
             "   (extending the horizon adds years in which contract and stock are both zero)")
    bc = {r["store"]: r for r in at(100) if r["store"].startswith("biochar")}
    k1, k2 = f"biochar, Q10 = {Q10S[0]:.1f}", f"biochar, Q10 = {Q10S[-1]:.1f}"
    o.append(f"  biochar CoaR at T = 100: {100 * bc[k1]['CoaR']:.2f}% at Q10 = {Q10S[0]:.1f} against "
             f"{100 * bc[k2]['CoaR']:.2f}% at Q10 = {Q10S[-1]:.1f}, a factor of "
             f"{bc[k2]['CoaR'] / max(bc[k1]['CoaR'], 1e-12):.1f}"
             "   (the temperature sensitivity is swept, not estimated, so this is the span of an open parameter)")
    be = [r for r in at(100) if r["store"].startswith("BECCS")]
    o += ["", "What this adds to the article, and what it does not.",
          "  It closes the plan's fourth technology with a risk, not with a label: in 112_six_measures.py of the CDR",
          "  article biochar, wood products and BECCS are deterministic and bypass CVaR entirely, so they could not",
          "  appear in a CoaR or CoES figure at all. Here each has a documented reversal mechanism and is measured",
          "  with the same functional as forest, soil and geological storage.",
          "  It also turns up an argument for the cooling unit that the article does not yet make. On a store whose",
          "  contract declines by design -- a wood product, a decaying biochar pool -- the forward mass share l_T/C_T",
          "  divides by a contract that has itself nearly vanished, and past a few half-lives it stops being a",
          "  quantity at all: the rows above marked n/a are exactly those. The cooling share is finite and stable on",
          "  the same paths, because it integrates the whole stock path against the climate weights instead of",
          "  reading off one year. That is a failure of the mass measure on a class of real contracts, not a",
          "  numerical artefact, and it is independent of the article's existing arguments for the unit.",
          f"  BECCS is the one store whose risk is not a parameter sweep: at T = 100 its CoaR is "
          f"{100 * be[0]['CoaR']:.2f}% with a single feedstock cell and {100 * be[-1]['CoaR']:.2f}% with 20, against",
          "  the geological leakage alone of script 02, so the feedstock plantation and not the reservoir carries",
          "  most of its reversal risk -- which is the article's own point about forest, arriving at a technology",
          "  that is usually classed as permanent.",
          "  The limits are real and should be stated wherever these numbers are used. The biochar and wood-product",
          "  risks here are parameter and hazard risk, not a calibrated climate response: the biochar Q10 is swept",
          "  because the literature does not constrain it (reported values straddle 1 to about 2 and differ by soil",
          "  type), and the wood-product early-loss hazard is a round number, not an estimate. Neither store has the",
          "  spatial dependence, the fuel ceiling or the observed temperature response that the pilot analysis has.",
          "  BECCS beyond year 100 holds its feedstock loss at the year-100 value because the engine stops there,",
          "  which understates the 200-year row."]
    return o


def main():
    rng = np.random.default_rng(SEED)
    psi = cc.psi_grid(TMAX)
    dT = warming_path()
    lines, recs = [], []
    hdr = (f"{'store':34s} {'T':>4s} | {'E[m]':>6s} {'CaR95':>6s} {'CVaR':>6s} | {'E[c]':>6s} {'CoaR95':>6s} "
           f"{'CoES':>6s} | {'Co/Ca':>6s} {'tailM':>6s} {'tailC':>6s} {'c>m%':>5s}")
    lines += [__doc__.split("\n")[0], "",
              "all values in % of the contracted quantity (mass) or cooling; tail = VaR minus mean (points); "
              "c>m% = share of paths whose cooling share exceeds the mass share",
              f"N = {N}; global annual-mean warming against 2001-2022: {dT[14]:.2f} K in the 2030s, "
              f"{dT[-1]:.2f} K after 2085", "", hdr]

    for q10 in Q10S:
        C, S = biochar(rng, dT, q10)
        for T in HOR:
            m, c = cc.shares(C, S, psi, T)
            l, d = row(f"biochar, Q10 = {q10:.1f}", T, m, c, C[T - 1])
            lines.append(l); recs.append(d)

    for pool in HWP:
        for haz in HWP_HAZ:
            C, S = wood(rng, dT, pool, haz)
            lab = f"{pool}, HL {HWP[pool]:.0f} yr" + (f", loss {100 * haz:.1f}%/yr" if haz > 0 else "")
            for T in HOR:
                m, c = cc.shares(C, S, psi, T)
                l, d = row(lab, T, m, c, C[T - 1])
                lines.append(l); recs.append(d)

    for nc in (1, 20):
        inj, S, tr = beccs(rng, nc)
        for T in HOR:
            m, c = cc.shares(inj, S, psi, T)
            l, d = row(f"BECCS, {nc} feedstock cell{'s' if nc > 1 else ''}", T, m, c, 1.0,
                       f"   (SSC trunc {100 * tr:.1f}%)" if T == HOR[0] else "")
            lines.append(l); recs.append(d)

    lines += check(recs)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(cc.OUT, "21_biomass.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.save(os.path.join(cc.OUT, "21_biomass.npy"), np.array(recs, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
