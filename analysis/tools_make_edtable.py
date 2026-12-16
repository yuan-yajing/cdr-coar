"""Build Extended Data Table 1 (store types, CoaR against CaR) of the CoaR manuscript from out/02_store_types.txt.
Output: D:/download/CoaR/paper/parts/edtable_stores.tex"""
import re

SRC = r"D:\download\CoaR\out\02_store_types.txt"
DST = r"D:\download\CoaR\paper\parts\edtable_stores.tex"
LEE = {("intact forest, California", 30): 47.5, ("intact forest, California", 100): 64.9,
       ("intact forest, California", 200): 73.1, ("intact forest, Mato Grosso", 30): 36.1,
       ("intact forest, Mato Grosso", 100): 50.6, ("intact forest, Mato Grosso", 200): 58.7,
       ("intact forest, Papua", 30): 2.3, ("intact forest, Papua", 100): 4.9, ("intact forest, Papua", 200): 7.4,
       ("geological, offshore", 200): 0.15, ("geological, onshore", 200): 16.96}
NAMES = {"afforestation (Lee), California": "afforestation, California",
         "afforestation (Lee), Mato Grosso": "afforestation, Mato Grosso",
         "afforestation (pilot), forward": "afforestation, pilot cells, forward",
         "afforestation (pilot), registry": "afforestation, pilot cells, registry",
         "soil carbon, drought": "soil carbon, drought only",
         "soil carbon, drought + reversal 1%": "soil carbon, drought + exit 1\\%/yr",
         "soil carbon, drought + reversal 2%": "soil carbon, drought + exit 2\\%/yr",
         "geological, offshore": "geological, offshore well-regulated",
         "geological, onshore": "geological, onshore poorly regulated"}

rows = []
for line in open(SRC, encoding="utf-8"):
    m = re.match(r"^(\S.*?)\s+(\d+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|\s+([\d.]+)"
                 r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
    if not m or m.group(1).startswith("store"):
        continue
    name, T = m.group(1).strip(), int(m.group(2))
    v = [float(x) for x in m.groups()[2:]]
    rows.append((name, T, v))

out = [r"\begin{edtable}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
       r"\caption{\textbf{Cooling at risk against carbon at risk for four store types.} Losses in per cent of the "
       r"contracted stock (mass) or of the contracted cooling, on the same simulated paths, at horizons $T$ of 30, 100 "
       r"and 200 years. $\E$, expected loss; CaR and CoaR, 95\% quantiles; CVaR and CoES, 95\% expected shortfalls; "
       r"tail, quantile minus expected loss (points); $c > m$, share of paths on which the cooling share lost exceeds "
       r"the mass share. Lee, $\CaR_{0.95}$ reported by Lee et al.\ \citep{Lee2026NCC}. Forward: mass loss is the stock "
       r"missing from the contract at $T$; registry: stock released at the reversal over the stock credited at $T$. "
       r"Intact forest and afforestation outside the pilot use the fire model of Lee et al.; the pilot cells use the "
       r"correlated hazard model of ref.~\citep{Yuan2026} (4,000 realizations, $T = 100$ only); soil carbon is the "
       r"maintained store of the Methods with the regional mean drought multiplier; geological storage uses the "
       r"Storage Security Calculator as adapted by Lee et al. 5,000 realizations otherwise.}",
       r"\label{edtab:stores}",
       r"\begin{tabular}{lrrrrrrrrrrrr}", r"\toprule",
       r"Store & $T$ & \multicolumn{4}{c}{Mass} & \multicolumn{3}{c}{Cooling} & CoaR/CaR & \multicolumn{2}{c}{Tail} & $c > m$ \\",
       r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){11-12}",
       r" & (yr) & $\E$ & CaR & Lee & CVaR & $\E$ & CoaR & CoES & & mass & cool. & (\%) \\", r"\midrule"]
prev = None
for name, T, v in rows:
    Em, Ca, Cv, Ec, Co, Ce, ratio, tm, tc, cm = v
    lee = LEE.get((name, T))
    label = NAMES.get(name, name) if name != prev else ""
    if prev is not None and name != prev:
        out.append(r"\addlinespace[2pt]")
    prev = name
    out.append(f"{label} & {T} & {Em:.1f} & {Ca:.1f} & {'' if lee is None else f'{lee:.1f}'} & {Cv:.1f} & "
               f"{Ec:.1f} & {Co:.1f} & {Ce:.1f} & {ratio:.2f} & {tm:.1f} & {tc:.1f} & {cm:.1f} \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{edtable}"]
open(DST, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"{len(rows)} rows -> {DST}")
