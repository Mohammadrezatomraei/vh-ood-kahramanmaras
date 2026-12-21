"""F12 data (round 2, referee items 16 and 31): observed ln(V/H) spectrum of one near-fault record of each mainshock
(smallest R_JB; first WFID among ties), the CV-selected ML model at its 7 periods (seed 0), the four empirical
V/H GMMs on a dense period grid (OpenQuake), the 2/3 rule and the TBDY-2018 design-spectrum ratio for T_B = 0.5 s.
Source: results/L_spectra.csv (round-2 full run). The other four example records stay in the CSV / ledger (spec.*)."""
import pandas as pd
from _common import RUN2, read, write_dat

s = read("L_spectra.csv")
ob = s[s.source == "observed"]
meta = ob.groupby("WFID")[["EQID", "dist_km"]].first().reset_index().sort_values(["EQID", "dist_km", "WFID"])
pick = meta.groupby("EQID").head(1)
for _, r in pick.iterrows():
    tag = "pazarcik" if int(r.EQID) == 8994 else "elbistan"
    w = s[s.WFID == r.WFID]
    o = w[(w.source == "observed") & (w.period_s >= 0.05) & (w.period_s <= 10.0)]
    write_dat(pd.DataFrame(dict(T=o.period_s, obs=o.ln_vh)), f"fig_spectra_{tag}_obs",
              f"observed ln V/H, WFID {int(r.WFID)}, EQID {int(r.EQID)}, RJB {r.dist_km:g} km (all periods usable)", run=RUN2)
    ml = w[w.source.str.endswith("_selected")].sort_values("period_s")
    write_dat(pd.DataFrame(dict(T=ml.period_s, ml=ml.ln_vh)), f"fig_spectra_{tag}_ml",
              f"CV-selected ML model (seed 0) at the 7 model periods, WFID {int(r.WFID)}", run=RUN2)
    dense = {}
    for src, k in (("GMM_BC16", "BC16"), ("GMM_SBSA16", "SBSA16"), ("GMM_GA11", "GA11"), ("GMM_ZEA18", "ZEA18"),
                   ("two_thirds_rule", "two3"), ("TBDY2018_TB0.5", "tbdy05")):
        x = w[w.source == src].set_index("period_s").ln_vh
        dense[k] = x
    d = pd.DataFrame(dense).sort_index().reset_index().rename(columns={"period_s": "T"})
    write_dat(d, f"fig_spectra_{tag}_dense", f"GMM medians, 2/3 rule, TBDY T_B=0.5 s; WFID {int(r.WFID)}; nan = undefined",
              run=RUN2)
