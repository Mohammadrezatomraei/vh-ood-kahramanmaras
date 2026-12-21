"""F11 data (round 2, referee item 16): standard residual diagnostics of the CV-selected model.
(a) between-event terms dB vs M: locked sequence at 0.2, 1 and 5 s, development OOF at 1 s;
(b, c) within-event residuals (r - c - dB) vs R_hyp and V_S30 at 1 s: development (seen stations), locked seen,
locked unseen. Binned mean +/- 1 SE; bins with n < 3 are exported separately (plotted as open markers, no bar).
Source: results/L_residual_trends.csv (round-2 full run)."""
import numpy as np
import pandas as pd
from _common import RUN2, read, write_dat

t = read("L_residual_trends.csv")
t["grp"] = t.station_group.fillna("all")


def export(sub, name, comment, xshift=1.0, logx=False):
    sub = sub.sort_values("x_median").copy()
    sub["xm"] = sub.x_median * xshift if logx else sub.x_median + (xshift - 1.0)
    big = sub[sub.n >= 3]
    small = sub[sub.n < 3]
    write_dat(pd.DataFrame(dict(x=big.xm, mean=big["mean"], se=big.se, n=big.n)), name, comment, run=RUN2)
    write_dat(pd.DataFrame(dict(x=small.xm, mean=small["mean"], n=small.n)), name + "_few", comment + " (n < 3)", run=RUN2)


for T, sh in ((0.2, 0.97), (1.0, 1.0), (5.0, 1.03)):
    q = t[(t.period_s == T) & (t.dataset == "kseq_locked") & (t.x == "Mag") & (t.value == "dB")]
    export(q, f"fig_trend_dB_kseq_T{T:g}", f"locked between-event terms vs M, T = {T:g} s", xshift=sh)
q = t[(t.period_s == 1.0) & (t.dataset == "dev_grouped_oof") & (t.x == "Mag") & (t.value == "dB")]
export(q, "fig_trend_dB_dev_T1", "development OOF between-event terms vs M, T = 1 s")
for xv, logx in (("Rhyp", True), ("Vs30", True)):
    for ds, grp, key, sh in (("dev_grouped_oof", "seen_pre2023", "dev", 0.95), ("kseq_locked", "seen_pre2023", "seen", 1.0),
                             ("kseq_locked", "unseen_pre2023", "unseen", 1.05)):
        q = t[(t.period_s == 1.0) & (t.dataset == ds) & (t.x == xv) & (t.value == "r_within") & (t.grp == grp)]
        export(q, f"fig_trend_{xv}_{key}_T1", f"within-event residual vs {xv}, {ds} {grp}, T = 1 s", xshift=sh, logx=logx)
