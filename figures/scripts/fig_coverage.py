"""F7 data (round 2): empirical coverage of nominal 90% intervals on the locked set by station group, with 95%
two-way (earthquake x station pigeonhole) bootstrap CIs; Gaussian development-CV sigma and CQR.
Source: results/I_coverage_ci.csv (round-2 full run). x offsets only separate the error bars."""
import pandas as pd
from _common import PER, RUN2, read, write_dat

d = read("I_coverage_ci.csv")
d = d[(d.nominal == 90) & (d.partition == "kseq")]
rows = []
for T in PER:
    r = {"T": T}
    for meth, mk in (("gaussian_devsigma", "gauss"), ("cqr", "cqr")):
        for grp, gk, f in (("all", "all", 1.0), ("seen_pre2023", "seen", 0.94), ("unseen_pre2023", "unseen", 1.06)):
            q = d[(d.period_s == T) & (d.method == meth) & (d.station_group == grp)].iloc[0]
            r[f"x_{gk}"] = T * f
            r[f"{mk}_{gk}"] = q.coverage
            r[f"{mk}_{gk}_lo"] = q.coverage - q.ci_lo_two_way
            r[f"{mk}_{gk}_hi"] = q.ci_hi_two_way - q.coverage
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_coverage", "coverage of nominal 90% intervals, locked K-seq, with two-way bootstrap "
          "95% CI distances", run=RUN2)
