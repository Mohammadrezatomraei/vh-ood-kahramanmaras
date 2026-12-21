"""F2 data: RMSE of the CV-selected model across the validation hierarchy, and the locked-minus-grouped-CV gap
for all four model families (seed-0 event bootstrap)."""
import numpy as np
import pandas as pd
from _common import PER, read, write_dat

s = read("A_selected.csv")
d = pd.DataFrame(dict(T=s.period_s, random=s.cv_rmse_random, grouped=s.cv_rmse_grouped, locked=s.kseq_rmse,
                      locked_lo=s.kseq_rmse - s.kseq_rmse_ci_lo, locked_hi=s.kseq_rmse_ci_hi - s.kseq_rmse,
                      oth23=s.oth23_rmse))
write_dat(d, "fig_rmse_hierarchy_a", "RMSE by validation level, CV-selected model (3-seed means; CI seed-0 event bootstrap)")
b = read("A_bootstrap.csv")
b = b[(b.condition == "gap_kseq_minus_grouped_cv") & (b.stat == "rmse")]
off = {"RidgePhysics": 0.88, "XGBoost": 0.96, "LightGBM": 1.04, "CatBoost": 1.12}  # log-axis dodge factors
rows = []
for T in PER:
    r = {"T": T}
    for m, f in off.items():
        q = b[(b.period_s == T) & (b.model == m)].iloc[0]
        r[f"x_{m}"] = T * f
        r[m] = q.estimate
        r[f"{m}_lo"] = q.estimate - q.ci_lo
        r[f"{m}_hi"] = q.ci_hi - q.estimate
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_rmse_hierarchy_b", "gap = locked RMSE - grouped-CV RMSE, seed 0, 95% event-bootstrap CI")
