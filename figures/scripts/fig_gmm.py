"""F6 data (round 2): locked RMSE of the CV-selected ML model vs empirical V/H GMMs and fixed baselines.
(a) all locked records: ML (seed 0, 95% event-bootstrap band from A_bootstrap), raw GMMs, development-mean constant,
    V/H = 2/3 rule, TBDY-2018 ratio (T_B = 0.5 s);
(b) common domain (records inside every GMM's applicability domain, results/K_gmm_domain.csv subset common_domain):
    ML, constant, 2/3 rule, GMMs with mixed-effects (event-term) calibration on the development set, TBDY-2018 ratio
    for T_B = 0.5 s (undefined for T > 3 s).
Sources: results/A_bootstrap.csv (round 1, identical seed-0 predictions), results/K_gmm_domain.csv (round 2)."""
import pandas as pd
from _common import PER, RUN2, read, selected, write_dat

b = read("A_bootstrap.csv")
k = read("K_gmm_domain.csv")
k = k[k.partition == "kseq"]
sel = selected()
rows = []
for T in PER:
    q = b[(b.period_s == T) & (b.model == sel[T]) & (b.condition == "kseq") & (b.stat == "rmse")].iloc[0]
    g = lambda sub, mod, ver: (lambda x: x.rmse.iloc[0] if len(x) and pd.notna(x.rmse.iloc[0]) else float("nan"))(
        k[(k.period_s == T) & (k.subset == sub) & (k.model == mod) & (k.version == ver)])
    ml_all = g("all", "ML_selected", "seed0")
    assert abs(ml_all - q.estimate) < 1e-9, (T, ml_all, q.estimate)
    r = dict(T=T, ml=ml_all, ml_lo=q.ci_lo, ml_hi=q.ci_hi, const=g("all", "constant", "dev_mean"),
             two3=g("all", "two_thirds_rule", "fixed"), tbdy05=g("all", "TBDY2018_TB0.5", "fixed"))
    for m in ("BC16", "SBSA16", "GA11", "ZEA18"):
        r[f"{m}_raw"] = g("all", m, "raw")
    r.update(cd_ml=g("common_domain", "ML_selected", "seed0"), cd_const=g("common_domain", "constant", "dev_mean"),
             cd_two3=g("common_domain", "two_thirds_rule", "fixed"), cd_tbdy05=g("common_domain", "TBDY2018_TB0.5", "fixed"))
    for m in ("BC16", "SBSA16", "GA11", "ZEA18"):
        r[f"cd_{m}_mixed"] = g("common_domain", m, "cal_mixed")
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_gmm", "locked RMSE: ML (seed 0, CI band) vs GMMs/baselines; all records and common domain; "
          "nan = undefined / outside period range", run=RUN2)
