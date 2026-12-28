"""Data for the V/H spectra (fig_vh_spectra, fig_vh_groups, fig_vh_records), error-analysis (fig_error, fig_within_trends)
and observed-versus-predicted (fig_obs_pred) figures. Sources: results/W_*.csv (code/s22_vh_spectra.py), L_spectra.csv,
L_residual_trends.csv. Spectra are written as V/H ratios (exp of the ln quantiles)."""
import numpy as np
import pandas as pd
from _common import read, write_dat

RUN = "20261206-191507_full_s0 + code/s22_vh_spectra.py"
g, p = read("W_spectra_groups.csv"), read("W_spectra_pred.csv")
KEY = {"<=20": "le20", "20-50": "20to50", "50-100": "50to100", "100-200": "100to200", ">200": "gt200", "<300": "lt300",
       "300-500": "300to500", "500-760": "500to760", ">760": "gt760", "4-5": "4to5", "5-6": "5to6", "6-7": "6to7",
       ">=7": "ge7", "all": "all", "seen": "seen", "unseen": "unseen"}
for (part, dim, lev), q in g.groupby(["partition", "dim", "level"]):
    if lev not in KEY:
        continue
    d = pd.DataFrame(dict(T=q.period_s, med=np.exp(q.q50), lo=np.exp(q.q16), hi=np.exp(q.q84), n=q.n))
    write_dat(d, f"fig_vh_{part}_{dim}_{KEY[lev]}_obs", f"observed V/H, {part} {dim} {lev}: median, 16-84 % quantiles", run=RUN)
    r = p[(p.partition == part) & (p.dim == dim) & (p.level == lev)]
    write_dat(pd.DataFrame(dict(T=r.period_s, obs=np.exp(r.obs_median), pred=np.exp(r.pred_median), n=r.n)),
              f"fig_vh_{part}_{dim}_{KEY[lev]}_ml", f"median V/H, {part} {dim} {lev}, same records", run=RUN)
s = read("L_spectra.csv")
SRC = (("GMM_BC16", "BC16"), ("GMM_SBSA16", "SBSA16"), ("GMM_GA11", "GA11"), ("GMM_ZEA18", "ZEA18"),
       ("two_thirds_rule", "two3"), ("TBDY2018_TB0.5", "tbdy05"))
for w, q in s.groupby("WFID"):
    o = q[(q.source == "observed") & q.period_s.between(0.05, 10) & q.usable.astype(bool)]
    write_dat(pd.DataFrame(dict(T=o.period_s, vh=np.exp(o.ln_vh))), f"fig_vhrec_{w}_obs", f"observed V/H, WFID {w}", run=RUN)
    m = q[q.source.str.endswith("_selected")].sort_values("period_s")
    write_dat(pd.DataFrame(dict(T=m.period_s, vh=np.exp(m.ln_vh))), f"fig_vhrec_{w}_ml", f"ML V/H, WFID {w}", run=RUN)
    d = pd.DataFrame({k: np.exp(q[q.source == a].set_index("period_s").ln_vh) for a, k in SRC})
    write_dat(d.sort_index().rename_axis("T").reset_index(), f"fig_vhrec_{w}_gmm", f"empirical V/H medians, WFID {w}", run=RUN)
r = read("W_residual_quantiles.csv")
for part, sh in (("dev", 0.92), ("kseq", 1.08)):
    q = r[r.partition == part]
    write_dat(pd.DataFrame(dict(x=q.period_s * sh, q05=q.q05, q25=q.q25, q50=q.q50, q75=q.q75, q95=q.q95,
                                whi=q.q95 - q.q50, wlo=q.q50 - q.q05, bhi=q.q75 - q.q50, blo=q.q50 - q.q25)),
              f"fig_error_quant_{part}", f"residual quantiles, {part}", run=RUN)
c = read("W_obs_pred_cells.csv")
for T in (0.2, 1.0, 2.0, 5.0):
    q = c[c.period_s == T].assign(lc=lambda d: np.log10(d["count"])).sort_values("count")
    write_dat(q[["pred", "obs", "lc"]], f"fig_obs_pred_T{T:g}", f"cells of 0.1 ln units, log10(count), T={T:g} s", run=RUN)
t = read("L_residual_trends.csv")
for T in (0.2, 5.0):
    for xv in ("Rhyp", "Vs30"):
        for ds, grp, key, sh in (("dev_grouped_oof", "seen_pre2023", "dev", 0.95), ("kseq_locked", "seen_pre2023", "seen", 1.0),
                                 ("kseq_locked", "unseen_pre2023", "unseen", 1.05)):
            q = t[(t.period_s == T) & (t.dataset == ds) & (t.x == xv) & (t.value == "r_within") & (t.station_group == grp)
                  & (t.n >= 3)].sort_values("x_median")
            assert len(q)
            write_dat(pd.DataFrame(dict(x=q.x_median * sh, mean=q["mean"], se=q.se, n=q.n)), f"fig_trend_{xv}_{key}_T{T:g}",
                      f"within-event residual vs {xv}, {ds} {grp}, T={T:g} s (bins with n >= 3)", run=RUN)
