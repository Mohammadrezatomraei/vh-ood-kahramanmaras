"""F4 data: locked RMSE by station group and by shock group (CV-selected model, seed 0).

Error bars (round 3, referee round 2 O7: plot two-way intervals where they exist):
  aftershocks    -> 95% TWO-WAY bootstrap (I_contrasts.csv quantity aftershock_rmse, seen_def global =
                    ledger con2.T*.<sel>.global.aftershock_rmse); same point value as A_diagnostics (asserted).
  seen / unseen  -> 95% earthquake bootstrap (A_diagnostics.csv): no group-level two-way CI was computed
                    (s10 stores only the unseen - seen DIFFERENCE, con2.*.d_rmse_unseen_minus_seen).
  mainshocks     -> no CI exported: only two events (degenerate earthquake bootstrap).
The earthquake-bootstrap bounds of the aftershock series are kept in after_lo_ev / after_hi_ev (not plotted).
"""
import pandas as pd
from _common import PER, RUN2, read, selected, write_dat

dg = read("A_diagnostics.csv")
ic = read("I_contrasts.csv")
sel = selected()
rows = []
for T in PER:
    r = {"T": T}
    for dim, grp, key, f in (("station_group", "seen_pre2023", "seen", 0.94), ("station_group", "unseen_pre2023", "unseen", 1.06),
                             ("shock_group", "mainshock", "main", 0.94), ("shock_group", "aftershock", "after", 1.06)):
        q = dg[(dg.period_s == T) & (dg.model == sel[T]) & (dg.dimension == dim) & (dg.group == grp)].iloc[0]
        r.update({f"x_{key}": T * f, key: q.rmse, f"{key}_lo": q.rmse - q.rmse_lo, f"{key}_hi": q.rmse_hi - q.rmse,
                  f"n_{key}": int(q.n)})
    tw = ic[(ic.period_s == T) & (ic.model == sel[T]) & (ic.seen_def == "global") & (ic.quantity == "aftershock_rmse")]
    assert len(tw) == 1, (T, len(tw))
    tw = tw.iloc[0]
    assert abs(tw.estimate - r["after"]) < 1e-9, (T, tw.estimate, r["after"])
    r["after_lo_ev"], r["after_hi_ev"] = r["after_lo"], r["after_hi"]
    r["after_lo"], r["after_hi"] = r["after"] - tw.ci_lo_two_way, tw.ci_hi_two_way - r["after"]
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_seen_unseen",
          "locked RMSE by group, CV-selected model, seed 0; station groups: 95% earthquake-bootstrap CI; aftershocks: "
          "95% two-way bootstrap CI; mainshocks: no CI", run=RUN2)
