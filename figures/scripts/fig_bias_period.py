"""F3 data: locked mean residual (bias) by period, all records (3-seed mean) and by station group (seed 0).

Error bars (round 3, referee round 2 O7: plot two-way intervals where they exist):
  all records    -> 95% TWO-WAY (earthquake x station, pigeonhole) bootstrap of the seed-0 model
                    (I_contrasts.csv quantity kseq_bias, seen_def global = ledger con2.T*.<sel>.global.kseq_bias);
                    the bar ends at the two-way CI bounds, as the round-1 bar ended at the seed-0 event-bootstrap bounds.
  seen / unseen  -> 95% earthquake bootstrap (A_diagnostics.csv): no group-level two-way CI was computed
                    (s10 stores only the unseen - seen DIFFERENCE, con2.*.d_bias_unseen_minus_seen).
The round-1 event-bootstrap bounds of the all-records series are kept in all_lo_ev / all_hi_ev (not plotted).
"""
import pandas as pd
from _common import PER, RUN2, read, selected, write_dat

s = read("A_selected.csv")
dg = read("A_diagnostics.csv")
ic = read("I_contrasts.csv")
sel = selected()
rows = []
for T in PER:
    a = s[s.period_s == T].iloc[0]
    tw = ic[(ic.period_s == T) & (ic.model == sel[T]) & (ic.seen_def == "global") & (ic.quantity == "kseq_bias")]
    assert len(tw) == 1, (T, len(tw))
    tw = tw.iloc[0]
    r = dict(T=T, all=a.kseq_bias, all_lo=a.kseq_bias - tw.ci_lo_two_way, all_hi=tw.ci_hi_two_way - a.kseq_bias,
             all_lo_ev=a.kseq_bias - a.kseq_bias_ci_lo, all_hi_ev=a.kseq_bias_ci_hi - a.kseq_bias)
    assert r["all_lo"] > 0 and r["all_hi"] > 0, T
    for grp, key, f in (("seen_pre2023", "seen", 0.92), ("unseen_pre2023", "unseen", 1.08)):
        q = dg[(dg.period_s == T) & (dg.model == sel[T]) & (dg.dimension == "station_group") & (dg.group == grp)].iloc[0]
        r.update({f"x_{key}": T * f, key: q.bias, f"{key}_lo": q.bias - q.bias_lo, f"{key}_hi": q.bias_hi - q.bias})
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_bias_period",
          "locked bias (ln units) of the CV-selected model; all records: 3-seed mean with 95% two-way bootstrap CI "
          "(seed 0); station groups: seed 0 with 95% earthquake-bootstrap CI", run=RUN2)
