"""F9 data (round 2, referee item 1): RMSE of the CV-selected model under earthquake-grouped, station-grouped,
earthquake x station and size-matched control CV versus the locked RMSE (seed 0), and the station-minus-earthquake
CV difference for the selected model, LightGBM and Ridge with two-way bootstrap CIs.
Sources: results/H_cv_schemes.csv, results/H_gap_decomposition.csv (round-2 full run)."""
import pandas as pd
from _common import PER, RUN2, read, selected, write_dat

c = read("H_cv_schemes.csv")
c = c[c.subset == "all"]
g = read("H_gap_decomposition.csv")
sel = selected()
rows = []
for T in PER:
    m = sel[T]
    q = lambda mod, sch: c[(c.period_s == T) & (c.model == mod) & (c.scheme == sch)].iloc[0]
    r = dict(T=T)
    for sch, k in (("event_cv_s0", "ev"), ("station_cv", "st"), ("double_cv", "dbl"), ("control_cv", "ctl")):
        r[k] = q(m, sch).rmse
    lk = g[(g.period_s == T) & (g.model == m) & (g.component == "RL_locked")].iloc[0]
    r.update(lock=lk.estimate, lock_lo=lk.estimate - lk.ci_lo_event, lock_hi=lk.ci_hi_event - lk.estimate)
    for mod, k, f in ((m, "sel", 1.0), ("LightGBM", "lgbm", 0.93), ("RidgePhysics", "ridge", 1.07)):
        x = q(mod, "station_cv")
        r.update({f"x_{k}": T * f, f"d_{k}": x.d_rmse_vs_ref, f"d_{k}_lo": x.d_rmse_vs_ref - x.d_rmse_ci_lo_two_way,
                  f"d_{k}_hi": x.d_rmse_ci_hi_two_way - x.d_rmse_vs_ref})
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_cv_schemes",
          "RMSE by CV scheme (selected model, seed 0), locked RMSE with event-bootstrap CI; station-minus-earthquake CV "
          "difference with two-way bootstrap CI", run=RUN2)
