"""F5 data (round 2): crossed-REML variance components of the CV-selected model with 95% Wald CIs (observed
information, log-variance scale): development grouped-CV OOF, locked K-seq (all stations), locked K-seq restricted to
stations seen before 2023, and other 2023 earthquakes. Parametric-bootstrap CIs (B = 100) stay in the ledger (vc2.*).
Source: results/I_variance_components.csv (round-2 full run). x offsets only separate the error bars."""
import pandas as pd
from _common import PER, RUN2, read, selected, write_dat

v = read("I_variance_components.csv")
sel = selected()
rows = []
for T in PER:
    r = {"T": T}
    for ds, key, f in (("dev", "dev", 0.92), ("kseq", "lock", 0.97), ("kseq_seen", "seen", 1.03), ("oth23", "oth", 1.08)):
        q = v[(v.period_s == T) & (v.model == sel[T]) & (v.dataset == ds)].iloc[0]
        r[f"x_{key}"] = T * f
        for c in ("tau", "phi_s2s", "phi_ss"):
            r[f"{c}_{key}"] = q[c]
            r[f"{c}_{key}_lo"] = q[c] - q[f"{c}_wald_lo"]
            r[f"{c}_{key}_hi"] = q[f"{c}_wald_hi"] - q[c]
    rows.append(r)
write_dat(pd.DataFrame(rows), "fig_variance", "tau, phi_S2S, phi_SS (ln units) of the selected model with Wald 95% CI "
          "distances; dev = grouped-CV OOF, lock = locked K-seq, seen = locked seen stations, oth = other 2023", run=RUN2)
