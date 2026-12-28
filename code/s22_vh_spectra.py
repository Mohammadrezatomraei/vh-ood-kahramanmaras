"""Descriptive V/H spectra and error summaries for the spectra and error-analysis figures. No model is fitted.

Inputs : SMD-TR TargetDataPeriodes.csv (H/V at 111 periods), stored s01 predictions (seed 0, CV-selected family).
Outputs: results/W_spectra_groups.csv     quantiles of observed ln(V/H) per group and period (records usable at T)
         results/W_spectra_pred.csv       observed and predicted medians on identical records at the 7 model periods
         results/W_residual_quantiles.csv residual quantiles, development grouped-CV OOF and locked sequence
         results/W_obs_pred_cells.csv     2-D counts of observed versus predicted ln(V/H), locked sequence
         results/W_checks.csv             agreement with the model targets and the reported seed-0 bias / RMSE
"""
import re
import time

import numpy as np
import pandas as pd

import common as C

MIN_N = 30  # smallest group size for which quantiles are written
Q = [0.05, 0.16, 0.25, 0.5, 0.75, 0.84, 0.95]


def groups(d):
    """name -> boolean mask; same bins as the diagnostics of s01."""
    k, g = (d.part == "kseq").to_numpy(), {}
    g["dev|all|all"], g["kseq|all|all"] = (d.part == "dev").to_numpy(), k
    for dim, col, labs in (("dist", "dist_bin", C.DIST_BINS[1]), ("mag", "mag_bin", C.MAG_BINS[1]),
                           ("vs30", "vs30_bin", C.VS30_BINS[1])):
        for b in labs:
            g[f"kseq|{dim}|{b}"] = k & (d[col] == b).to_numpy()
    seen = d.seen_station.to_numpy(bool)
    g["kseq|station|seen"], g["kseq|station|unseen"] = k & seen, k & ~seen
    return g


def main():
    t0 = time.time()
    df = C.load_data()
    path = C.RAW / "Intensity Measures/TargetDataPeriodes.csv"
    cols = [c for c in pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns if re.fullmatch(r"T\d+_\d{3}s", c)]
    per = np.array([float(c[1:-1].replace("_", ".")) for c in cols])
    keep = (per >= 0.05) & (per <= 10.0)
    cols, per = [c for c, k in zip(cols, keep) if k], per[keep]
    sp = pd.read_csv(path, usecols=["WFID"] + cols, encoding="utf-8-sig", dtype={c: "float32" for c in cols})
    sp = sp.set_index("WFID").loc[df.WFID]
    G, rows, chk = groups(df), [], []
    for c, T in zip(cols, per):
        y = -np.log(sp[c].to_numpy(float))
        u = (df.Usable_Period.to_numpy() >= T - 1e-12) & np.isfinite(y)
        for name, m in G.items():
            v = y[m & u]
            if len(v) >= MIN_N:
                part, dim, lev = name.split("|")
                rows.append(dict(partition=part, dim=dim, level=lev, period_s=T, n=len(v),
                                 **{f"q{int(q * 100):02d}": x for q, x in zip(Q, np.quantile(v, Q))}))
    pd.DataFrame(rows).to_csv(C.RES / "W_spectra_groups.csv", index=False)

    sel = pd.read_csv(C.RES / "A_selected.csv").set_index("period_s").selected_model
    rep = pd.read_csv(C.RES / "A_test_metrics.csv")
    pr, rq, cells = [], [], []
    ix = df.set_index("WFID")
    for T in C.PERIODS:
        p = pd.read_csv(C.PREDS / f"A_T{T:g}.csv.gz", usecols=["WFID", "part", "y", f"pred_{sel[T]}_s0"])
        p.columns = ["WFID", "part", "y", "pred"]
        d = ix.loc[p.WFID].reset_index()
        dense = -np.log(sp.loc[p.WFID, C.tcol(T)].to_numpy(float))
        r = (p.y - p.pred).to_numpy()
        k = (p.part == "kseq").to_numpy()
        q = rep[(rep.model == sel[T]) & (rep.partition == "kseq") & (rep.seed == 0) & np.isclose(rep.period_s, T)].iloc[0]
        chk.append(dict(period_s=T, model=sel[T], n=int(k.sum()), max_abs_target_diff=np.abs(dense - p.y).max(),
                        bias=r[k].mean(), bias_diff=r[k].mean() - q.bias, rmse=np.sqrt(np.mean(r[k] ** 2)),
                        rmse_diff=np.sqrt(np.mean(r[k] ** 2)) - q.rmse, n_diff=int(k.sum() - q.n)))
        for name, m in groups(d).items():
            if m.sum() >= MIN_N:
                part, dim, lev = name.split("|")
                pr.append(dict(partition=part, dim=dim, level=lev, period_s=T, n=int(m.sum()),
                               obs_median=p.y[m].median(), pred_median=p.pred[m].median()))
        for part in ("dev", "kseq"):
            v = r[(p.part == part).to_numpy()]
            rq.append(dict(partition=part, period_s=T, n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                           within_30pct=np.mean(np.abs(v) <= np.log(1.3)), within_factor2=np.mean(np.abs(v) <= np.log(2)),
                           **{f"q{int(a * 100):02d}": b for a, b in zip(Q, np.quantile(v, Q))}))
        e = np.round(np.arange(-6.0, 6.01, 0.1), 1)
        h, _, _ = np.histogram2d(p.pred[k], p.y[k], bins=[e, e])
        i, j = np.nonzero(h)
        assert h.sum() == k.sum()
        cells += [dict(period_s=T, pred=e[a] + 0.05, obs=e[b] + 0.05, count=int(h[a, b])) for a, b in zip(i, j)]
    for d, n in ((pr, "spectra_pred"), (rq, "residual_quantiles"), (cells, "obs_pred_cells"), (chk, "checks")):
        pd.DataFrame(d).to_csv(C.RES / f"W_{n}.csv", index=False)
    c = pd.DataFrame(chk)
    print(c.to_string())
    assert c.max_abs_target_diff.max() < 1e-5 and c.bias_diff.abs().max() < 1e-9 and c.rmse_diff.abs().max() < 1e-9
    assert (c.n_diff == 0).all()
    print(f"all checks passed, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
