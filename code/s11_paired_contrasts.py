"""Round 2, referee items 7 and 10: paired bootstrap CIs for the T6 (joint / rich vs core LightGBM)
and T8 (robustness variants vs base) contrasts, and rich-field missingness.

No model is refitted. Inputs: preds/A_T* (s01 core LightGBM, seeds), preds/A2_rich_T*, preds/A2_joint
(s02, round 2), preds/G_T* (s08, round 2).
For each contrast, arm and base are evaluated on the SAME records (intersection of non-missing
predictions); for each seed s the RMSE difference d_s = RMSE(arm_s) - RMSE(base_s) is computed on the
same bootstrap replicate (event bootstrap; two-way pigeonhole bootstrap with station resampling
stratified by seen/unseen), and the reported contrast is the mean over the main seeds, so the point
estimate equals the difference of the 3-seed mean RMSEs reported in round 1 (T6, T8).
sig_event / sig_two_way = 95 % CI excludes 0 (the colouring rule for the revised tables).
"""
import time

import numpy as np
import pandas as pd

import common as C

VARIANTS = ["dist_repi", "dist_rjb_fill", "vs30_flag", "vs30_proxy_nan", "vs30_measured", "strict_period"]


def paired(T, table, contrast, frame, arm_cols, base_cols, seen, B, seed):
    """frame: rows of one partition; arm_cols/base_cols: lists of per-seed prediction columns (same order)."""
    rows = []
    ok = np.ones(len(frame), bool)
    for c in arm_cols + base_cols:
        ok &= frame[c].notna().to_numpy()
    f = frame[ok]
    if len(f) == 0:
        return rows
    y = f.y.to_numpy()
    vals = {}
    for i, (ca, cb) in enumerate(zip(arm_cols, base_cols)):
        vals[f"a{i}"], vals[f"b{i}"] = y - f[ca].to_numpy(), y - f[cb].to_numpy()
    part = f.part.iloc[0]
    sn = seen[ok] if seen is not None else None
    masks = {"all": np.ones(len(f), bool)}
    if part == "kseq":
        masks.update(seen_pre2023=sn, unseen_pre2023=~sn)
    ev, st = f.EQID.to_numpy(), f.STID.to_numpy()
    outs = {"event": C.cluster_bootstrap(vals, masks, ev, st, B=B, seed=seed, mode="event"),
            "two_way": C.cluster_bootstrap(vals, masks, ev, st, B=B, seed=seed + 1, mode="two_way",
                                           st_strata=sn if part == "kseq" else None)}
    ns = len(arm_cols)
    cond = "dev_grouped_cv" if part == "dev" else part
    for g, m in masks.items():
        if m.sum() == 0:
            continue
        rm = lambda k: float(np.sqrt(np.mean(vals[k][m] ** 2)))
        bi = lambda k: float(np.mean(vals[k][m]))
        row = dict(period_s=T, table=table, contrast=contrast, condition=cond, station_group=g, n=int(m.sum()),
                   n_seeds=ns, rmse_arm=np.mean([rm(f"a{i}") for i in range(ns)]),
                   rmse_base=np.mean([rm(f"b{i}") for i in range(ns)]),
                   d_rmse=np.mean([rm(f"a{i}") - rm(f"b{i}") for i in range(ns)]),
                   d_bias=np.mean([bi(f"a{i}") - bi(f"b{i}") for i in range(ns)]), B=B)
        for mode, o in outs.items():
            d_r = np.mean([o[(f"a{i}", g)][1] - o[(f"b{i}", g)][1] for i in range(ns)], axis=0)
            d_b = np.mean([o[(f"a{i}", g)][0] - o[(f"b{i}", g)][0] for i in range(ns)], axis=0)
            row[f"d_rmse_ci_lo_{mode}"], row[f"d_rmse_ci_hi_{mode}"] = C.ci_nan(d_r)
            row[f"d_bias_ci_lo_{mode}"], row[f"d_bias_ci_hi_{mode}"] = C.ci_nan(d_b)
            lo, hi = row[f"d_rmse_ci_lo_{mode}"], row[f"d_rmse_ci_hi_{mode}"]
            row[f"sig_{mode}"] = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
        rows.append(row)
    return rows


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, seeds, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s11_paired_contrasts" + tag)
    df = C.load_data()
    rows, miss = [], []
    J = pd.read_csv(C.PREDS / f"A2_joint{tag}.csv.gz")
    for T in periods:
        tt = time.time()
        A = pd.read_csv(C.PREDS / f"A_T{T:g}{tag}.csv.gz").merge(df[["WFID", "seen_station"]], on="WFID", how="left")
        core = [f"pred_LightGBM_s{s}" for s in seeds]
        R = pd.read_csv(C.PREDS / f"A2_rich_T{T:g}{tag}.csv.gz")[["WFID"] + [f"pred_rich_s{s}" for s in seeds]]
        Jt = J[np.isclose(J.period_s, T)][["WFID"] + [f"pred_joint_s{s}" for s in seeds]]
        M = A.merge(R, on="WFID", how="left", validate="1:1").merge(Jt, on="WFID", how="left", validate="1:1")
        for part in ("dev", "kseq", "oth23"):
            f = M[M.part == part].reset_index(drop=True)
            sn = f.seen_station.to_numpy().astype(bool)
            for exp, cols in (("rich_minus_core", [f"pred_rich_s{s}" for s in seeds]),
                              ("joint_minus_core", [f"pred_joint_s{s}" for s in seeds])):
                rows += paired(T, "T6", exp, f, cols, core, sn, B, 400)
        G = pd.read_csv(C.PREDS / f"G_T{T:g}{tag}.csv.gz").merge(df[["WFID", "seen_station"]], on="WFID", how="left")
        for part in ("dev", "kseq", "oth23"):
            f = G[G.part == part].reset_index(drop=True)
            sn = f.seen_station.to_numpy().astype(bool)
            for v in VARIANTS:
                rows += paired(T, "T8", f"{v}_minus_base", f, [f"pred_{v}_s{s}" for s in seeds],
                               [f"pred_base_s{s}" for s in seeds], sn, B, 500)
        # rich-field missingness (share non-missing) by partition / station group, usable records at T
        u = df[C.usable(df, T)]
        for part in ("dev", "kseq", "oth23"):
            d = u[u.part == part]
            groups = {"all": d}
            if part == "kseq":
                groups.update(seen_pre2023=d[d.seen_station], unseen_pre2023=d[~d.seen_station])
            for g, dd in groups.items():
                for fld in C.RICH_EXTRA:
                    miss.append(dict(period_s=T, partition=part, station_group=g, field=fld, n=len(dd),
                                     share_nonmissing=float(dd[fld].notna().mean()) if len(dd) else np.nan,
                                     n_stations_with_value=int(dd.loc[dd[fld].notna(), "STID"].nunique())))
        L.log(f"T={T} done {time.time() - tt:.1f}s")
    res = pd.DataFrame(rows)
    o1 = C.RES / f"J_paired_contrasts{tag}.csv"; res.to_csv(o1, index=False)
    o2 = C.RES / f"J_rich_missingness{tag}.csv"; pd.DataFrame(miss).to_csv(o2, index=False)
    L.log(res[res.station_group == "all"][["period_s", "table", "contrast", "condition", "d_rmse", "d_rmse_ci_lo_event",
                                           "d_rmse_ci_hi_event", "sig_event", "sig_two_way"]].round(4).to_string())
    C.write_stamp("s11_paired_contrasts" + tag, 0, t0, [o1, o2], extra=dict(periods=periods, seeds=seeds, B=B))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
