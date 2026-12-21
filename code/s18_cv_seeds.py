"""Round 4, E4 (external reviewer major 9): fitting-seed and fold-seed replication of the CV-scheme comparison.

Per period, for the CV-selected model, RidgePhysics and (where ridge is selected) the best GBDT by s01 grouped-CV
RMSE, s01 best configurations (no re-tuning):
  replicate 0 = the existing s01 / s09 predictions (GroupKFold folds, training seed 0); the station-grouped CV
                of the first model is recomputed as a reproduction check (must equal s09 exactly);
  replicate r (default r = 1, 2) = training seed r AND fold seed r: events and stations are assigned to 5 folds by
                a seeded random, record-balanced group assignment (r4lib.seeded_group_folds, seeds 100 + r and
                200 + r); the event x station double design (25 cells) and the size-matched control (train event not
                in E_i, station not in S_(j+1 mod 5)) are rebuilt from these folds exactly as in s09.
Schemes: event CV, station CV, double CV, control CV. Contrasts per replicate (two-way bootstrap, seed 1800 + r):
station - event, double - event, double - control. Summary over replicates: mean, SD, min, max.
Checkpoints: results/cache/s18_ckpt<tag>/T<T>_rep<r>.pkl.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel

import common as C
import r4lib as R

SCHEMES = ["event", "station", "double", "control"]
CONTRASTS = [("station_minus_event", "station", "event"), ("double_minus_event", "double", "event"),
             ("double_minus_control", "double", "control")]


def design(g, st, ev_f, st_f):
    fe, fs = R.fold_ids(ev_f, len(g)), R.fold_ids(st_f, len(st))
    cells = [(i, j) for i in range(5) for j in range(5) if ((fe == i) & (fs == j)).any()]
    dbl = [(np.flatnonzero((fe != i) & (fs != j)), np.flatnonzero((fe == i) & (fs == j))) for i, j in cells]
    ctl = [(np.flatnonzero((fe != i) & (fs != (j + 1) % 5)), np.flatnonzero((fe == i) & (fs == j))) for i, j in cells]
    return dbl, ctl


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--rep-seeds", default="1,2")
    a = ap.parse_args()
    periods, n_configs, _, B, tag = C.resolve_args(a)
    reps = [int(x) for x in a.rep_seeds.split(",")]
    t0 = time.time()
    L = C.Logger("s18_cv_seeds" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    sel = C.load_selected(tag)
    cfg = C.load_best_configs(tag)
    summ = pd.read_csv(C.RES / f"A_summary{tag}.csv")
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    L.log("periods", periods, "replicates", reps, "B", B, "n_jobs", C.N_JOBS)
    ck_dir = C.CACHE / f"s18_ckpt{tag}"
    sig = dict(smoke=bool(a.smoke), v=1, code=R.code_sig(__file__))
    cv_rows, con_rows, checks = [], [], []
    units = 0.0

    def chk(name, ours, ref, tol, detail=""):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok,
                           detail=detail))
        if not ok:
            L.log(f"CHECK FAILED {name}: ours {ours} ref {ref} {detail}")

    for T in periods:
        tT = time.time()
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        P = C.load_A_preds(T, df, tag)
        Pd = P[P.part == "dev"].reset_index(drop=True)
        assert (Pd.WFID.to_numpy() == dev.WFID.to_numpy()).all()
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        Hd = H[H.part == "dev"].reset_index(drop=True)
        assert (Hd.WFID.to_numpy() == dev.WFID.to_numpy()).all()
        X, y, g, st = dev[C.CORE], dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
        nd = len(y)
        models = [sel[T], "RidgePhysics"]
        if sel[T] == "RidgePhysics":
            s_ = summ[np.isclose(summ.period_s, T) & (summ.condition == "dev_grouped_cv") & summ.model.isin(C.GBDT)]
            models.append(s_.sort_values("rmse_mean").model.iloc[0])
        models = list(dict.fromkeys(models))
        ev0, st0 = C.grouped_folds(g), C.station_folds(st)
        oof = {}  # (model, rep, scheme) -> OOF
        # ---- replicate 0: existing predictions (computed with the standard folds if s09 lacks the model)
        for m in models:
            params = cfg[str(float(T))][m]
            oof[(m, 0, "event")] = Pd[f"pred_{m}_s0"].to_numpy()
            if f"stcv_{m}" in Hd:
                for s, col in (("station", "stcv"), ("double", "dbl"), ("control", "ctl")):
                    oof[(m, 0, s)] = Hd[f"{col}_{m}"].to_numpy()
            else:
                def run0(m=m, params=params):
                    dbl, ctl = design(g, st, ev0, st0)
                    return {s: R.oof_from(X, y, m, params, 0, f, par) for s, f in (("station", st0), ("double", dbl),
                                                                                   ("control", ctl))}
                o = R.ckpt(ck_dir, f"T{T:g}_rep0_{m}", sig, run0, L)
                for s in o:
                    oof[(m, 0, s)] = o[s]
                units += (4 + 32) * nd / 31321 if m in C.GBDT else 0
        m0 = models[0]
        if f"stcv_{m0}" in Hd:
            o = R.ckpt(ck_dir, f"T{T:g}_repro_{m0}", sig,
                       lambda: R.oof_from(X, y, m0, cfg[str(float(T))][m0], 0, st0, par), L)
            chk(f"rep0_station_cv_equals_s09_T{T:g}_{m0}", R.rmse(y - o), R.rmse(y - oof[(m0, 0, "station")]), 1e-9)
            units += 4 * nd / 31321 if m0 in C.GBDT else 0
        # ---- replicates r: training seed r, fold seed r
        for r in reps:
            ev_f = R.seeded_group_folds(g, 5, 100 + r)
            st_f = R.seeded_group_folds(st, 5, 200 + r)
            for tr, te in ev_f:
                assert not set(g[tr]) & set(g[te])
            for tr, te in st_f:
                assert not set(st[tr]) & set(st[te])
            same_ev = sorted(frozenset(g[te]) for _, te in ev_f) == sorted(frozenset(g[te]) for _, te in ev0)
            same_st = sorted(frozenset(st[te]) for _, te in st_f) == sorted(frozenset(st[te]) for _, te in st0)
            chk(f"rep{r}_folds_differ_T{T:g}", float(same_ev or same_st), 0.0, 0, "fold partition identical to replicate 0")
            dbl, ctl = design(g, st, ev_f, st_f)
            for m in models:
                params = cfg[str(float(T))][m]

                def run_r(m=m, params=params, r=r, ev_f=ev_f, st_f=st_f, dbl=dbl, ctl=ctl):
                    return {s: R.oof_from(X, y, m, params, r, f, par)
                            for s, f in (("event", ev_f), ("station", st_f), ("double", dbl), ("control", ctl))}
                o = R.ckpt(ck_dir, f"T{T:g}_rep{r}_{m}", sig, run_r, L)
                for s in SCHEMES:
                    assert np.isfinite(o[s]).all(), f"missing OOF {m} rep {r} {s}"
                    oof[(m, r, s)] = o[s]
                units += (8 + 32) * nd / 31321 if m in C.GBDT else 0
            if models[0] in C.GBDT:
                d_ = float(np.max(np.abs(oof[(models[0], r, "event")] - oof[(models[0], 0, "event")])))
                chk(f"rep{r}_predictions_differ_T{T:g}", float(d_ > 1e-9), 1.0, 0, f"max |rep - rep0| event OOF {d_:.3g}")
        # ---- metrics and contrasts
        for m in models:
            for r in [0] + reps:
                vals = {s: y - oof[(m, r, s)] for s in SCHEMES}
                bt = R.two_way(vals, nd, g, st, B, 1800 + r)
                for s in SCHEMES:
                    cv_rows.append(dict(period_s=T, model=m, selected=m == sel[T], replicate=r, train_seed=r,
                                        fold_seed="GroupKFold" if r == 0 else f"{100 + r}/{200 + r}", scheme=s, n=nd,
                                        rmse=R.rmse(vals[s]), bias=float(np.mean(vals[s])), **R.ci_row("rmse", bt[(s, "all")][1])))
                for nm, s1, s0 in CONTRASTS:
                    con_rows.append(dict(period_s=T, model=m, selected=m == sel[T], replicate=r, contrast=nm,
                                         d_rmse=R.rmse(vals[s1]) - R.rmse(vals[s0]),
                                         **R.ci_row("d_rmse", bt[(s1, "all")][1] - bt[(s0, "all")][1]), B=B))
        out = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        for (m, r, s), v in oof.items():
            out[f"{s[:3]}_{m}_r{r}"] = np.concatenate([v, np.full(len(out) - nd, np.nan)])
        out.to_csv(C.PREDS / f"R_T{T:g}{tag}.csv.gz", index=False)
        cn = pd.DataFrame([c for c in con_rows if c["period_s"] == T])
        L.log(f"T={T}: " + cn.pivot_table(index=["model", "contrast"], columns="replicate", values="d_rmse").round(4).to_string()
              + f"\n  {time.time() - tT:.1f}s")
    CN = pd.DataFrame(con_rows)
    S = CN.groupby(["period_s", "model", "selected", "contrast"]).d_rmse.agg(
        n_reps="count", mean="mean", sd="std", min="min", max="max").reset_index()
    CV = pd.DataFrame(cv_rows)
    S2 = CV.groupby(["period_s", "model", "selected", "scheme"]).rmse.agg(
        n_reps="count", mean="mean", sd="std", min="min", max="max").reset_index().rename(columns={"scheme": "contrast"})
    S2["contrast"] = "rmse_" + S2["contrast"]
    S = pd.concat([S, S2], ignore_index=True)
    outs = []
    for name, d in (("R_seed_cv", CV), ("R_seed_contrasts", CN), ("R_seed_summary", S), ("R_repro_checks", pd.DataFrame(checks))):
        p = C.RES / f"{name}{tag}.csv"
        d.to_csv(p, index=False)
        outs.append(p)
    L.log(S[S.contrast.isin([c[0] for c in CONTRASTS])].round(4).to_string())
    nbad = int((~pd.DataFrame(checks).ok).sum()) if checks else 0
    C.write_stamp("s18_cv_seeds" + tag, 0, t0, outs + [C.PREDS / f"R_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, replicates=reps, B=B, fit_units=round(units, 2), n_jobs=C.N_JOBS,
                             repro_failed=nbad))
    L.log(f"total {time.time() - t0:.1f}s; full-size-equivalent fit units {units:.1f}")


if __name__ == "__main__":
    main()
