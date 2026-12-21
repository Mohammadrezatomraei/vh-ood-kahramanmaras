"""Item G: robustness of the LightGBM conclusions (hyper-parameters fixed at the step-A best
LightGBM configuration per period; no re-tuning, so only the input treatment changes).

Variants (train on dev, evaluate dev grouped-CV OOF, K-seq, other-2023; K-seq also by station group):
  base             CORE (Mag, Depth, Rhyp, Vs30, Stat_Elevation)
  dist_repi        Rhyp replaced by Repi
  dist_rjb_fill    Rhyp replaced by RJB where available, Rhyp otherwise
  vs30_flag        CORE + proxy indicator (Vs30_Flag == 4)
  vs30_proxy_nan   proxy Vs30 set to missing (native NaN handling)
  vs30_measured    train and test only on records with measured/reported Vs30 (Vs30_Flag 1-3)
  strict_period    train and test only on records with T <= 0.8 * Usable_Period (stricter rule)
For the two subset variants the base model is also scored on the same subset (eval_set column),
so comparisons are like-for-like. Seed variability: base with 10 seeds.
Round 2 (referee item 10): per-record predictions of every variant for the main seeds are stored in
preds/G_T{T}{tag}.csv.gz (pred_<variant>_s<seed>; dev rows = grouped-CV OOF, test rows = refit on dev;
NaN where a record is outside the variant's evaluation set) for paired bootstraps in s11. Nothing else
changes.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C


def design(d, variant):
    X = d[C.CORE].copy()
    if variant == "dist_repi":
        X["Rhyp"] = d["Repi"].to_numpy()
        X = X.rename(columns={"Rhyp": "Repi"})
    elif variant == "dist_rjb_fill":
        X["Rhyp"] = d["RJB"].fillna(d["Rhyp"]).to_numpy()
        X = X.rename(columns={"Rhyp": "RJB_fill"})
    elif variant == "vs30_flag":
        X["Vs30_proxy"] = (d["Vs30_Flag"] == 4).astype(float).to_numpy()
    elif variant == "vs30_proxy_nan":
        X["Vs30"] = d["Vs30"].where(d["Vs30_Flag"] != 4).to_numpy()
    return X


def _run(params, seed, Xtr, ytr, Xtes):
    ps, _ = C.fit_predict("LightGBM", params, seed, Xtr, ytr, Xtes, n_jobs=1)
    return ps


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, seeds, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s08_robustness" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    cfg = C.load_best_configs(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    seed_var = list(range(3 if (a.smoke or a.preflight) else 10))
    variants = ["base", "dist_repi", "dist_rjb_fill", "vs30_flag", "vs30_proxy_nan", "vs30_measured", "strict_period"]
    rows = []
    for T in periods:
        tt = time.time()
        params = cfg[str(float(T))]["LightGBM"]
        u_ = df[C.usable(df, T)]
        store = u_[["WFID", "EQID", "STID", "part"]].reset_index(drop=True)
        store["y"] = u_[C.ycol(T)].to_numpy()
        pos = pd.Series(np.arange(len(store)), index=store.WFID.to_numpy())
        store_cols = {}
        for v in variants:
            if v == "vs30_measured":
                keep = lambda d: d[d.Vs30_Flag.isin([1, 2, 3])]
                fac = 1.0
            elif v == "strict_period":
                keep = lambda d: d
                fac = 0.8
            else:
                keep = lambda d: d
                fac = 1.0
            dev = keep(C.subset(df, T, "dev", fac)).reset_index(drop=True)
            tests = {p: keep(C.subset(df, T, p, fac)).reset_index(drop=True) for p in ("kseq", "oth23")}
            X, y, g = design(dev, v), dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy()
            folds = C.grouped_folds(g)
            ss = seed_var if v == "base" else seeds
            jobs = []
            for s in ss:
                for k, (tr, va) in enumerate(folds):
                    jobs.append((s, k))
                jobs.append((s, -1))
            outs = par(delayed(_run)(params, s, X.iloc[folds[k][0]] if k >= 0 else X,
                                     y[folds[k][0]] if k >= 0 else y,
                                     [X.iloc[folds[k][1]]] if k >= 0 else [design(tests["kseq"], v), design(tests["oth23"], v)])
                       for s, k in jobs)
            for s in ss:
                oof = np.full(len(y), np.nan)
                for (s2, k), p in zip(jobs, outs):
                    if s2 == s and k >= 0:
                        oof[folds[k][1]] = p[0]
                    if s2 == s and k == -1:
                        pk, po = p
                if s in seeds:
                    arr = np.full(len(store), np.nan)
                    arr[pos.loc[dev.WFID.to_numpy()].to_numpy()] = oof
                    arr[pos.loc[tests["kseq"].WFID.to_numpy()].to_numpy()] = pk
                    arr[pos.loc[tests["oth23"].WFID.to_numpy()].to_numpy()] = po
                    store_cols[f"pred_{v}_s{s}"] = arr
                rows.append(dict(period_s=T, variant=v, eval_set=v, condition="dev_grouped_cv", station_group="all",
                                 seed=s, **C.metrics(y, oof)))
                for part, pp in (("kseq", pk), ("oth23", po)):
                    t_ = tests[part]
                    groups = {"all": np.ones(len(t_), bool)}
                    if part == "kseq":
                        groups.update(seen_pre2023=t_.seen_station.to_numpy(), unseen_pre2023=~t_.seen_station.to_numpy())
                    for gname, gm in groups.items():
                        if gm.sum() == 0:
                            continue
                        rows.append(dict(period_s=T, variant=v, eval_set=v, condition=part, station_group=gname, seed=s,
                                         **C.metrics(t_[C.ycol(T)].to_numpy()[gm], pp[gm])))
                if v == "base":
                    # base scored on the subsets used by subset variants (like-for-like)
                    for sub, mask_fn in (("vs30_measured", lambda d: d.Vs30_Flag.isin([1, 2, 3]).to_numpy()),
                                         ("strict_period", lambda d: (d.Usable_Period * 0.8 >= T - 1e-12).to_numpy())):
                        mdv = mask_fn(dev)
                        rows.append(dict(period_s=T, variant="base", eval_set=sub, condition="dev_grouped_cv",
                                         station_group="all", seed=s, **C.metrics(y[mdv], oof[mdv])))
                        for part, pp in (("kseq", pk), ("oth23", po)):
                            t_ = tests[part]
                            mt = mask_fn(t_)
                            groups = {"all": mt}
                            if part == "kseq":
                                groups.update(seen_pre2023=mt & t_.seen_station.to_numpy(),
                                              unseen_pre2023=mt & ~t_.seen_station.to_numpy())
                            for gname, gm in groups.items():
                                if gm.sum() == 0:
                                    continue
                                rows.append(dict(period_s=T, variant="base", eval_set=sub, condition=part,
                                                 station_group=gname, seed=s,
                                                 **C.metrics(t_[C.ycol(T)].to_numpy()[gm], pp[gm])))
        pd.concat([store, pd.DataFrame(store_cols)], axis=1).to_csv(C.PREDS / f"G_T{T:g}{tag}.csv.gz", index=False)
        L.log(f"T={T} done {time.time() - tt:.1f}s")
    res = pd.DataFrame(rows)
    o1 = C.RES / f"G_robustness_seeds{tag}.csv"; res.to_csv(o1, index=False)
    main_seeds = set(seeds)
    r3 = res[(res.variant != "base") | res.seed.isin(main_seeds)]
    agg = r3.groupby(["period_s", "variant", "eval_set", "condition", "station_group"]).agg(
        n=("n", "first"), n_seeds=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        bias_mean=("bias", "mean"), bias_sd=("bias", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean")).reset_index()
    sv = res[(res.variant == "base") & (res.eval_set == "base")].groupby(["period_s", "condition", "station_group"]).agg(
        n=("n", "first"), n_seeds=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        rmse_min=("rmse", "min"), rmse_max=("rmse", "max"), bias_mean=("bias", "mean"), bias_sd=("bias", "std")).reset_index()
    o2 = C.RES / f"G_robustness_summary{tag}.csv"; agg.to_csv(o2, index=False)
    o3 = C.RES / f"G_seed_variability{tag}.csv"; sv.to_csv(o3, index=False)
    L.log(agg[(agg.condition == "kseq") & (agg.station_group == "all")].round(4).to_string())
    L.log(sv.round(4).to_string())
    C.write_stamp("s08_robustness" + tag, 0, t0, [o1, o2, o3] + [C.PREDS / f"G_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, seeds=seeds, seed_var=seed_var))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
