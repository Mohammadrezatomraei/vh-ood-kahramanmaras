"""Item A (core): reproduction of the draft experiment.

Per period: random-search tuning of 4 model families with GroupKFold(5) by EQID on dev ONLY,
model selection by pooled out-of-fold (OOF) grouped-CV RMSE, refit on all dev (3 seeds for GBDTs),
evaluation on the locked K-sequence and on other-2023; random record-level 5-fold CV with the
same hyper-parameters; event-level bootstrap CIs; residual diagnostics by group;
cross-check against the author's CSVs.
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C


def _fit_fold(model, params, seed, Xtr, ytr, Xva):
    (p,), _ = C.fit_predict(model, params, seed, Xtr, ytr, [Xva], n_jobs=1)
    return p


def cv_oof(model, params, seed, X, y, folds, par):
    """Pooled OOF predictions for one configuration (folds run in parallel)."""
    outs = par(delayed(_fit_fold)(model, params, seed, X.iloc[tr], y[tr], X.iloc[va]) for tr, va in folds)
    oof = np.full(len(y), np.nan)
    for (tr, va), p in zip(folds, outs):
        oof[va] = p
    return oof


def tune(model, configs, X, y, folds, par):
    """Return list of (cid, pooled OOF RMSE, fold RMSEs, oof) for all configs; parallel over config x fold."""
    tasks = [(cid, k) for cid in range(len(configs)) for k in range(len(folds))]
    outs = par(delayed(_fit_fold)(model, configs[cid], 0, X.iloc[folds[k][0]], y[folds[k][0]],
                                  X.iloc[folds[k][1]]) for cid, k in tasks)
    res = []
    for cid in range(len(configs)):
        oof = np.full(len(y), np.nan)
        frm = []
        for (c2, k), p in zip(tasks, outs):
            if c2 == cid:
                va = folds[k][1]
                oof[va] = p
                frm.append(float(np.sqrt(np.mean((y[va] - p) ** 2))))
        res.append((cid, float(np.sqrt(np.mean((y - oof) ** 2))), frm, oof))
    return res


def group_table(d, resid, T, model, boot, seed=0):
    """Diagnostics by group (author's schema + event-bootstrap CIs)."""
    rows = []
    dims = {"distance_bin": d["dist_bin"], "magnitude_bin": d["mag_bin"], "vs30_bin": d["vs30_bin"],
            "shock_group": np.where(d["mainshock"], "mainshock", "aftershock"),
            "station_group": np.where(d["seen_station"], "seen_pre2023", "unseen_pre2023"),
            "Kahramanmaras_Cluster": d["AllClusterIdx"].map(C.KSEQ_CLUSTERS).fillna("other")}
    for dim, lab in dims.items():
        lab = np.asarray(lab)
        for g in pd.unique(lab):
            m = lab == g
            r = resid[m]
            met = C.metrics(r, np.zeros(m.sum()))  # residual-only stats (r2 unused)
            b_bias, b_rmse = C.event_bootstrap(r, d["EQID"].to_numpy()[m], B=boot, seed=seed)
            rows.append(dict(period_s=T, model=model, dimension=dim, group=g, n=int(m.sum()),
                             n_events=int(len(np.unique(d["EQID"].to_numpy()[m]))),
                             n_stations=int(len(np.unique(d["STID"].to_numpy()[m]))),
                             bias=met["bias"], rmse=met["rmse"], mae=met["mae"],
                             p05=float(np.percentile(r, 5)), p95=float(np.percentile(r, 95)),
                             bias_lo=C.ci(b_bias)[0], bias_hi=C.ci(b_bias)[1],
                             rmse_lo=C.ci(b_rmse)[0], rmse_hi=C.ci(b_rmse)[1]))
    return rows


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, n_configs, seeds, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s01_reproduce" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    L.log("periods", periods, "n_configs", n_configs, "seeds", seeds, "B", B, "n_jobs", C.N_JOBS)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    tun_rows, cv_rows, te_rows, boot_rows, diag_rows = [], [], [], [], []
    best_cfg = {}
    # per-period checkpoints: each period is independent (config sampling and bootstrap seeds depend only on T),
    # so a resumed run is identical to an uninterrupted one. A checkpoint is reused only if the run settings match.
    ck_dir = C.RES / "cache" / f"s01_ckpt{tag}"
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck_sig = dict(n_configs=n_configs, seeds=list(seeds), B=B, smoke=bool(a.smoke), models=list(C.MODELS))
    for T in periods:
        tT = time.time()
        ck = ck_dir / f"T{T:g}.pkl"
        if ck.exists() and (C.PREDS / f"A_T{T:g}{tag}.csv.gz").exists():
            with open(ck, "rb") as fh:
                saved = pickle.load(fh)
            if saved["sig"] == ck_sig:
                for lst, key in ((tun_rows, "tun"), (cv_rows, "cv"), (te_rows, "te"), (boot_rows, "boot"),
                                 (diag_rows, "diag")):
                    lst += saved[key]
                best_cfg[str(T)] = saved["best_cfg"]
                L.log(f"T={T} restored from checkpoint {ck.name}")
                continue
            L.log(f"T={T} checkpoint settings differ -> recomputing")
        n0 = dict(tun=len(tun_rows), cv=len(cv_rows), te=len(te_rows), boot=len(boot_rows), diag=len(diag_rows))
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        tests = {p: C.subset(df, T, p).reset_index(drop=True) for p in ("kseq", "oth23")}
        # leakage guards
        assert not set(dev.EQID) & set(tests["kseq"].EQID), "locked EQID in dev"
        assert (dev.part == "dev").all()
        X, y, g = dev[C.CORE], dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy()
        gf = C.grouped_folds(g)
        for tr, va in gf:
            assert not set(g[tr]) & set(g[va])
        rf = C.random_folds(len(y), seed=0)
        pred_df = pd.concat([dev[["WFID", "EQID", "STID", "part"]],
                             tests["kseq"][["WFID", "EQID", "STID", "part"]],
                             tests["oth23"][["WFID", "EQID", "STID", "part"]]], ignore_index=True)
        pred_df["y"] = np.concatenate([y, tests["kseq"][C.ycol(T)].to_numpy(), tests["oth23"][C.ycol(T)].to_numpy()])
        nd = len(dev)
        best_cfg[str(T)] = {}
        for model in C.MODELS:
            tm = time.time()
            cfgs = C.sample_configs(model, n_configs, seed=1000 + int(T * 100) + C.MODELS.index(model))
            res = tune(model, cfgs, X, y, gf, par)
            for cid, rm, frm, _ in res:
                tun_rows.append(dict(period_s=T, model=model, config_id=cid, params=json.dumps(cfgs[cid]),
                                     n=nd, cv_rmse_grouped=rm, cv_rmse_fold_sd=float(np.std(frm))))
            cid_best = int(np.argmin([r[1] for r in res]))
            params = cfgs[cid_best]
            best_cfg[str(T)][model] = params
            mseeds = seeds if model in C.GBDT else [0]
            for s in mseeds:
                oof_g = res[cid_best][3] if s == 0 else cv_oof(model, params, s, X, y, gf, par)
                oof_r = cv_oof(model, params, s, X, y, rf, par)
                (pk, po), _ = C.fit_predict(model, params, s, X, y,
                                            [tests["kseq"][C.CORE], tests["oth23"][C.CORE]], n_jobs=C.N_JOBS)
                pred_df[f"pred_{model}_s{s}"] = np.concatenate([oof_g, pk, po])
                pred_df[f"rand_{model}_s{s}"] = np.concatenate([oof_r, np.full(len(pk) + len(po), np.nan)])
                for scheme, oof in (("grouped", oof_g), ("random", oof_r)):
                    cv_rows.append(dict(period_s=T, model=model, scheme=scheme, seed=s, n_events=len(np.unique(g)),
                                        **C.metrics(y, oof)))
                for part, p in (("kseq", pk), ("oth23", po)):
                    d = tests[part]
                    te_rows.append(dict(period_s=T, model=model, partition=part, seed=s,
                                        n_events=d.EQID.nunique(), **C.metrics(d[C.ycol(T)], p)))
                if s == 0:
                    # event bootstrap: locked bias/RMSE, other-2023, and gap (locked RMSE - grouped CV RMSE)
                    rk = tests["kseq"][C.ycol(T)].to_numpy() - pk
                    bk_bias, bk_rmse = C.event_bootstrap(rk, tests["kseq"].EQID, B=B, seed=11)
                    ro = tests["oth23"][C.ycol(T)].to_numpy() - po
                    bo_bias, bo_rmse = C.event_bootstrap(ro, tests["oth23"].EQID, B=B, seed=12)
                    rg = y - oof_g
                    bg_bias, bg_rmse = C.event_bootstrap(rg, g, B=B, seed=13)
                    rr = y - oof_r
                    br_bias, br_rmse = C.event_bootstrap(rr, g, B=B, seed=14)
                    stats = [("kseq", "bias", rk.mean(), bk_bias), ("kseq", "rmse", np.sqrt(np.mean(rk ** 2)), bk_rmse),
                             ("oth23", "bias", ro.mean(), bo_bias), ("oth23", "rmse", np.sqrt(np.mean(ro ** 2)), bo_rmse),
                             ("dev_grouped_cv", "rmse", np.sqrt(np.mean(rg ** 2)), bg_rmse),
                             ("dev_grouped_cv", "bias", rg.mean(), bg_bias),
                             ("dev_random_cv", "rmse", np.sqrt(np.mean(rr ** 2)), br_rmse),
                             ("gap_kseq_minus_grouped_cv", "rmse", np.sqrt(np.mean(rk ** 2)) - np.sqrt(np.mean(rg ** 2)),
                              bk_rmse - bg_rmse),
                             ("gap_grouped_minus_random_cv", "rmse", np.sqrt(np.mean(rg ** 2)) - np.sqrt(np.mean(rr ** 2)),
                              bg_rmse - br_rmse)]
                    for cond, stat, pt, bs in stats:
                        lo, hi = C.ci(bs)
                        boot_rows.append(dict(period_s=T, model=model, seed=0, condition=cond, stat=stat,
                                              estimate=float(pt), ci_lo=lo, ci_hi=hi, B=B,
                                              p_le_0=float(np.mean(bs <= 0))))
                    diag_rows += group_table(tests["kseq"], rk, T, model, B)
            L.log(f"T={T} {model}: best cid={cid_best} cvRMSE={res[cid_best][1]:.4f} "
                  f"({len(cfgs)} cfgs, {len(mseeds)} seeds) {time.time() - tm:.1f}s")
        pred_df.to_csv(C.PREDS / f"A_T{T:g}{tag}.csv.gz", index=False)
        saved = dict(sig=ck_sig, best_cfg=best_cfg[str(T)], tun=tun_rows[n0["tun"]:], cv=cv_rows[n0["cv"]:],
                     te=te_rows[n0["te"]:], boot=boot_rows[n0["boot"]:], diag=diag_rows[n0["diag"]:])
        with open(ck.with_suffix(".tmp"), "wb") as fh:
            pickle.dump(saved, fh)
        os.replace(ck.with_suffix(".tmp"), ck)  # atomic: a kill mid-write never leaves a half checkpoint
        L.log(f"T={T} done {time.time() - tT:.1f}s (checkpoint saved)")

    out = {}
    tun = pd.DataFrame(tun_rows); out["tuning"] = C.RES / f"A_tuning_log{tag}.csv"; tun.to_csv(out["tuning"], index=False)
    cv = pd.DataFrame(cv_rows); out["cv"] = C.RES / f"A_cv_metrics{tag}.csv"; cv.to_csv(out["cv"], index=False)
    te = pd.DataFrame(te_rows); out["test"] = C.RES / f"A_test_metrics{tag}.csv"; te.to_csv(out["test"], index=False)
    bt = pd.DataFrame(boot_rows); out["boot"] = C.RES / f"A_bootstrap{tag}.csv"; bt.to_csv(out["boot"], index=False)
    dg = pd.DataFrame(diag_rows); out["diag"] = C.RES / f"A_diagnostics{tag}.csv"; dg.to_csv(out["diag"], index=False)
    (C.RES / f"A_best_configs{tag}.json").write_text(json.dumps(best_cfg, indent=1))
    out["cfg"] = C.RES / f"A_best_configs{tag}.json"

    # seed-aggregated summary (one row per period x model x condition)
    agg = lambda d, keys: d.groupby(keys).agg(n=("n", "first"), n_seeds=("seed", "nunique"),
                                             bias_mean=("bias", "mean"), bias_sd=("bias", "std"),
                                             rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                                             mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                                             r2_mean=("r2", "mean"), r2_sd=("r2", "std")).reset_index()
    s1 = agg(cv, ["period_s", "model", "scheme"]).rename(columns={"scheme": "condition"})
    s1["condition"] = "dev_" + s1["condition"] + "_cv"
    s2 = agg(te, ["period_s", "model", "partition"]).rename(columns={"partition": "condition"})
    summ = pd.concat([s1, s2], ignore_index=True).sort_values(["period_s", "model", "condition"])
    out["summary"] = C.RES / f"A_summary{tag}.csv"; summ.to_csv(out["summary"], index=False)

    # model selection per period by mean grouped CV RMSE
    sel = []
    for T in periods:
        g_ = s1[(s1.period_s == T) & (s1.condition == "dev_grouped_cv")].set_index("model")
        m = g_["rmse_mean"].idxmin()
        row = dict(period_s=T, selected_model=m, cv_rmse_grouped=g_.loc[m, "rmse_mean"],
                   cv_rmse_grouped_sd=g_.loc[m, "rmse_sd"])
        r_ = s1[(s1.period_s == T) & (s1.condition == "dev_random_cv") & (s1.model == m)].iloc[0]
        row["cv_rmse_random"] = r_.rmse_mean
        for part in ("kseq", "oth23"):
            k_ = s2[(s2.period_s == T) & (s2.condition == part) & (s2.model == m)].iloc[0]
            row.update({f"{part}_n": k_.n, f"{part}_rmse": k_.rmse_mean, f"{part}_rmse_sd": k_.rmse_sd,
                        f"{part}_bias": k_.bias_mean, f"{part}_mae": k_.mae_mean, f"{part}_r2": k_.r2_mean})
        row["gap_kseq_minus_cv"] = row["kseq_rmse"] - row["cv_rmse_grouped"]
        b_ = bt[(bt.period_s == T) & (bt.model == m)]
        for cond, stat in (("kseq", "bias"), ("kseq", "rmse"), ("gap_kseq_minus_grouped_cv", "rmse")):
            r2 = b_[(b_.condition == cond) & (b_.stat == stat)].iloc[0]
            row[f"{cond}_{stat}_ci_lo"], row[f"{cond}_{stat}_ci_hi"] = r2.ci_lo, r2.ci_hi
        sel.append(row)
    sel = pd.DataFrame(sel)
    out["selected"] = C.RES / f"A_selected{tag}.csv"; sel.to_csv(out["selected"], index=False)

    # cross-check vs author's comparison CSV
    au = pd.read_csv(C.WS / "source/serious_2023_model_comparison.csv")
    ours = s2[s2.condition == "kseq"]
    xc = au.merge(ours, left_on=["period_s", "model"], right_on=["period_s", "model"], how="inner",
                  suffixes=("_author", "_ours"))
    xc = pd.DataFrame(dict(period_s=xc.period_s, model=xc.model, n_author=xc.n_author, n_ours=xc.n_ours,
                           rmse_author=xc.rmse, rmse_ours=xc.rmse_mean, rmse_diff=xc.rmse_mean - xc.rmse,
                           bias_author=xc.bias, bias_ours=xc.bias_mean, bias_diff=xc.bias_mean - xc.bias,
                           r2_author=xc.r2, r2_ours=xc.r2_mean, mae_author=xc.mae, mae_ours=xc.mae_mean))
    out["xcheck"] = C.RES / f"A_crosscheck_author{tag}.csv"; xc.to_csv(out["xcheck"], index=False)
    # diagnostics cross-check (author's diagnostics vs ours for LightGBM and for the selected model)
    ad = pd.read_csv(C.WS / "source/serious_2023_residual_diagnostics.csv")
    dsel = dg.merge(sel[["period_s", "selected_model"]], on="period_s")
    dsel = dsel[dsel.model == dsel.selected_model]
    xd = ad.merge(dsel, on=["period_s", "dimension", "group"], how="left", suffixes=("_author", "_ours"))
    xd = xd[["period_s", "dimension", "group", "model", "n_author", "n_ours", "bias_author", "bias_ours",
             "rmse_author", "rmse_ours"]]
    xd["rmse_diff"] = xd.rmse_ours - xd.rmse_author
    out["xdiag"] = C.RES / f"A_crosscheck_diagnostics{tag}.csv"; xd.to_csv(out["xdiag"], index=False)

    L.log(sel.to_string())
    L.log(xc.to_string())
    C.write_stamp("s01_reproduce" + tag, 0, t0, list(out.values()) +
                  [C.PREDS / f"A_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, n_configs=n_configs, seeds=seeds, B=B))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
