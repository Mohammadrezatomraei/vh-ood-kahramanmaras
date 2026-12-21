"""Item A (sensitivities): joint period-conditioned LightGBM and richer-predictor LightGBM.

Joint model: all 7 periods stacked (usable rows only), ln(T) as an extra feature, one LightGBM
tuned by GroupKFold(5) by EQID on dev; evaluated per period on the locked test and compared with
the period-specific LightGBM of s01.
Rich model: per-period LightGBM on CORE + RJB, Rrup, Ztor, SoF, f0, Z1, Slope, Vs30_Flag with
native missing-value handling (NaN) and categorical SoF/Slope; same tuning protocol.

Round 2 (referee items 7, 10; backward compatible, round-1 metrics unchanged):
  * per-record predictions are stored: preds/A2_joint{tag}.csv.gz (dev grouped-CV OOF + test, all 7
    periods, every seed) and preds/A2_rich_T{T}{tag}.csv.gz;
  * rich-model TreeSHAP (seed-0 dev refit; dev subsample 5,000 as in s06, K-seq, other-2023) and
    split/gain usage -> A_rich_shap{tag}.csv;
  * --reuse-tuning: take the best configuration index from the round-1 tuning log
    (A_joint_rich_tuning{tag}.csv) instead of re-running the 25-configuration search. The candidate
    list is regenerated with the same sampler seed and asserted identical to the logged params, so the
    subsequent fits are exactly those of round 1.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C


def _fit(params, seed, Xtr, ytr, Xte, cat):
    (p,), _ = C.fit_predict("LightGBM", params, seed, Xtr, ytr, [Xte], n_jobs=1, categorical=cat)
    return p


def tune_lgb(X, y, g, cfgs, par, cat=None, seeds=(0,)):
    folds = C.grouped_folds(g)
    tasks = [(c, k) for c in range(len(cfgs)) for k in range(len(folds))]
    outs = par(delayed(_fit)(cfgs[c], 0, X.iloc[folds[k][0]], y[folds[k][0]], X.iloc[folds[k][1]], cat)
               for c, k in tasks)
    rm = []
    for c in range(len(cfgs)):
        oof = np.full(len(y), np.nan)
        for (c2, k), p in zip(tasks, outs):
            if c2 == c:
                oof[folds[k][1]] = p
        rm.append(float(np.sqrt(np.mean((y - oof) ** 2))))
    best = int(np.argmin(rm))
    return best, rm, folds


def reuse_best(tun_log, experiment, period, cfgs):
    """Best config index from the round-1 tuning log; asserts identical candidate configurations."""
    q = tun_log[tun_log.experiment == experiment]
    q = q[q.period_s.isna()] if period is None else q[np.isclose(q.period_s, period)]
    q = q.sort_values("config_id")
    assert len(q) == len(cfgs), f"tuning log has {len(q)} configs for {experiment} {period}, expected {len(cfgs)}"
    for c, prm in zip(q.config_id, q.params):
        assert json.loads(prm) == cfgs[int(c)], f"config {c} differs from the logged one ({experiment} {period})"
    rm = q.cv_rmse_grouped.to_list()
    return int(np.argmin(rm)), rm


def rich_shap(model, frames, T):
    """TreeSHAP (LightGBM pred_contrib) + split/gain usage of the rich model."""
    rows = []
    b = model.booster_
    names = b.feature_name()
    split = b.feature_importance("split")
    gain = b.feature_importance("gain")
    for part, X in frames.items():
        sh = b.predict(X, pred_contrib=True)
        pr = b.predict(X)
        assert np.allclose(sh.sum(1), pr, atol=1e-6), "SHAP additivity violated (rich model)"
        for j, f in enumerate(names):
            rows.append(dict(period_s=T, dataset=part, feature=f, n=len(X), mean_abs_shap=float(np.abs(sh[:, j]).mean()),
                             mean_shap=float(sh[:, j].mean()), split_count=int(split[j]),
                             gain_share=float(gain[j] / gain.sum()) if gain.sum() > 0 else np.nan,
                             share_nonmissing=float(np.isfinite(X[f].to_numpy(float)).mean())))
    return rows


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--reuse-tuning", action="store_true",
                    help="take best configs from the round-1 tuning log instead of re-tuning (round 2)")
    a = ap.parse_args()
    periods, n_configs, seeds, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s02_joint_rich" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    rows, tun_rows, shap_rows = [], [], []
    tun_log = pd.read_csv(C.RES / f"A_joint_rich_tuning{tag}.csv") if a.reuse_tuning else None
    if a.reuse_tuning:
        L.log("reuse-tuning: best configurations read from", f"A_joint_rich_tuning{tag}.csv")
    # ---------------- joint period-conditioned model (always trained on all 7 periods)
    stack = []
    for T in C.PERIODS:
        u = df[C.usable(df, T)].copy()
        u["lnT"] = np.log(T)
        u["period_s"] = T
        u["y"] = u[C.ycol(T)]
        stack.append(u)
    st = pd.concat(stack, ignore_index=True)
    feats = C.CORE + ["lnT"]
    dv = st[st.part == "dev"].reset_index(drop=True)
    cfgs = C.sample_configs("LightGBM", n_configs, seed=777)
    tj = time.time()
    if a.reuse_tuning:
        best, rm = reuse_best(tun_log, "joint", None, cfgs)
        folds = C.grouped_folds(dv.EQID.to_numpy())
    else:
        best, rm, folds = tune_lgb(dv[feats], dv.y.to_numpy(), dv.EQID.to_numpy(), cfgs, par)
    for c, r in enumerate(rm):
        tun_rows.append(dict(experiment="joint", period_s=np.nan, config_id=c, params=json.dumps(cfgs[c]), cv_rmse_grouped=r))
    params = cfgs[best]
    L.log(f"joint tuned: best {best} cvRMSE(all periods pooled)={rm[best]:.4f} {time.time() - tj:.1f}s n={len(dv)}")
    te = st[st.part != "dev"].reset_index(drop=True)
    jp_dev = dv[["WFID", "EQID", "STID", "period_s", "part", "y"]].copy()
    jp_te = te[["WFID", "EQID", "STID", "period_s", "part", "y"]].copy()
    for s in seeds:
        oof = np.full(len(dv), np.nan)
        outs = par(delayed(_fit)(params, s, dv[feats].iloc[tr], dv.y.to_numpy()[tr], dv[feats].iloc[va], None)
                   for tr, va in folds)
        for (tr, va), p in zip(folds, outs):
            oof[va] = p
        (pt,), _ = C.fit_predict("LightGBM", params, s, dv[feats], dv.y.to_numpy(), [te[feats]], n_jobs=C.N_JOBS)
        jp_dev[f"pred_joint_s{s}"], jp_te[f"pred_joint_s{s}"] = oof, pt
        for T in periods:
            m = (dv.period_s == T).to_numpy()
            rows.append(dict(experiment="joint_period_conditioned", period_s=T, condition="dev_grouped_cv", seed=s,
                             **C.metrics(dv.y[m], oof[m])))
            for part in ("kseq", "oth23"):
                m = ((te.period_s == T) & (te.part == part)).to_numpy()
                rows.append(dict(experiment="joint_period_conditioned", period_s=T, condition=part, seed=s,
                                 **C.metrics(te.y[m], pt[m])))
    o_jp = C.PREDS / f"A2_joint{tag}.csv.gz"
    pd.concat([jp_dev, jp_te], ignore_index=True).to_csv(o_jp, index=False)
    L.log(f"joint done {time.time() - tj:.1f}s")
    # ---------------- richer predictors, per period
    for T in periods:
        tr_ = time.time()
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        X, y, g = dev[C.RICH], dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy()
        cfgs = C.sample_configs("LightGBM", n_configs, seed=2000 + int(T * 100))
        if a.reuse_tuning:
            best, rm = reuse_best(tun_log, "rich", T, cfgs)
            folds = C.grouped_folds(g)
        else:
            best, rm, folds = tune_lgb(X, y, g, cfgs, par, cat=C.RICH_CATEGORICAL)
        for c, r in enumerate(rm):
            tun_rows.append(dict(experiment="rich", period_s=T, config_id=c, params=json.dumps(cfgs[c]), cv_rmse_grouped=r))
        params = cfgs[best]
        tests = [C.subset(df, T, p) for p in ("kseq", "oth23")]
        rp = pd.concat([dev[["WFID", "EQID", "STID", "part"]]] + [t[["WFID", "EQID", "STID", "part"]] for t in tests],
                       ignore_index=True)
        rp["y"] = np.concatenate([y] + [t[C.ycol(T)].to_numpy() for t in tests])
        for s in seeds:
            oof = np.full(len(y), np.nan)
            outs = par(delayed(_fit)(params, s, X.iloc[tr], y[tr], X.iloc[va], C.RICH_CATEGORICAL) for tr, va in folds)
            for (tr, va), p in zip(folds, outs):
                oof[va] = p
            rows.append(dict(experiment="rich_predictors", period_s=T, condition="dev_grouped_cv", seed=s,
                             **C.metrics(y, oof)))
            preds, mdl = C.fit_predict("LightGBM", params, s, X, y, [t[C.RICH] for t in tests], n_jobs=C.N_JOBS,
                                       categorical=C.RICH_CATEGORICAL)
            rp[f"pred_rich_s{s}"] = np.concatenate([oof] + list(preds))
            if s == seeds[0]:
                Xd = X if len(X) <= 5000 else dev[C.RICH].sample(5000, random_state=0)
                shap_rows += rich_shap(mdl, {"dev": Xd, "kseq": tests[0][C.RICH], "oth23": tests[1][C.RICH]}, T)
            for part, t, p in zip(("kseq", "oth23"), tests, preds):
                rows.append(dict(experiment="rich_predictors", period_s=T, condition=part, seed=s,
                                 **C.metrics(t[C.ycol(T)], p)))
        rp.to_csv(C.PREDS / f"A2_rich_T{T:g}{tag}.csv.gz", index=False)
        L.log(f"rich T={T} best cvRMSE={rm[best]:.4f} {time.time() - tr_:.1f}s")
    res = pd.DataFrame(rows)
    # attach the period-specific core LightGBM from s01 for direct comparison
    sA = C.RES / f"A_summary{tag}.csv"
    if sA.exists():
        a_ = pd.read_csv(sA)
        a_ = a_[(a_.model == "LightGBM") & a_.period_s.isin(periods)]
        a_ = a_[a_.condition.isin(["dev_grouped_cv", "kseq", "oth23"])]
    agg = res.groupby(["experiment", "period_s", "condition"]).agg(
        n=("n", "first"), n_seeds=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        bias_mean=("bias", "mean"), bias_sd=("bias", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean")).reset_index()
    if sA.exists():
        base = a_.assign(experiment="period_specific_core")[["experiment", "period_s", "condition", "n", "n_seeds",
                                                               "rmse_mean", "rmse_sd", "bias_mean", "bias_sd",
                                                               "mae_mean", "r2_mean"]]
        agg = pd.concat([agg, base], ignore_index=True)
        piv = agg.pivot_table(index=["period_s", "condition"], columns="experiment", values="rmse_mean")
        for e in ("joint_period_conditioned", "rich_predictors"):
            if e in piv:
                piv[f"delta_{e}"] = piv[e] - piv["period_specific_core"]
        L.log(piv.round(4).to_string())
    o1 = C.RES / f"A_joint_rich_seeds{tag}.csv"; res.to_csv(o1, index=False)
    o2 = C.RES / f"A_joint_rich_summary{tag}.csv"; agg.sort_values(["period_s", "condition", "experiment"]).to_csv(o2, index=False)
    o3 = C.RES / f"A_joint_rich_tuning{tag}.csv"; pd.DataFrame(tun_rows).to_csv(o3, index=False)
    o4 = C.RES / f"A_rich_shap{tag}.csv"; pd.DataFrame(shap_rows).to_csv(o4, index=False)
    C.write_stamp("s02_joint_rich" + tag, 0, t0, [o1, o2, o3, o4, o_jp] + [C.PREDS / f"A2_rich_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, n_configs=n_configs, seeds=seeds, reuse_tuning=bool(a.reuse_tuning)))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
