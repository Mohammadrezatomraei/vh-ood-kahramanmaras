"""Item E: TreeSHAP interpretation (LightGBM pred_contrib) and covariate-shift quantification.

SHAP: per period, LightGBM with the step-A best configuration (seed 0) refit on all dev; exact
TreeSHAP via LightGBM's pred_contrib on dev (fixed random subsample of 5,000 records), K-seq and
other-2023 (all records); mean |SHAP| and mean SHAP per
feature; dependence data (feature value, SHAP) for Mag, Rhyp, Vs30 at 1 s and 5 s.
Shift: adversarial validation (LightGBM classifier dev vs K-seq / dev vs other-2023, event-grouped
stratified 5-fold CV, pooled OOF AUC and per-feature univariate AUC), two-sample KS statistics per
feature, and Mw-lnR-lnVs30 coverage (fraction of test records in cells with < 5 dev records).
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import common as C

SHAP_DEV_N = 5000
ADV_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=1.0, verbose=-1)


def adv_auc(X, lab, groups, seed=0):
    import lightgbm as lgb
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(lab))
    imps = np.zeros(X.shape[1])
    for tr, va in cv.split(X, lab, groups):
        m = lgb.LGBMClassifier(random_state=seed, n_jobs=C.N_JOBS, **ADV_PARAMS)
        m.fit(X.iloc[tr], lab[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        imps += m.booster_.feature_importance("gain")
    return float(roc_auc_score(lab, oof)), imps / imps.sum()


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s06_shap_shift" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    cfg = C.load_best_configs(tag)
    imp_rows, dep_rows, shift_rows, cov_rows = [], [], [], []
    for T in periods:
        tt = time.time()
        params = cfg[str(float(T))]["LightGBM"]
        dev = C.subset(df, T, "dev")
        (_,), model = C.fit_predict("LightGBM", params, 0, dev[C.CORE], dev[C.ycol(T)].to_numpy(), [dev[C.CORE].iloc[:5]],
                                    n_jobs=C.N_JOBS)
        for part in ("dev", "kseq", "oth23"):
            d = C.subset(df, T, part)
            if part == "dev" and len(d) > SHAP_DEV_N:
                # exact TreeSHAP is O(trees x leaves x depth^2) per row: fixed random dev subsample
                d = d.sample(SHAP_DEV_N, random_state=0)
            sh = model.booster_.predict(d[C.CORE], pred_contrib=True)  # (n, F+1): last col = expected value
            pr = model.booster_.predict(d[C.CORE])
            assert np.allclose(sh.sum(1), pr, atol=1e-6), "SHAP additivity violated"
            for j, f in enumerate(C.CORE):
                imp_rows.append(dict(period_s=T, dataset=part, feature=f, n=len(d), mean_abs_shap=float(np.abs(sh[:, j]).mean()),
                                     mean_shap=float(sh[:, j].mean()), expected_value=float(sh[0, -1])))
            if T in (1.0, 5.0):
                take = np.arange(len(d))
                for f in ("Mag", "Rhyp", "Vs30"):
                    j = C.CORE.index(f)
                    dep_rows.append(pd.DataFrame(dict(period_s=T, dataset=part, WFID=d.WFID.to_numpy()[take], feature=f,
                                                      value=d[f].to_numpy()[take], shap=sh[take, j])))
        L.log(f"SHAP T={T} {time.time() - tt:.1f}s")
    # ---- covariate shift
    subsets = {"all_records": 0.1, "T5s_usable": 5.0, "T10s_usable": 10.0}
    if a.smoke or a.preflight:
        subsets = {"all_records": 0.1}
    for sname, T in subsets.items():
        u = df[C.usable(df, T)]
        for other in ("kseq", "oth23"):
            d = u[u.part.isin(["dev", other])].reset_index(drop=True)
            lab = (d.part == other).to_numpy().astype(int)
            auc, imp = adv_auc(d[C.CORE], lab, d.EQID.to_numpy())
            shift_rows.append(dict(subset=sname, comparison=f"dev_vs_{other}", feature="ALL", metric="adversarial_auc",
                                   value=auc, n_dev=int((lab == 0).sum()), n_test=int(lab.sum())))
            for f, w in zip(C.CORE, imp):
                shift_rows.append(dict(subset=sname, comparison=f"dev_vs_{other}", feature=f, metric="adversarial_gain_share",
                                       value=float(w), n_dev=int((lab == 0).sum()), n_test=int(lab.sum())))
                a1, _ = adv_auc(d[[f]], lab, d.EQID.to_numpy())
                shift_rows.append(dict(subset=sname, comparison=f"dev_vs_{other}", feature=f, metric="univariate_auc",
                                       value=a1, n_dev=int((lab == 0).sum()), n_test=int(lab.sum())))
                ks = ks_2samp(d.loc[lab == 0, f], d.loc[lab == 1, f])
                shift_rows.append(dict(subset=sname, comparison=f"dev_vs_{other}", feature=f, metric="ks_stat",
                                       value=float(ks.statistic), n_dev=int((lab == 0).sum()), n_test=int(lab.sum())))
                shift_rows.append(dict(subset=sname, comparison=f"dev_vs_{other}", feature=f, metric="ks_pvalue",
                                       value=float(ks.pvalue), n_dev=int((lab == 0).sum()), n_test=int(lab.sum())))
            L.log(f"shift {sname} dev_vs_{other}: AUC={auc:.3f}")
        # Mw-lnR-lnVs30 coverage
        dv = u[u.part == "dev"]
        def cells(d):
            return list(zip(np.floor(d.Mag / 0.5).astype(int), np.floor(np.log(d.Rhyp) / 0.25).astype(int),
                            np.floor(np.log(d.Vs30) / 0.25).astype(int)))
        cnt = pd.Series(cells(dv)).value_counts()
        for other in ("kseq", "oth23"):
            dt = u[u.part == other]
            c = pd.Series(cells(dt)).map(cnt).fillna(0).to_numpy()
            for thr in (1, 5, 20):
                cov_rows.append(dict(subset=sname, partition=other, min_dev_records_in_cell=thr, n=len(dt),
                                     frac_records_below=float(np.mean(c < thr)),
                                     frac_mainshock_records_below=float(np.mean(c[dt.mainshock.to_numpy()] < thr))
                                     if dt.mainshock.any() else np.nan,
                                     cell="dM=0.5, dlnR=0.25, dlnVs30=0.25"))
    outs = []
    for name, obj in (("E_shap_importance", pd.DataFrame(imp_rows)), ("E_shap_dependence", pd.concat(dep_rows) if dep_rows else pd.DataFrame()),
                      ("E_shift", pd.DataFrame(shift_rows)), ("E_coverage", pd.DataFrame(cov_rows))):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    L.log(pd.DataFrame(imp_rows).pivot_table(index=["period_s", "feature"], columns="dataset", values="mean_abs_shap").round(3).to_string())
    L.log(pd.DataFrame(shift_rows).query("metric in ['adversarial_auc','univariate_auc','ks_stat']").round(3).to_string())
    L.log(pd.DataFrame(cov_rows).round(3).to_string())
    C.write_stamp("s06_shap_shift" + tag, 0, t0, outs, extra=dict(periods=periods))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
