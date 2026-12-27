"""Export the trained models behind the article to models/ and check them against the reported results.

The experiment steps keep predictions, not fitted estimators. This step refits every final model on all
development records (1976-2022) with the configuration, seed and thread count of the original run:
  core  : 4 families x 7 periods (ridge: 1 fit; GBDTs: seeds 0-2)                 -> s01, 70 models
  joint : period-conditioned LightGBM on all periods stacked (seeds 0-2)          -> s02, 3 models
  rich  : LightGBM with the richer predictors x 7 periods (seeds 0-2)             -> s02, 21 models
Models are stored in native formats (XGBoost .ubj, LightGBM .txt, CatBoost .cbm, ridge .json; no pickles).
models/manifest.csv lists, per model, the file, its SHA-256, the RMSE of the reloaded file on both 2023 sets and
the largest difference from the stored predictions of the original run (NaN if results/preds is absent).

  python code/s21_export_models.py                 # fit missing models, save, reload, compare
  python code/s21_export_models.py --periods 10    # subset of periods (core and rich)
  python code/s21_export_models.py --verify        # no fitting: score the shipped files, compare with results/*.csv

XGBoost with row subsampling depends on the thread count: the article used VH_NJOBS=4 (set here by default).
"""
import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("VH_NJOBS", "4")

import numpy as np
import pandas as pd

import common as C

OUT = C.WS / "models"
EXT = {"RidgePhysics": "json", "XGBoost": "ubj", "LightGBM": "txt", "CatBoost": "cbm"}
TOL_RMSE = 1e-6  # tolerance on RMSE against the reported result tables


def save(model, m, path):
    if model == "RidgePhysics":
        sc, rg = m.pipe.steps[0][1], m.pipe.steps[1][1]
        path.write_text(json.dumps(dict(alpha=m.alpha, features=C.RIDGE_FEATURE_NAMES, h_fix=float(C.H_FIX),
                                        mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                                        coef=rg.coef_.tolist(), intercept=float(rg.intercept_)), indent=1))
    elif model == "LightGBM":
        # Python I/O: the LightGBM C++ writer fails on non-ASCII Windows paths
        path.write_text(m.booster_.model_to_string(), encoding="utf-8", newline="\n")
    else:
        m.save_model(str(path))


def load_predict(model, path, X):
    """Predictions of ln(V/H) from a stored model file."""
    if model == "RidgePhysics":
        d = json.loads(path.read_text())
        assert d["features"] == C.RIDGE_FEATURE_NAMES and d["h_fix"] == C.H_FIX
        return (C.ridge_features(X) - np.array(d["mean"])) / np.array(d["scale"]) @ np.array(d["coef"]) + d["intercept"]
    if model == "LightGBM":
        import lightgbm as lgb
        return lgb.Booster(model_str=path.read_text(encoding="utf-8")).predict(X)
    if model == "XGBoost":
        import xgboost as xgb
        m = xgb.XGBRegressor()
    else:
        import catboost as cb
        m = cb.CatBoostRegressor()
    m.load_model(str(path))
    return np.asarray(m.predict(X), float)


def best_from_log(log, experiment, T=None):
    q = log[log.experiment == experiment]
    q = q[q.period_s.isna()] if T is None else q[np.isclose(q.period_s, T)]
    return json.loads(q.sort_values("config_id").iloc[int(np.argmin(q.sort_values("config_id").cv_rmse_grouped))].params)


def jobs(df, periods):
    """Yield (group, model, period, seed, params, feats, categorical, dev, test, target, pred file, pred column)."""
    cfg = json.loads((C.RES / "A_best_configs.json").read_text())
    log = pd.read_csv(C.RES / "A_joint_rich_tuning.csv")
    for T in periods:
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        te = pd.concat([C.subset(df, T, p) for p in ("kseq", "oth23")], ignore_index=True)
        for model in C.MODELS:
            for s in (C.SEEDS if model in C.GBDT else [0]):
                yield ("core", model, T, s, cfg[str(T)][model], C.CORE, None, dev, te, C.ycol(T),
                       f"A_T{T:g}.csv.gz", f"pred_{model}_s{s}")
        for s in C.SEEDS:
            yield ("rich", "LightGBM", T, s, best_from_log(log, "rich", T), C.RICH, C.RICH_CATEGORICAL, dev, te,
                   C.ycol(T), f"A2_rich_T{T:g}.csv.gz", f"pred_rich_s{s}")
    if list(periods) == list(C.PERIODS):
        st = pd.concat([df[C.usable(df, T)].assign(lnT=np.log(T), period_s=T, y=lambda u, T=T: u[C.ycol(T)])
                        for T in C.PERIODS], ignore_index=True)
        dev, te = st[st.part == "dev"].reset_index(drop=True), st[st.part != "dev"].reset_index(drop=True)
        for s in C.SEEDS:
            yield ("joint", "LightGBM", None, s, best_from_log(log, "joint"), C.CORE + ["lnT"], None, dev, te, "y",
                   "A2_joint.csv.gz", f"pred_joint_s{s}")


def reported(group, model, T, s, part, tabs):
    if group == "core":
        t = tabs[0]
        q = t[(t.model == model) & np.isclose(t.period_s, T) & (t.partition == part) & (t.seed == s)]
    else:
        t = tabs[1]
        e = "rich_predictors" if group == "rich" else "joint_period_conditioned"
        q = t[(t.experiment == e) & np.isclose(t.period_s, T) & (t.condition == part) & (t.seed == s)]
    assert len(q) == 1
    return float(q.rmse.iloc[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--periods", default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    periods = [float(x) for x in a.periods.split(",")] if a.periods else C.PERIODS
    OUT.mkdir(exist_ok=True)
    df = C.load_data()
    tabs = (pd.read_csv(C.RES / "A_test_metrics.csv"), pd.read_csv(C.RES / "A_joint_rich_seeds.csv"))
    rows, stored = [], {}
    for group, model, T, s, params, feats, cat, dev, te, ycol, pf, pc in jobs(df, periods):
        t0 = time.time()
        name = f"{group}_{model}_" + (f"T{T:g}_" if T is not None else "") + f"s{s}.{EXT[model]}"
        path = OUT / group / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            assert not a.verify, f"missing model file {path}"
            m = C.make_model(model, params, s, n_jobs=C.N_JOBS)
            kw = dict(categorical_feature=cat) if cat else {}
            m.fit(dev[feats], dev[ycol].to_numpy(), **kw)
            tmp = path.with_name("tmp_" + name)
            save(model, m, tmp)
            os.replace(tmp, path)
        p = load_predict(model, path, te[feats])
        y = te[ycol].to_numpy()
        dmax = np.nan
        if (C.PREDS / pf).exists():
            if pf not in stored:
                stored = {pf: pd.read_csv(C.PREDS / pf)}
            q = stored[pf]
            q = q[q.part != "dev"].reset_index(drop=True)
            assert (q.WFID.to_numpy() == te.WFID.to_numpy()).all()
            dmax = float(np.max(np.abs(q[pc].to_numpy() - p)))
        r = dict(group=group, model=model, period_s=T, seed=s, file=f"{group}/{name}", n_dev=len(dev))
        dr = 0.0
        for part in ("kseq", "oth23"):
            k = (te.part == part).to_numpy()
            r[f"rmse_{part}"] = float(np.sqrt(np.mean((y[k] - p[k]) ** 2)))
            for t in ([T] if T is not None else C.PERIODS):
                kk = k if T is not None else k & (te.period_s == t).to_numpy()
                dr = max(dr, abs(float(np.sqrt(np.mean((y[kk] - p[kk]) ** 2))) - reported(group, model, t, s, part, tabs)))
        r.update(max_abs_pred_diff=dmax, max_abs_rmse_diff_reported=dr, matches_reported=dr <= TOL_RMSE,
                 params=json.dumps(params), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(r)
        print(f"{name:34s} dpred={dmax:.2e} drmse={dr:.2e} {path.stat().st_size / 1e6:6.2f} MB {time.time() - t0:5.1f}s",
              flush=True)
    d = pd.DataFrame(rows)
    ok = int(d.matches_reported.sum())
    print(f"{ok}/{len(d)} models reproduce the reported RMSE within {TOL_RMSE:g}; max diff "
          f"{d.max_abs_rmse_diff_reported.max():.2e}")
    if not a.verify and not a.periods:
        d.to_csv(OUT / "manifest.csv", index=False)
    return 0 if ok == len(d) else 1


if __name__ == "__main__":
    raise SystemExit(main())
