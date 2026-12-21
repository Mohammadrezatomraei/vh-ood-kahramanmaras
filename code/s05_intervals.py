"""Item D: prediction-interval calibration on the locked test.

Methods (nominal 68 % and 90 %):
  gaussian_devsigma  : selected-model prediction +- z * RMSE of dev grouped-CV OOF residuals
  conformal_abs      : split-conformal, |r| quantile of dev grouped-CV OOF residuals (record weights)
  conformal_abs_evw  : same, each dev event weighted equally (event-grouped conformal)
  conformal_signed   : asymmetric, signed-residual quantiles (alpha/2, 1-alpha/2) of dev OOF residuals
  qlgbm              : quantile LightGBM (alpha 0.05/0.16/0.84/0.95), selected LightGBM hyper-parameters
  cqr                : conformalised quantile regression on the qlgbm dev OOF quantiles
Dev OOF residuals come from GroupKFold by EQID, so every dev conformity score is out-of-event.
Coverage and mean width reported on dev (OOF), K-seq and other-2023, by station group.
Round 2 (referee item 17): the per-record interval bounds are also stored in
preds/D_T{T}{tag}.csv.gz (columns lo_<method>_<level>, hi_<method>_<level>) so that coverage CIs can
be bootstrapped in s10; nothing else changes.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C

LEVELS = {68: (0.16, 0.84), 90: (0.05, 0.95)}
ZS = {68: 0.994458, 90: 1.644854}


def wquantile(x, q, w=None):
    """Finite-sample conformal quantile: ceil((n+1)q)/n order statistic (weighted version if w)."""
    x = np.asarray(x, float)
    if w is None:
        n = len(x)
        k = min(int(np.ceil((n + 1) * q)), n)
        return float(np.sort(x)[k - 1])
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w, float)[o])
    cw /= cw[-1]
    n = len(x)
    qq = min(q * (n + 1) / n, 1.0)
    return float(x[o][np.searchsorted(cw, qq)])


def _qfit(params, alpha, seed, Xtr, ytr, Xte):
    obj = dict(objective="quantile", alpha=alpha)
    (p,), _ = C.fit_predict("LightGBM", params, seed, Xtr, ytr, [Xte], n_jobs=1, objective=obj)
    return p


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s05_intervals" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    cfg = C.load_best_configs(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    rows = []
    qs = sorted({q for v in LEVELS.values() for q in v})
    for T in periods:
        tt = time.time()
        P = C.load_A_preds(T, df, tag)
        m = sel[T]
        pred = P[f"pred_{m}_s0"].to_numpy()
        y = P.y.to_numpy()
        dev = (P.part == "dev").to_numpy()
        r_dev = y[dev] - pred[dev]
        ev_dev = P.EQID.to_numpy()[dev]
        ne = pd.Series(ev_dev).map(pd.Series(ev_dev).value_counts()).to_numpy()
        intervals = {}
        sd = float(np.sqrt(np.mean(r_dev ** 2)))
        for lev, (ql, qh) in LEVELS.items():
            alpha = 1 - lev / 100
            intervals[("gaussian_devsigma", lev)] = (pred - ZS[lev] * sd, pred + ZS[lev] * sd)
            qa = wquantile(np.abs(r_dev), lev / 100)
            intervals[("conformal_abs", lev)] = (pred - qa, pred + qa)
            qe = wquantile(np.abs(r_dev), lev / 100, w=1.0 / ne)
            intervals[("conformal_abs_evw", lev)] = (pred - qe, pred + qe)
            lo, hi = wquantile(r_dev, alpha / 2), wquantile(r_dev, 1 - alpha / 2)
            intervals[("conformal_signed", lev)] = (pred + lo, pred + hi)
        # quantile LightGBM: grouped-CV OOF on dev (for CQR scores and dev coverage) + refit on dev
        params = cfg[str(float(T))]["LightGBM"] if str(float(T)) in cfg else cfg[str(T)]["LightGBM"]
        Xd = P.loc[dev, C.CORE].reset_index(drop=True)
        Xt = P.loc[~dev, C.CORE].reset_index(drop=True)
        folds = C.grouped_folds(ev_dev)
        tasks = [(q, k) for q in qs for k in range(len(folds))]
        outs = par(delayed(_qfit)(params, q, 0, Xd.iloc[folds[k][0]], y[dev][folds[k][0]], Xd.iloc[folds[k][1]])
                   for q, k in tasks)
        full = par(delayed(_qfit)(params, q, 0, Xd, y[dev], Xt) for q in qs)
        Q = {}
        for q in qs:
            arr = np.full(len(P), np.nan)
            oof = np.full(dev.sum(), np.nan)
            for (q2, k), p in zip(tasks, outs):
                if q2 == q:
                    oof[folds[k][1]] = p
            arr[dev] = oof
            arr[~dev] = full[qs.index(q)]
            Q[q] = arr
        for lev, (ql, qh) in LEVELS.items():
            lo, hi = np.minimum(Q[ql], Q[qh]), np.maximum(Q[ql], Q[qh])  # no crossing
            intervals[("qlgbm", lev)] = (lo, hi)
            E = np.maximum(lo[dev] - y[dev], y[dev] - hi[dev])
            qc = wquantile(E, lev / 100)
            intervals[("cqr", lev)] = (lo - qc, hi + qc)
        ivd = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        for (meth, lev), (lo, hi) in intervals.items():
            ivd[f"lo_{meth}_{lev}"], ivd[f"hi_{meth}_{lev}"] = lo, hi
        ivd.to_csv(C.PREDS / f"D_T{T:g}{tag}.csv.gz", index=False)
        groups = {"all": np.ones(len(P), bool), "seen_pre2023": P.seen_station.to_numpy(),
                  "unseen_pre2023": ~P.seen_station.to_numpy()}
        for (meth, lev), (lo, hi) in intervals.items():
            inside = (y >= lo) & (y <= hi)
            width = hi - lo
            for part in ("dev", "kseq", "oth23"):
                pm = (P.part == part).to_numpy()
                for g, gm in groups.items():
                    mm = pm & gm
                    if mm.sum() == 0 or (part == "dev" and g != "all"):
                        continue
                    rows.append(dict(period_s=T, point_model=m if meth != "qlgbm" and meth != "cqr" else "LightGBM-quantile",
                                     method=meth, nominal=lev, partition=part, station_group=g, n=int(mm.sum()),
                                     coverage=float(inside[mm].mean()), mean_width=float(width[mm].mean()),
                                     below=float((y[mm] < lo[mm]).mean()), above=float((y[mm] > hi[mm]).mean())))
        L.log(f"T={T} ({m}) done {time.time() - tt:.1f}s")
    res = pd.DataFrame(rows)
    o = C.RES / f"D_calibration{tag}.csv"; res.to_csv(o, index=False)
    L.log(res[(res.partition == "kseq") & (res.station_group == "all")].round(3).to_string())
    C.write_stamp("s05_intervals" + tag, 0, t0, [o] + [C.PREDS / f"D_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
