"""Item B: empirical V/H GMM benchmark (BC16, SBSA16, GA11, ZEA18 via OpenQuake hazardlib).

1. Build rupture/site/distance contexts from SMD-TR metadata (approximations documented and counted).
2. Run OpenQuake's own verification tables (code/oq_vh.py verify) -> results/B_oq_verification.csv.
3. Predict ln(V/H) with each model (OQ venv), then score raw and dev-calibrated versions
   (calibration = per-period mean pre-2023 residual added to the prediction) on dev, K-seq, other-2023:
   bias, RMSE, MAE, R2, coverage of the model's own sigma (68/90 %), mean sigma, LLH (Scherbaum 2009).

Context rules (when the metadata field is missing, typically small events without finite-fault info):
  rake  = Rake_P1, else SoF (SS 0 / NM -90 / RV 90), else 0 (strike-slip assumed)
  dip   = Dip_P1, else 90 (SS) / 50 (NM) / 40 (RV)
  width = RW, else Wells & Coppersmith (1994) all-type: log10 W = -1.01 + 0.32 M
  ztor  = Ztor, else max(Zhyp - 0.6 W sin(dip), 0)  (Kaklamanos et al. 2011)
  rjb   = RJB, else Repi;  rrup = Rrup, else Rhyp;  rx = Rxx, else -rjb (footwall, no hanging-wall term)
  vs30  = Inputdata Vs30 (measured or proxy); vs30measured = Vs30_Flag in {1,2,3}
  z1pt0, z2pt5 = NGA-West2 global defaults from Vs30 (CY14, CB14)
"""
import subprocess
import time

import numpy as np
import pandas as pd

import common as C

GMMS = ["BC16", "SBSA16", "GA11", "ZEA18"]


def build_context(df):
    c = pd.DataFrame({"WFID": df.WFID.values})
    approx = pd.DataFrame({"WFID": df.WFID.values, "part": df.part.values})
    sof_rake = df.SoF.map({"SS": 0.0, "NM": -90.0, "RV": 90.0})
    rake = df.Rake.copy()
    approx["rake"] = rake.isna().values
    rake = rake.fillna(sof_rake).fillna(0.0)
    mech = np.where((rake > 30) & (rake < 150), "RV", np.where((rake > -150) & (rake < -30), "NM", "SS"))
    dip_def = pd.Series(mech).map({"SS": 90.0, "NM": 50.0, "RV": 40.0}).values
    dip = df.Dip.to_numpy(float).copy()
    approx["dip"] = np.isnan(dip)
    dip = np.where(np.isnan(dip), dip_def, dip)
    M = df.Mag.to_numpy(float)
    W = df.RW.to_numpy(float).copy()
    approx["width"] = np.isnan(W)
    W = np.where(np.isnan(W), 10 ** (-1.01 + 0.32 * M), W)
    zh = np.clip(df.Depth.to_numpy(float), 0.0, None)
    zt = df.Ztor.to_numpy(float).copy()
    approx["ztor"] = np.isnan(zt)
    zt = np.where(np.isnan(zt), np.maximum(zh - 0.6 * W * np.sin(np.radians(dip)), 0.0), zt)
    rjb = df.RJB.to_numpy(float).copy()
    approx["rjb"] = np.isnan(rjb)
    rjb = np.where(np.isnan(rjb), df.Repi.to_numpy(float), rjb)
    rrup = df.Rrup.to_numpy(float).copy()
    approx["rrup"] = np.isnan(rrup)
    rrup = np.where(np.isnan(rrup), df.Rhyp.to_numpy(float), rrup)
    rx = df.Rx.to_numpy(float).copy()
    approx["rx"] = np.isnan(rx)
    rx = np.where(np.isnan(rx), -rjb, rx)
    c["mag"], c["rake"], c["dip"], c["width"], c["ztor"], c["hypo_depth"] = M, rake.values, dip, W, zt, zh
    c["rjb"], c["rrup"], c["rx"], c["ry0"] = np.maximum(rjb, 0.0), np.maximum(rrup, 0.1), rx, 0.0
    c["vs30"] = df.Vs30.to_numpy(float)
    c["vs30measured"] = df.Vs30_Flag.isin([1, 2, 3]).values
    approx["vs30_proxy"] = (df.Vs30_Flag == 4).values
    approx["ml_or_md_magnitude"] = (~df.Mag_Type.eq("Mw")).values
    approx["depth_gt_35km"] = (df.Depth > 35).values
    return c, approx


def llh(y, mu, sig):
    """Average negative log2-likelihood (Scherbaum et al. 2009)."""
    ln_pdf = -0.5 * np.log(2 * np.pi * sig ** 2) - 0.5 * ((y - mu) / sig) ** 2
    return float(-np.mean(ln_pdf) / np.log(2))


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s03_empirical_vh" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    ctx, approx = build_context(df)
    cpath = C.CACHE / f"B_gmm_context{tag}.csv"
    ctx.to_csv(cpath, index=False)
    ap_ = approx.drop(columns="WFID").groupby("part").mean().reset_index()
    ap_["n"] = approx.groupby("part").size().values
    o_ap = C.RES / f"B_context_approximations{tag}.csv"; ap_.to_csv(o_ap, index=False)
    L.log("fraction approximated by partition:\n" + ap_.round(3).to_string())
    # OQ verification (fails loudly)
    o_ver = C.RES / "B_oq_verification.csv"
    r = subprocess.run([str(C.OQ_PYTHON), str(C.CODE / "oq_vh.py"), "verify", "--out", str(o_ver)],
                       capture_output=True, text=True)
    L.log(r.stdout[-2500:], r.stderr[-1500:] if r.returncode else "")
    if r.returncode != 0:
        raise SystemExit(f"OpenQuake verification FAILED rc={r.returncode}")
    ppath = C.CACHE / f"B_gmm_predictions{tag}.csv"
    r = subprocess.run([str(C.OQ_PYTHON), str(C.CODE / "oq_vh.py"), "predict", "--ctx", str(cpath), "--out", str(ppath),
                        "--periods", ",".join("%g" % p for p in periods), "--models", ",".join(GMMS)],
                       capture_output=True, text=True)
    L.log(r.stdout[-2500:], r.stderr[-2500:] if r.returncode else "")
    if r.returncode != 0:
        raise SystemExit(f"OpenQuake predict FAILED rc={r.returncode}")
    pr = pd.read_csv(ppath)
    rows, med_rows = [], []
    for T in periods:
        u = df[C.usable(df, T)][["WFID", "EQID", "part", C.ycol(T)]].rename(columns={C.ycol(T): "y"})
        for g in GMMS:
            p = pr[(pr.model == g) & np.isclose(pr.period_s, T)]
            if p.empty:
                continue
            d = u.merge(p, on="WFID", how="inner", validate="1:1")
            dv = d[d.part == "dev"]
            offset = float((dv.y - dv.ln_vh_pred).mean())  # dev-calibration constant (pre-2023 only)
            for ver, add in (("raw", 0.0), ("dev_calibrated", offset)):
                for part in ("dev", "kseq", "oth23"):
                    dd = d[d.part == part]
                    mu = dd.ln_vh_pred.to_numpy() + add
                    yy = dd.y.to_numpy()
                    sg = dd.sigma.to_numpy()
                    z = np.abs(yy - mu) / sg
                    row = dict(period_s=T, model=g, version=ver, partition=part, calib_offset=add,
                               n_events=dd.EQID.nunique(), **C.metrics(yy, mu),
                               cover68=float(np.mean(z <= 1.0)), cover90=float(np.mean(z <= 1.6449)),
                               mean_sigma=float(sg.mean()), llh=llh(yy, mu, sg))
                    if part == "kseq":
                        bb, br = C.event_bootstrap(yy - mu, dd.EQID, B=B, seed=21)
                        row.update(rmse_ci_lo=C.ci(br)[0], rmse_ci_hi=C.ci(br)[1],
                                   bias_ci_lo=C.ci(bb)[0], bias_ci_hi=C.ci(bb)[1])
                    rows.append(row)
            for part in ("dev", "kseq", "oth23"):
                dd = d[d.part == part]
                vh = np.exp(dd.ln_vh_pred)
                med_rows.append(dict(period_s=T, model=g, partition=part, n=len(dd),
                                     vh_pred_median=float(np.median(vh)), vh_pred_p05=float(np.percentile(vh, 5)),
                                     vh_pred_p95=float(np.percentile(vh, 95)),
                                     vh_obs_median=float(np.median(np.exp(dd.y)))))
    res = pd.DataFrame(rows)
    o1 = C.RES / f"B_empirical_metrics{tag}.csv"; res.to_csv(o1, index=False)
    o2 = C.RES / f"B_empirical_medians{tag}.csv"; pd.DataFrame(med_rows).to_csv(o2, index=False)
    L.log(res[res.partition == "kseq"][["period_s", "model", "version", "n", "bias", "rmse", "cover68", "cover90",
                                        "mean_sigma"]].round(3).to_string())
    L.log(pd.DataFrame(med_rows).round(3).to_string())
    C.write_stamp("s03_empirical_vh" + tag, 0, t0, [o1, o2, o_ap, o_ver], extra=dict(periods=periods, models=GMMS))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
