"""Round 2, referee items 9 and 18: empirical V/H GMMs scored within a common applicability domain,
on Mw-only records and by magnitude stratum, with event-weighted / mixed-effects calibration, against the
selected ML model and practice baselines (constant, 2/3 rule, TBDY-2018).

No GMM is re-run: predictions come from the s03 OpenQuake cache (results/cache/B_gmm_predictions{tag}.csv,
verified against the OpenQuake test tables in s03). ML = CV-selected model, seed 0 (preds/A_T*).

Subsets (record level; 'M' is the SMD-TR catalogue magnitude, of mixed type):
  all            every usable record (= round 1)
  Mw_only        Mag_Type == 'Mw' (no M_L / M_d records; no magnitude conversion is applied)
  M_lt5, M_ge5   magnitude strata
  Mw_ge5         Mw-type and M >= 5
  common_domain  Mw-type, M >= 5, Rrup <= 200 km (metadata Rrup, else Rhyp as in s03), hypocentral depth
                 <= 20 km, 150 <= Vs30 <= 1500 m/s (chosen inside the stated ranges of the NGA-West2
                 models and above the lower magnitude limits of GA11 / ZEA18; author to confirm)
GMM versions (offsets estimated on dev records of the SAME subset, never on 2023 data):
  raw; cal_record_mean (round-1 rule: mean dev residual); cal_event_mean (mean of dev event means);
  cal_mixed (REML intercept of the crossed event + station model of the dev residuals; subsets 'all' and
  'common_domain' only, for cost).
Baselines: constant = mean dev ln(V/H) at the period (all dev records, as sanity E1); two_thirds = ln(2/3);
  TBDY2018_TB{0.3,0.5,0.8} = ratio of the TBDY-2018 vertical (Eq. 2.4: T_AD = T_A/3, T_BD = T_B/3,
  T_LD = T_L/2) to horizontal elastic design spectra, T_A = 0.2 T_B, T_L = 6 s; depends only on
  T_B = S_D1/S_DS, which needs site-specific hazard values not available offline -> sensitivity over T_B;
  undefined for T > T_LD = 3 s (NaN at 5 and 10 s).
Outputs: K_gmm_domain (metrics), K_gmm_paired (K-seq / other-2023 differences vs ML, event and two-way CIs),
  K_calibration_constants, K_context_approx (share of approximated rake / dip / ztor / distances by subset).
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
import mixed
from s03_empirical_vh import GMMS, build_context, llh

TB_GRID = [0.3, 0.5, 0.8]
MIXED_SUBSETS = ("all", "common_domain")


def tbdy_vh(T, TB, TL=6.0):
    """TBDY-2018 vertical / horizontal elastic design-spectrum ratio (S_DS cancels)."""
    TA = 0.2 * TB
    TAD, TBD, TLD = TA / 3.0, TB / 3.0, TL / 2.0
    if T > TLD:
        return np.nan
    h = 0.4 + 0.6 * T / TA if T <= TA else (1.0 if T <= TB else (TB / T if T <= TL else TB * TL / T ** 2))
    v = 0.32 + 0.48 * T / TAD if T <= TAD else (0.8 if T <= TBD else 0.8 * TBD / T)
    return v / h


def subset_masks(d, ctx):
    mw = (d.Mag_Type == "Mw").to_numpy()
    M = d.Mag.to_numpy(float)
    dom = (mw & (M >= 5.0) & (ctx.rrup.to_numpy() <= 200.0) & (ctx.hypo_depth.to_numpy() <= 20.0)
           & (ctx.vs30.to_numpy() >= 150.0) & (ctx.vs30.to_numpy() <= 1500.0))
    return {"all": np.ones(len(d), bool), "Mw_only": mw, "M_lt5": M < 5.0, "M_ge5": M >= 5.0,
            "Mw_ge5": mw & (M >= 5.0), "common_domain": dom}


def _mixed_c(key, r, ev, st):
    return key, mixed.decompose(r, ev, st)["c"]


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s12_gmm_domain" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    sel = C.load_selected(tag)
    gp = pd.read_csv(C.CACHE / f"B_gmm_predictions{tag}.csv")
    ctx_all, approx = build_context(df)
    ctx_all = ctx_all.set_index("WFID")
    approx = approx.set_index("WFID")
    # ---- context approximation shares by subset (item 9 iii)
    ap_rows = []
    dsub = df.set_index("WFID")
    sm_all = subset_masks(dsub.reset_index(), ctx_all.loc[dsub.index].reset_index())
    for sname, mk in sm_all.items():
        for part in ("dev", "kseq", "oth23"):
            mm = mk & (dsub.part == part).to_numpy()
            if mm.sum() == 0:
                continue
            q = approx[mm].drop(columns="part").mean()
            ap_rows.append(dict(subset=sname, partition=part, n=int(mm.sum()), **{f"share_{k}": float(v) for k, v in q.items()}))
    # ---- assemble per period frames and mixed-calibration jobs
    frames, jobs = {}, []
    for T in periods:
        P = C.load_A_preds(T, df, tag)
        P = P.merge(df[["WFID", "Mag_Type"]], on="WFID", how="left", validate="1:1")
        ctx = ctx_all.loc[P.WFID.to_numpy()].reset_index()
        masks = subset_masks(P, ctx)
        frames[T] = (P, masks)
        for g in GMMS:
            p = gp[(gp.model == g) & np.isclose(gp.period_s, T)].set_index("WFID")
            if p.empty:
                continue
            res = P.y.to_numpy() - p.ln_vh_pred.reindex(P.WFID).to_numpy()
            dv = (P.part == "dev").to_numpy() & np.isfinite(res)
            for sname in MIXED_SUBSETS:
                mm = dv & masks[sname]
                if mm.sum() >= 50:
                    jobs.append(((T, g, sname), res[mm], P.EQID.to_numpy()[mm], P.STID.to_numpy()[mm]))
    jobs.sort(key=lambda j: -len(j[1]))
    tm = time.time()
    cm = dict(Parallel(n_jobs=C.N_JOBS, backend="loky")(delayed(_mixed_c)(*j) for j in jobs))
    L.log(f"mixed-effects calibration constants: {len(cm)} REML fits {time.time() - tm:.1f}s")
    rows, prow, crow = [], [], []
    for T in periods:
        P, masks = frames[T]
        m = sel[T]
        y = P.y.to_numpy()
        part = P.part.to_numpy()
        dev_all = part == "dev"
        const = float(y[dev_all].mean())
        preds = {("ML_selected", "seed0"): (P[f"pred_{m}_s0"].to_numpy(), None),
                 ("constant", "dev_mean"): (np.full(len(P), const), None),
                 ("two_thirds_rule", "fixed"): (np.full(len(P), np.log(2.0 / 3.0)), None)}
        for TB in TB_GRID:
            v = tbdy_vh(T, TB)
            preds[(f"TBDY2018_TB{TB:g}", "fixed")] = (np.full(len(P), np.log(v) if np.isfinite(v) else np.nan), None)
        gmm_base = {}
        for g in GMMS:
            p = gp[(gp.model == g) & np.isclose(gp.period_s, T)].set_index("WFID")
            if p.empty:
                continue
            mu = p.ln_vh_pred.reindex(P.WFID).to_numpy()
            sg = p.sigma.reindex(P.WFID).to_numpy()
            gmm_base[g] = (mu, sg)
        for sname, mk in masks.items():
            for g, (mu, sg) in gmm_base.items():
                dv = dev_all & mk & np.isfinite(mu)
                if dv.sum() == 0:
                    continue
                rdev = y[dv] - mu[dv]
                evm = pd.Series(rdev).groupby(P.EQID.to_numpy()[dv]).mean()
                offs = {"raw": 0.0, "cal_record_mean": float(rdev.mean()), "cal_event_mean": float(evm.mean())}
                if (T, g, sname) in cm:
                    offs["cal_mixed"] = float(cm[(T, g, sname)])
                for ver, off in offs.items():
                    crow.append(dict(period_s=T, model=g, subset=sname, version=ver, offset=off, n_dev=int(dv.sum()),
                                     n_dev_events=int(len(evm))))
                    preds[(g, f"{ver}|{sname}")] = (mu + off, sg)
            for (name, ver), (mu, sg) in preds.items():
                if "|" in ver and not ver.endswith("|" + sname):
                    continue
                vlab = ver.split("|")[0]
                for prt in ("dev", "kseq", "oth23"):
                    mm = mk & (part == prt) & np.isfinite(mu)
                    if mm.sum() == 0:
                        continue
                    yy, pp = y[mm], mu[mm]
                    row = dict(period_s=T, subset=sname, model=name, version=vlab, partition=prt,
                               n_events=int(P.EQID[mm].nunique()), **C.metrics(yy, pp))
                    if sg is not None:
                        s_ = sg[mm]
                        z = np.abs(yy - pp) / s_
                        row.update(cover68=float(np.mean(z <= 1.0)), cover90=float(np.mean(z <= 1.6449)),
                                   mean_sigma=float(s_.mean()), llh=llh(yy, pp, s_))
                    rows.append(row)
            # paired differences vs ML on 2023 data: one bootstrap per (subset, partition, mode), all arms at once
            for prt in ("kseq", "oth23"):
                mm = mk & (part == prt)
                if mm.sum() == 0:
                    continue
                vals = {}
                for (name, ver), (mu, _) in preds.items():
                    if "|" in ver and not ver.endswith("|" + sname):
                        continue
                    if np.isfinite(mu[mm]).all():
                        vals[(name, ver.split("|")[0])] = y[mm] - mu[mm]
                e_, s_t = P.EQID.to_numpy()[mm], P.STID.to_numpy()[mm]
                ob = {mode: C.cluster_bootstrap(vals, {"m": np.ones(int(mm.sum()), bool)}, e_, s_t, B=B, seed=sd, mode=mode)
                      for mode, sd in (("event", 600), ("two_way", 601))}
                kml = ("ML_selected", "seed0")
                for key, r in vals.items():
                    if key == kml:
                        continue
                    pr = dict(period_s=T, subset=sname, model=key[0], version=key[1], partition=prt, n=int(mm.sum()),
                              ml_model=m, rmse=float(np.sqrt(np.mean(r ** 2))),
                              rmse_ml=float(np.sqrt(np.mean(vals[kml] ** 2))), B=B)
                    pr["d_rmse_minus_ml"] = pr["rmse"] - pr["rmse_ml"]
                    for mode, o in ob.items():
                        pr[f"ci_lo_{mode}"], pr[f"ci_hi_{mode}"] = C.ci_nan(o[(key, "m")][1] - o[(kml, "m")][1])
                        pr[f"rmse_ci_lo_{mode}"], pr[f"rmse_ci_hi_{mode}"] = C.ci_nan(o[(key, "m")][1])
                    prow.append(pr)
        L.log(f"T={T} done")
    outs = []
    for name, obj in (("K_gmm_domain", pd.DataFrame(rows)), ("K_gmm_paired", pd.DataFrame(prow)),
                      ("K_calibration_constants", pd.DataFrame(crow)), ("K_context_approx", pd.DataFrame(ap_rows))):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    q = pd.DataFrame(prow)
    L.log(q[(q.partition == "kseq") & q.subset.isin(["all", "common_domain", "Mw_ge5"])][
        ["period_s", "subset", "model", "version", "n", "rmse", "rmse_ml", "d_rmse_minus_ml", "ci_lo_event", "ci_hi_event"]
    ].round(3).to_string())
    L.log(pd.DataFrame(ap_rows).round(3).to_string())
    C.write_stamp("s12_gmm_domain" + tag, 0, t0, outs, extra=dict(periods=periods, B=B, tb_grid=TB_GRID))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
