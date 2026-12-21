"""Round 2: site terms, mainshock terms and station-aware uncertainty (referee items 2, 3, 5, 6, 14, 17).

No model is refitted. Inputs: preds/A_T* (s01, seed-0 predictions), preds/H_T* (s09 ablation
LightGBM noelev_vs30bin), preds/D_T* (s05 interval bounds), A_bootstrap, C_site_correction, D_calibration.

Residual bootstraps (B; event = resample earthquakes, station = resample stations, two_way = pigeonhole;
station resampling stratified by seen/unseen for group contrasts):
  I_contrasts        locked RMSE/bias, gap (locked - event-CV), other-2023 gap (item 3; event bootstrap
                     with the s01 seeds, so the other-2023 RMSE CI reproduces A_bootstrap), unseen - seen
                     RMSE/bias (item 5) with the global and the per-period "seen" definition (item 14d), the
                     provenance-matched contrast unseen-proxy vs seen-proxy and proxy vs measured among seen
                     stations (item 14b), within-event unseen - seen on events recorded by both (item 14c),
                     mainshock / aftershock bias and RMSE (item 2)
  I_unseen_stations  per-station mean residual of the unseen stations; I_unseen_summary: n positive, sign test
  I_coverage_ci      coverage CIs of every interval method / level / partition / station group (item 17)
Crossed REML (exact, as s04) with return_model=True:
  I_variance_components  tau, phiS2S, phiSS (dev OOF, K-seq, K-seq seen-only, other-2023) with Wald CIs
                     (observed REML information, log scale) and parametric-bootstrap CIs (item 5, 6)
  I_vc_ratios        K-seq/dev and K-seq-seen/dev ratios (Wald delta method and parametric bootstrap)
  I_mainshock_terms  mainshock event terms dB with conditional SEs, c + dB, z vs dev tau (item 2)
  I_fixed_effects    REML with fixed effects [unseen] and [unseen, proxy Vs30] + crossed random effects (14c)
  I_site_transfer    dev -> locked site-term transfer for the selected model, LightGBM, RidgePhysics and the
                     no-elevation / binned-Vs30 LightGBM (item 6): dev phiS2S, SD of dev dS2S, correction with
                     event and two-way CIs, dev-locked dS2S correlation and its perfect-persistence ceiling
  I_station_table    metadata of the 305 locked-sequence stations (item 14a)
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest

import common as C
import mixed

METHODS = ["gaussian_devsigma", "conformal_abs", "conformal_abs_evw", "conformal_signed", "qlgbm", "cqr"]
LEVELS = [68, 90]
PB_DATASETS = ("dev", "kseq", "kseq_seen")


def boot_ci(out, key):
    return C.ci_nan(out[key][1])


def contrast_rows(T, model, seen_def, r, ev, st, grp, masks_pair, B, seed, label, extra=None):
    """unseen - seen style contrast of two masks (a - b) for RMSE and bias, 3 bootstrap modes."""
    ma, mb = masks_pair
    if ma.sum() == 0 or mb.sum() == 0:
        return []
    rows = []
    vals, masks = {"r": r}, {"a": ma, "b": mb}
    outs = {"event": C.cluster_bootstrap(vals, masks, ev, st, B=B, seed=seed, mode="event"),
            "station": C.cluster_bootstrap(vals, masks, ev, st, B=B, seed=seed + 1, mode="station", st_strata=grp),
            "two_way": C.cluster_bootstrap(vals, masks, ev, st, B=B, seed=seed + 2, mode="two_way", st_strata=grp)}
    for stat, idx, fn in (("rmse", 1, lambda x: np.sqrt(np.mean(x ** 2))), ("bias", 0, np.mean)):
        row = dict(period_s=T, model=model, seen_def=seen_def, quantity=f"d_{stat}_{label}",
                   estimate=float(fn(r[ma]) - fn(r[mb])), value_a=float(fn(r[ma])), value_b=float(fn(r[mb])),
                   n_a=int(ma.sum()), n_b=int(mb.sum()), n_st_a=int(len(np.unique(st[ma]))),
                   n_st_b=int(len(np.unique(st[mb]))), B=B)
        for mode, o in outs.items():
            d = o[("r", "a")][idx] - o[("r", "b")][idx]
            row[f"ci_lo_{mode}"], row[f"ci_hi_{mode}"] = C.ci_nan(d)
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


def level_rows(T, model, quantity, r, ev, st, mask, B, seed, grp=None, modes=("event", "station", "two_way")):
    if mask.sum() == 0:
        return []
    o = {m: C.cluster_bootstrap({"r": r}, {"m": mask}, ev, st, B=B, seed=seed + i, mode=m, st_strata=grp)
         for i, m in enumerate(modes)}
    rows = []
    for stat, idx, fn in (("rmse", 1, lambda x: np.sqrt(np.mean(x ** 2))), ("bias", 0, np.mean)):
        row = dict(period_s=T, model=model, seen_def="global", quantity=f"{quantity}_{stat}", estimate=float(fn(r[mask])),
                   n_a=int(mask.sum()), n_st_a=int(len(np.unique(st[mask]))), n_ev_a=int(len(np.unique(ev[mask]))), B=B)
        for m, oo in o.items():
            row[f"ci_lo_{m}"], row[f"ci_hi_{m}"] = C.ci_nan(oo[("r", "m")][idx])
        rows.append(row)
    return rows


# ------------------------------------------------------------------ REML worker (runs in a loky process)
def reml_task(T, model, dataset, r, ev, st, n_dev_rec, pb_B, seed):
    t0 = time.time()
    D = mixed.decompose(r, ev, st, return_model=True)
    se_b, se_s = mixed.random_effect_se(D)
    wci, eta, cov = mixed.wald_ci(D)
    pb, fail = (None, 0)
    if pb_B > 0:
        pb, fail = mixed.parametric_bootstrap(D, B=pb_B, seed=seed)
    # refit check: the fast optimiser used for bootstrap refits must recover the point estimate on the data
    tf, sf, ef, cf, okf, _ = mixed._fit_fast(D["_m"], D["theta"] + 0.3)
    vc = dict(period_s=T, model=model, dataset=dataset, n=len(r), n_events=len(D["events"]), n_stations=len(D["stations"]),
              c=D["c"], tau=D["tau"], phi_s2s=D["phi_s2s"], phi_ss=D["phi_ss"], converged=D["converged"],
              fastfit_max_abs_diff=float(max(abs(tf - D["tau"]), abs(sf - D["phi_s2s"]), abs(ef - D["phi_ss"]))),
              pb_B=pb_B, pb_failed=fail, seconds=round(time.time() - t0, 1))
    for k in ("tau", "phi_s2s", "phi_ss"):
        vc[f"{k}_wald_lo"], vc[f"{k}_wald_hi"], vc[f"{k}_wald_sd_log_var"] = wci[k]
        if pb is not None:
            j = ("tau", "phi_s2s", "phi_ss").index(k)
            vc[f"{k}_pb_lo"], vc[f"{k}_pb_hi"] = C.ci_nan(pb[:, j])
            vc[f"{k}_pb_median"] = float(np.nanmedian(pb[:, j]))
    ev_t = pd.DataFrame(dict(EQID=D["events"], n=D["n_e"], dB=D["dB"], dB_se=se_b))
    st_t = pd.DataFrame(dict(STID=D["stations"], n=D["n_s"], dS2S=D["dS2S"], dS2S_se=se_s))
    return dict(key=(T, model, dataset), vc=vc, eta=eta, cov=cov, pb=pb, ev=ev_t, st=st_t, dB_rec=D["dB_rec"])


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    pb_B = 10 if a.smoke else (40 if a.preflight else 100)
    t0 = time.time()
    L = C.Logger("s10_site_uncertainty" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    L.log("periods", periods, "B", B, "parametric bootstrap B", pb_B, "n_jobs", C.N_JOBS)
    con_rows, uns_rows, uns_sum, cov_rows = [], [], [], []
    reml_jobs, Pk = [], {}
    abl = "LightGBM_noelev_vs30bin"
    for T in periods:
        tt = time.time()
        P = C.load_A_preds(T, df, tag)  # includes Vs30_Flag, seen_station, mainshock
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        assert (H.WFID.to_numpy() == P.WFID.to_numpy()).all(), "s09 preds not aligned with s01 preds"
        P[f"pred_{abl}_s0"] = H["pred_noelev_vs30bin"].to_numpy()
        m = sel[T]
        dev_st = set(P.loc[P.part == "dev", "STID"])
        P["seen_T"] = P.STID.isin(dev_st)
        P["proxy"] = (P.Vs30_Flag == 4).to_numpy()
        Pk[T] = P
        K = P[P.part == "kseq"].reset_index(drop=True)
        Dv = P[P.part == "dev"].reset_index(drop=True)
        O = P[P.part == "oth23"].reset_index(drop=True)
        rk = (K.y - K[f"pred_{m}_s0"]).to_numpy()
        rd = (Dv.y - Dv[f"pred_{m}_s0"]).to_numpy()
        ro = (O.y - O[f"pred_{m}_s0"]).to_numpy()
        evk, stk = K.EQID.to_numpy(), K.STID.to_numpy()
        # ---- item 3: other-2023 gap, event bootstrap with s01's seeds (reproduces A_bootstrap) + two-way
        bo_bias, bo_rmse = C.event_bootstrap(ro, O.EQID, B=B, seed=12)
        bg_bias, bg_rmse = C.event_bootstrap(rd, Dv.EQID.to_numpy(), B=B, seed=13)
        bk_bias, bk_rmse = C.event_bootstrap(rk, K.EQID, B=B, seed=11)
        two = lambda r, e, s, sd: C.cluster_bootstrap({"r": r}, {"a": np.ones(len(r), bool)}, e, s, B=B, seed=sd,
                                                      mode="two_way")[("r", "a")]
        to_, td_, tk_ = two(ro, O.EQID.to_numpy(), O.STID.to_numpy(), 101), two(rd, Dv.EQID.to_numpy(), Dv.STID.to_numpy(), 102), \
            two(rk, evk, stk, 103)
        rmse = lambda r: float(np.sqrt(np.mean(r ** 2)))
        for q, est, ev_d, tw_d in (("oth23_rmse", rmse(ro), bo_rmse, to_[1]), ("kseq_rmse", rmse(rk), bk_rmse, tk_[1]),
                                   ("kseq_bias", float(rk.mean()), bk_bias, tk_[0]),
                                   ("dev_event_cv_rmse", rmse(rd), bg_rmse, td_[1]),
                                   ("gap_oth23_minus_cv", rmse(ro) - rmse(rd), bo_rmse - bg_rmse, to_[1] - td_[1]),
                                   ("gap_kseq_minus_cv", rmse(rk) - rmse(rd), bk_rmse - bg_rmse, tk_[1] - td_[1])):
            row = dict(period_s=T, model=m, seen_def="global", quantity=q, estimate=est, B=B)
            row["ci_lo_event"], row["ci_hi_event"] = C.ci(ev_d)
            row["ci_lo_two_way"], row["ci_hi_two_way"] = C.ci_nan(tw_d)
            row["p_le_0_event"] = float(np.mean(ev_d <= 0))
            con_rows.append(row)
        # ---- item 5 / 14: station-group contrasts (global and per-period seen), provenance-matched, within-event
        for sdef, seen in (("global", K.seen_station.to_numpy()), ("per_period", K.seen_T.to_numpy())):
            con_rows += contrast_rows(T, m, sdef, rk, evk, stk, seen, (~seen, seen), B, 200, "unseen_minus_seen")
            px = K.proxy.to_numpy()
            con_rows += contrast_rows(T, m, sdef, rk, evk, stk, seen, (~seen & px, seen & px), B, 210,
                                      "unseen_minus_seen_proxy_only")
            con_rows += contrast_rows(T, m, sdef, rk, evk, stk, px, (seen & px, seen & ~px), B, 220,
                                      "proxy_minus_measured_seen_only")
            # within-event: events recorded by both groups; statistic = mean over events of the group difference
            g_ = pd.DataFrame(dict(e=evk, s=seen, r=rk))
            mu = g_.groupby(["e", "s"]).r.mean().unstack()
            if True in mu and False in mu:
                mu = mu.dropna()
                dlt = (mu[False] - mu[True]).to_numpy()
                if len(dlt) >= 2:
                    rng = np.random.default_rng(230)
                    bb = dlt[rng.integers(0, len(dlt), (B, len(dlt)))].mean(1)
                    lo, hi = C.ci(bb)
                    con_rows.append(dict(period_s=T, model=m, seen_def=sdef, quantity="d_bias_unseen_minus_seen_within_event",
                                         estimate=float(dlt.mean()), n_a=int(len(dlt)), B=B, ci_lo_event=lo, ci_hi_event=hi,
                                         n_st_a=int(len(np.unique(stk[np.isin(evk, mu.index) & ~seen])))))
            # mainshock / aftershock levels (item 2), station-cluster CI for single events
            if sdef == "global":
                ms = K.mainshock.to_numpy()
                con_rows += level_rows(T, m, "mainshock_all", rk, evk, stk, ms, B, 240, modes=("station",))
                con_rows += level_rows(T, m, "aftershock", rk, evk, stk, ~ms, B, 250)
                for eq in np.unique(evk[ms]):
                    mk = evk == eq
                    con_rows += level_rows(T, m, f"mainshock_EQ{eq}", rk, evk, stk, mk, B, 260, modes=("station",))
                con_rows += contrast_rows(T, m, sdef, rk, evk, stk, seen, (ms, ~ms), B, 270, "mainshock_minus_aftershock")
        # ---- unseen-station distribution (item 5)
        un = ~K.seen_station.to_numpy()
        if un.any():
            g = pd.DataFrame(dict(STID=stk[un], r=rk[un])).groupby("STID").r.agg(["size", "mean"]).reset_index()
            g.insert(0, "period_s", T)
            g.insert(1, "model", m)
            npos = int((g["mean"] > 0).sum())
            uns_rows.append(g.rename(columns={"size": "n", "mean": "mean_resid"}))
            uns_sum.append(dict(period_s=T, model=m, n_unseen_stations=len(g), n_positive=npos,
                                sign_test_p=float(binomtest(npos, len(g), 0.5).pvalue),
                                median_station_mean=float(g["mean"].median())))
        # ---- item 17: coverage CIs from the stored s05 intervals
        Dp = pd.read_csv(C.PREDS / f"D_T{T:g}{tag}.csv.gz")
        assert (Dp.WFID.to_numpy() == P.WFID.to_numpy()).all()
        yv = Dp.y.to_numpy()
        for meth in METHODS:
            for lev in LEVELS:
                lo, hi = Dp[f"lo_{meth}_{lev}"].to_numpy(), Dp[f"hi_{meth}_{lev}"].to_numpy()
                ins = ((yv >= lo) & (yv <= hi)).astype(float)
                for part in ("dev", "kseq", "oth23"):
                    pm = (P.part == part).to_numpy()
                    grp = P.seen_station.to_numpy()[pm]
                    masks = {"all": np.ones(pm.sum(), bool)}
                    if part == "kseq":
                        masks.update(seen_pre2023=grp, unseen_pre2023=~grp)
                    e_, s_ = P.EQID.to_numpy()[pm], P.STID.to_numpy()[pm]
                    modes = {"event": None, "two_way": grp if part == "kseq" else None}
                    if part == "kseq":
                        modes["station"] = grp
                    outs = {md: C.cluster_bootstrap({"c": ins[pm]}, masks, e_, s_, B=B, seed=300 + LEVELS.index(lev),
                                                    mode=md, st_strata=sg) for md, sg in modes.items()}
                    for gname, gm in masks.items():
                        if gm.sum() == 0:
                            continue
                        row = dict(period_s=T, method=meth, nominal=lev, partition=part, station_group=gname, n=int(gm.sum()),
                                   coverage=float(ins[pm][gm].mean()), mean_width=float((hi - lo)[pm][gm].mean()), B=B)
                        for md, o in outs.items():
                            row[f"ci_lo_{md}"], row[f"ci_hi_{md}"] = C.ci_nan(o[("c", gname)][0])
                        cov_rows.append(row)
        # ---- REML jobs
        sources = list(dict.fromkeys([m, "LightGBM", "RidgePhysics", abl]))
        for model in sources:
            col = f"pred_{model}_s0"
            sets = {"dev": Dv, "kseq": K, "kseq_seen": K[K.seen_station]}
            if model in (m, "LightGBM"):
                sets["oth23"] = O
            for ds, d in sets.items():
                pbB = pb_B if (model in (m, "LightGBM") and ds in PB_DATASETS) else 0
                seed = int(T * 1000) + 10 * sources.index(model) + list(sets).index(ds)
                reml_jobs.append((len(d) * (1 + pbB / 20), (T, model, ds, (d.y - d[col]).to_numpy(), d.EQID.to_numpy(),
                                                            d.STID.to_numpy(), 0, pbB, seed)))
        L.log(f"T={T} ({m}) residual bootstraps done {time.time() - tt:.1f}s")
    # ---- run REML jobs (largest first)
    reml_jobs.sort(key=lambda x: -x[0])
    tr = time.time()
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    res = par(delayed(reml_task)(*args) for _, args in reml_jobs)
    L.log(f"REML: {len(res)} decompositions in {time.time() - tr:.1f}s")
    R = {r["key"]: r for r in res}
    vc_rows = [r["vc"] for r in res]
    ratio_rows, ms_rows, fx_rows, tr_rows = [], [], [], []
    for T in periods:
        m = sel[T]
        P = Pk[T]
        K = P[P.part == "kseq"].reset_index(drop=True)
        sources = list(dict.fromkeys([m, "LightGBM", "RidgePhysics", abl]))
        # ratios (item 5, 6)
        for model in sources:
            d0 = R[(T, model, "dev")]
            for ds in ("kseq", "kseq_seen", "oth23"):
                if (T, model, ds) not in R:
                    continue
                d1 = R[(T, model, ds)]
                for j, k in enumerate(("tau", "phi_s2s", "phi_ss")):
                    est = d1["vc"][k] / d0["vc"][k]
                    sd = np.sqrt((d1["cov"][j, j] + d0["cov"][j, j]) / 4)
                    row = dict(period_s=T, model=model, numerator=ds, denominator="dev", component=k, ratio=float(est),
                               wald_lo=float(est * np.exp(-1.959964 * sd)), wald_hi=float(est * np.exp(1.959964 * sd)))
                    if d1["pb"] is not None and d0["pb"] is not None:
                        row["pb_lo"], row["pb_hi"] = C.ci_nan(d1["pb"][:, j] / d0["pb"][:, j])
                    ratio_rows.append(row)
        # mainshock event terms (item 2)
        for model in dict.fromkeys([m, "LightGBM"]):
            dk, d0 = R[(T, model, "kseq")], R[(T, model, "dev")]
            msev = set(K.loc[K.mainshock, "EQID"])
            for _, e in dk["ev"][dk["ev"].EQID.isin(msev)].iterrows():
                c = dk["vc"]["c"]
                ms_rows.append(dict(period_s=T, model=model, EQID=int(e.EQID),
                                    cluster=C.KSEQ_CLUSTERS.get(int(K.loc[K.EQID == e.EQID, "AllClusterIdx"].iloc[0]), ""),
                                    Mag=float(K.loc[K.EQID == e.EQID, "Mag"].iloc[0]), n=int(e.n), dB=float(e.dB),
                                    dB_se=float(e.dB_se), c_kseq=c, event_offset=float(c + e.dB),
                                    event_offset_se=float(e.dB_se), tau_kseq=dk["vc"]["tau"], tau_dev=d0["vc"]["tau"],
                                    tau_dev_wald_lo=d0["vc"]["tau_wald_lo"], tau_dev_wald_hi=d0["vc"]["tau_wald_hi"],
                                    z_vs_tau_dev=float((c + e.dB) / d0["vc"]["tau"]),
                                    z_dB_vs_se=float(e.dB / e.dB_se)))
        # fixed effects (item 14c): unseen and proxy, crossed random effects
        rk = (K.y - K[f"pred_{m}_s0"]).to_numpy()
        one = np.ones(len(K))
        for spec, cols, names in (("unseen", [one, (~K.seen_station).to_numpy(float)], ["c", "unseen"]),
                                  ("unseen_proxy", [one, (~K.seen_station).to_numpy(float), K.proxy.to_numpy(float)],
                                   ["c", "unseen", "proxy"]),
                                  ("unseen_per_period", [one, (~K.seen_T).to_numpy(float)], ["c", "unseen"])):
            X = np.column_stack(cols)
            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue
            f = mixed.decompose_fixed(rk, K.EQID.to_numpy(), K.STID.to_numpy(), X, names)
            for nm in names:
                fx_rows.append(dict(period_s=T, model=m, spec=spec, term=nm, beta=f["beta"][nm], se=f["se"][nm],
                                    ci_lo=f["beta"][nm] - 1.959964 * f["se"][nm], ci_hi=f["beta"][nm] + 1.959964 * f["se"][nm],
                                    tau=f["tau"], phi_s2s=f["phi_s2s"], phi_ss=f["phi_ss"], n=f["n"],
                                    n_stations=f["n_stations"], converged=f["converged"]))
        # site-term transfer (item 6)
        for model in sources:
            d0, dk = R[(T, model, "dev")], R[(T, model, "kseq")]
            sd = d0["st"].rename(columns={"n": "n_dev", "dS2S": "dS_dev", "dS2S_se": "se_dev"})
            sk = dk["st"].rename(columns={"n": "n_k", "dS2S": "dS_k", "dS2S_se": "se_k"})
            mm = sd.merge(sk, on="STID")
            ph_d, ph_k = d0["vc"]["phi_s2s"], dk["vc"]["phi_s2s"]
            base = dict(period_s=T, model=model, selected=model == m, phi_s2s_dev=ph_d, phi_s2s_kseq=ph_k,
                        phi_s2s_kseq_seen=R[(T, model, "kseq_seen")]["vc"]["phi_s2s"],
                        sd_dS2S_dev_all=float(d0["st"].dS2S.std()), mean_se_dS2S_dev=float(d0["st"].dS2S_se.mean()))
            for thr in (1, 3, 10):
                q = mm[(mm.n_dev >= thr) & (mm.n_k >= thr)]
                if len(q) < 3:
                    continue
                r_d = np.clip(1 - q.se_dev ** 2 / ph_d ** 2, 0, 1)
                r_k = np.clip(1 - q.se_k ** 2 / ph_k ** 2, 0, 1)
                cmax = float(np.mean(r_d * r_k) / np.sqrt(np.mean(r_d) * np.mean(r_k)))
                tr_rows.append(dict(base, kind="correlation", min_records=thr, n_stations=len(q),
                                    pearson_r=float(np.corrcoef(q.dS_dev, q.dS_k)[0, 1]), corr_ceiling=cmax,
                                    slope=float(np.polyfit(q.dS_dev, q.dS_k, 1)[0]),
                                    slope_ceiling=float(np.mean(r_d * r_k) / np.mean(r_d) * ph_k / ph_d),
                                    sd_dS2S_dev=float(q.dS_dev.std()), mean_reliability_dev=float(r_d.mean()),
                                    mean_reliability_kseq=float(r_k.mean())))
            dkk = K[["EQID", "STID", "y", f"pred_{model}_s0", "seen_station"]].merge(sd[["STID", "dS_dev", "n_dev"]], on="STID",
                                                                                      how="left")
            r0 = (dkk.y - dkk[f"pred_{model}_s0"]).to_numpy()
            r1 = r0 - dkk.dS_dev.fillna(0.0).to_numpy()
            seen = dkk.seen_station.to_numpy()
            for grp, gm in (("all", np.ones(len(dkk), bool)), ("seen_pre2023", seen)):
                for thr in ((1,) if grp == "all" else (1, 5, 20)):
                    mk = gm & ((dkk.n_dev.fillna(0).to_numpy() >= thr) | ~seen)
                    if mk.sum() == 0:
                        continue
                    vals = {"before": r0, "after": r1}
                    oe = C.cluster_bootstrap(vals, {"m": mk}, dkk.EQID.to_numpy(), dkk.STID.to_numpy(), B=B, seed=31, mode="event")
                    o2 = C.cluster_bootstrap(vals, {"m": mk}, dkk.EQID.to_numpy(), dkk.STID.to_numpy(), B=B, seed=32,
                                             mode="two_way")
                    rb, ra = np.sqrt(np.mean(r0[mk] ** 2)), np.sqrt(np.mean(r1[mk] ** 2))
                    row = dict(base, kind="correction", station_group=grp, min_dev_records=thr, n=int(mk.sum()),
                               rmse_before=float(rb), rmse_after=float(ra), delta_rmse=float(ra - rb),
                               rel_change=float(ra / rb - 1))
                    row["delta_ci_lo_event"], row["delta_ci_hi_event"] = C.ci_nan(oe[("after", "m")][1] - oe[("before", "m")][1])
                    row["delta_ci_lo_two_way"], row["delta_ci_hi_two_way"] = C.ci_nan(o2[("after", "m")][1] - o2[("before", "m")][1])
                    tr_rows.append(row)
    # ---- station table (item 14a)
    md = pd.read_csv(C.RAW / "Metadata/Metadata.csv", low_memory=False, encoding="utf-8-sig",
                     usecols=["WFID", "STID", "Station_Code", "Network", "Province", "District", "Stat_Latitude",
                              "Stat_Longitude", "Stat_Elevation", "SensorDepth", "InstallationDate", "RemovalDate",
                              "Enstrument", "Slope", "Vs30_(m/s)", "Vs30_Flag", "BoreholeLog"])
    k = df[df.part == "kseq"]
    stt = md[md.STID.isin(set(k.STID))].sort_values("WFID").groupby("STID").last().reset_index()
    stt = stt.drop(columns="WFID")
    cnt = lambda d: d.groupby("STID").size()
    stt["n_dev_records"] = stt.STID.map(cnt(df[df.part == "dev"])).fillna(0).astype(int)
    stt["n_kseq_records"] = stt.STID.map(cnt(k)).fillna(0).astype(int)
    stt["n_kseq_mainshock_records"] = stt.STID.map(cnt(k[k.mainshock])).fillna(0).astype(int)
    stt["first_kseq_record"] = stt.STID.map(k.groupby("STID").UTC_Time.min())
    stt["seen_pre2023"] = stt.STID.isin(set(df.loc[df.part == "dev", "STID"]))
    for T in C.PERIODS:
        stt[f"seen_T{T:g}"] = stt.STID.isin(set(df.loc[(df.part == "dev") & C.usable(df, T), "STID"]))
    ep = k[k.mainshock].groupby("EQID")[["EQ_Lat", "EQ_Lon"]].first()
    for eq, rr in ep.iterrows():
        la1, lo1 = np.radians(stt.Stat_Latitude.to_numpy(float)), np.radians(stt.Stat_Longitude.to_numpy(float))
        la2, lo2 = np.radians(rr.EQ_Lat), np.radians(rr.EQ_Lon)
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        stt[f"repi_km_EQ{eq}"] = 2 * 6371.0 * np.arcsin(np.sqrt(h))
    outs = []
    for name, obj in (("I_contrasts", pd.DataFrame(con_rows)),
                      ("I_unseen_stations", pd.concat(uns_rows) if uns_rows else pd.DataFrame()),
                      ("I_unseen_summary", pd.DataFrame(uns_sum)), ("I_coverage_ci", pd.DataFrame(cov_rows)),
                      ("I_variance_components", pd.DataFrame(vc_rows)), ("I_vc_ratios", pd.DataFrame(ratio_rows)),
                      ("I_mainshock_terms", pd.DataFrame(ms_rows)), ("I_fixed_effects", pd.DataFrame(fx_rows)),
                      ("I_site_transfer", pd.DataFrame(tr_rows)), ("I_station_table", stt)):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    L.log(pd.DataFrame(con_rows)[["period_s", "seen_def", "quantity", "estimate", "ci_lo_event", "ci_hi_event",
                                  "ci_lo_two_way", "ci_hi_two_way"]].round(3).to_string())
    L.log(pd.DataFrame(vc_rows)[["period_s", "model", "dataset", "tau", "phi_s2s", "phi_ss", "phi_s2s_wald_lo",
                                 "phi_s2s_wald_hi", "fastfit_max_abs_diff", "seconds"]].round(3).to_string())
    L.log(pd.DataFrame(ratio_rows).round(3).to_string())
    L.log(pd.DataFrame(ms_rows).round(3).to_string())
    L.log(pd.DataFrame(fx_rows).round(3).to_string())
    L.log(pd.DataFrame(tr_rows).round(3).to_string())
    C.write_stamp("s10_site_uncertainty" + tag, 0, t0, outs, extra=dict(periods=periods, B=B, pb_B=pb_B))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
