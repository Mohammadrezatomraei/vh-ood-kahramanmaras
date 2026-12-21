"""Round 5 (internal referee round 3, notes/hakem-tur3.md C1(c), C2(c), C4(a)): post-processing of STORED predictions.
No model is refitted. The only new estimation is the dev REML station terms (dS2S) of the ablated LightGBM.

Inputs: preds/A_T* (s01: dev grouped-CV OOF + refit-on-dev locked predictions), preds/H_T* (s09: station-CV OOF of
ridge / LightGBM / selected; ablated LightGBM 'noelev_vs30bin' = no elevation, V_S30 in 4 classes, re-tuned:
event-CV OOF on dev, refit on dev -> locked, station-CV OOF), preds/Q_T* (s17: FF subset arms ff_rhyp / ff_rrup),
results/cache/s14_dS2S<tag>.pkl (s14 dev REML terms, re-used when the residual hash matches), I_contrasts (s10),
A_bootstrap (s01), H_ablation / H_cv_schemes (s09), M_station_history / M_site_terms (s14), Q_subset_* (s17),
raw Metadata.csv (FD_flag, as s17).

1. C1(c) V_gaps        locked RMSE - earthquake-grouped CV RMSE (seed 0) for the CV-selected model, RidgePhysics and the
                       ablated LightGBM, with EXACTLY the bootstrap of con2.*.gap_kseq_minus_cv (s10 / s14 M_gap_holm):
                       two-way (event x station pigeonhole), dev and locked resampled independently, seeds 102 / 103, no
                       station strata; event bootstrap with s01's seeds 13 (dev) / 11 (locked) as a second column
                       (reproduces A_bootstrap). The three models share every bootstrap draw, so the paired gap
                       differences 'selected - ridge' and 'selected - ablated' (learner-specific excess) get CIs too.
                       One-sided (H0: gap <= 0) and two-sided percentile p, Holm over the 7 periods per model.
2. C2(c) V_station_history   paired RMSE contrasts a - b, two-way (and event) bootstrap with s14's seeds and strata:
                       (i)   dev_station_cv          ridge - ablated (station-grouped CV OOF; seed 1410 / 1411)
                       (ii)  locked_unseen           ridge - ablated; ablated - each GBDT (seed 1420 / 1421, locked
                                                     stations stratified unseen / seen-at-T / seen-only-at-other-T)
                       (iii) locked_seen_dS2S        ridge - ablated, both minus their OWN pre-2023 dS2S (dev REML on the
                                                     model's dev event-CV OOF residuals, as s14 sthist); ablated+terms -
                                                     each GBDT+terms (XGBoost = the reviewer's comparison)
                       (iv)  locked_seen_raw         ridge - ablated, no terms (context)
                       Reproduction: ridge - GBDT rows of M_station_history are recomputed from the same draws.
       V_site_terms    dS2S of the ablated LightGBM (dev REML) with its variance components.
3. C4(a) V_ff_distance FF locked subset (s17 rule: Rrup and RJB present, FD_flag in {0, 1}): per group mainshock
                       (FD_flag 0 = the two Mw >= 7.5 events, checked) / aftershock (FD_flag 1) / all, counts, median and
                       IQR of |ln(Rrup/Rhyp)|, signed median, n(Rrup > Rhyp + 0.5 km); per s17 role (selected / ridge /
                       best_gbdt) median and IQR of |pred(FF-Rrup model) - pred(FF-Rhyp model)| on the same records,
                       RMSE of both and their difference (= Q_subset_contrasts locked_fd0 / fd1, whose two-way CI is
                       copied). Dev FF records (event-CV OOF predictions) are reported as context rows (part = dev).
       V_repro_checks  every reproduction check -> sanity.py FAILs on a blocking mismatch.

Conventions: --smoke uses the *_smoke stored predictions (1 s and 5 s, B=100), --preflight the *_preflight ones (1 s and
10 s, B=200), full = 7 periods, B=1000. Stamp results/stamps/s19_c1c2c4_stats<tag>.done.
"""
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
import r4lib as R
from s14_rev3_stats import reml_terms, rhash
from s17_confounders import load_extra

STEP = "s19_c1c2c4_stats"
ABL = "LightGBM_noelev_vs30bin"          # s09 arm 'noelev_vs30bin'
GAP_SEED_DEV, GAP_SEED_KSEQ = 102, 103    # s10 / s14 two-way (I_contrasts gap_kseq_minus_cv)
EV_SEED_DEV, EV_SEED_KSEQ = 13, 11        # s01 event bootstrap (A_bootstrap gap_kseq_minus_grouped_cv)
SEED_STCV, SEED_LOCK = 1410, 1420         # s14 M_station_history (two-way; +1 = event)
ROLES = ["selected", "ridge", "best_gbdt"]


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger(STEP + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    L.log("periods", periods, "B", B, "n_jobs", C.N_JOBS)
    checks = []

    def chk(name, ours, ref, tol, blocking=True, detail=""):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok,
                           blocking=blocking, detail=detail))
        if not ok:
            L.log(f"CHECK {'FAILED' if blocking else 'note'} {name}: ours {ours} ref {ref} {detail}")

    def opt(name):
        p = C.RES / f"{name}{tag}.csv"
        return pd.read_csv(p) if p.exists() else None

    con, aboot, hab, hcv = opt("I_contrasts"), opt("A_bootstrap"), opt("H_ablation"), opt("H_cv_schemes")
    msh, mst, qsm, qsc = opt("M_station_history"), opt("M_site_terms"), opt("Q_subset_metrics"), opt("Q_subset_contrasts")
    L.log("references present:", {k: v is not None for k, v in dict(I_contrasts=con, A_bootstrap=aboot, H_ablation=hab,
                                                                    M_station_history=msh, M_site_terms=mst,
                                                                    Q_subset_metrics=qsm).items()})
    P_by = {}
    for T in periods:
        P = C.load_A_preds(T, df, tag)
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        assert (H.WFID.to_numpy() == P.WFID.to_numpy()).all(), "H preds not aligned with A preds"
        for c in H.columns:
            if c.startswith("stcv_") and not c.endswith(("noelev", "vs30bin")):
                P[c] = H[c].to_numpy()
        P[f"pred_{ABL}_s0"] = H["pred_noelev_vs30bin"].to_numpy()
        P[f"stcv_{ABL}"] = H["stcv_noelev_vs30bin"].to_numpy()
        P["seen_T"] = P.STID.isin(set(P.loc[P.part == "dev", "STID"]))
        assert P.loc[P.part != "oth23", f"pred_{ABL}_s0"].notna().all(), "ablated predictions missing"
        P_by[T] = P

    # ================================================================ 1. C1(c): gaps with the con2 bootstrap
    gap_rows = []
    for T in periods:
        P, m = P_by[T], sel[T]
        K = P[P.part == "kseq"].reset_index(drop=True)
        Dv = P[P.part == "dev"].reset_index(drop=True)
        models = list(dict.fromkeys([m, "RidgePhysics", ABL]))
        rk = {g: (K.y - K[f"pred_{g}_s0"]).to_numpy() for g in models}
        rd = {g: (Dv.y - Dv[f"pred_{g}_s0"]).to_numpy() for g in models}
        evk, stk, evd, std_ = K.EQID.to_numpy(), K.STID.to_numpy(), Dv.EQID.to_numpy(), Dv.STID.to_numpy()
        td = C.cluster_bootstrap(rd, {"a": np.ones(len(Dv), bool)}, evd, std_, B=B, seed=GAP_SEED_DEV, mode="two_way")
        tk = C.cluster_bootstrap(rk, {"a": np.ones(len(K), bool)}, evk, stk, B=B, seed=GAP_SEED_KSEQ, mode="two_way")
        rep2 = {g: tk[(g, "a")][1] - td[(g, "a")][1] for g in models}
        rep1 = {g: C.event_bootstrap(rk[g], evk, B=B, seed=EV_SEED_KSEQ)[1] - C.event_bootstrap(rd[g], evd, B=B, seed=EV_SEED_DEV)[1]
                for g in models}
        est = {g: R.rmse(rk[g]) - R.rmse(rd[g]) for g in models}
        base = dict(period_s=T, selected_model=m, n_kseq=len(K), n_ev_kseq=int(len(np.unique(evk))),
                    n_st_kseq=int(len(np.unique(stk))), n_dev=len(Dv), n_ev_dev=int(len(np.unique(evd))),
                    n_st_dev=int(len(np.unique(std_))), B=B)

        def add(quantity, model_a, model_b, e, r2, r1, extra=None):
            p1, p2, nb = R.boot_p(r2)
            row = dict(base, quantity=quantity, model_a=model_a, model_b=model_b, estimate=float(e),
                       **R.ci_row("two_way", r2), boot_sd_two_way=float(np.nanstd(r2, ddof=1)), n_valid_reps=nb,
                       p_one_sided=p1, p_two_sided=p2, **R.ci_row("event", r1))
            row["sig_two_way"] = bool(row["two_way_ci_lo"] > 0 or row["two_way_ci_hi"] < 0)
            row["sig_event"] = bool(row["event_ci_lo"] > 0 or row["event_ci_hi"] < 0)
            row.update(extra or {})
            gap_rows.append(row)
            return row

        for g in models:
            role = "selected" if g == m else ("ridge" if g == "RidgePhysics" else "ablated_lgbm")
            for lab in ([role] + (["ridge"] if g == "RidgePhysics" and role == "selected" else [])):
                add("gap_kseq_minus_cv", g, "", est[g], rep2[g], rep1[g],
                    dict(role=lab, rmse_kseq=R.rmse(rk[g]), rmse_cv=R.rmse(rd[g]), bias_kseq=float(np.mean(rk[g])),
                         bias_cv=float(np.mean(rd[g]))))
        for g, lab in (("RidgePhysics", "selected_minus_ridge"), (ABL, "selected_minus_ablated")):
            if g != m:
                add("gap_difference", m, g, est[m] - est[g], rep2[m] - rep2[g], rep1[m] - rep1[g], dict(role=lab))
        # reproduction: selected gap and CI = I_contrasts (s10); ridge event CI = A_bootstrap (s01); ablated = H_ablation
        if con is not None:
            r_ = con[np.isclose(con.period_s, T) & (con.quantity == "gap_kseq_minus_cv")]
            if len(r_) == 1:
                lo, hi = R.ci_row("x", rep2[m]).values()
                chk(f"gap_selected_estimate_vs_I_contrasts_T{T:g}", est[m], r_.estimate.iloc[0], 1e-12)
                chk(f"gap_selected_ci_lo_two_way_vs_I_contrasts_T{T:g}", lo, r_.ci_lo_two_way.iloc[0], 1e-12)
                chk(f"gap_selected_ci_hi_two_way_vs_I_contrasts_T{T:g}", hi, r_.ci_hi_two_way.iloc[0], 1e-12)
                chk(f"gap_selected_ci_lo_event_vs_I_contrasts_T{T:g}", C.ci(rep1[m])[0], r_.ci_lo_event.iloc[0], 1e-12)
        if aboot is not None:
            q = aboot[np.isclose(aboot.period_s, T) & (aboot.model == "RidgePhysics") & (aboot.seed == 0)
                      & (aboot.condition == "gap_kseq_minus_grouped_cv") & (aboot.stat == "rmse")]
            if len(q) == 1:
                chk(f"gap_ridge_estimate_vs_A_bootstrap_T{T:g}", est["RidgePhysics"], q.estimate.iloc[0], 1e-9)
                chk(f"gap_ridge_ci_lo_event_vs_A_bootstrap_T{T:g}", C.ci(rep1["RidgePhysics"])[0], q.ci_lo.iloc[0], 1e-9)
                chk(f"gap_ridge_ci_hi_event_vs_A_bootstrap_T{T:g}", C.ci(rep1["RidgePhysics"])[1], q.ci_hi.iloc[0], 1e-9)
        if hab is not None:
            h = hab[np.isclose(hab.period_s, T) & (hab.arm == "noelev_vs30bin")].set_index(["condition", "station_group"]).rmse
            chk(f"ablated_kseq_rmse_vs_H_ablation_T{T:g}", R.rmse(rk[ABL]), h[("kseq", "all")], 1e-9)
            chk(f"ablated_dev_event_cv_rmse_vs_H_ablation_T{T:g}", R.rmse(rd[ABL]), h[("dev_event_cv", "all")], 1e-9)
        L.log(f"C1 T={T}: gaps " + ", ".join(f"{g} {est[g]:+.4f} [{R.ci_row('x', rep2[g])['x_ci_lo']:+.4f}, "
                                              f"{R.ci_row('x', rep2[g])['x_ci_hi']:+.4f}]" for g in models))
    G = pd.DataFrame(gap_rows)
    G["holm_p_one_sided"] = np.nan
    for (q_, r_), idx in G.groupby(["quantity", "role"]).groups.items():
        G.loc[idx, "holm_p_one_sided"] = R.holm(G.loc[idx, "p_one_sided"].to_numpy())
    lead = ["period_s", "quantity", "role", "model_a", "model_b", "selected_model", "estimate", "two_way_ci_lo", "two_way_ci_hi",
            "sig_two_way", "p_one_sided", "holm_p_one_sided", "p_two_sided", "event_ci_lo", "event_ci_hi", "sig_event"]
    G = G[lead + [c for c in G.columns if c not in lead]]
    o_gap = C.RES / f"V_gaps{tag}.csv"
    G.to_csv(o_gap, index=False)
    L.log(G[["period_s", "role", "model_a", "estimate", "two_way_ci_lo", "two_way_ci_hi", "p_one_sided", "holm_p_one_sided",
             "event_ci_lo", "event_ci_hi"]].round(4).to_string())

    # ================================================================ 2. C2(c): station history incl. the ablated LightGBM
    want = list(C.MODELS) + [ABL]
    s14p = C.CACHE / f"s14_dS2S{tag}.pkl"
    s14c = pickle.loads(s14p.read_bytes()) if s14p.exists() else {}
    cache_p = C.CACHE / f"s19_dS2S{tag}.pkl"
    cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
    jobs, keys, reused = [], {}, 0
    for T in periods:
        Dv = P_by[T][P_by[T].part == "dev"]
        for g in want:
            r = (Dv.y - Dv[f"pred_{g}_s0"]).to_numpy()
            h = rhash(r, Dv.EQID.to_numpy(), Dv.STID.to_numpy())
            keys[(T, g)] = h
            if cache.get((T, g), {}).get("hash") == h:
                continue
            if s14c.get((T, g), {}).get("hash") == h:
                cache[(T, g)] = s14c[(T, g)]
                reused += 1
                continue
            jobs.append((len(r), (T, g, r, Dv.EQID.to_numpy(), Dv.STID.to_numpy())))
    L.log(f"dS2S: {reused} re-used from s14 cache, {len(jobs)} REML decompositions to run")
    if jobs:
        jobs.sort(key=lambda x: -x[0])
        tr = time.time()
        res = Parallel(n_jobs=min(C.N_JOBS, len(jobs)), backend="loky")(delayed(reml_terms)(*j) for _, j in jobs)
        for r in res:
            r["hash"] = keys[r["key"]]
            cache[r["key"]] = r
            L.log(f"REML dev T={r['key'][0]} {r['key'][1]}: phiS2S={r['vc']['phi_s2s']:.4f} converged={r['vc']['converged']} "
                  f"({r['seconds']}s)")
        L.log(f"REML: {len(res)} decompositions in {time.time() - tr:.1f}s")
    cache_p.write_bytes(pickle.dumps(cache))
    st_rows = []
    for T in periods:
        q = cache[(T, ABL)]
        st_rows.append(q["st"].assign(period_s=T, model=ABL, tau_dev=q["vc"]["tau"], phi_s2s_dev=q["vc"]["phi_s2s"],
                                      phi_ss_dev=q["vc"]["phi_ss"], converged=q["vc"]["converged"]))
        if mst is not None:  # ridge / GBDT terms must equal s14's
            for g in C.MODELS:
                ref = mst[np.isclose(mst.period_s, T) & (mst.model == g)][["STID", "dS2S"]]
                mm = cache[(T, g)]["st"].merge(ref, on="STID", suffixes=("", "_r"))
                chk(f"dS2S_{g}_vs_M_site_terms_T{T:g}",
                    float((mm.dS2S - mm.dS2S_r).abs().max()) if len(mm) == len(ref) and len(ref) else np.inf, 0.0, 1e-9)
    VS = pd.concat(st_rows, ignore_index=True)[["period_s", "model", "STID", "n", "dS2S", "tau_dev", "phi_s2s_dev",
                                                "phi_ss_dev", "converged"]]
    o_vs = C.RES / f"V_site_terms{tag}.csv"
    VS.to_csv(o_vs, index=False)

    sh_rows = []
    for T in periods:
        P, m = P_by[T], sel[T]
        # (i) station-grouped CV on dev
        Dv = P[P.part == "dev"].reset_index(drop=True)
        avail = [g for g in want if f"stcv_{g}" in Dv.columns]
        vals = {g: (Dv.y - Dv[f"stcv_{g}"]).to_numpy() for g in avail}
        for g in avail:
            assert np.isfinite(vals[g]).all(), f"station-CV OOF missing for {g}"
        evd, std_ = Dv.EQID.to_numpy(), Dv.STID.to_numpy()
        msk = {"all": np.ones(len(Dv), bool)}
        bt = {"two_way": C.cluster_bootstrap(vals, msk, evd, std_, B=B, seed=SEED_STCV, mode="two_way"),
              "event": C.cluster_bootstrap(vals, msk, evd, std_, B=B, seed=SEED_STCV + 1, mode="event")}
        if hcv is not None and "RidgePhysics" in avail:
            ref = hcv[np.isclose(hcv.period_s, T) & (hcv.model == "RidgePhysics") & (hcv.scheme == "station_cv") & (hcv.subset == "all")]
            if len(ref) == 1:
                chk(f"station_cv_rmse_RidgePhysics_vs_H_cv_schemes_T{T:g}", R.rmse(vals["RidgePhysics"]), ref.rmse.iloc[0], 1e-12)
        if hab is not None:
            h = hab[np.isclose(hab.period_s, T) & (hab.arm == "noelev_vs30bin") & (hab.condition == "dev_station_cv")]
            chk(f"station_cv_rmse_ablated_vs_H_ablation_T{T:g}", R.rmse(vals[ABL]), h.rmse.iloc[0], 1e-9)

        def row_of(cond, ga, gb, ka, kb, mk, v, bt_, n_st, n_ev, reproduce=False):
            xa, xb = v[ka][mk_mask[mk]], v[kb][mk_mask[mk]]
            row = dict(period_s=T, condition=cond, model_a=ga, model_b=gb, terms_a=ka.endswith("|dS2S"), terms_b=kb.endswith("|dS2S"),
                       selected_model=m, n=int(mk_mask[mk].sum()), n_stations=n_st, n_events=n_ev,
                       rmse_a=R.rmse(xa), rmse_b=R.rmse(xb), B=B)
            row["d_rmse_a_minus_b"] = row["rmse_a"] - row["rmse_b"]
            for mode, o in bt_.items():
                d = o[(ka, mk)][1] - o[(kb, mk)][1]
                row[f"ci_lo_{mode}"], row[f"ci_hi_{mode}"] = C.ci_nan(d)
                row[f"sig_{mode}"] = bool(row[f"ci_lo_{mode}"] > 0 or row[f"ci_hi_{mode}"] < 0)
                if mode == "two_way":
                    row["p_two_sided_two_way"] = R.boot_p(d)[1]
            if not reproduce:
                sh_rows.append(row)
            return row

        mk_mask = {"all": msk["all"]}
        if "RidgePhysics" in avail and ABL in avail:
            row_of("dev_station_cv", "RidgePhysics", ABL, "RidgePhysics", ABL, "all", vals, bt,
                   int(len(np.unique(std_))), int(len(np.unique(evd))))
        if msh is not None:
            for g in [x for x in avail if x in C.GBDT]:
                ref = msh[np.isclose(msh.period_s, T) & (msh.condition == "dev_station_cv") & (msh.arm == g)]
                if len(ref) == 1:
                    r_ = row_of("dev_station_cv", "RidgePhysics", g, "RidgePhysics", g, "all", vals, bt, 0, 0, reproduce=True)
                    chk(f"sthist_dev_station_cv_{g}_ci_lo_T{T:g}", r_["ci_lo_two_way"], ref.ci_lo_two_way.iloc[0], 1e-9)
                    chk(f"sthist_dev_station_cv_{g}_ci_hi_T{T:g}", r_["ci_hi_two_way"], ref.ci_hi_two_way.iloc[0], 1e-9)
        # (ii)-(iv) locked set, s14's strata and seeds
        K = P[P.part == "kseq"].reset_index(drop=True)
        evk, stk = K.EQID.to_numpy(), K.STID.to_numpy()
        unseen = ~K.seen_station.to_numpy().astype(bool)
        seenT = K.seen_T.to_numpy().astype(bool)
        strata = np.where(unseen, "unseen", np.where(seenT, "seen_T", "seen_other"))
        vals = {}
        for g in want:
            r = (K.y - K[f"pred_{g}_s0"]).to_numpy()
            kk = K[["STID"]].merge(cache[(T, g)]["st"][["STID", "dS2S", "n"]], on="STID", how="left")
            assert (kk.n.fillna(0).to_numpy() >= 1).tolist() == seenT.tolist(), "seen_T != stations with dev terms"
            vals[f"{g}|raw"], vals[f"{g}|dS2S"] = r, r - kk.dS2S.fillna(0.0).to_numpy()
        mk_mask = {"unseen": unseen, "seen_T": seenT}
        bt = {"two_way": C.cluster_bootstrap(vals, mk_mask, evk, stk, B=B, seed=SEED_LOCK, mode="two_way", st_strata=strata),
              "event": C.cluster_bootstrap(vals, mk_mask, evk, stk, B=B, seed=SEED_LOCK + 1, mode="event")}
        if hab is not None and unseen.any():
            h = hab[np.isclose(hab.period_s, T) & (hab.arm == "noelev_vs30bin") & (hab.condition == "kseq")
                    & (hab.station_group == "unseen_pre2023")]
            chk(f"locked_unseen_rmse_ablated_vs_H_ablation_T{T:g}", R.rmse(vals[f"{ABL}|raw"][unseen]), h.rmse.iloc[0], 1e-9)
        cnt = lambda mk: (int(len(np.unique(stk[mk_mask[mk]]))), int(len(np.unique(evk[mk_mask[mk]]))))
        plan = []
        if unseen.any():
            plan += [("locked_unseen", "RidgePhysics", ABL, "raw", "raw", "unseen")]
            plan += [("locked_unseen", ABL, g, "raw", "raw", "unseen") for g in C.GBDT]
        if seenT.any():
            plan += [("locked_seen_dS2S", "RidgePhysics", ABL, "dS2S", "dS2S", "seen_T")]
            plan += [("locked_seen_dS2S", ABL, g, "dS2S", "dS2S", "seen_T") for g in C.GBDT]
            plan += [("locked_seen_raw", "RidgePhysics", ABL, "raw", "raw", "seen_T")]
            plan += [("locked_seen_ablated_dS2S_vs_model_raw", ABL, g, "dS2S", "raw", "seen_T") for g in C.GBDT]
        for cond, ga, gb, ta, tb, mk in plan:
            row_of(cond, ga, gb, f"{ga}|{ta}", f"{gb}|{tb}", mk, vals, bt, *cnt(mk))
        if msh is not None:
            for cond, kr, km, mk in (("locked_unseen", "raw", "raw", "unseen"), ("locked_seen_dS2S", "dS2S", "dS2S", "seen_T")):
                if not mk_mask[mk].any():
                    continue
                for g in C.GBDT:
                    ref = msh[np.isclose(msh.period_s, T) & (msh.condition == cond) & (msh.arm == g)]
                    if len(ref) == 1:
                        r_ = row_of(cond, "RidgePhysics", g, f"RidgePhysics|{kr}", f"{g}|{km}", mk, vals, bt, 0, 0, reproduce=True)
                        chk(f"sthist_{cond}_{g}_estimate_T{T:g}", r_["d_rmse_a_minus_b"], ref.d_rmse_ridge_minus_model.iloc[0], 1e-9)
                        chk(f"sthist_{cond}_{g}_ci_lo_T{T:g}", r_["ci_lo_two_way"], ref.ci_lo_two_way.iloc[0], 1e-9)
                        chk(f"sthist_{cond}_{g}_ci_hi_T{T:g}", r_["ci_hi_two_way"], ref.ci_hi_two_way.iloc[0], 1e-9)
        L.log(f"C2 T={T} done ({time.time() - t0:.1f}s); station-CV arms {avail}")
    SH = pd.DataFrame(sh_rows)
    o_sh = C.RES / f"V_station_history{tag}.csv"
    SH.to_csv(o_sh, index=False)
    L.log(SH[["period_s", "condition", "model_a", "model_b", "n", "rmse_a", "rmse_b", "d_rmse_a_minus_b", "ci_lo_two_way",
              "ci_hi_two_way", "sig_two_way"]].round(4).to_string())

    # ================================================================ 3. C4(a): R_rup vs R_hyp on the FF subset
    dx = load_extra(df)[["WFID", "FD_flag", "Rrup", "RJB", "Rhyp", "Mag"]]
    ff_rows = []
    for T in periods:
        Q = pd.read_csv(C.PREDS / f"Q_T{T:g}{tag}.csv.gz").merge(dx, on="WFID", how="left", validate="1:1")
        for part, pre in (("kseq", "fit"), ("dev", "ev")):
            F = Q[(Q.part == part) & Q[f"{pre}_ff_rrup_selected"].notna()].reset_index(drop=True)
            assert F[f"{pre}_ff_rhyp_selected"].notna().all(), "FF arms cover different records"
            nbad = int((~(F.Rrup.notna() & F.RJB.notna() & F.FD_flag.isin([0, 1]))).sum())
            chk(f"ff_rule_{part}_T{T:g}", float(nbad), 0.0, 0)
            lr = np.log(F.Rrup.to_numpy(float) / F.Rhyp.to_numpy(float))
            chk(f"ff_lnratio_finite_{part}_T{T:g}", float((~np.isfinite(lr)).sum()), 0.0, 0)
            if part == "kseq":
                big = set(F.loc[F.Mag >= 7.5, "EQID"])
                fd0 = set(F.loc[F.FD_flag == 0, "EQID"])
                chk(f"ff_fd0_events_equal_mw75_events_T{T:g}", float(len(big ^ fd0)), 0.0, 0,
                    detail=f"FD_flag-0 events {sorted(fd0)}, Mw>=7.5 events {sorted(big)}")
            groups = {"mainshock_fd0": (F.FD_flag == 0).to_numpy(), "aftershock_fd1": (F.FD_flag == 1).to_numpy(),
                      "all_ff": np.ones(len(F), bool)}
            for gname, gm in groups.items():
                if not gm.any():
                    continue
                al = np.abs(lr[gm])
                dist = dict(period_s=T, part=part, group=gname, n_records=int(gm.sum()), n_events=int(F.EQID[gm].nunique()),
                            n_stations=int(F.STID[gm].nunique()), median_abs_ln_rrup_rhyp=float(np.median(al)),
                            q25_abs_ln_rrup_rhyp=float(np.quantile(al, 0.25)), q75_abs_ln_rrup_rhyp=float(np.quantile(al, 0.75)),
                            mean_abs_ln_rrup_rhyp=float(al.mean()), median_ln_rrup_rhyp=float(np.median(lr[gm])),
                            share_abs_ln_gt_0p1=float(np.mean(al > 0.1)),
                            n_rrup_gt_rhyp_plus_0p5=int((F.Rrup[gm] > F.Rhyp[gm] + 0.5).sum()),
                            median_rrup_km=float(F.Rrup[gm].median()), median_rhyp_km=float(F.Rhyp[gm].median()))
                for role in ROLES:
                    pa, pb = F[f"{pre}_ff_rrup_{role}"].to_numpy()[gm], F[f"{pre}_ff_rhyp_{role}"].to_numpy()[gm]
                    y = F.y.to_numpy()[gm]
                    dp = np.abs(pa - pb)
                    row = dict(dist, role=role, median_abs_dpred=float(np.median(dp)), q25_abs_dpred=float(np.quantile(dp, 0.25)),
                               q75_abs_dpred=float(np.quantile(dp, 0.75)), mean_abs_dpred=float(dp.mean()),
                               mean_dpred_rrup_minus_rhyp=float(np.mean(pa - pb)), rmse_ff_rrup=R.rmse(y - pa),
                               rmse_ff_rhyp=R.rmse(y - pb))
                    row["d_rmse_rrup_minus_rhyp"] = row["rmse_ff_rrup"] - row["rmse_ff_rhyp"]
                    if part == "kseq" and qsm is not None:
                        mk = {"mainshock_fd0": "fd0", "aftershock_fd1": "fd1", "all_ff": "all"}[gname]
                        for arm, col in (("ff_rrup", "rmse_ff_rrup"), ("ff_rhyp", "rmse_ff_rhyp")):
                            q = qsm[np.isclose(qsm.period_s, T) & (qsm.view == arm) & (qsm.role == role)]
                            if len(q) == 1:
                                row[f"model_{arm}"] = q.model.iloc[0]
                                chk(f"ff_{arm}_{role}_{gname}_rmse_vs_Q_T{T:g}", row[col], q[f"locked_rmse_{mk}"].iloc[0], 1e-9)
                                chk(f"ff_{arm}_{role}_{gname}_n_vs_Q_T{T:g}", row["n_records"], q[f"n_kseq_{mk}"].iloc[0], 0)
                        if qsc is not None:
                            q = qsc[np.isclose(qsc.period_s, T) & (qsc.contrast == "ff_rrup_minus_ff_rhyp") & (qsc.role == role)
                                    & (qsc.quantity == f"locked_{mk}")]
                            if len(q) == 1:
                                row.update(s17_d_rmse_ci_lo_two_way=float(q.d_rmse_ci_lo.iloc[0]),
                                           s17_d_rmse_ci_hi_two_way=float(q.d_rmse_ci_hi.iloc[0]),
                                           s17_p_two_sided=float(q.p_two_sided.iloc[0]))
                                chk(f"ff_d_rmse_{role}_{gname}_vs_Q_contrasts_T{T:g}", row["d_rmse_rrup_minus_rhyp"],
                                    q.d_rmse.iloc[0], 1e-9)
                    ff_rows.append(row)
        L.log(f"C4 T={T} done")
    FF = pd.DataFrame(ff_rows)
    o_ff = C.RES / f"V_ff_distance{tag}.csv"
    FF.to_csv(o_ff, index=False)
    L.log(FF[FF.role == "selected"][["period_s", "part", "group", "n_records", "n_events", "median_abs_ln_rrup_rhyp",
                                     "q25_abs_ln_rrup_rhyp", "q75_abs_ln_rrup_rhyp", "median_abs_dpred", "d_rmse_rrup_minus_rhyp"]]
          .round(4).to_string())

    RC = pd.DataFrame(checks)
    o_rc = C.RES / f"V_repro_checks{tag}.csv"
    RC.to_csv(o_rc, index=False)
    nbad = int((~RC.ok & RC.blocking).sum()) if len(RC) else 0
    L.log(f"reproduction checks: {len(RC)} run, {nbad} blocking failed")
    if nbad:
        L.log(RC[~RC.ok].to_string())
    outs = [o_gap, o_sh, o_vs, o_ff, o_rc]
    C.write_stamp(STEP + tag, 0, t0, outs,
                  extra=dict(periods=periods, B=B, n_jobs=C.N_JOBS, reml_run=len(jobs), reml_reused_s14=reused,
                             repro_checks=len(RC), repro_failed=nbad,
                             seeds=dict(gap_dev=GAP_SEED_DEV, gap_kseq=GAP_SEED_KSEQ, ev_dev=EV_SEED_DEV, ev_kseq=EV_SEED_KSEQ,
                                        stcv=SEED_STCV, lock=SEED_LOCK)))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
