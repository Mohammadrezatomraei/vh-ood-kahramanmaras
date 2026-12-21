"""Round 3 (referee round 2: K2, K3, O1, O7): post-processing of STORED predictions. No model is refitted.

Inputs: preds/A_T* (s01: grouped-CV OOF on dev, refit-on-dev predictions on kseq/oth23), preds/H_T* (s09:
station-grouped CV OOF), A_selected, A_summary, I_contrasts / I_unseen_summary / I_site_transfer (s10),
C_site_terms (s04), H_cv_schemes (s09), A_diagnostics (s01), evidence/derived/paired_bootstrap.csv (T3, event).

1. K3  M_gap_holm      the 7 confirmatory locked-gap tests (selected model, seed 0): gap = locked RMSE - earthquake-
                       grouped CV RMSE. The two-way replicates of s10 (I_contrasts 'gap_kseq_minus_cv': dev and
                       locked resampled INDEPENDENTLY, seeds 102 / 103) are regenerated exactly; from them
                       one-sided (H0: gap <= 0) and two-sided percentile p-values, (1 + #)/(B + 1), Holm-adjusted
                       over the 7 periods; a normal-approximation p (gap / bootstrap SD) as sensitivity. A JOINT
                       two-way bootstrap (one draw of events and stations over the union of all periods, per
                       partition, seed 1401) gives max-|t| simultaneous 95 % intervals, one-sided max-t
                       simultaneous lower bounds and single-step max-t adjusted p-values.
2. K2  M_station_history  RMSE(ridge) - RMSE(model) for each GBDT and the CV-selected model, paired two-way
                       (and event) bootstrap: (a) pre-2023 station-grouped CV (H preds; only the models s09 ran:
                       selected, LightGBM, ridge), (b) locked unseen stations, (c) locked seen stations raw,
                       (d) locked seen stations after subtracting each model's OWN pre-2023 station terms dS2S
                       (exact crossed REML on the model's dev grouped-CV OOF residuals, as s10's site correction),
                       (e) ridge WITH its terms vs the model WITHOUT terms (explicit vs implicit station terms).
                       Seen = station has dev records usable at T (= s10's 'seen_pre2023, min_dev_records 1');
                       unseen = no pre-2023 record at any period (as A_diagnostics). Locked station resampling
                       is stratified by station class (unseen / seen-at-T / seen-only-at-other-periods).
       M_site_terms    the dS2S of every model (dev REML), n and the dev variance components.
3. O1  M_rank_test     per period, selected model: mean locked residual per unseen station vs the seen-station
                       means: Mann-Whitney U (two-sided), Hodges-Lehmann shift, counts positive / total, medians,
                       station-label permutation p-values (difference of means and of medians); seen definition
                       global and per-period, stations with >= 1 and >= 3 records.
       M_station_means per-station locked mean residual (selected model) with group labels.
4. O7  M_families_two_way  T3 contrasts RMSE(model) - RMSE(selected), seed 0, locked set (paired event bootstrap
                       reproducing evidence/derived/paired_bootstrap.csv, plus two-way stratified by seen/unseen)
                       and the dev grouped-CV analogue (two-way).
       M_repro_checks  every reproduction check (ours vs reference, tolerance, ok) -> sanity.py FAILs on a mismatch.

Conventions: --smoke uses the stored *_smoke predictions (25 % dev events, 1 s and 5 s, B=100); full = 7 periods,
B=1000. Seeds fixed (listed above and in the code); stamp results/stamps/s14_rev3_stats<tag>.done.
"""
import hashlib
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, mannwhitneyu, norm

import common as C
import mixed

SEED_JOINT, SEED_STCV, SEED_LOCK, SEED_PERM, SEED_T3, SEED_T3DEV = 1401, 1410, 1420, 1430, 1440, 1450
GAP_SEED_DEV, GAP_SEED_KSEQ = 102, 103  # s10 (I_contrasts gap_kseq_minus_cv)
T3_EVENT_SEED = 2026                    # evidence/scripts/derived_paired.py: SEED + int(T * 100)


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="mergesort")
    m = len(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def boot_p(rep, B):
    rep = np.asarray(rep, float)
    rep = rep[np.isfinite(rep)]
    nb = len(rep)
    p1 = (1 + np.sum(rep <= 0)) / (nb + 1)
    p2 = min(1.0, 2 * min(1 + np.sum(rep <= 0), 1 + np.sum(rep >= 0)) / (nb + 1))
    return float(p1), float(p2), float(np.mean(rep <= 0)), nb


# ------------------------------------------------------------------ joint (multi-period) two-way bootstrap
def joint_two_way_rms(frames, B, rng, chunk=50):
    """frames: list (one per period) of (r, event_codes, station_codes) with codes into a common union.
    One event draw and one station draw per replicate are shared by all periods. Returns (B, nT) RMS."""
    E = max(int(f[1].max()) for f in frames) + 1
    S = max(int(f[2].max()) for f in frames) + 1
    out = np.full((B, len(frames)), np.nan)
    for c0 in range(0, B, chunk):
        cb = min(chunk, B - c0)
        we = np.stack([np.bincount(rng.integers(0, E, E), minlength=E) for _ in range(cb)]).astype(float)
        ws = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(cb)]).astype(float)
        for j, (r, ei, si) in enumerate(frames):
            W = we[:, ei] * ws[:, si]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[c0:c0 + cb, j] = np.sqrt((W @ (r * r)) / W.sum(1))
    return out


def codes_union(arrs):
    u = np.unique(np.concatenate([np.asarray(a) for a in arrs]))
    return [np.searchsorted(u, np.asarray(a)) for a in arrs]


# ------------------------------------------------------------------ REML worker
def reml_terms(T, model, r, ev, st):
    t0 = time.time()
    D = mixed.decompose(r, ev, st)
    return dict(key=(T, model), st=pd.DataFrame(dict(STID=D["stations"], n=D["n_s"], dS2S=D["dS2S"])),
                vc=dict(tau=D["tau"], phi_s2s=D["phi_s2s"], phi_ss=D["phi_ss"], c=D["c"], converged=D["converged"]),
                seconds=round(time.time() - t0, 1))


def rhash(*arrs):
    h = hashlib.sha1()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--n-perm", type=int, default=None)
    a = ap.parse_args()
    periods, _, seeds_all, B, tag = C.resolve_args(a)
    n_perm = a.n_perm or (2000 if a.smoke else 10000)
    t0 = time.time()
    L = C.Logger("s14_rev3_stats" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    L.log("periods", periods, "B", B, "n_perm", n_perm, "n_jobs", C.N_JOBS)
    checks = []

    def chk(name, ours, ref, tol):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok))
        if not ok:
            L.log(f"REPRO MISMATCH {name}: ours {ours} ref {ref}")

    con = pd.read_csv(C.RES / f"I_contrasts{tag}.csv")
    asel = pd.read_csv(C.RES / f"A_selected{tag}.csv")
    P_by = {}
    for T in periods:
        P = C.load_A_preds(T, df, tag)
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        assert (H.WFID.to_numpy() == P.WFID.to_numpy()).all(), "H preds not aligned with A preds"
        for c in H.columns:
            if c.startswith("stcv_"):
                P[c] = H[c].to_numpy()
        P["seen_T"] = P.STID.isin(set(P.loc[P.part == "dev", "STID"]))
        P_by[T] = P

    # ================================================================ 1. K3: Holm / max-t over the 7 gaps
    gap_rows, frames_k, frames_d = [], [], []
    for T in periods:
        P, m = P_by[T], sel[T]
        K = P[P.part == "kseq"].reset_index(drop=True)
        Dv = P[P.part == "dev"].reset_index(drop=True)
        rk = (K.y - K[f"pred_{m}_s0"]).to_numpy()
        rd = (Dv.y - Dv[f"pred_{m}_s0"]).to_numpy()
        evk, stk, evd, std_ = K.EQID.to_numpy(), K.STID.to_numpy(), Dv.EQID.to_numpy(), Dv.STID.to_numpy()
        two = lambda r, e, s, sd: C.cluster_bootstrap({"r": r}, {"a": np.ones(len(r), bool)}, e, s, B=B, seed=sd,
                                                      mode="two_way")[("r", "a")]
        td_, tk_ = two(rd, evd, std_, GAP_SEED_DEV), two(rk, evk, stk, GAP_SEED_KSEQ)
        rep = tk_[1] - td_[1]
        est = rmse(rk) - rmse(rd)
        lo, hi = C.ci_nan(rep)
        p1, p2, p1raw, nb = boot_p(rep, B)
        sd = float(np.nanstd(rep, ddof=1))
        # 3-seed point estimate (what T2 prints)
        sc = [c for c in P.columns if c.startswith(f"pred_{m}_s")]
        g3 = np.mean([rmse(K.y - K[c]) for c in sc]) - np.mean([rmse(Dv.y - Dv[c]) for c in sc])
        row = dict(period_s=T, model=m, n_kseq=len(K), n_ev_kseq=int(len(np.unique(evk))), n_st_kseq=int(len(np.unique(stk))),
                   n_dev=len(Dv), n_ev_dev=int(len(np.unique(evd))), n_st_dev=int(len(np.unique(std_))),
                   rmse_kseq_s0=rmse(rk), rmse_cv_s0=rmse(rd), gap_s0=est, gap_3seed=float(g3), n_seeds=len(sc), B=B,
                   ci_lo_two_way=lo, ci_hi_two_way=hi, boot_sd=sd, n_valid_reps=nb, p_le_0_raw=p1raw,
                   p_one_sided=p1, p_two_sided=p2, p_one_sided_normal=float(norm.sf(est / sd)),
                   p_two_sided_normal=float(2 * norm.sf(abs(est) / sd)))
        r_ = con[np.isclose(con.period_s, T) & (con.quantity == "gap_kseq_minus_cv")]
        if len(r_) == 1:
            r_ = r_.iloc[0]
            row.update(ref_estimate=float(r_.estimate), ref_ci_lo_two_way=float(r_.ci_lo_two_way),
                       ref_ci_hi_two_way=float(r_.ci_hi_two_way), ref_B=int(r_.B))
            chk(f"gap_estimate_T{T:g}", est, r_.estimate, 1e-12)
            chk(f"gap_ci_lo_two_way_T{T:g}", lo, r_.ci_lo_two_way, 1e-12)
            chk(f"gap_ci_hi_two_way_T{T:g}", hi, r_.ci_hi_two_way, 1e-12)
        else:
            checks.append(dict(check=f"gap_reference_present_T{T:g}", ours=np.nan, ref=np.nan, abs_diff=np.nan, tol=0, ok=False))
        a_ = asel[np.isclose(asel.period_s, T)]
        if len(a_) == 1:
            chk(f"gap_3seed_vs_A_selected_T{T:g}", g3, a_.gap_kseq_minus_cv.iloc[0], 1e-9)
        gap_rows.append(row)
        frames_k.append((rk, evk, stk))
        frames_d.append((rd, evd, std_))
    G = pd.DataFrame(gap_rows)
    G["holm_p_one_sided"] = holm(G.p_one_sided.to_numpy())
    G["holm_p_two_sided"] = holm(G.p_two_sided.to_numpy())
    G["holm_p_one_sided_normal"] = holm(G.p_one_sided_normal.to_numpy())
    G["holm_rank"] = G.p_one_sided.rank(method="first").astype(int)
    G["holm_reject_one_sided_05"] = G.holm_p_one_sided < 0.05
    G["holm_reject_two_sided_05"] = G.holm_p_two_sided < 0.05
    # joint bootstrap (shared draws across periods; dev and locked independent, as in s10)
    ek = codes_union([f[1] for f in frames_k]); sk = codes_union([f[2] for f in frames_k])
    ed = codes_union([f[1] for f in frames_d]); sd_ = codes_union([f[2] for f in frames_d])
    rng = np.random.default_rng(SEED_JOINT)
    RK = joint_two_way_rms([(f[0], ek[j], sk[j]) for j, f in enumerate(frames_k)], B, rng)
    RD = joint_two_way_rms([(f[0], ed[j], sd_[j]) for j, f in enumerate(frames_d)], B, rng)
    J = RK - RD
    ghat = G.gap_s0.to_numpy()
    sdj = np.nanstd(J, axis=0, ddof=1)
    tb = (J - ghat) / sdj
    ok = np.isfinite(tb).all(1)
    tb = tb[ok]
    # bootstrap principle: (ghat - theta)/sd ~ (g* - ghat)/sd = tb; simultaneous lower bounds ghat - c1 sd with
    # c1 = q95(max_k tb_k); the one-sided adjusted p below uses the same max_k tb_k distribution
    maxabs, maxpos = np.abs(tb).max(1), tb.max(1)
    c2, c1 = float(np.quantile(maxabs, 0.95)), float(np.quantile(maxpos, 0.95))
    nbj = len(tb)
    tobs = ghat / sdj
    G["joint_boot_sd"] = sdj
    G["joint_ci_lo_marginal"] = [C.ci_nan(J[:, j])[0] for j in range(len(periods))]
    G["joint_ci_hi_marginal"] = [C.ci_nan(J[:, j])[1] for j in range(len(periods))]
    G["maxt_c_two_sided"], G["maxt_c_one_sided"], G["joint_n_valid_reps"] = c2, c1, nbj
    G["simult_lo_two_sided"], G["simult_hi_two_sided"] = ghat - c2 * sdj, ghat + c2 * sdj
    G["simult_lo_one_sided"] = ghat - c1 * sdj
    G["p_maxt_adj_two_sided"] = [(1 + np.sum(maxabs >= abs(t))) / (nbj + 1) for t in tobs]
    G["p_maxt_adj_one_sided"] = [(1 + np.sum(maxpos >= t)) / (nbj + 1) for t in tobs]
    G["simult_excludes_0_two_sided"] = (G.simult_lo_two_sided > 0) | (G.simult_hi_two_sided < 0)
    G["simult_lower_gt_0_one_sided"] = G.simult_lo_one_sided > 0
    o_gap = C.RES / f"M_gap_holm{tag}.csv"
    G.to_csv(o_gap, index=False)
    L.log(G[["period_s", "model", "gap_s0", "gap_3seed", "ci_lo_two_way", "ci_hi_two_way", "p_one_sided", "holm_p_one_sided",
             "p_two_sided", "holm_p_two_sided", "simult_lo_two_sided", "simult_hi_two_sided", "simult_lo_one_sided",
             "p_maxt_adj_one_sided"]].round(4).to_string())
    L.log(f"K3 done {time.time() - t0:.1f}s; max-t c two-sided {c2:.3f}, one-sided {c1:.3f}")

    # ================================================================ 2. K2: station history, ridge - model
    # each model's own pre-2023 station terms (dev REML), cached on a residual hash
    cache_p = C.CACHE / f"s14_dS2S{tag}.pkl"
    cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
    jobs, keys = [], {}
    for T in periods:
        Dv = P_by[T][P_by[T].part == "dev"]
        for model in C.MODELS:
            r = (Dv.y - Dv[f"pred_{model}_s0"]).to_numpy()
            h = rhash(r, Dv.EQID.to_numpy(), Dv.STID.to_numpy())
            keys[(T, model)] = h
            if cache.get((T, model), {}).get("hash") != h:
                jobs.append((len(r), (T, model, r, Dv.EQID.to_numpy(), Dv.STID.to_numpy())))
    if jobs:
        jobs.sort(key=lambda x: -x[0])
        tr = time.time()
        res = Parallel(n_jobs=min(C.N_JOBS, len(jobs)), backend="loky")(delayed(reml_terms)(*j) for _, j in jobs)
        for r in res:
            r["hash"] = keys[r["key"]]
            cache[r["key"]] = r
            L.log(f"REML dev T={r['key'][0]} {r['key'][1]}: phiS2S={r['vc']['phi_s2s']:.4f} ({r['seconds']}s)")
        L.log(f"REML: {len(res)} decompositions in {time.time() - tr:.1f}s")
        cache_p.write_bytes(pickle.dumps(cache))
    st_rows = []
    for T in periods:
        for model in C.MODELS:
            q = cache[(T, model)]
            st_rows.append(q["st"].assign(period_s=T, model=model, selected=model == sel[T], tau_dev=q["vc"]["tau"],
                                          phi_s2s_dev=q["vc"]["phi_s2s"], phi_ss_dev=q["vc"]["phi_ss"],
                                          converged=q["vc"]["converged"]))
    ST = pd.concat(st_rows, ignore_index=True)[["period_s", "model", "selected", "STID", "n", "dS2S", "tau_dev",
                                               "phi_s2s_dev", "phi_ss_dev", "converged"]]
    o_st = C.RES / f"M_site_terms{tag}.csv"
    ST.to_csv(o_st, index=False)
    cst = pd.read_csv(C.RES / f"C_site_terms{tag}.csv")
    ist = pd.read_csv(C.RES / f"I_site_transfer{tag}.csv")
    for T in periods:
        m = sel[T]
        ref = cst[np.isclose(cst.period_s, T) & (cst.model == m) & (cst.dataset == "dev_grouped_oof")]
        mine = ST[np.isclose(ST.period_s, T) & (ST.model == m)]
        mm = mine.merge(ref, on="STID", suffixes=("", "_r"))
        chk(f"dS2S_selected_vs_C_site_terms_T{T:g}", float((mm.dS2S - mm.dS2S_r).abs().max()) if len(mm) == len(ref) else np.inf,
            0.0, 1e-6)

    k2_rows = []
    pair_models = list(C.GBDT)
    for T in periods:
        P, m = P_by[T], sel[T]
        arms = [(g, g) for g in pair_models] + ([("selected", m)] if m != "RidgePhysics" else [])
        # (a) station-grouped CV on dev
        Dv = P[P.part == "dev"].reset_index(drop=True)
        avail = [g for g in C.MODELS if f"stcv_{g}" in Dv.columns]
        vals = {g: (Dv.y - Dv[f"stcv_{g}"]).to_numpy() for g in avail}
        msk = {"all": np.ones(len(Dv), bool)}
        evd, std_ = Dv.EQID.to_numpy(), Dv.STID.to_numpy()
        bt = {"two_way": C.cluster_bootstrap(vals, msk, evd, std_, B=B, seed=SEED_STCV, mode="two_way"),
              "event": C.cluster_bootstrap(vals, msk, evd, std_, B=B, seed=SEED_STCV + 1, mode="event")}
        hcv = pd.read_csv(C.RES / f"H_cv_schemes{tag}.csv")
        for g in avail:
            ref = hcv[np.isclose(hcv.period_s, T) & (hcv.model == g) & (hcv.scheme == "station_cv") & (hcv.subset == "all")]
            if len(ref) == 1:
                chk(f"station_cv_rmse_{g}_T{T:g}", rmse(vals[g]), ref.rmse.iloc[0], 1e-12)
        if "RidgePhysics" in avail:
            for lab, g in arms:
                if g not in avail:
                    continue
                row = dict(period_s=T, condition="dev_station_cv", arm=lab, arm_model=g, selected_model=m, n=len(Dv),
                           n_stations=int(len(np.unique(std_))), n_events=int(len(np.unique(evd))),
                           rmse_ridge=rmse(vals["RidgePhysics"]), rmse_model=rmse(vals[g]), B=B)
                row["d_rmse_ridge_minus_model"] = row["rmse_ridge"] - row["rmse_model"]
                for mode, o in bt.items():
                    d = o[("RidgePhysics", "all")][1] - o[(g, "all")][1]
                    row[f"ci_lo_{mode}"], row[f"ci_hi_{mode}"] = C.ci_nan(d)
                    row[f"sig_{mode}"] = bool(row[f"ci_lo_{mode}"] > 0 or row[f"ci_hi_{mode}"] < 0)
                k2_rows.append(row)
        # (b)-(e) locked set
        K = P[P.part == "kseq"].reset_index(drop=True)
        evk, stk = K.EQID.to_numpy(), K.STID.to_numpy()
        unseen = ~K.seen_station.to_numpy().astype(bool)
        seenT = K.seen_T.to_numpy().astype(bool)
        strata = np.where(unseen, "unseen", np.where(seenT, "seen_T", "seen_other"))
        vals, raw3 = {}, {}
        for g in C.MODELS:
            r = (K.y - K[f"pred_{g}_s0"]).to_numpy()
            t_ = ST[np.isclose(ST.period_s, T) & (ST.model == g)][["STID", "dS2S", "n"]]
            kk = K[["STID"]].merge(t_, on="STID", how="left")
            assert (kk.n.fillna(0).to_numpy() >= 1).tolist() == seenT.tolist(), "seen_T != stations with dev terms"
            vals[f"{g}|raw"], vals[f"{g}|dS2S"] = r, r - kk.dS2S.fillna(0.0).to_numpy()
            raw3[g] = [(K.y - K[c]).to_numpy() for c in K.columns if c.startswith(f"pred_{g}_s")]
            # reproduction: s10 site correction (seen, min_dev_records 1) and A_diagnostics unseen RMSE
            ref = ist[np.isclose(ist.period_s, T) & (ist.model == g) & (ist.kind == "correction")
                      & (ist.station_group == "seen_pre2023") & np.isclose(ist.min_dev_records, 1)]
            if len(ref) == 1:
                chk(f"site_corr_rmse_before_{g}_T{T:g}", rmse(r[seenT]), ref.rmse_before.iloc[0], 1e-9)
                chk(f"site_corr_rmse_after_{g}_T{T:g}", rmse(vals[f"{g}|dS2S"][seenT]), ref.rmse_after.iloc[0], 1e-6)
        dg = pd.read_csv(C.RES / f"A_diagnostics{tag}.csv")
        for g in C.MODELS:
            ref = dg[np.isclose(dg.period_s, T) & (dg.model == g) & (dg.dimension == "station_group") & (dg.group == "unseen_pre2023")]
            if len(ref) == 1 and unseen.any():
                chk(f"locked_unseen_rmse_{g}_T{T:g}", rmse(vals[f"{g}|raw"][unseen]), ref.rmse.iloc[0], 1e-9)
        msk = {"unseen": unseen, "seen_T": seenT}
        bt = {"two_way": C.cluster_bootstrap(vals, msk, evk, stk, B=B, seed=SEED_LOCK, mode="two_way", st_strata=strata),
              "event": C.cluster_bootstrap(vals, msk, evk, stk, B=B, seed=SEED_LOCK + 1, mode="event")}
        for cond, mk, kr, km in (("locked_unseen", "unseen", "raw", "raw"), ("locked_seen_raw", "seen_T", "raw", "raw"),
                                 ("locked_seen_dS2S", "seen_T", "dS2S", "dS2S"),
                                 ("locked_seen_ridge_dS2S_vs_model_raw", "seen_T", "dS2S", "raw")):
            mm = msk[mk]
            if mm.sum() == 0:
                continue
            for lab, g in arms:
                xr, xm = vals[f"RidgePhysics|{kr}"], vals[f"{g}|{km}"]
                row = dict(period_s=T, condition=cond, arm=lab, arm_model=g, selected_model=m, n=int(mm.sum()),
                           n_stations=int(len(np.unique(stk[mm]))), n_events=int(len(np.unique(evk[mm]))),
                           rmse_ridge=rmse(xr[mm]), rmse_model=rmse(xm[mm]), B=B)
                row["d_rmse_ridge_minus_model"] = row["rmse_ridge"] - row["rmse_model"]
                if km == "raw" and len(raw3[g]) > 1:
                    row["rmse_model_3seed"] = float(np.mean([rmse(x[mm]) for x in raw3[g]]))
                    row["d_rmse_ridge_minus_model_3seed"] = row["rmse_ridge"] - row["rmse_model_3seed"]
                for mode, o in bt.items():
                    d = o[(f"RidgePhysics|{kr}", mk)][1] - o[(f"{g}|{km}", mk)][1]
                    row[f"ci_lo_{mode}"], row[f"ci_hi_{mode}"] = C.ci_nan(d)
                    row[f"sig_{mode}"] = bool(row[f"ci_lo_{mode}"] > 0 or row[f"ci_hi_{mode}"] < 0)
                k2_rows.append(row)
        L.log(f"K2 T={T} done ({time.time() - t0:.1f}s); station-CV arms available: {avail}")
    K2 = pd.DataFrame(k2_rows)
    o_k2 = C.RES / f"M_station_history{tag}.csv"
    K2.to_csv(o_k2, index=False)
    L.log(K2[K2.arm != "selected"][["period_s", "condition", "arm", "n", "n_stations", "rmse_ridge", "rmse_model",
                                     "d_rmse_ridge_minus_model", "ci_lo_two_way", "ci_hi_two_way", "sig_two_way"]].round(4).to_string())

    # ================================================================ 3. O1: rank test, unseen vs seen station means
    rank_rows, sm_rows = [], []
    usum = pd.read_csv(C.RES / f"I_unseen_summary{tag}.csv")
    for T in periods:
        P, m = P_by[T], sel[T]
        K = P[P.part == "kseq"].reset_index(drop=True)
        g = pd.DataFrame(dict(STID=K.STID, r=(K.y - K[f"pred_{m}_s0"]).to_numpy(), seen=K.seen_station.astype(bool),
                              seen_T=K.seen_T.astype(bool))).groupby("STID").agg(n=("r", "size"), mean_resid=("r", "mean"),
                                                                                  seen=("seen", "first"), seen_T=("seen_T", "first")).reset_index()
        sm_rows.append(g.assign(period_s=T, model=m))
        for sdef, col in (("global", "seen"), ("per_period", "seen_T")):
            for minr in (1, 3):
                q = g[g.n >= minr]
                un, se = q.loc[~q[col], "mean_resid"].to_numpy(), q.loc[q[col], "mean_resid"].to_numpy()
                if len(un) < 2 or len(se) < 2:
                    continue
                U, p_mwu = mannwhitneyu(un, se, alternative="two-sided")
                diffs = (un[:, None] - se[None, :]).ravel()
                lab = np.r_[np.ones(len(un), bool), np.zeros(len(se), bool)]
                x = np.r_[un, se]
                rng = np.random.default_rng(SEED_PERM + int(T * 100) + (0 if sdef == "global" else 7) + minr)
                perm = np.stack([rng.permutation(lab) for _ in range(n_perm)])
                nu = len(un)
                pm_u = (perm * x).sum(1) / nu
                pm_s = ((~perm) * x).sum(1) / len(se)
                d_mean = un.mean() - se.mean()
                d_med = np.median(un) - np.median(se)
                xs = np.broadcast_to(x, perm.shape)
                med_u = np.array([np.median(xs[i][perm[i]]) for i in range(n_perm)])
                med_s = np.array([np.median(xs[i][~perm[i]]) for i in range(n_perm)])
                row = dict(period_s=T, model=m, seen_def=sdef, min_records=minr, n_unseen_st=nu, n_seen_st=len(se),
                           n_unseen_rec=int(q.loc[~q[col], "n"].sum()), n_seen_rec=int(q.loc[q[col], "n"].sum()),
                           n_pos_unseen=int((un > 0).sum()), n_pos_seen=int((se > 0).sum()),
                           share_pos_unseen=float((un > 0).mean()), share_pos_seen=float((se > 0).mean()),
                           median_unseen=float(np.median(un)), median_seen=float(np.median(se)),
                           mean_unseen=float(un.mean()), mean_seen=float(se.mean()), d_mean=float(d_mean), d_median=float(d_med),
                           hodges_lehmann=float(np.median(diffs)), mwu_U=float(U), prob_superiority=float(U / (nu * len(se))),
                           mwu_p_two_sided=float(p_mwu),
                           perm_p_mean_two_sided=float((1 + np.sum(np.abs(pm_u - pm_s) >= abs(d_mean) - 1e-12)) / (n_perm + 1)),
                           perm_p_median_two_sided=float((1 + np.sum(np.abs(med_u - med_s) >= abs(d_med) - 1e-12)) / (n_perm + 1)),
                           sign_test_p_unseen=float(binomtest(int((un > 0).sum()), nu, 0.5).pvalue), n_perm=n_perm)
                rank_rows.append(row)
                if sdef == "global" and minr == 1:
                    ref = usum[np.isclose(usum.period_s, T)]
                    if len(ref) == 1:
                        chk(f"unseen_n_positive_T{T:g}", row["n_pos_unseen"], ref.n_positive.iloc[0], 0)
                        chk(f"unseen_n_stations_T{T:g}", nu, ref.n_unseen_stations.iloc[0], 0)
                        chk(f"unseen_sign_test_p_T{T:g}", row["sign_test_p_unseen"], ref.sign_test_p.iloc[0], 1e-12)
                        chk(f"unseen_median_T{T:g}", row["median_unseen"], ref.median_station_mean.iloc[0], 1e-12)
    RT = pd.DataFrame(rank_rows)
    o_rt = C.RES / f"M_rank_test{tag}.csv"
    RT.to_csv(o_rt, index=False)
    o_sm = C.RES / f"M_station_means{tag}.csv"
    pd.concat(sm_rows, ignore_index=True)[["period_s", "model", "STID", "n", "mean_resid", "seen", "seen_T"]].to_csv(o_sm, index=False)
    L.log(RT[["period_s", "seen_def", "min_records", "n_pos_unseen", "n_unseen_st", "n_pos_seen", "n_seen_st", "median_unseen",
              "median_seen", "hodges_lehmann", "mwu_p_two_sided", "perm_p_mean_two_sided", "perm_p_median_two_sided"]].round(4).to_string())

    # ================================================================ 4. O7: T3 family contrasts, two-way
    t3_rows = []
    pbp = C.WS / "evidence" / "derived" / "paired_bootstrap.csv"
    pb = pd.read_csv(pbp) if (tag == "" and pbp.exists()) else None
    summ = pd.read_csv(C.RES / f"A_summary{tag}.csv")
    for T in periods:
        P, m = P_by[T], sel[T]
        for part, cond in (("kseq", "kseq"), ("dev", "dev_grouped_cv")):
            F = P[P.part == part].reset_index(drop=True)
            ev, st = F.EQID.to_numpy(), F.STID.to_numpy()
            vals = {g: (F.y - F[f"pred_{g}_s0"]).to_numpy() for g in C.MODELS}
            msk = {"all": np.ones(len(F), bool)}
            if part == "kseq":
                strata = np.where(F.seen_station.to_numpy().astype(bool), "seen", "unseen")
                o2 = C.cluster_bootstrap(vals, msk, ev, st, B=B, seed=SEED_T3, mode="two_way", st_strata=strata)
                seed_e = T3_EVENT_SEED + int(T * 100)
                eb = {g: C.event_bootstrap(vals[g], F.EQID, B=B, seed=seed_e)[1] for g in C.MODELS}
            else:
                o2 = C.cluster_bootstrap(vals, msk, ev, st, B=B, seed=SEED_T3DEV, mode="two_way")
                eb = None
            sm = summ[np.isclose(summ.period_s, T) & (summ.condition == cond)].set_index("model").rmse_mean
            for g in C.MODELS:
                if g == m:
                    continue
                row = dict(period_s=T, condition=cond, model=g, selected_model=m, n=len(F), n_events=int(len(np.unique(ev))),
                           n_stations=int(len(np.unique(st))), rmse_model=rmse(vals[g]), rmse_selected=rmse(vals[m]), B=B)
                row["d_rmse_model_minus_selected"] = row["rmse_model"] - row["rmse_selected"]
                if g in sm.index and m in sm.index:
                    row["d_rmse_3seed_means"] = float(sm[g] - sm[m])
                d2 = o2[(g, "all")][1] - o2[(m, "all")][1]
                row["ci_lo_two_way"], row["ci_hi_two_way"] = C.ci_nan(d2)
                row["sig_two_way"] = bool(row["ci_lo_two_way"] > 0 or row["ci_hi_two_way"] < 0)
                row["p_two_sided_two_way"] = boot_p(d2, B)[1]
                if eb is not None:
                    de = eb[g] - eb[m]
                    row["ci_lo_event"], row["ci_hi_event"] = C.ci(de)
                    row["sig_event"] = bool(row["ci_lo_event"] > 0 or row["ci_hi_event"] < 0)
                    if pb is not None:
                        ref = pb[np.isclose(pb.period_s, T) & (pb.stat == "d_rmse_model_minus_selected") & (pb.arm_a == g)]
                        if len(ref) == 1:
                            chk(f"T3_estimate_{g}_T{T:g}", row["d_rmse_model_minus_selected"], ref.estimate.iloc[0], 1e-12)
                            chk(f"T3_event_ci_lo_{g}_T{T:g}", row["ci_lo_event"], ref.ci_lo.iloc[0], 1e-12)
                            chk(f"T3_event_ci_hi_{g}_T{T:g}", row["ci_hi_event"], ref.ci_hi.iloc[0], 1e-12)
                t3_rows.append(row)
    T3 = pd.DataFrame(t3_rows)
    o_t3 = C.RES / f"M_families_two_way{tag}.csv"
    T3.to_csv(o_t3, index=False)
    L.log(T3[["period_s", "condition", "model", "selected_model", "d_rmse_model_minus_selected", "ci_lo_event", "ci_hi_event",
              "ci_lo_two_way", "ci_hi_two_way", "sig_two_way"]].round(4).to_string())

    RC = pd.DataFrame(checks)
    o_rc = C.RES / f"M_repro_checks{tag}.csv"
    RC.to_csv(o_rc, index=False)
    nbad = int((~RC.ok).sum()) if len(RC) else 0
    L.log(f"reproduction checks: {len(RC)} run, {nbad} failed")
    if nbad:
        L.log(RC[~RC.ok].to_string())
    outs = [o_gap, o_k2, o_st, o_rt, o_sm, o_t3, o_rc]
    C.write_stamp("s14_rev3_stats" + tag, 0, t0, outs,
                  extra=dict(periods=periods, B=B, n_perm=n_perm, repro_checks=len(RC), repro_failed=nbad,
                             seeds=dict(joint=SEED_JOINT, stcv=SEED_STCV, lock=SEED_LOCK, perm=SEED_PERM, t3=SEED_T3,
                                        t3dev=SEED_T3DEV, gap_dev=GAP_SEED_DEV, gap_kseq=GAP_SEED_KSEQ, t3_event=T3_EVENT_SEED)))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
