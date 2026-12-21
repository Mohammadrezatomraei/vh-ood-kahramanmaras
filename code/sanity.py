"""Sanity gate (Phase 2.5). Writes evidence/SANITY_ALERT{tag}.md and exits 0 / 1 / 2.

  exit 0 : all checks pass
  exit 1 : warnings only (non-blocking scientific expectations failed -> inspect, then decide)
  exit 2 : a mechanical (P) check or a blocking expectation (E) failed -> DO NOT use the results

P (mechanical): partition counts == manifest; per-period locked n == author CSV; no leakage
(no locked/other-2023 EQID in dev; tuning row counts == dev counts; grouped folds event-disjoint);
metrics finite; empirical V/H medians plausible (0.2 <= V/H <= 1.5); OpenQuake verification
passed; REML agrees with statsmodels; arms differ (no two models / variants with identical
predictions or metrics); GBDT seeds differ; all step stamps rc=0.
E (pre-registered expectations, written before the full run; see kuyruk/vh_ood.beklenti.json):
  E1 [blocking] selected model beats the naive constant (dev-mean) predictor on K-seq at every period
  E2 [blocking] best GBDT grouped-CV RMSE < RidgePhysics grouped-CV RMSE at 1 s
  E3 random-CV RMSE <= grouped-CV RMSE + 0.005 for the selected model (leakage direction)
  E4 K-seq RMSE > grouped-CV RMSE (selected model) at 1 s and 5 s
  E5 |our selected-model K-seq RMSE - author's| <= 0.05 at every period
  E6 unseen-station RMSE > seen-station RMSE at 1 s
  E7 selected ML model K-seq RMSE <= best raw empirical V/H GMM K-seq RMSE at 1 s
  E8 K-seq bias of the selected model is positive at 5 s (draft: +0.117)
Round 2 (revision, referee round 1; P checks in round2_checks(), E9-E15 pre-registered in
kuyruk/vh_ood-rev.beklenti.json BEFORE the revision full run; all E9-E15 non-blocking):
  P  s02/s05/s08 re-runs reproduce the round-1 CSVs exactly (results/round1_snapshot; smoke: smoke_baseline)
  P  stored predictions / intervals reproduce the step's own metrics (A2_rich, G, D)
  P  s09 event-CV OOF = s01 seed-0 grouped-CV RMSE; all schemes present; ablation arms differ from base;
     gap components sum to the total
  P  s10 coverage = D_calibration; other-2023 RMSE CI = A_bootstrap; selected-model variance components =
     C_variance_components; site correction of the selected model = C_site_correction; fast refit recovers the
     REML optimum; Wald CIs contain the estimate
  P  s11 contrasts = differences of the round-1 3-seed means (T6, T8)
  P  s12 'all' subset raw / record-mean-calibrated K-seq RMSE = B_empirical_metrics; TBDY NaN only for T > 3 s
  P  s13 spectra: 6 mainshock records observed, finite GMM rows
  E9  station-grouped CV RMSE > event-grouped CV RMSE for the selected GBDT at 1 s (station leakage)
  E10 double-grouped minus size-matched control CV RMSE > 0 at 1 s (new-station penalty)
  E11 RidgePhysics station-CV excess < selected-GBDT station-CV excess at 1 s (ridge cannot memorise stations)
  E12 two-way CI of the unseen-seen RMSE contrast at least as wide as the event-only CI at 1 s
  E13 LightGBM phiS2S ratio K-seq/dev Wald CI lower bound > 1 at 1 s (round-1 point estimate 2.3x)
  E14 selected ML beats every GMM version on K-seq in the common domain at 1 s (round-1 E7 analogue)
  E15 constant and 2/3-rule baselines worse than the selected ML model on K-seq at 0.1-5 s
Round 3 (referee round 2: K2, K3, O1, O7; s14_rev3_stats, post-processing only; round3_checks()):
  P  [FAIL] s14 stamp rc=0; every M_repro_checks row ok (gap estimate + two-way CI = I_contrasts exactly; 3-seed gap =
     A_selected; selected-model dS2S = C_site_terms; site correction = I_site_transfer; unseen RMSE = A_diagnostics;
     station-CV RMSE = H_cv_schemes; unseen-station counts/sign test = I_unseen_summary; T3 event CIs =
     evidence/derived/paired_bootstrap.csv); Holm p >= raw p and <= 1; max-t critical value >= 1.96 and simultaneous
     intervals contain the estimate; all gap replicates valid; no K2 / T3 arm identical to its reference (plasebo)
  P  [WARN] joint-bootstrap marginal gap CI within 0.02 of the reproduced s10 CI (different draws, same law)
  E16-E20 pre-registered (written before the s14 full run, from the round-2 ledger point values), non-blocking:
  E16 Holm-adjusted one-sided gap p < 0.05 at 0.5, 1, 2 and 5 s
  E17 ridge - selected-GBDT station-CV RMSE < 0 at 1 s (ridge better at new stations; ledger 0.422 vs 0.453)
  E18 ridge - selected-GBDT locked seen-station RMSE > 0 at 1 s (GBDT better at known stations)
  E19 ridge with its dS2S - selected GBDT raw <= 0 at 1 s, locked seen (explicit = implicit terms; ledger 0.338 vs 0.348)
  E20 median unseen-station mean residual > median seen-station mean residual at 5 s (O1)
Round 4 (external reviewer; s15-s18; round4_checks(); each block runs only if that step's stamp exists, because
the round-4 steps are split over two queues vh_ood-r4a (s17, s18) and vh_ood-r4b (s15, s16)):
  P  [FAIL] stamp rc=0; every blocking row of N/O/Q/R_repro_checks ok (s15: candidates = s01 log, fixed s01 selection
     in the outer folds = s01 OOF, reduced-grid winner OOF = log, decomposition identity; s16: event-tuned config =
     s01 best, its event OOF = s01, fresh event-CV RMSE = log, station/double OOF = s09; s17: full_ref OOF = s01 and
     station CV = s09, subset rules, FF arms differ; s18: replicate-0 station CV = s09, replicate folds and
     predictions differ from replicate 0); outputs finite; Holm monotone; s16 tuned-under-X optimal under X (event,
     station); s17 Mw / FF locked counts = data; s18 three replicates per contrast; [WARN] non-blocking notes
  E21-E29 pre-registered in kuyruk/vh_ood-r4a.beklenti.json and vh_ood-r4b.beklenti.json (non-blocking):
  E21 s01 CV not pessimistic vs nested CV (optimism_s01 <= +0.003) and |optimism_s01| <= 0.015 at every period
  E22 nested gap Holm one-sided p < 0.05 at 0.5, 1, 2 and 5 s
  E23 ridge - best GBDT (both tuned under double CV) < 0 under double-CV evaluation at 1 s
  E24 where station-tuning changes a GBDT's configuration, its capacity parameter (XGBoost/CatBoost depth,
      LightGBM num_leaves) is <= the event-tuned one in >= 50 % of such (period, family) cells
  E25 Mw-only gap > 0 at 1 s and 5 s (selected model)
  E26 |gap(ff_rrup) - gap(ff_rhyp)| <= 0.03 at 1 s (selected role)
  E27 station-ID top-1 accuracy from (Vs30, elevation) on identifiable records >= 0.80
  E28 elevation -> 0.5 deg cell: station-CV RMSE <= base at 1 s
  E29 replicate SD of station - event CV difference <= 0.01 at every period and its minimum > 0.05 at 1 s
      (selected model, GBDT-selected periods)
Round 5 (internal referee round 3, notes/hakem-tur3.md C1c / C2c / C4a; s19_c1c2c4_stats, stored predictions only;
round5_checks(), runs only if the s19 stamp exists):
  P  [FAIL] stamp rc=0; every blocking V_repro_checks row ok (selected gap + two-way and event CI = I_contrasts exactly;
     ridge event CI = A_bootstrap; ablated LightGBM RMSEs = H_ablation; ridge/GBDT dS2S = M_site_terms; ridge - GBDT
     station-history rows = M_station_history from the same draws; FF counts / RMSEs / d_rmse = Q_subset_*; FD_flag-0
     events = the Mw >= 7.5 events); outputs finite; all gap replicates valid; no contrast identically zero (plasebo);
     ablated dS2S REML converged at every period and its terms not all zero
  E30-E33 pre-registered on 2026-12-10 BEFORE the first s19 run (from the round-3 ledger values and the referee's
  arithmetic in hakem-tur3.md C1/C2/C4), non-blocking:
  E30 ridge gap < selected-GBDT gap at 0.1, 0.2, 0.5 and 1 s (ledger: ridge -0.020..+0.013 vs XGB/LGBM +0.034..+0.053)
  E31 |RMSE(ridge) - RMSE(ablated LightGBM)| in station-grouped CV <= 0.015 at 0.1-2 s (T12b 0.441/0.423/0.438/0.429/0.437
      vs ridge 0.440/-/0.427/0.422/0.430)
  E32 ablated LightGBM + its dS2S - XGBoost + its dS2S <= 0 at 0.1 s on seen locked stations (referee arithmetic
      ~0.327 vs ~0.337)
  E33 mechanism active: median |ln(Rrup/Rhyp)| AND median |pred(FF-Rrup) - pred(FF-Rhyp)| (selected role) larger on the
      mainshock (FD_flag 0) than on the aftershock (FD_flag 1) locked records at every period
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

MANIFEST = {"dev": (31321, 4828, 926), "kseq": (6037, 227, 305), "oth23": (1146, 61, 355)}
STEPS = ["s01_reproduce", "s02_joint_rich", "s03_empirical_vh", "s04_mixed_effects", "s05_intervals",
         "s06_shap_shift", "s07_spatial", "s08_robustness",
         "s09_station_cv", "s10_site_uncertainty", "s11_paired_contrasts", "s12_gmm_domain", "s13_figure_data"]
SNAP = C.RES / "round1_snapshot"
TOL = 1e-9


class Gate:
    def __init__(self):
        self.rows = []

    def add(self, cls, name, ok, detail, blocking=True):
        lvl = "PASS" if ok else ("FAIL" if blocking else "WARN")
        self.rows.append((cls, name, lvl, detail))
        print(f"[{lvl}] {cls} {name}: {detail}")

    def code(self):
        if any(r[2] == "FAIL" for r in self.rows):
            return 2
        return 1 if any(r[2] == "WARN" for r in self.rows) else 0


def rd(name, tag):
    p = C.RES / f"{name}{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="'' (full), '_preflight' or '_smoke'")
    a = ap.parse_args()
    tag = a.tag
    G = Gate()
    df = C.load_data()
    # ---------------- P: partition
    for p, (nr, ne, ns) in MANIFEST.items():
        s = df[df.part == p]
        got = (len(s), s.EQID.nunique(), s.STID.nunique())
        G.add("P", f"partition_{p}", got == (nr, ne, ns), f"records/events/stations {got} vs manifest {(nr, ne, ns)}")
    k = df[df.part == "kseq"]
    su = (k[k.seen_station].STID.nunique(), k[~k.seen_station].STID.nunique())
    G.add("P", "seen_unseen_stations", su == (286, 19), f"seen/unseen {su} vs (286, 19)")
    # ---------------- P: leakage
    dev_ev = set(df.loc[df.part == "dev", "EQID"])
    G.add("P", "no_locked_EQID_in_dev", not (dev_ev & set(k.EQID)), f"overlap {len(dev_ev & set(k.EQID))}")
    G.add("P", "no_oth23_EQID_in_dev", not (dev_ev & set(df.loc[df.part == 'oth23', 'EQID'])), "checked")
    G.add("P", "dev_years_le_2022", int(df.loc[df.part == "dev", "year"].max()) <= 2022, "max dev year")
    au = pd.read_csv(C.WS / "source/serious_2023_model_comparison.csv")
    sel_path = C.RES / f"A_selected{tag}.csv"
    if not sel_path.exists():
        G.add("P", "step_A_outputs", False, f"missing {sel_path.name}")
        return finish(G, tag)
    sel = pd.read_csv(sel_path)
    periods = sel.period_s.tolist()
    tun = rd("A_tuning_log", tag)
    dfx = C.smoke_subsample(df) if tag == "_smoke" else df  # smoke runs use the 25 % dev-event subsample
    for T in periods:
        nd = int(C.usable(dfx[dfx.part == "dev"], T).sum())
        nt = set(tun[tun.period_s == T].n.unique())
        G.add("P", f"tuning_rows_dev_only_T{T:g}", nt == {nd}, f"tuning n {nt} vs dev usable n {nd}")
        g = dfx[(dfx.part == "dev") & C.usable(dfx, T)].EQID.to_numpy()
        ok = all(not (set(g[tr]) & set(g[va])) for tr, va in C.grouped_folds(g))
        G.add("P", f"grouped_folds_event_disjoint_T{T:g}", ok, "GroupKFold(5) by EQID")
    # ---------------- P: per-period n == author
    te = rd("A_test_metrics", tag)
    for T in periods:
        n_ours = set(te[(te.period_s == T) & (te.partition == "kseq")].n)
        n_au = set(au[au.period_s == T].n)
        G.add("P", f"kseq_n_T{T:g}", n_ours == n_au, f"ours {n_ours} vs author {n_au}")
    # ---------------- P: finite metrics
    for name in ("A_summary", "A_test_metrics", "A_cv_metrics", "A_bootstrap", "A_joint_rich_summary",
                 "B_empirical_metrics", "C_variance_components", "D_calibration", "E_shap_importance",
                 "F_morans_I", "G_robustness_summary"):
        d = rd(name, tag)
        if d is None:
            G.add("P", f"finite_{name}", False, "file missing")
            continue
        cols = [c for c in d.columns if c in ("rmse", "bias", "rmse_mean", "bias_mean", "coverage", "mean_width",
                                              "tau", "phi_s2s", "phi_ss", "estimate", "ci_lo", "ci_hi",
                                              "mean_abs_shap", "morans_I", "llh")]
        vals = d[cols].to_numpy(float) if cols else np.array([0.0])
        nonfin = int((~np.isfinite(vals)).sum())
        G.add("P", f"finite_{name}", nonfin == 0, f"{nonfin} non-finite values in {cols}")
    # ---------------- P: empirical V/H plausibility + OQ verification
    med = rd("B_empirical_medians", tag)
    if med is not None:
        bad = med[(med.vh_pred_median < 0.2) | (med.vh_pred_median > 1.5)]
        G.add("P", "empirical_VH_medians_plausible", bad.empty,
              f"median V/H range {med.vh_pred_median.min():.3f}-{med.vh_pred_median.max():.3f}; {len(bad)} outside [0.2, 1.5]")
    ver = C.RES / "B_oq_verification.csv"
    if ver.exists():
        v = pd.read_csv(ver)
        G.add("P", "openquake_verification", bool(v.passed.all()),
              f"{int(v.passed.sum())}/{len(v)} IMT checks passed; models {sorted(v.model.unique())}")
    else:
        G.add("P", "openquake_verification", False, "B_oq_verification.csv missing")
    rv = rd("C_reml_validation", tag)
    if rv is not None:
        md_ = float(rv.statsmodels_max_abs_diff.iloc[0])
        G.add("P", "reml_vs_statsmodels", md_ < 1e-3, f"max abs diff {md_:.2e}")
    # ---------------- P: arms differ, seeds differ
    for T in periods:
        P = pd.read_csv(C.PREDS / f"A_T{T:g}{tag}.csv.gz")
        cols = [f"pred_{m}_s0" for m in C.MODELS]
        same = [(x, y) for i, x in enumerate(cols) for y in cols[i + 1:] if np.allclose(P[x], P[y], atol=1e-9)]
        G.add("P", f"arms_differ_T{T:g}", not same, f"identical pairs: {same}" if same else "all 4 models distinct")
        sc = [c for c in P.columns if c.startswith("pred_LightGBM_s")]
        if len(sc) >= 2:
            G.add("P", f"gbdt_seeds_differ_T{T:g}", not np.allclose(P[sc[0]], P[sc[1]]), f"{sc[0]} vs {sc[1]}")
    gr = rd("G_robustness_summary", tag)
    if gr is not None:
        q = gr[(gr.condition == "kseq") & (gr.station_group == "all") & (gr.variant == gr.eval_set)]
        dup = q.groupby("period_s").rmse_mean.apply(lambda s: s.round(12).duplicated().any())
        G.add("P", "robustness_variants_differ", not dup.any(), f"periods with identical variant RMSE: {list(dup[dup].index)}",
              blocking=False)
    # ---------------- P: stamps
    for s in STEPS:
        st = C.STAMPS / f"{s}{tag}.done"
        ok = st.exists() and json.loads(st.read_text()).get("rc") == 0
        G.add("P", f"stamp_{s}", ok, "rc=0" if ok else "missing or rc!=0")
    # ---------------- E: pre-registered expectations
    summ = rd("A_summary", tag)
    for T in periods:
        m = sel.loc[sel.period_s == T, "selected_model"].iloc[0]
        dv = df[(df.part == "dev") & C.usable(df, T)]
        kk = df[(df.part == "kseq") & C.usable(df, T)]
        naive = float(np.sqrt(np.mean((kk[C.ycol(T)] - dv[C.ycol(T)].mean()) ** 2)))
        ours = float(sel.loc[sel.period_s == T, "kseq_rmse"].iloc[0])
        G.add("E", f"E1_beats_constant_T{T:g}", ours < naive, f"{m} K-seq RMSE {ours:.4f} vs constant {naive:.4f}")
    if 1.0 in periods:
        s1 = summ[(summ.period_s == 1.0) & (summ.condition == "dev_grouped_cv")].set_index("model").rmse_mean
        G.add("E", "E2_gbdt_beats_ridge_cv_T1", s1[C.GBDT].min() < s1["RidgePhysics"],
              f"best GBDT {s1[C.GBDT].min():.4f} vs ridge {s1['RidgePhysics']:.4f}")
    for T in periods:
        r = sel[sel.period_s == T].iloc[0]
        G.add("E", f"E3_random_le_grouped_T{T:g}", r.cv_rmse_random <= r.cv_rmse_grouped + 0.005,
              f"random {r.cv_rmse_random:.4f} vs grouped {r.cv_rmse_grouped:.4f}", blocking=False)
        if T in (1.0, 5.0):
            G.add("E", f"E4_locked_gt_cv_T{T:g}", r.kseq_rmse > r.cv_rmse_grouped,
                  f"K-seq {r.kseq_rmse:.4f} vs CV {r.cv_rmse_grouped:.4f}", blocking=False)
        a_ = au[(au.period_s == T)].set_index("model").rmse
        au_sel = a_.min()  # author's best locked value at this period
        G.add("E", f"E5_close_to_author_T{T:g}", abs(r.kseq_rmse - au_sel) <= 0.05,
              f"ours {r.kseq_rmse:.4f} ({r.selected_model}) vs author best {au_sel:.4f}", blocking=False)
    dg = rd("A_diagnostics", tag)
    if dg is not None and 1.0 in periods:
        m = sel.loc[sel.period_s == 1.0, "selected_model"].iloc[0]
        q = dg[(dg.period_s == 1.0) & (dg.model == m) & (dg.dimension == "station_group")].set_index("group").rmse
        G.add("E", "E6_unseen_gt_seen_T1", q["unseen_pre2023"] > q["seen_pre2023"],
              f"unseen {q['unseen_pre2023']:.4f} vs seen {q['seen_pre2023']:.4f}", blocking=False)
    be = rd("B_empirical_metrics", tag)
    if be is not None and 1.0 in periods:
        q = be[(be.period_s == 1.0) & (be.partition == "kseq") & (be.version == "raw")]
        if not q.empty:
            ours = float(sel.loc[sel.period_s == 1.0, "kseq_rmse"].iloc[0])
            G.add("E", "E7_ml_le_empirical_T1", ours <= q.rmse.min(),
                  f"ML {ours:.4f} vs best raw GMM {q.rmse.min():.4f} ({q.loc[q.rmse.idxmin(), 'model']})", blocking=False)
    if 5.0 in periods:
        b5 = float(sel.loc[sel.period_s == 5.0, "kseq_bias"].iloc[0])
        G.add("E", "E8_positive_bias_T5", b5 > 0, f"bias {b5:+.4f}", blocking=False)
    round2_checks(G, tag, df, sel, periods)
    round3_checks(G, tag, sel, periods)
    round4_checks(G, tag, df, sel, periods)
    round5_checks(G, tag, sel, periods)
    return finish(G, tag)


def round3_checks(G, tag, sel, periods):
    """Round-3 (s14_rev3_stats) P checks and pre-registered E16-E20 (see module docstring)."""
    selm = dict(zip(sel.period_s, sel.selected_model))
    st = C.STAMPS / f"s14_rev3_stats{tag}.done"
    gh, k2, rt, t3, rc = (rd(n, tag) for n in ("M_gap_holm", "M_station_history", "M_rank_test", "M_families_two_way",
                                               "M_repro_checks"))
    if not st.exists() or any(x is None for x in (gh, k2, rt, t3, rc)):
        # registered in run_all STEPS for full and smoke; pre-flight was never run for s14
        G.add("P", "r3_s14_outputs", False, "s14_rev3_stats stamp or M_* outputs missing", blocking=tag != "_preflight")
        return
    G.add("P", "r3_stamp_s14_rev3_stats", json.loads(st.read_text()).get("rc") == 0, "rc=0")
    bad = rc[~rc.ok.astype(bool)]
    G.add("P", "r3_s14_reproduction", len(rc) > 0 and bad.empty,
          f"{len(rc)} checks, {len(bad)} failed" + (f": {', '.join(bad.check.head(8))}" if len(bad) else ""))
    ok_h = bool((gh.holm_p_one_sided >= gh.p_one_sided - 1e-15).all() and (gh.holm_p_one_sided <= 1).all()
                and (gh.holm_p_two_sided >= gh.p_two_sided - 1e-15).all() and (gh.holm_p_two_sided <= 1).all())
    G.add("P", "r3_holm_monotone", ok_h, "Holm-adjusted p >= raw p, <= 1")
    ok_t = bool((gh.maxt_c_two_sided >= 1.959964).all() and (gh.simult_lo_two_sided <= gh.gap_s0).all()
                and (gh.gap_s0 <= gh.simult_hi_two_sided).all() and (gh.simult_lo_one_sided <= gh.gap_s0).all())
    G.add("P", "r3_maxt_intervals", ok_t, f"c(two-sided) {gh.maxt_c_two_sided.iloc[0]:.3f}, c(one-sided) "
          f"{gh.maxt_c_one_sided.iloc[0]:.3f}; intervals contain the estimate")
    G.add("P", "r3_gap_replicates_valid", bool((gh.n_valid_reps == gh.B).all() and (gh.joint_n_valid_reps == gh.B).all()),
          f"valid replicates {int(gh.n_valid_reps.min())}/{int(gh.B.iloc[0])}, joint {int(gh.joint_n_valid_reps.min())}")
    dj = float(np.max(np.abs(np.r_[gh.joint_ci_lo_marginal - gh.ci_lo_two_way, gh.joint_ci_hi_marginal - gh.ci_hi_two_way])))
    G.add("P", "r3_joint_marginal_ci_close", dj <= 0.02, f"max |joint marginal - s10 CI bound| {dj:.4f}", blocking=False)
    same = int((k2.d_rmse_ridge_minus_model.abs() < 1e-12).sum()) + int((t3.d_rmse_model_minus_selected.abs() < 1e-12).sum())
    G.add("P", "r3_arms_differ", same == 0, f"{same} contrasts identically zero")
    # ---- E16-E20 (pre-registered, non-blocking)
    q = gh[gh.period_s.isin([0.5, 1.0, 2.0, 5.0])]
    if len(q):
        G.add("E", "E16_holm_gap_0p5_to_5s", bool((q.holm_p_one_sided < 0.05).all()),
              "Holm one-sided p: " + ", ".join(f"{r.period_s:g}s {r.holm_p_one_sided:.4f}" for r in gh.itertuples()),
              blocking=False)
    if 1.0 in periods and selm.get(1.0) in C.GBDT:
        m1 = selm[1.0]
        f = lambda cond: k2[(k2.period_s == 1.0) & (k2.condition == cond) & (k2.arm == "selected")]
        a_ = f("dev_station_cv")
        if len(a_) == 1:
            r = a_.iloc[0]
            G.add("E", "E17_ridge_better_station_cv_T1", r.d_rmse_ridge_minus_model < 0,
                  f"ridge - {m1} {r.d_rmse_ridge_minus_model:+.4f} [{r.ci_lo_two_way:+.4f}, {r.ci_hi_two_way:+.4f}]", blocking=False)
        a_ = f("locked_seen_raw")
        if len(a_) == 1:
            r = a_.iloc[0]
            G.add("E", "E18_gbdt_better_seen_raw_T1", r.d_rmse_ridge_minus_model > 0,
                  f"ridge - {m1} {r.d_rmse_ridge_minus_model:+.4f} [{r.ci_lo_two_way:+.4f}, {r.ci_hi_two_way:+.4f}]", blocking=False)
        a_ = f("locked_seen_ridge_dS2S_vs_model_raw")
        if len(a_) == 1:
            r = a_.iloc[0]
            G.add("E", "E19_ridge_terms_match_gbdt_T1", r.d_rmse_ridge_minus_model <= 0,
                  f"ridge+dS2S - {m1} raw {r.d_rmse_ridge_minus_model:+.4f} [{r.ci_lo_two_way:+.4f}, {r.ci_hi_two_way:+.4f}]",
                  blocking=False)
    q = rt[(rt.period_s == 5.0) & (rt.seen_def == "global") & (rt.min_records == 1)]
    if len(q) == 1:
        r = q.iloc[0]
        G.add("E", "E20_unseen_median_gt_seen_T5", r.median_unseen > r.median_seen,
              f"unseen {r.median_unseen:+.3f} vs seen {r.median_seen:+.3f}; MWU p {r.mwu_p_two_sided:.4f}", blocking=False)
    return


def _repro_block(G, tag, step, name, label):
    rc = rd(name, tag)
    if rc is None:
        G.add("P", f"r4_{label}_repro_present", False, f"{name} missing")
        return
    blk = rc["blocking"].astype(bool) if "blocking" in rc else pd.Series(True, index=rc.index)
    bad = rc[blk & ~rc.ok.astype(bool)]
    G.add("P", f"r4_{label}_reproduction", len(rc) > 0 and bad.empty,
          f"{len(rc)} checks, {len(bad)} blocking failed" + (f": {', '.join(bad.check.head(6))}" if len(bad) else ""))
    nb = rc[~blk & ~rc.ok.astype(bool)]
    if len(nb):
        G.add("P", f"r4_{label}_nonblocking_notes", False,
              "; ".join(f"{r.check} ours {r.ours:.4g} ref {r.ref:.4g}" for r in nb.head(6).itertuples()), blocking=False)


def round4_checks(G, tag, df, sel, periods):
    """Round-4 (s15-s18) P checks and pre-registered E21-E29 (see module docstring)."""
    selm = dict(zip(sel.period_s, sel.selected_model))
    have = {s: (C.STAMPS / f"{s}{tag}.done").exists()
            for s in ("s15_nested_cv", "s16_station_tuning", "s17_confounders", "s18_cv_seeds")}
    for s, h in have.items():
        if h:
            G.add("P", f"r4_stamp_{s}", json.loads((C.STAMPS / f"{s}{tag}.done").read_text()).get("rc") == 0, "rc=0")
    # ---------------- s15 nested CV
    if have["s15_nested_cv"]:
        _repro_block(G, tag, "s15", "N_repro_checks", "s15")
        N = rd("N_nested_summary", tag)
        cols = ["rmse_nested_cv", "rmse_locked_nested", "gap_nested", "gap_nested_ci_lo", "gap_nested_ci_hi", "optimism_s01"]
        G.add("P", "r4_s15_finite", N is not None and bool(np.isfinite(N[cols].to_numpy(float)).all()), "summary finite")
        if N is not None:
            okh = bool((N.gap_nested_holm_p_one_sided >= N.gap_nested_p_one_sided - 1e-15).all()
                       and (N.gap_nested_holm_p_one_sided <= 1).all())
            G.add("P", "r4_s15_holm_monotone", okh, "Holm >= raw, <= 1")
            G.add("P", "r4_s15_valid_reps", bool((N.n_valid_reps == N.B).all()), f"min {int(N.n_valid_reps.min())}/{int(N.B.iloc[0])}",
                  blocking=False)
            bad = []
            for T in periods:
                p = C.PREDS / f"N_T{T:g}{tag}.csv.gz"
                if not p.exists():
                    bad.append(T); continue
                q = pd.read_csv(p, usecols=["part", "outer_fold", "pred_nested"])
                d = q[q.part == "dev"]
                if not (np.isfinite(q.pred_nested).all() and d.outer_fold.between(0, 4).all()):
                    bad.append(T)
            G.add("P", "r4_s15_preds_complete", not bad, f"periods with incomplete nested predictions {bad}")
            # E21 / E22
            G.add("E", "E21_s01_cv_not_pessimistic", bool((N.optimism_s01 <= 0.003).all() and (N.optimism_s01.abs() <= 0.015).all()),
                  "optimism_s01 (s01 CV - nested CV): " + ", ".join(f"{r.period_s:g}s {r.optimism_s01:+.4f}" for r in N.itertuples()),
                  blocking=False)
            q = N[N.period_s.isin([0.5, 1.0, 2.0, 5.0])]
            if len(q):
                G.add("E", "E22_nested_gap_holm", bool((q.gap_nested_holm_p_one_sided < 0.05).all()),
                      "nested gap (Holm p): " + ", ".join(f"{r.period_s:g}s {r.gap_nested:+.4f} ({r.gap_nested_holm_p_one_sided:.4f})"
                                                         for r in N.itertuples()), blocking=False)
    # ---------------- s16 station tuning
    if have["s16_station_tuning"]:
        _repro_block(G, tag, "s16", "O_repro_checks", "s16")
        M = rd("O_matrix", tag)
        G.add("P", "r4_s16_finite", M is not None and bool(np.isfinite(M.rmse).all()), "O_matrix RMSE finite")
        if M is not None:
            bad = []
            for (T, m), q in M.groupby(["period_s", "model"]):
                for X_ in ("event", "station"):
                    e = q[q.evaluated_under == X_].set_index("tuned_under").rmse
                    if len(e) == 3 and e[X_] > e.min() + 1e-12:
                        bad.append(f"{T:g}s {m} {X_}")
            G.add("P", "r4_s16_tuned_optimal_under_own_scheme", not bad, f"violations {bad}")
            con = rd("O_contrasts", tag)
            q = con[(con.period_s == 1.0) & con.primary.astype(bool)] if con is not None else []
            if len(q) == 1:
                r = q.iloc[0]
                G.add("E", "E23_ridge_better_new_eq_new_station_T1", r.d_rmse < 0,
                      f"ridge - {r.gbdt_family} (double-tuned, double CV) {r.d_rmse:+.4f} [{r.d_rmse_ci_lo:+.4f}, {r.d_rmse_ci_hi:+.4f}]",
                      blocking=False)
            ch = rd("O_chosen", tag)
            cap = {"XGBoost": "hp_max_depth", "CatBoost": "hp_depth", "LightGBM": "hp_num_leaves"}
            n_ch, n_reg = 0, 0
            for (T, m), q in ch[ch.model.isin(C.GBDT)].groupby(["period_s", "model"]):
                q = q.set_index("tuned_under")
                if q.loc["station", "config_id"] != q.loc["event", "config_id"]:
                    n_ch += 1
                    n_reg += int(q.loc["station", cap[m]] <= q.loc["event", cap[m]])
            G.add("E", "E24_station_tuning_lower_capacity", n_ch == 0 or n_reg >= 0.5 * n_ch,
                  f"{n_reg}/{n_ch} changed (period, GBDT) cells chose capacity <= event-tuned", blocking=False)
    # ---------------- s17 confounders
    if have["s17_confounders"]:
        _repro_block(G, tag, "s17", "Q_repro_checks", "s17")
        Q = rd("Q_subset_metrics", tag)
        G.add("P", "r4_s17_finite", Q is not None and bool(np.isfinite(Q[["event_cv_rmse", "station_cv_rmse", "locked_rmse_all",
                                                                          "gap"]].to_numpy(float)).all()), "subset metrics finite")
        if Q is not None:
            dfx = C.smoke_subsample(df) if tag == "_smoke" else df
            bad = []
            for T in periods:
                k = dfx[(dfx.part == "kseq") & C.usable(dfx, T)]
                for v, n_exp in (("mw_only", int((k.Mag_Type == "Mw").sum())), ("ff_rhyp", int(k.Rrup.notna().sum())),
                                 ("full_ref", len(k))):
                    got = set(Q[(Q.period_s == T) & (Q.view == v)].n_kseq)
                    if got != {n_exp}:
                        bad.append(f"{T:g}s {v} {got} vs {n_exp}")
            G.add("P", "r4_s17_subset_counts", not bad, f"mismatches {bad}")
            sid, idf, ab = rd("Q_station_id", tag), rd("Q_identifiability", tag), rd("Q_ablation", tag)
            okr = sid is not None and bool(sid[["top1_dev_all", "top1_dev_identifiable"]].stack().between(0, 1).all())
            G.add("P", "r4_s17_station_id_valid", okr and idf is not None and bool(idf.share_unique.between(0, 1).all()),
                  "accuracies and shares in [0, 1]")
            q = ab[(ab.condition == "kseq") & (ab.station_group == "all")] if ab is not None else []
            G.add("P", "r4_s17_ablation_differs", len(q) > 0 and bool((q.d_rmse_vs_base.abs() > 1e-12).all()), "arm != base")
            sm = Q[Q.role == "selected"].set_index(["period_s", "view"])
            for T in (1.0, 5.0):
                if (T, "mw_only") in sm.index:
                    r = sm.loc[(T, "mw_only")]
                    G.add("E", f"E25_mw_gap_positive_T{T:g}", r.gap > 0, f"Mw-only gap {r.gap:+.4f} [{r.gap_ci_lo:+.4f}, "
                          f"{r.gap_ci_hi:+.4f}] ({r.model}; full-set {sm.loc[(T, 'full_ref')].gap:+.4f})", blocking=False)
            if (1.0, "ff_rrup") in sm.index:
                d = sm.loc[(1.0, "ff_rrup")].gap - sm.loc[(1.0, "ff_rhyp")].gap
                G.add("E", "E26_ff_distance_metric_small_T1", abs(d) <= 0.03, f"gap(Rrup) - gap(Rhyp) {d:+.4f}", blocking=False)
            r = sid[sid.descriptor_set == "vs30_elev"]
            if len(r):
                G.add("E", "E27_station_id_vs30_elev", float(r.top1_dev_identifiable.iloc[0]) >= 0.80,
                      f"top-1 {float(r.top1_dev_identifiable.iloc[0]):.3f} (identifiable records), locked seen "
                      f"{float(r.top1_locked_seen.iloc[0]):.3f}", blocking=False)
            q = ab[(ab.period_s == 1.0) & (ab.condition == "dev_station_cv")]
            if len(q) == 1:
                G.add("E", "E28_cell05_station_cv_T1", float(q.d_rmse_vs_base.iloc[0]) <= 0,
                      f"station-CV RMSE cell05 - base {float(q.d_rmse_vs_base.iloc[0]):+.4f}", blocking=False)
    # ---------------- s18 seeds
    if have["s18_cv_seeds"]:
        _repro_block(G, tag, "s18", "R_repro_checks", "s18")
        S = rd("R_seed_summary", tag)
        q = S[S.contrast.isin(["station_minus_event", "double_minus_event", "double_minus_control"])] if S is not None else []
        G.add("P", "r4_s18_three_replicates", len(q) > 0 and bool((q.n_reps == 3).all()) and bool(np.isfinite(q["mean"]).all()),
              f"n_reps {sorted(set(q.n_reps)) if len(q) else []}")
        if len(q):
            se = q[(q.contrast == "station_minus_event") & q.selected.astype(bool) & q.model.isin(C.GBDT)]
            ok = bool((se.sd <= 0.01).all())
            r1 = se[se.period_s == 1.0]
            ok1 = len(r1) == 0 or float(r1["min"].iloc[0]) > 0.05
            G.add("E", "E29_seed_stability", ok and ok1,
                  "station-event SD/min: " + ", ".join(f"{r.period_s:g}s {r.sd:.4f}/{r.min:+.4f}" for r in se.itertuples()),
                  blocking=False)


def round5_checks(G, tag, sel, periods):
    """Round-5 (s19_c1c2c4_stats) P checks and pre-registered E30-E33 (see module docstring)."""
    st = C.STAMPS / f"s19_c1c2c4_stats{tag}.done"
    if not st.exists():
        return
    selm = dict(zip(sel.period_s, sel.selected_model))
    G.add("P", "r5_stamp_s19_c1c2c4_stats", json.loads(st.read_text()).get("rc") == 0, "rc=0")
    _repro_block(G, tag, "s19", "V_repro_checks", "s19")
    V, SH, VS, FF = (rd(n, tag) for n in ("V_gaps", "V_station_history", "V_site_terms", "V_ff_distance"))
    if any(x is None for x in (V, SH, VS, FF)):
        G.add("P", "r5_s19_outputs", False, "V_* outputs missing")
        return
    fin = bool(np.isfinite(V[["estimate", "two_way_ci_lo", "two_way_ci_hi", "event_ci_lo", "event_ci_hi"]].to_numpy(float)).all()
               and np.isfinite(SH[["rmse_a", "rmse_b", "ci_lo_two_way", "ci_hi_two_way"]].to_numpy(float)).all()
               and np.isfinite(FF[["median_abs_ln_rrup_rhyp", "median_abs_dpred", "rmse_ff_rrup", "rmse_ff_rhyp"]].to_numpy(float)).all())
    G.add("P", "r5_s19_finite", fin, "V_gaps / V_station_history / V_ff_distance finite")
    G.add("P", "r5_s19_valid_reps", bool((V.n_valid_reps == V.B).all()), f"min {int(V.n_valid_reps.min())}/{int(V.B.iloc[0])}")
    same = int((SH.d_rmse_a_minus_b.abs() < 1e-12).sum()) + int((V[V.quantity == "gap_difference"].estimate.abs() < 1e-12).sum())
    G.add("P", "r5_s19_arms_differ", same == 0, f"{same} contrasts identically zero")
    conv = VS.groupby("period_s").agg(c=("converged", "first"), sd=("dS2S", "std"))
    G.add("P", "r5_s19_ablated_reml", bool(conv.c.astype(bool).all() and (conv.sd > 1e-6).all()),
          "converged / sd(dS2S): " + ", ".join(f"{T:g}s {bool(r.c)}/{r.sd:.3f}" for T, r in conv.iterrows()))
    # ---- E30-E33 (pre-registered, non-blocking)
    g = V[V.quantity == "gap_kseq_minus_cv"].set_index(["period_s", "role"]).estimate
    ps = [T for T in (0.1, 0.2, 0.5, 1.0) if T in periods and selm.get(T) in C.GBDT]
    if ps:
        G.add("E", "E30_ridge_gap_below_gbdt_gap", all(g[(T, "ridge")] < g[(T, "selected")] for T in ps),
              ", ".join(f"{T:g}s ridge {g[(T, 'ridge')]:+.4f} vs {selm[T]} {g[(T, 'selected')]:+.4f}" for T in ps), blocking=False)
    q = SH[(SH.condition == "dev_station_cv") & (SH.model_a == "RidgePhysics") & SH.period_s.isin([0.1, 0.2, 0.5, 1.0, 2.0])]
    if len(q):
        G.add("E", "E31_ridge_vs_ablated_station_cv_close", bool((q.d_rmse_a_minus_b.abs() <= 0.015).all()),
              ", ".join(f"{r.period_s:g}s {r.d_rmse_a_minus_b:+.4f}" for r in q.itertuples()), blocking=False)
    q = SH[(SH.period_s == 0.1) & (SH.condition == "locked_seen_dS2S") & (SH.model_b == "XGBoost")]
    if len(q) == 1:
        r = q.iloc[0]
        G.add("E", "E32_ablated_terms_vs_xgb_terms_T0p1", r.d_rmse_a_minus_b <= 0,
              f"ablated+dS2S {r.rmse_a:.4f} - XGBoost+dS2S {r.rmse_b:.4f} = {r.d_rmse_a_minus_b:+.4f} "
              f"[{r.ci_lo_two_way:+.4f}, {r.ci_hi_two_way:+.4f}]", blocking=False)
    f = FF[(FF.part == "kseq") & (FF.role == "selected")].set_index(["period_s", "group"])
    pp = sorted(set(f.index.get_level_values(0)))
    ok = all(f.loc[(T, "mainshock_fd0"), "median_abs_ln_rrup_rhyp"] > f.loc[(T, "aftershock_fd1"), "median_abs_ln_rrup_rhyp"]
             and f.loc[(T, "mainshock_fd0"), "median_abs_dpred"] > f.loc[(T, "aftershock_fd1"), "median_abs_dpred"] for T in pp)
    G.add("E", "E33_rrup_mechanism_active_on_mainshocks", ok,
          ", ".join(f"{T:g}s |lnR| {f.loc[(T, 'mainshock_fd0'), 'median_abs_ln_rrup_rhyp']:.3f}/"
                    f"{f.loc[(T, 'aftershock_fd1'), 'median_abs_ln_rrup_rhyp']:.3f} |dpred| "
                    f"{f.loc[(T, 'mainshock_fd0'), 'median_abs_dpred']:.3f}/{f.loc[(T, 'aftershock_fd1'), 'median_abs_dpred']:.3f}"
                    for T in pp), blocking=False)


def _maxdiff(a, b):
    num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
    if a.shape != b.shape:
        return np.inf
    x, y = a[num].to_numpy(float), b[num].to_numpy(float)
    both_nan = np.isnan(x) & np.isnan(y)
    d = np.where(both_nan, 0.0, np.abs(x - y))
    return float(np.nanmax(d)) if d.size else 0.0


def round2_checks(G, tag, df, sel, periods):
    """Round-2 P checks and pre-registered E9-E15 (see module docstring)."""
    selm = dict(zip(sel.period_s, sel.selected_model))
    # ---- P: exact reproduction of round-1 outputs by the re-run steps
    snap = SNAP if tag == "" else (SNAP / "smoke_baseline" if tag == "_smoke" else None)
    if snap is not None and snap.exists():
        for f in ("A_joint_rich_seeds", "A_joint_rich_summary", "A_joint_rich_tuning", "D_calibration",
                  "G_robustness_seeds", "G_robustness_summary", "G_seed_variability"):
            ref, new = snap / f"{f}{tag}.csv", C.RES / f"{f}{tag}.csv"
            if not ref.exists() or not new.exists():
                G.add("P", f"r2_reproduces_round1_{f}", False, "file missing")
                continue
            a_, b_ = pd.read_csv(ref), pd.read_csv(new)
            md = _maxdiff(a_, b_)
            same_txt = a_.select_dtypes(exclude="number").equals(b_.select_dtypes(exclude="number"))
            G.add("P", f"r2_reproduces_round1_{f}", md <= TOL and same_txt, f"max |diff| {md:.2e}; text cols equal {same_txt}")
    # ---- P: stored predictions reproduce the step's own metrics
    js = rd("A_joint_rich_seeds", tag)
    gs = rd("G_robustness_seeds", tag)
    dc = rd("D_calibration", tag)
    for T in periods:
        p = C.PREDS / f"A2_rich_T{T:g}{tag}.csv.gz"
        if p.exists() and js is not None:
            R = pd.read_csv(p)
            k = R[R.part == "kseq"]
            ref = js[(js.experiment == "rich_predictors") & (js.period_s == T) & (js.condition == "kseq") & (js.seed == 0)].rmse
            got = float(np.sqrt(np.mean((k.y - k.pred_rich_s0) ** 2)))
            G.add("P", f"r2_rich_preds_match_T{T:g}", len(ref) == 1 and abs(got - float(ref.iloc[0])) <= TOL,
                  f"{got:.6f} vs {float(ref.iloc[0]) if len(ref) else np.nan:.6f}")
        else:
            G.add("P", f"r2_rich_preds_match_T{T:g}", False, "A2_rich preds or seeds file missing")
        p = C.PREDS / f"G_T{T:g}{tag}.csv.gz"
        if p.exists() and gs is not None:
            Gp = pd.read_csv(p)
            bad = []
            for v in ("base", "dist_repi", "vs30_proxy_nan", "vs30_measured", "strict_period"):
                k = Gp[(Gp.part == "kseq") & Gp[f"pred_{v}_s0"].notna()]
                ref = gs[(gs.variant == v) & (gs.eval_set == v) & (gs.period_s == T) & (gs.condition == "kseq")
                         & (gs.station_group == "all") & (gs.seed == 0)].rmse
                got = float(np.sqrt(np.mean((k.y - k[f"pred_{v}_s0"]) ** 2)))
                if len(ref) != 1 or abs(got - float(ref.iloc[0])) > TOL:
                    bad.append(v)
            G.add("P", f"r2_robustness_preds_match_T{T:g}", not bad, f"mismatching variants {bad}")
        else:
            G.add("P", f"r2_robustness_preds_match_T{T:g}", False, "G preds or seeds file missing")
        p = C.PREDS / f"D_T{T:g}{tag}.csv.gz"
        if p.exists() and dc is not None:
            Dp = pd.read_csv(p)
            k = Dp[Dp.part == "kseq"]
            bad = []
            for meth in ("gaussian_devsigma", "conformal_abs", "conformal_abs_evw", "conformal_signed", "qlgbm", "cqr"):
                for lev in (68, 90):
                    cov = float(((k.y >= k[f"lo_{meth}_{lev}"]) & (k.y <= k[f"hi_{meth}_{lev}"])).mean())
                    ref = dc[(dc.period_s == T) & (dc.method == meth) & (dc.nominal == lev) & (dc.partition == "kseq")
                             & (dc.station_group == "all")].coverage
                    if len(ref) != 1 or abs(cov - float(ref.iloc[0])) > TOL:
                        bad.append(f"{meth}_{lev}")
            G.add("P", f"r2_interval_preds_match_T{T:g}", not bad, f"mismatching {bad}")
        else:
            G.add("P", f"r2_interval_preds_match_T{T:g}", False, "D preds or D_calibration missing")
    # ---- P: s09
    h = rd("H_cv_schemes", tag)
    cvm = rd("A_cv_metrics", tag)
    if h is None:
        G.add("P", "r2_s09_outputs", False, "H_cv_schemes missing")
    else:
        G.add("P", "r2_s09_finite", bool(np.isfinite(h.rmse).all()), f"{int((~np.isfinite(h.rmse)).sum())} non-finite RMSE")
        for T in periods:
            q = h[(h.period_s == T) & (h.subset == "all")]
            for mdl in q.model.unique():
                sch = set(q[q.model == mdl].scheme)
                ok = {"event_cv_s0", "station_cv", "double_cv", "control_cv"} <= sch
                ev0 = float(q[(q.model == mdl) & (q.scheme == "event_cv_s0")].rmse.iloc[0])
                ref = cvm[(cvm.period_s == T) & (cvm.model == mdl) & (cvm.scheme == "grouped") & (cvm.seed == 0)].rmse
                ok2 = len(ref) == 1 and abs(ev0 - float(ref.iloc[0])) <= TOL
                G.add("P", f"r2_s09_schemes_T{T:g}_{mdl}", ok and ok2,
                      f"schemes {sorted(sch)}; event-CV {ev0:.6f} vs s01 seed-0 {float(ref.iloc[0]) if len(ref) else np.nan:.6f}")
        gd = rd("H_gap_decomposition", tag)
        if gd is not None:
            pv = gd.pivot_table(index=["period_s", "model"], columns="component", values="estimate")
            err = (pv.station_novelty + pv.regional_composition + pv.residual_sequence - pv.gap_total).abs().max()
            G.add("P", "r2_s09_gap_components_sum", bool(err <= 1e-9), f"max |sum - total| {err:.2e}")
        ab = rd("H_ablation", tag)
        if ab is not None:
            q = ab[(ab.condition == "kseq") & (ab.station_group == "all")]
            dup = q.groupby("period_s").rmse.apply(lambda s_: s_.round(12).duplicated().any())
            G.add("P", "r2_s09_ablation_arms_differ", not dup.any(), f"periods with identical arm RMSE {list(dup[dup].index)}")
    # ---- P: s10
    cc = rd("I_coverage_ci", tag)
    if cc is None:
        G.add("P", "r2_s10_outputs", False, "I_coverage_ci missing")
    else:
        m_ = cc.merge(dc, on=["period_s", "method", "nominal", "partition", "station_group"], suffixes=("", "_r1"))
        err = float((m_.coverage - m_.coverage_r1).abs().max()) if len(m_) else np.inf
        G.add("P", "r2_s10_coverage_equals_D_calibration", err <= TOL and len(m_) == len(cc), f"max |diff| {err:.2e}; n {len(m_)}/{len(cc)}")
        con, bt = rd("I_contrasts", tag), rd("A_bootstrap", tag)
        bad = []
        for T in periods:
            a_ = con[(con.period_s == T) & (con.quantity == "oth23_rmse")]
            b_ = bt[(bt.period_s == T) & (bt.model == selm[T]) & (bt.condition == "oth23") & (bt.stat == "rmse")]
            if len(a_) != 1 or len(b_) != 1 or abs(a_.ci_lo_event.iloc[0] - b_.ci_lo.iloc[0]) > 1e-12 or                     abs(a_.ci_hi_event.iloc[0] - b_.ci_hi.iloc[0]) > 1e-12:
                bad.append(T)
        G.add("P", "r2_s10_oth23_ci_reproduces_A_bootstrap", not bad, f"mismatching periods {bad}")
        vc, vc1 = rd("I_variance_components", tag), rd("C_variance_components", tag)
        mp = {"dev": "dev_grouped_oof", "kseq": "kseq_locked", "oth23": "oth23"}
        q = vc[vc.dataset.isin(list(mp))].assign(dataset=lambda d: d.dataset.map(mp)).merge(
            vc1, on=["period_s", "model", "dataset"], suffixes=("", "_r1"))
        err = float(max((q.tau - q.tau_r1).abs().max(), (q.phi_s2s - q.phi_s2s_r1).abs().max(),
                        (q.phi_ss - q.phi_ss_r1).abs().max())) if len(q) else np.inf
        # tolerance = REML convergence tolerance, not machine precision: mixed.decompose stops at Nelder-Mead
        # xatol=1e-5 on theta = log variance ratio -> |d sigma| <= sigma*xatol/2 ~ 0.6*5e-6 = 3e-6 (pre-flight 2026-12-06:
        # s04 vs s10 refits differed by 1.7e-7, i.e. inside it). 1e-5 keeps a margin; 3-decimal reporting is unaffected.
        G.add("P", "r2_s10_vc_equal_s04", err <= 1e-5, f"max |diff| {err:.2e} over {len(q)} decompositions")
        ff = float(vc.fastfit_max_abs_diff.max())
        G.add("P", "r2_s10_fast_refit_recovers_optimum", ff <= 2e-3, f"max |fast - NM| {ff:.2e}")
        inside = all(((vc[f"{k}_wald_lo"] <= vc[k] + 1e-12) & (vc[k] <= vc[f"{k}_wald_hi"] + 1e-12)).all()
                     for k in ("tau", "phi_s2s", "phi_ss"))
        G.add("P", "r2_s10_wald_contains_estimate", inside, "tau, phiS2S, phiSS")
        pbf = int(vc.pb_failed.sum())
        G.add("P", "r2_s10_parametric_bootstrap_refits", pbf <= 0.02 * max(int(vc.pb_B.sum()), 1),
              f"{pbf} failed of {int(vc.pb_B.sum())}", blocking=False)
        st_, sc1 = rd("I_site_transfer", tag), rd("C_site_correction", tag)
        q = st_[(st_.kind == "correction") & st_.selected.astype(bool)].merge(
            sc1, on=["period_s", "model", "station_group", "min_dev_records"], suffixes=("", "_r1"))
        err = float((q.rmse_after - q.rmse_after_r1).abs().max()) if len(q) else np.inf
        G.add("P", "r2_s10_site_correction_equals_s04", err <= 1e-5,  # same REML-tolerance argument as above
              f"max |diff| {err:.2e} over {len(q)} rows")
    # ---- P: s11
    jp, jr, gr = rd("J_paired_contrasts", tag), rd("A_joint_rich_summary", tag), rd("G_robustness_summary", tag)
    if jp is None:
        G.add("P", "r2_s11_outputs", False, "J_paired_contrasts missing")
    else:
        bad = 0
        for r in jp[(jp.station_group == "all") & (jp.table == "T6")].itertuples():
            e = "rich_predictors" if r.contrast.startswith("rich") else "joint_period_conditioned"
            a1 = jr[(jr.experiment == e) & (jr.period_s == r.period_s) & (jr.condition == r.condition)].rmse_mean
            a0 = jr[(jr.experiment == "period_specific_core") & (jr.period_s == r.period_s) & (jr.condition == r.condition)].rmse_mean
            if len(a1) != 1 or len(a0) != 1 or abs((a1.iloc[0] - a0.iloc[0]) - r.d_rmse) > 1e-9:
                bad += 1
        for r in jp[(jp.station_group == "all") & (jp.table == "T8")].itertuples():
            v = r.contrast.replace("_minus_base", "")
            if v in ("vs30_measured", "strict_period"):
                continue  # base on the subset is compared in s08 via eval_set; checked through G preds above
            a1 = gr[(gr.variant == v) & (gr.eval_set == v) & (gr.period_s == r.period_s) & (gr.condition == r.condition)
                    & (gr.station_group == "all")].rmse_mean
            a0 = gr[(gr.variant == "base") & (gr.eval_set == "base") & (gr.period_s == r.period_s)
                    & (gr.condition == r.condition) & (gr.station_group == "all")].rmse_mean
            if len(a1) != 1 or len(a0) != 1 or abs((a1.iloc[0] - a0.iloc[0]) - r.d_rmse) > 1e-9:
                bad += 1
        G.add("P", "r2_s11_contrasts_equal_round1_means", bad == 0, f"{bad} mismatching contrasts")
    # ---- P: s12
    kd, be = rd("K_gmm_domain", tag), rd("B_empirical_metrics", tag)
    if kd is None:
        G.add("P", "r2_s12_outputs", False, "K_gmm_domain missing")
    else:
        bad = 0
        for ver, ver1 in (("raw", "raw"), ("cal_record_mean", "dev_calibrated")):
            q = kd[(kd.subset == "all") & (kd.version == ver)].merge(
                be[be.version == ver1], on=["period_s", "model", "partition"], suffixes=("", "_r1"))
            bad += int(((q.rmse - q.rmse_r1).abs() > 1e-9).sum()) + int(len(q) == 0)
        G.add("P", "r2_s12_all_subset_equals_s03", bad == 0, f"{bad} mismatches")
        tb = kd[kd.model.str.startswith("TBDY")]
        # explicit masks (the former Series-OR aligned on index and returned False when no T > 3 s rows existed)
        okn = bool(tb.loc[tb.period_s > 3, "rmse"].isna().all() and tb.loc[tb.period_s <= 3, "rmse"].notna().all()
                   and (tb.period_s <= 3).any())
        G.add("P", "r2_s12_tbdy_defined_le_3s", okn, "TBDY rows present only for T <= 3 s")
    # ---- P: s13
    sp = rd("L_spectra", tag)
    if sp is None:
        G.add("P", "r2_s13_outputs", False, "L_spectra missing")
    else:
        nob = sp[sp.source == "observed"].WFID.nunique()
        gm = sp[sp.source.str.startswith("GMM_")]
        G.add("P", "r2_s13_spectra", nob == 6 and np.isfinite(gm.ln_vh).all() and len(gm) > 0,
              f"{nob} observed records; {len(gm)} GMM rows, finite {bool(np.isfinite(gm.ln_vh).all())}")
    # ---- E9-E15 (pre-registered, non-blocking)
    if h is not None and 1.0 in periods:
        m1 = selm[1.0]
        q = h[(h.period_s == 1.0) & (h.subset == "all")].set_index(["model", "scheme"])
        if m1 in C.GBDT:
            d_st = float(q.loc[(m1, "station_cv"), "d_rmse_vs_ref"])
            G.add("E", "E9_station_cv_gt_event_cv_T1", d_st > 0, f"{m1} station - event CV RMSE {d_st:+.4f}", blocking=False)
            d_nov = float(q.loc[(m1, "double_cv"), "rmse"] - q.loc[(m1, "control_cv"), "rmse"])
            G.add("E", "E10_double_gt_control_T1", d_nov > 0, f"double - control {d_nov:+.4f}", blocking=False)
            d_r = float(q.loc[("RidgePhysics", "station_cv"), "d_rmse_vs_ref"])
            G.add("E", "E11_ridge_less_leakage_T1", d_r < d_st, f"ridge {d_r:+.4f} vs {m1} {d_st:+.4f}", blocking=False)
    con = rd("I_contrasts", tag)
    if con is not None and 1.0 in periods:
        q = con[(con.period_s == 1.0) & (con.quantity == "d_rmse_unseen_minus_seen") & (con.seen_def == "global")]
        if len(q) == 1:
            w_e = float(q.ci_hi_event.iloc[0] - q.ci_lo_event.iloc[0])
            w_2 = float(q.ci_hi_two_way.iloc[0] - q.ci_lo_two_way.iloc[0])
            G.add("E", "E12_two_way_ci_wider_T1", w_2 >= w_e, f"two-way width {w_2:.4f} vs event {w_e:.4f}", blocking=False)
    vr = rd("I_vc_ratios", tag)
    if vr is not None and 1.0 in periods:
        q = vr[(vr.period_s == 1.0) & (vr.model == "LightGBM") & (vr.numerator == "kseq") & (vr.component == "phi_s2s")]
        if len(q) == 1:
            G.add("E", "E13_phis2s_ratio_gt1_T1", float(q.wald_lo.iloc[0]) > 1,
                  f"ratio {float(q.ratio.iloc[0]):.2f} Wald [{float(q.wald_lo.iloc[0]):.2f}, {float(q.wald_hi.iloc[0]):.2f}]",
                  blocking=False)
    kp = rd("K_gmm_paired", tag)
    if kp is not None:
        if 1.0 in periods:
            q = kp[(kp.period_s == 1.0) & (kp.subset == "common_domain") & (kp.partition == "kseq") & kp.model.isin(
                ["BC16", "SBSA16", "GA11", "ZEA18"])]
            if len(q):
                G.add("E", "E14_ml_beats_gmms_common_domain_T1", bool((q.d_rmse_minus_ml > 0).all()),
                      f"min GMM - ML {q.d_rmse_minus_ml.min():+.4f} ({q.loc[q.d_rmse_minus_ml.idxmin(), 'model']} "
                      f"{q.loc[q.d_rmse_minus_ml.idxmin(), 'version']}), n={int(q.n.iloc[0])}", blocking=False)
        q = kp[(kp.subset == "all") & (kp.partition == "kseq") & kp.model.isin(["constant", "two_thirds_rule"])
               & (kp.period_s <= 5)]
        if len(q):
            G.add("E", "E15_ml_beats_null_baselines", bool((q.d_rmse_minus_ml > 0).all()),
                  f"min baseline - ML {q.d_rmse_minus_ml.min():+.4f}", blocking=False)


def finish(G, tag):
    code = G.code()
    out = C.WS / "evidence" / f"SANITY_ALERT{tag}.md"
    L = [f"# SANITY ALERT{tag} — exit code {code} "
         f"({'CLEAN' if code == 0 else 'WARNINGS (inspect)' if code == 1 else 'FAILED (do not use results)'})", "",
         f"Generated by code/sanity.py; provenance {C.provenance()}", "",
         "| class | check | result | detail |", "|---|---|---|---|"]
    L += [f"| {c} | {n} | {l} | {d} |" for c, n, l, d in G.rows]
    L += ["", "Exit codes: 0 clean; 1 warnings only (non-blocking E expectations); 2 mechanical/blocking failure.",
          "On any E failure: DUR-VE-INCELE (a) method bug -> fix and rerun pre-flight; (b) expectation wrong -> "
          "correct with a literature source; (c) method truly does not work -> report as a finding."]
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"SANITY exit {code} -> {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
