"""Run the experiment steps in order (each writes results/stamps/<step><tag>.done), then the sanity gate.

Usage (from anywhere):
  python code/run_all.py                    # full run, all steps + sanity
  python code/run_all.py --preflight        # pre-flight (full data, 1 s & 10 s, 4 configs, 2 seeds)
  python code/run_all.py --smoke            # smoke (25 % dev events, 1 s & 5 s, 2 configs, 1 seed)
  python code/run_all.py --step s03         # a single step (prefix match), optionally with --smoke
  python code/run_all.py --from s04         # resume from a step
  python code/run_all.py --steps s02,s05,s08,s09,s10,s11,s12,s13 --reuse-tuning   # round-2 revision run
  ... --metrics-out {RUN_DIR}/metrics.json  # flat metrics for the kuyruk/kosum.py contract
Steps s02..s08 depend on s01 outputs (selected models, best configs, predictions).
Round-2 steps: s09 (station CV, needs s01), s10 (needs s01, s04, s05 intervals, s09 preds), s11 (needs s02 and
s08 stored preds), s12 (needs s03 cache), s13 (needs s04, s07).
Round-4 steps (external reviewer; queues vh_ood-r4a = s17,s18 and vh_ood-r4b = s15,s16): s15 nested CV, s16 station
tuning, s17 confounders, s18 CV seeds; all need s01 outputs, s16-s18 also s09 predictions.
Round-5 step: s19 (post-processing of stored s01/s09/s17 preds; needs s14 outputs/cache for the reproduction checks).
Round-3 step: s14 (post-processing of stored s01/s09 preds; needs s01, s04, s09, s10 outputs and, for the full run,
evidence/derived/paired_bootstrap.csv for the T3 reproduction check). --reuse-tuning is forwarded to s02 only.
Exit code: first failing step's rc, else the sanity exit code (2 is treated as failure).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

import common as C

STEPS = ["s01_reproduce", "s02_joint_rich", "s03_empirical_vh", "s04_mixed_effects", "s05_intervals",
         "s06_shap_shift", "s07_spatial", "s08_robustness",
         "s09_station_cv", "s10_site_uncertainty", "s11_paired_contrasts", "s12_gmm_domain", "s13_figure_data",
         "s14_rev3_stats", "s15_nested_cv", "s16_station_tuning", "s17_confounders", "s18_cv_seeds",
         "s19_c1c2c4_stats"]
# estimated wall time (min) of the FULL run on this 8-core machine, from smoke timings (see notes)
# (single-thread fit benchmark at full 1 s size: LightGBM 13 s, XGBoost 12 s, CatBoost 16 s; 8 workers)
EST_MIN = {"s01_reproduce": 90, "s02_joint_rich": 45, "s03_empirical_vh": 2, "s04_mixed_effects": 10,
           "s05_intervals": 6, "s06_shap_shift": 20, "s07_spatial": 3, "s08_robustness": 25}
# round 2, VH_NJOBS=4 (from the round-1 full-run stamps at 4 workers and the round-2 smoke timings; see notes)
EST_MIN.update({"s01_reproduce": 137, "s02_joint_rich": 63, "s04_mixed_effects": 16, "s08_robustness": 32,
                "s09_station_cv": 95, "s10_site_uncertainty": 40, "s11_paired_contrasts": 5, "s12_gmm_domain": 15,
                "s13_figure_data": 3})
# round 3 (post-processing only): 28 dev REML fits (4 models x 7 periods) at VH_NJOBS=4 + bootstraps; smoke 84 s
EST_MIN.update({"s14_rev3_stats": 12})
# round 4 (external reviewer), VH_NJOBS=3: fit counts of each step x cost per full-size-equivalent GBDT fit calibrated on
# the s01 / s09 full-run stamps (12-17 CPU-s at 4 workers) - see notes/eksik-kod-uygulama.md (round 4)
EST_MIN.update({"s15_nested_cv": 250, "s16_station_tuning": 215, "s17_confounders": 170, "s18_cv_seeds": 42})
# round 5 (internal referee round 3: C1c, C2c, C4a; post-processing of stored preds, 7 new dev REML fits at VH_NJOBS=3)
EST_MIN.update({"s19_c1c2c4_stats": 15})
EST_MIN_REUSE = {"s02_joint_rich": 10}


def collect_metrics(tag, step_rc, durations, sanity_rc):
    m = {"sanity_exit": sanity_rc, "sanity_ok": int(sanity_rc in (0, 1)),
         "steps_failed": int(sum(1 for r in step_rc.values() if r != 0)),
         "steps_ok": int(sum(1 for r in step_rc.values() if r == 0)), "steps_total": len(step_rc)}
    m.update({f"dur_{k}_s": v for k, v in durations.items()})
    p = C.RES / f"A_selected{tag}.csv"
    if p.exists():
        s = pd.read_csv(p)
        for r in s.itertuples():
            m[f"kseq_rmse_selected_T{r.period_s:g}"] = float(r.kseq_rmse)
            m[f"cv_rmse_grouped_selected_T{r.period_s:g}"] = float(r.cv_rmse_grouped)
            m[f"gap_T{r.period_s:g}"] = float(r.gap_kseq_minus_cv)
        m["kseq_rmse_selected_mean"] = float(s.kseq_rmse.mean())
    p = C.RES / f"A_summary{tag}.csv"
    if p.exists():
        s = pd.read_csv(p)
        q = s[(s.condition == "kseq") & s.model.isin(C.GBDT)]
        m["gbdt_seed_sd_max"] = float(q.rmse_sd.max()) if q.rmse_sd.notna().any() else 0.0
    p = C.RES / f"H_cv_schemes{tag}.csv"
    if p.exists():
        h = pd.read_csv(p)
        h = h[(h.subset == "all") & h.selected.astype(bool)]
        for r in h.itertuples():
            if r.scheme in ("station_cv", "double_cv"):
                m[f"{r.scheme}_minus_event_cv_T{r.period_s:g}"] = float(r.d_rmse_vs_ref)
    # ---- round 4
    p = C.RES / f"N_nested_summary{tag}.csv"
    if p.exists() and (C.STAMPS / f"s15_nested_cv{tag}.done").exists():
        for r in pd.read_csv(p).itertuples():
            m[f"nested_gap_T{r.period_s:g}"] = float(r.gap_nested)
            m[f"nested_cv_rmse_T{r.period_s:g}"] = float(r.rmse_nested_cv)
            m[f"nested_optimism_s01_T{r.period_s:g}"] = float(r.optimism_s01)
    p = C.RES / f"O_contrasts{tag}.csv"
    if p.exists() and (C.STAMPS / f"s16_station_tuning{tag}.done").exists():
        o = pd.read_csv(p)
        for r in o[o.primary.astype(bool)].itertuples():
            m[f"ridge_minus_gbdt_double_T{r.period_s:g}"] = float(r.d_rmse)
    p = C.RES / f"Q_subset_metrics{tag}.csv"
    if p.exists() and (C.STAMPS / f"s17_confounders{tag}.done").exists():
        q = pd.read_csv(p)
        q = q[q.role == "selected"]
        for r in q.itertuples():
            if r.view in ("mw_only", "ff_rrup", "ff_rhyp", "full_ref"):
                m[f"{'mw' if r.view == 'mw_only' else r.view}_gap_T{r.period_s:g}"] = float(r.gap)
        sid = pd.read_csv(C.RES / f"Q_station_id{tag}.csv")
        r = sid[sid.descriptor_set == "vs30_elev"]
        if len(r):
            m["station_id_top1_vs30_elev"] = float(r.top1_dev_identifiable.iloc[0])
    p = C.RES / f"R_seed_summary{tag}.csv"
    if p.exists() and (C.STAMPS / f"s18_cv_seeds{tag}.done").exists():
        q = pd.read_csv(p)
        q = q[(q.contrast == "station_minus_event") & q.selected.astype(bool)]
        for r in q.itertuples():
            m[f"seed_sd_station_minus_event_T{r.period_s:g}"] = float(r.sd)
            m[f"seed_min_station_minus_event_T{r.period_s:g}"] = float(r.min)
    # ---- round 5
    p = C.RES / f"V_gaps{tag}.csv"
    if p.exists() and (C.STAMPS / f"s19_c1c2c4_stats{tag}.done").exists():
        v = pd.read_csv(p)
        for r in v[v.quantity == "gap_kseq_minus_cv"].itertuples():
            if r.role in ("ridge", "ablated_lgbm"):
                m[f"gap_{r.role}_T{r.period_s:g}"] = float(r.estimate)
                m[f"gap_{r.role}_ci_lo_T{r.period_s:g}"] = float(r.two_way_ci_lo)
        sh = pd.read_csv(C.RES / f"V_station_history{tag}.csv")
        for r in sh[(sh.model_a == "RidgePhysics") & (sh.model_b == "LightGBM_noelev_vs30bin")].itertuples():
            m[f"ridge_minus_ablated_{r.condition}_T{r.period_s:g}"] = float(r.d_rmse_a_minus_b)
    rf = 0
    for s_ in ("s15_nested_cv", "s16_station_tuning", "s17_confounders", "s18_cv_seeds", "s19_c1c2c4_stats"):
        st_ = C.STAMPS / f"{s_}{tag}.done"
        if st_.exists():
            rf += int(json.loads(st_.read_text()).get("repro_failed", 0) or 0)
    m["r4_repro_failed"] = rf
    alert = C.WS / "evidence" / f"SANITY_ALERT{tag}.md"
    if alert.exists():
        txt = alert.read_text(encoding="utf-8")
        m["sanity_fail_count"] = txt.count("| FAIL |")
        m["sanity_warn_count"] = txt.count("| WARN |")
        m["E_blocking_failures"] = sum(1 for ln in txt.splitlines() if ln.startswith("| E |") and "| FAIL |" in ln)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--step", default=None)
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--steps", default=None, help="comma list of step prefixes, run in pipeline order")
    ap.add_argument("--reuse-tuning", action="store_true", help="forwarded to s02 (round 2: no re-tuning)")
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--metrics-out", default=None)
    a = ap.parse_args()
    mode = ["--smoke"] if a.smoke else (["--preflight"] if a.preflight else [])
    tag = "_smoke" if a.smoke else ("_preflight" if a.preflight else "")
    steps = STEPS
    if a.steps:
        want = [w.strip() for w in a.steps.split(",") if w.strip()]
        steps = [s for s in STEPS if any(s.startswith(w) for w in want)]
        assert len(steps) == len(want), f"--steps {want} matched {steps}"
    elif a.step:
        steps = [s for s in STEPS if s.startswith(a.step)]
    elif a.start:
        steps = STEPS[[i for i, s in enumerate(STEPS) if s.startswith(a.start)][0]:]
    est = {s: (EST_MIN_REUSE.get(s, EST_MIN[s]) if a.reuse_tuning else EST_MIN[s]) for s in steps}
    print(f"[run_all] mode={tag or 'full'} steps={steps}; estimated full-run minutes (rounds 1-3: 4 workers, round 4: 3 workers): "
          f"{est} total ~{sum(est.values())} min", flush=True)
    step_rc, dur = {}, {}
    t_all = time.time()
    for s in steps:
        t0 = time.time()
        print(f"[run_all] START {s} {time.strftime('%H:%M:%S')}", flush=True)
        extra = ["--reuse-tuning"] if (a.reuse_tuning and s == "s02_joint_rich") else []
        r = subprocess.run([sys.executable, str(C.CODE / f"{s}.py")] + mode + extra, cwd=str(C.CODE))
        step_rc[s], dur[s] = r.returncode, round(time.time() - t0, 1)
        print(f"[run_all] END {s} rc={r.returncode} {dur[s]}s", flush=True)
        if os.environ.get("RUN_DIR"):  # progress for kosum.py heartbeat / early-stop rules
            Path(os.environ["RUN_DIR"], "progress.json").write_text(json.dumps(
                {"adim": steps.index(s) + 1, "toplam": len(steps), "step": s, "rc": r.returncode, "sure_sn": dur[s]}))
        if r.returncode != 0:
            (C.STAMPS / f"{s}{tag}.done").write_text(json.dumps(dict(step=s, rc=r.returncode, duration_s=dur[s],
                                                                    **C.provenance()), indent=2))
            break
    sanity_rc = -1
    if not a.no_sanity and all(v == 0 for v in step_rc.values()) and not a.step:
        r = subprocess.run([sys.executable, str(C.CODE / "sanity.py"), "--tag", tag], cwd=str(C.CODE))
        sanity_rc = r.returncode
    m = collect_metrics(tag, step_rc, dur, sanity_rc)
    m["total_s"] = round(time.time() - t_all, 1)
    (C.STAMPS / f"run_all{tag}.done").write_text(json.dumps(dict(steps=step_rc, durations=dur, sanity_exit=sanity_rc,
                                                                 **C.provenance()), indent=2))
    if a.metrics_out:
        Path(a.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.metrics_out).write_text(json.dumps(m, indent=1))
    print("[run_all] metrics", json.dumps(m))
    bad = [r for r in step_rc.values() if r != 0]
    if bad:
        sys.exit(bad[0])
    sys.exit(2 if sanity_rc == 2 else 0)


if __name__ == "__main__":
    main()
