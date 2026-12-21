"""Round 4, E1 (external reviewer major 1 / essential 1): NESTED earthquake-grouped CV.

Per period T (dev = pre-2023 records usable at T):
  outer  = the 5 s01 GroupKFold(EQID) folds (identical to s01);
  inner  = GroupKFold(5) by EQID inside each outer-training set;
  grid   = for each of the 4 families the FIRST K (default 10) s01 random-search candidates (same sampler seed,
           checked against A_tuning_log); the s01 winner is NOT added (it was selected with the outer test folds);
  select = family + configuration with the lowest pooled inner OOF RMSE (training seed 0, as s01 tuning);
  outer prediction of the selected pipeline -> nested pre-2023 error. The inner-best configuration of EVERY
  family is also refitted per outer fold (per-family nested CV).
The whole selection procedure applied to all dev (its inner folds are then the s01 folds, so the selection is
read from the s01 tuning-log rows 0..K-1 and the winner's OOF is recomputed as a reproduction check), refit on
all dev (seed 0) -> locked K-seq and other-2023 predictions.

Quantities (seed 0 throughout; s01 reference = its CV-selected model, seed 0, as s14):
  gap_nested        = RMSE_locked(nested procedure) - RMSE_nestedCV
  optimism_s01      = RMSE_CV(s01, 25 candidates, non-nested) - RMSE_nestedCV      (< 0: s01 CV optimistic)
  optimism_reduced  = RMSE_CV(reduced grid, non-nested)       - RMSE_nestedCV
  decomposition     gap_s01 = gap_nested - optimism_s01 + (RMSE_locked(s01) - RMSE_locked(nested))
Two-way (event x station) bootstrap, dev and locked resampled independently (as s10/s14), B replicates;
one-sided (H0: gap <= 0) percentile p-values, Holm-adjusted over the periods run.
Reproduction checks (-> N_repro_checks, sanity FAIL): regenerated candidates == A_tuning_log params; the FIXED
s01 selection (s01 family + s01 configuration) refitted in the outer folds reproduces the s01 seed-0 OOF; the
reduced-grid non-nested winner's recomputed OOF RMSE == its A_tuning_log value; folds event-disjoint.
Checkpoints: results/cache/s15_ckpt<tag>/T<T>_outer<k>.pkl (one per period x outer fold).
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel

import common as C
import r4lib as R

K_NESTED = 10
SEED_DEV, SEED_KSEQ = 1501, 1502


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--k-nested", type=int, default=K_NESTED)
    a = ap.parse_args()
    periods, n_configs, _, B, tag = C.resolve_args(a)
    K = min(a.k_nested, n_configs)
    t0 = time.time()
    RT = R.refit_threads(tag)
    L = C.Logger("s15_nested_cv" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    sel = C.load_selected(tag)
    best = C.load_best_configs(tag)
    tun = R.tuning_log(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    L.log("periods", periods, "K", K, "n_configs(s01)", n_configs, "B", B, "n_jobs", C.N_JOBS)
    ck_dir = C.CACHE / f"s15_ckpt{tag}"
    sig = dict(K=K, n_configs=n_configs, smoke=bool(a.smoke), models=list(C.MODELS), v=1, code=R.code_sig(__file__))
    inner_rows, sel_rows, sum_rows, fam_rows, checks = [], [], [], [], []
    units = 0.0

    def chk(name, ours, ref, tol):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok))
        if not ok:
            L.log(f"REPRO MISMATCH {name}: ours {ours} ref {ref}")

    def flag(name, ok, detail=""):
        checks.append(dict(check=name, ours=float(ok), ref=1.0, abs_diff=float(not ok), tol=0.0, ok=bool(ok), detail=detail))
        if not ok:
            L.log(f"CHECK FAILED {name} {detail}")

    for T in periods:
        tT = time.time()
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        tests = {p: C.subset(df, T, p).reset_index(drop=True) for p in ("kseq", "oth23")}
        assert not set(dev.EQID) & set(tests["kseq"].EQID)
        P = C.load_A_preds(T, df, tag)
        Pd = P[P.part == "dev"].reset_index(drop=True)
        assert (Pd.WFID.to_numpy() == dev.WFID.to_numpy()).all(), "A preds not aligned with dev subset"
        for p in ("kseq", "oth23"):
            assert (P[P.part == p].WFID.to_numpy() == tests[p].WFID.to_numpy()).all()
        X, y, g, st = dev[C.CORE], dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
        nd = len(y)
        gf = C.grouped_folds(g)
        cids = list(range(K))
        cfgs = {}
        for m in C.MODELS:
            cfgs[m], bad = R.check_candidates(tun, T, m, n_configs, cids)
            flag(f"candidates_equal_s01_T{T:g}_{m}", not bad, f"mismatching ids {bad}")
        m01 = sel[T]
        cid01 = R.s01_best_id(tun, T, m01)
        cfg01 = R.s01_candidates(m01, T, n_configs)[cid01]
        flag(f"s01_best_config_T{T:g}", cfg01 == best[str(float(T))][m01], f"{m01} cid {cid01}")

        # ---------------- outer loop (checkpoint per outer fold)
        outer = []
        for k, (otr, ote) in enumerate(gf):
            assert not set(g[otr]) & set(g[ote]), "outer folds not event-disjoint"

            def run_outer(otr=otr, ote=ote, k=k):
                Xo, yo, go = X.iloc[otr], y[otr], g[otr]
                inner = C.grouped_folds(go)
                for itr, iva in inner:
                    assert not set(go[itr]) & set(go[iva]), "inner folds not event-disjoint"
                inner_rm = {}
                for m in C.MODELS:
                    res = R.tune_many(par, m, cfgs[m], cids, Xo, yo, inner, seed=0)
                    for c in cids:
                        inner_rm[(m, c)] = R.pooled_rmse(yo, res[c])
                order = [(m, c) for m in C.MODELS for c in cids]
                win = order[int(np.argmin([inner_rm[mc] for mc in order]))]
                fam_best = {m: cids[int(np.argmin([inner_rm[(m, c)] for c in cids]))] for m in C.MODELS}
                jobs = [(m, cfgs[m][fam_best[m]], 0, Xo, yo, [X.iloc[ote]]) for m in C.MODELS]
                jobs.append((m01, cfg01, 0, Xo, yo, [X.iloc[ote]]))  # fixed s01 selection (reproduction check)
                outs = R.run_jobs(par, jobs)
                return dict(inner_rm=inner_rm, win=win, fam_best=fam_best,
                            fam_pred={m: outs[i][0] for i, m in enumerate(C.MODELS)}, fixed_pred=outs[-1][0],
                            n_train=len(otr), n_test=len(ote), n_inner_fits=len(C.GBDT) * K * len(inner))
            outer.append(R.ckpt(ck_dir, f"T{T:g}_outer{k}", sig, run_outer, L))
            units += outer[-1]["n_inner_fits"] * 0.8 * len(otr) / 31321 + 4 * len(otr) / 31321

        # assemble nested OOF
        pred_nested = np.full(nd, np.nan)
        fam_oof = {m: np.full(nd, np.nan) for m in C.MODELS}
        fixed = np.full(nd, np.nan)
        fold_id = np.full(nd, -1)
        fold_fam = np.empty(nd, dtype=object)
        for k, ((otr, ote), o) in enumerate(zip(gf, outer)):
            wm, wc = o["win"]
            pred_nested[ote] = o["fam_pred"][wm]
            for m in C.MODELS:
                fam_oof[m][ote] = o["fam_pred"][m]
            fixed[ote] = o["fixed_pred"]
            fold_id[ote], fold_fam[ote] = k, wm
            for (m, c), v in o["inner_rm"].items():
                inner_rows.append(dict(period_s=T, outer_fold=k, model=m, config_id=c, params=json.dumps(cfgs[m][c]),
                                       n_train=o["n_train"], inner_cv_rmse=v))
            sel_rows.append(dict(period_s=T, fold=str(k), selected_model=wm, config_id=wc, params=json.dumps(cfgs[wm][wc]),
                                 inner_cv_rmse=o["inner_rm"][(wm, wc)], n_train=o["n_train"], n_test=o["n_test"],
                                 outer_rmse=R.rmse(y[ote] - o["fam_pred"][wm]),
                                 **{f"best_cid_{m}": o["fam_best"][m] for m in C.MODELS},
                                 **{f"inner_rmse_{m}": o["inner_rm"][(m, o["fam_best"][m])] for m in C.MODELS}))
        for v_ in [pred_nested, fixed] + list(fam_oof.values()):
            assert np.isfinite(v_).all(), "missing nested OOF predictions"
        # reproduction: fixed s01 selection == s01 seed-0 OOF
        ref01 = Pd[f"pred_{m01}_s0"].to_numpy()
        chk(f"fixed_selection_oof_rmse_T{T:g}", R.rmse(y - fixed), R.rmse(y - ref01), 1e-9)
        chk(f"fixed_selection_oof_maxabs_T{T:g}", float(np.max(np.abs(fixed - ref01))), 0.0, 1e-6)

        # ---------------- the procedure on all dev (= s01 tuning-log rows 0..K-1) + refit
        q = tun[np.isclose(tun.period_s, T) & (tun.config_id < K)]
        full_best = {m: int(q[q.model == m].sort_values(["cv_rmse_grouped", "config_id"]).config_id.iloc[0]) for m in C.MODELS}
        full_rm = {m: float(q[(q.model == m) & (q.config_id == full_best[m])].cv_rmse_grouped.iloc[0]) for m in C.MODELS}
        order = list(C.MODELS)
        fstar = order[int(np.argmin([full_rm[m] for m in order]))]

        def run_full():
            refit = {m: R.refit(m, cfgs[m][full_best[m]], 0, X, y, [tests["kseq"][C.CORE], tests["oth23"][C.CORE]], RT)
                     for m in C.MODELS}
            red = R.oof_from(X, y, fstar, cfgs[fstar][full_best[fstar]], 0, gf, par)
            return dict(refit=refit, red_oof=red)
        full = R.ckpt(ck_dir, f"T{T:g}_fulldev", dict(sig, refit_threads=RT), run_full, L)
        units += 4 + 5 * 0.8 * nd / 31321
        red_oof = full["red_oof"]
        chk(f"reduced_grid_winner_oof_rmse_T{T:g}", R.rmse(y - red_oof), full_rm[fstar], 1e-9)
        sel_rows.append(dict(period_s=T, fold="full_dev", selected_model=fstar, config_id=full_best[fstar],
                             params=json.dumps(cfgs[fstar][full_best[fstar]]), inner_cv_rmse=full_rm[fstar], n_train=nd,
                             n_test=len(tests["kseq"]), outer_rmse=np.nan,
                             **{f"best_cid_{m}": full_best[m] for m in C.MODELS},
                             **{f"inner_rmse_{m}": full_rm[m] for m in C.MODELS}))
        for m in C.MODELS:
            if full_best[m] == R.s01_best_id(tun, T, m):
                ref_k = P.loc[P.part == "kseq", f"pred_{m}_s0"].to_numpy()
                chk(f"full_dev_refit_equals_s01_locked_T{T:g}_{m}", float(np.max(np.abs(full["refit"][m][0] - ref_k))), 0.0, 1e-9)
        pk, po = full["refit"][fstar]
        yk, yo_ = tests["kseq"][C.ycol(T)].to_numpy(), tests["oth23"][C.ycol(T)].to_numpy()
        K_ = P[P.part == "kseq"].reset_index(drop=True)
        pk01 = K_[f"pred_{m01}_s0"].to_numpy()

        # ---------------- statistics
        ev_d, st_d = g, st
        ev_k, st_k = tests["kseq"].EQID.to_numpy(), tests["kseq"].STID.to_numpy()
        dvals = {"nested": y - pred_nested, "s01": y - ref01, "reduced": y - red_oof}
        kvals = {"nested": yk - pk, "s01": yk - pk01}
        bd = R.two_way(dvals, nd, ev_d, st_d, B, SEED_DEV)
        bk = R.two_way(kvals, len(yk), ev_k, st_k, B, SEED_KSEQ)
        rd_ = {v: bd[(v, "all")][1] for v in dvals}
        rk_ = {v: bk[(v, "all")][1] for v in kvals}
        est = dict(rmse_nested_cv=R.rmse(dvals["nested"]), rmse_s01_cv_s0=R.rmse(dvals["s01"]),
                   rmse_reduced_cv=R.rmse(dvals["reduced"]), rmse_locked_nested=R.rmse(kvals["nested"]),
                   rmse_locked_s01_s0=R.rmse(kvals["s01"]), rmse_oth23_nested=R.rmse(yo_ - po))
        reps = dict(gap_nested=rk_["nested"] - rd_["nested"], gap_s01=rk_["s01"] - rd_["s01"],
                    optimism_s01=rd_["s01"] - rd_["nested"], optimism_reduced=rd_["reduced"] - rd_["nested"],
                    locked_s01_minus_nested=rk_["s01"] - rk_["nested"])
        pts = dict(gap_nested=est["rmse_locked_nested"] - est["rmse_nested_cv"],
                   gap_s01=est["rmse_locked_s01_s0"] - est["rmse_s01_cv_s0"],
                   optimism_s01=est["rmse_s01_cv_s0"] - est["rmse_nested_cv"],
                   optimism_reduced=est["rmse_reduced_cv"] - est["rmse_nested_cv"],
                   locked_s01_minus_nested=est["rmse_locked_s01_s0"] - est["rmse_locked_nested"])
        # decomposition identity: gap_s01 = gap_nested - optimism_s01 + locked_s01_minus_nested
        dec = pts["gap_nested"] - pts["optimism_s01"] + pts["locked_s01_minus_nested"] - pts["gap_s01"]
        chk(f"decomposition_identity_T{T:g}", dec, 0.0, 1e-12)
        a_ = pd.read_csv(C.RES / f"A_selected{tag}.csv")
        a_ = a_[np.isclose(a_.period_s, T)].iloc[0]
        nfam = pd.Series([o["win"][0] for o in outer]).value_counts().to_dict()
        row = dict(period_s=T, s01_selected=m01, nested_full_dev_selected=fstar, nested_full_dev_config=full_best[fstar],
                   nested_outer_families=json.dumps(nfam), same_family_all_folds=len(nfam) == 1,
                   n_dev=nd, n_ev_dev=int(len(np.unique(g))), n_kseq=len(yk), K=K, B=B, **est,
                   s01_cv_rmse_3seed=float(a_.cv_rmse_grouped), s01_gap_3seed=float(a_.gap_kseq_minus_cv))
        for nm, v in pts.items():
            row[nm] = v
            row.update(R.ci_row(nm, reps[nm]))
            p1, p2, nb = R.boot_p(reps[nm])
            row[f"{nm}_p_one_sided"], row[f"{nm}_p_two_sided"] = p1, p2
        row["n_valid_reps"] = int(np.isfinite(reps["gap_nested"]).sum())
        sum_rows.append(row)
        for m in C.MODELS:
            fam_rows.append(dict(period_s=T, model=m, nested_cv_rmse=R.rmse(y - fam_oof[m]),
                                 nonnested_reduced_cv_rmse=full_rm[m],
                                 s01_cv_rmse_s0=R.rmse(y - Pd[f"pred_{m}_s0"].to_numpy()),
                                 locked_rmse_reduced=R.rmse(yk - full["refit"][m][0]),
                                 locked_rmse_s01_s0=R.rmse(yk - K_[f"pred_{m}_s0"].to_numpy()),
                                 optimism_reduced=full_rm[m] - R.rmse(y - fam_oof[m]),
                                 n_folds_selected=int(nfam.get(m, 0))))
        # ---------------- predictions
        out = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        nk, no = len(yk), len(yo_)
        out["outer_fold"] = np.concatenate([fold_id, np.full(nk + no, -1)])
        out["nested_family"] = np.concatenate([fold_fam, np.full(nk + no, fstar, dtype=object)])
        out["pred_nested"] = np.concatenate([pred_nested, pk, po])
        for m in C.MODELS:
            out[f"pred_nested_{m}"] = np.concatenate([fam_oof[m], full["refit"][m][0], full["refit"][m][1]])
        out["pred_fixed_s01"] = np.concatenate([fixed, np.full(nk + no, np.nan)])
        out["pred_reduced_nonnested"] = np.concatenate([red_oof, pk, po])
        out.to_csv(C.PREDS / f"N_T{T:g}{tag}.csv.gz", index=False)
        L.log(f"T={T}: nested CV {est['rmse_nested_cv']:.4f} (s01 {est['rmse_s01_cv_s0']:.4f}, reduced "
              f"{est['rmse_reduced_cv']:.4f}) locked {est['rmse_locked_nested']:.4f}; gap_nested {pts['gap_nested']:+.4f} "
              f"[{row['gap_nested_ci_lo']:+.4f}, {row['gap_nested_ci_hi']:+.4f}] optimism_s01 {pts['optimism_s01']:+.4f}; "
              f"folds {nfam} full-dev {fstar}; {time.time() - tT:.1f}s")

    S = pd.DataFrame(sum_rows)
    for nm in ("gap_nested", "gap_s01"):
        S[f"{nm}_holm_p_one_sided"] = R.holm(S[f"{nm}_p_one_sided"].to_numpy())
        S[f"{nm}_holm_p_two_sided"] = R.holm(S[f"{nm}_p_two_sided"].to_numpy())
    S["optimism_s01_holm_p_two_sided"] = R.holm(S["optimism_s01_p_two_sided"].to_numpy())
    outs = []
    for name, d in (("N_nested_summary", S), ("N_nested_family", pd.DataFrame(fam_rows)),
                    ("N_nested_selection", pd.DataFrame(sel_rows)), ("N_nested_inner", pd.DataFrame(inner_rows)),
                    ("N_repro_checks", pd.DataFrame(checks))):
        p = C.RES / f"{name}{tag}.csv"
        d.to_csv(p, index=False)
        outs.append(p)
    L.log(S[["period_s", "s01_selected", "nested_full_dev_selected", "rmse_nested_cv", "rmse_s01_cv_s0",
             "rmse_locked_nested", "gap_nested", "gap_nested_ci_lo", "gap_nested_ci_hi", "gap_nested_holm_p_one_sided",
             "optimism_s01", "optimism_s01_ci_lo", "optimism_s01_ci_hi"]].round(4).to_string())
    nbad = int((~pd.DataFrame(checks).ok).sum())
    L.log(f"reproduction checks: {len(checks)} run, {nbad} failed")
    C.write_stamp("s15_nested_cv" + tag, 0, t0, outs + [C.PREDS / f"N_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, K=K, n_configs=n_configs, B=B, fit_units=round(units, 2),
                             n_jobs=C.N_JOBS, repro_failed=nbad))
    L.log(f"total {time.time() - t0:.1f}s; full-size-equivalent fit units {units:.1f}")


if __name__ == "__main__":
    main()
