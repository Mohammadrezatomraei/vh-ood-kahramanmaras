"""Round 4, E2 (external reviewer major 3 / essential 2): RE-TUNING under station-held-out objectives.

Per period T and family (XGBoost, LightGBM, CatBoost, RidgePhysics):
  candidates  the s01 winner + the first K-1 (default K = 15) other s01 random-search candidates (same sampler
              seed; parameters checked against A_tuning_log). Containing the s01 winner makes objective (a)
              reproduce s01 exactly and lets every re-tuning fall back to it.
  objectives  (a) 'event'   earthquake-grouped CV, GroupKFold(5) by EQID (= s01 tuning log, no refit);
              (b) 'station' station-grouped CV, GroupKFold(5) by STID (= s09 folds);
              (c) 'double'  earthquake x station: the 5 diagonal cells (i, i) of s09's 5x5 block design (train:
                            event fold != i AND station fold != i; test: cell (i, i)) - a 5-fit tuning objective.
  evaluation  each tuned configuration (distinct ones fitted once) under event CV, station CV and FULL double CV
              (all 25 cells, as s09), refit on all dev (seed 0) -> locked K-seq (all / seen / unseen stations)
              and other-2023 => the 3 x 3 (tuned-under x evaluated-under) matrix + locked columns.
Deployment objectives (reviewer): new earthquake / known station = event CV; known earthquake / new station
= station CV (diagnostic); new earthquake / new station = double CV (primary for the ridge-vs-GBDT question).
Contrasts (paired two-way bootstrap; dev and locked resampled separately; locked stations stratified by
seen/unseen): RMSE(ridge tuned X) - RMSE(GBDT tuned X) for each GBDT and for the best GBDT under X; re-tuning
gain RMSE(GBDT tuned X) - RMSE(GBDT tuned event) under X's own evaluation scheme.
Reproduction checks (O_repro_checks; sanity FAIL where blocking): (a)-tuned config == A_best_configs; its event
OOF == s01 seed-0 OOF; fresh event-CV RMSE of every tuned config == its A_tuning_log value; (a)-tuned station /
double OOF == s09 (models s09 ran); its locked RMSE == s01 (refits use 4 threads like s01, see r4lib.REFIT_THREADS).
Checkpoints: results/cache/s16_ckpt<tag>/T<T>_<family>.pkl.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel

import common as C
import r4lib as R

K_E2 = 15
OBJ = ["event", "station", "double"]
SEED_DEV, SEED_KSEQ, SEED_OTH = 1601, 1602, 1603


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--k-grid", type=int, default=K_E2)
    a = ap.parse_args()
    periods, n_configs, _, B, tag = C.resolve_args(a)
    K = min(a.k_grid, n_configs)
    t0 = time.time()
    RT = R.refit_threads(tag)
    L = C.Logger("s16_station_tuning" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    sel = C.load_selected(tag)
    best = C.load_best_configs(tag)
    tun = R.tuning_log(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    L.log("periods", periods, "K", K, "n_configs(s01)", n_configs, "B", B, "n_jobs", C.N_JOBS)
    ck_dir = C.CACHE / f"s16_ckpt{tag}"
    sig = dict(K=K, n_configs=n_configs, smoke=bool(a.smoke), v=1, refit_threads=RT, code=R.code_sig(__file__))
    tun_rows, cho_rows, mat_rows, con_rows, checks = [], [], [], [], []
    units = 0.0

    def chk(name, ours, ref, tol, blocking=True):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok,
                           blocking=blocking))
        if not ok:
            L.log(f"REPRO {'MISMATCH' if blocking else 'note'} {name}: ours {ours} ref {ref}")

    for T in periods:
        tT = time.time()
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        tests = {p: C.subset(df, T, p).reset_index(drop=True) for p in ("kseq", "oth23")}
        P = C.load_A_preds(T, df, tag)
        Pd = P[P.part == "dev"].reset_index(drop=True)
        assert (Pd.WFID.to_numpy() == dev.WFID.to_numpy()).all()
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        assert (H.WFID.to_numpy() == P.WFID.to_numpy()).all()
        Hd = H[H.part == "dev"].reset_index(drop=True)
        X, y, g, st = dev[C.CORE], dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
        nd = len(y)
        ev_f, st_f = C.grouped_folds(g), C.station_folds(st)
        fe, fs = C.double_folds(g, st)
        cells = [(i, j) for i in range(5) for j in range(5) if ((fe == i) & (fs == j)).any()]
        cf = {(i, j): (np.flatnonzero((fe != i) & (fs != j)), np.flatnonzero((fe == i) & (fs == j))) for i, j in cells}
        diag = [cf[(i, i)] for i in range(5) if (i, i) in cf]
        offd = [cf[c] for c in cells if c[0] != c[1]]
        m_diag = np.zeros(nd, bool)
        for _, te in diag:
            m_diag[te] = True
        Kt, Ot = tests["kseq"], tests["oth23"]
        res = {}
        for m in C.MODELS:
            b01 = R.s01_best_id(tun, T, m)
            cids = R.grid(m, T, n_configs, K, include=b01)
            cfgs, bad = R.check_candidates(tun, T, m, n_configs, cids)
            chk(f"candidates_equal_s01_T{T:g}_{m}", float(len(bad)), 0.0, 0)
            q = tun[np.isclose(tun.period_s, T) & (tun.model == m)].set_index("config_id").cv_rmse_grouped

            def run_family(m=m, cids=cids, cfgs=cfgs, q=q):
                o_st = R.tune_many(par, m, cfgs, cids, X, y, st_f)
                o_dg = R.tune_many(par, m, cfgs, cids, X, y, diag)
                rm = {"event": {c: float(q.loc[c]) for c in cids},
                      "station": {c: R.pooled_rmse(y, o_st[c]) for c in cids},
                      "double": {c: R.rmse(y[m_diag] - o_dg[c][m_diag]) for c in cids}}
                chosen = {X_: cids[int(np.argmin([rm[X_][c] for c in cids]))] for X_ in OBJ}
                ev = {}
                for c in sorted(set(chosen.values())):
                    o_ev = R.oof_from(X, y, m, cfgs[c], 0, ev_f, par)
                    o_db = o_dg[c].copy()
                    jobs = [(m, cfgs[c], 0, X.iloc[tr], y[tr], [X.iloc[te]]) for tr, te in offd]
                    outs = R.run_jobs(par, jobs)
                    for (tr, te), (p,) in zip(offd, outs):
                        o_db[te] = p
                    pk, po = R.refit(m, cfgs[c], 0, X, y, [Kt[C.CORE], Ot[C.CORE]], RT)
                    ev[c] = dict(event=o_ev, station=o_st[c], double=o_db, kseq=pk, oth23=po)
                return dict(rm=rm, chosen=chosen, ev=ev, cids=cids)
            res[m] = R.ckpt(ck_dir, f"T{T:g}_{m}", sig, run_family, L)
            if m in C.GBDT:
                nc = len(set(res[m]["chosen"].values()))
                units += len(cids) * 5 * (0.8 + 0.64) * nd / 31321 + nc * (5 * 0.8 + 20 * 0.64 + 1) * nd / 31321
            r = res[m]
            for c in r["cids"]:
                tun_rows.append(dict(period_s=T, model=m, config_id=c, params=json.dumps(cfgs[c]), is_s01_best=c == b01,
                                     **{f"rmse_{X_}": r["rm"][X_][c] for X_ in OBJ}))
            # ---- reproduction checks
            ca = r["chosen"]["event"]
            chk(f"event_tuned_is_s01_best_T{T:g}_{m}", float(cfgs[ca] == best[str(float(T))][m]), 1.0, 0)
            for c, e in r["ev"].items():
                chk(f"event_oof_equals_tuning_log_T{T:g}_{m}_cid{c}", R.rmse(y - e["event"]), float(q.loc[c]), 1e-9)
                assert all(np.isfinite(e[k_]).all() for k_ in ("event", "station", "double")), "missing OOF"
            ea = r["ev"][ca]
            chk(f"event_oof_equals_s01_T{T:g}_{m}", float(np.max(np.abs(ea["event"] - Pd[f"pred_{m}_s0"].to_numpy()))), 0.0, 1e-6)
            if f"stcv_{m}" in Hd:
                chk(f"station_oof_equals_s09_T{T:g}_{m}", R.rmse(y - ea["station"]), R.rmse(y - Hd[f"stcv_{m}"].to_numpy()), 1e-9)
                chk(f"double_oof_equals_s09_T{T:g}_{m}", R.rmse(y - ea["double"]), R.rmse(y - Hd[f"dbl_{m}"].to_numpy()), 1e-9)
            pk01 = P.loc[P.part == "kseq", f"pred_{m}_s0"].to_numpy()
            chk(f"locked_rmse_vs_s01_refit_T{T:g}_{m}", R.rmse(Kt[C.ycol(T)].to_numpy() - ea["kseq"]),
                R.rmse(Kt[C.ycol(T)].to_numpy() - pk01), 1e-9)
            for X_ in OBJ:
                c = r["chosen"][X_]
                row = dict(period_s=T, model=m, tuned_under=X_, config_id=c, is_s01_best=c == b01,
                           objective_value=r["rm"][X_][c], n_candidates=len(r["cids"]), params=json.dumps(cfgs[c]))
                row.update({f"hp_{k_}": v for k_, v in cfgs[c].items()})
                cho_rows.append(row)
        # ---- family selected per objective, best GBDT per objective
        fam_obj = {X_: min(C.MODELS, key=lambda m: res[m]["rm"][X_][res[m]["chosen"][X_]]) for X_ in OBJ}
        gb_obj = {X_: min(C.GBDT, key=lambda m: res[m]["rm"][X_][res[m]["chosen"][X_]]) for X_ in OBJ}
        for X_ in OBJ:
            cho_rows.append(dict(period_s=T, model="selected_by_objective", tuned_under=X_, selected_family=fam_obj[X_],
                                 best_gbdt=gb_obj[X_], config_id=res[fam_obj[X_]]["chosen"][X_],
                                 objective_value=res[fam_obj[X_]]["rm"][X_][res[fam_obj[X_]]["chosen"][X_]]))
        # ---- bootstrap: dev (3 eval schemes) and locked (all / seen / unseen), paired across arms
        yk, yo = Kt[C.ycol(T)].to_numpy(), Ot[C.ycol(T)].to_numpy()
        seen = Kt.seen_station.to_numpy()
        dv, kv, ov = {}, {}, {}
        for m in C.MODELS:
            for X_ in OBJ:
                e = res[m]["ev"][res[m]["chosen"][X_]]
                for E_ in OBJ:
                    dv[f"{m}|{X_}|{E_}"] = y - e[E_]
                kv[f"{m}|{X_}"] = yk - e["kseq"]
                ov[f"{m}|{X_}"] = yo - e["oth23"]
        bd = R.two_way(dv, nd, g, st, B, SEED_DEV)
        kmask = {"all": np.ones(len(yk), bool), "seen": seen, "unseen": ~seen}
        bk = R.two_way(kv, len(yk), Kt.EQID.to_numpy(), Kt.STID.to_numpy(), B, SEED_KSEQ, masks=kmask, st_strata=seen)
        bo = R.two_way(ov, len(yo), Ot.EQID.to_numpy(), Ot.STID.to_numpy(), B, SEED_OTH)

        def rep_of(m, X_, E_):
            """(point RMSE, bootstrap RMS replicates, n) for family m tuned X_, evaluated E_."""
            if E_ in OBJ:
                v = dv[f"{m}|{X_}|{E_}"]
                return R.rmse(v), bd[(f"{m}|{X_}|{E_}", "all")][1], len(v), float(np.mean(v))
            if E_ == "oth23":
                v = ov[f"{m}|{X_}"]
                return R.rmse(v), bo[(f"{m}|{X_}", "all")][1], len(v), float(np.mean(v))
            mk = E_.split("_")[1]
            v = kv[f"{m}|{X_}"][kmask[mk]]
            return R.rmse(v), bk[(f"{m}|{X_}", mk)][1], len(v), float(np.mean(v)) if len(v) else np.nan
        EVALS = OBJ + ["locked_all", "locked_seen", "locked_unseen", "oth23"]
        for m in C.MODELS:
            for X_ in OBJ:
                for E_ in EVALS:
                    pt, rp, n_, bias = rep_of(m, X_, E_)
                    if n_ == 0:
                        continue
                    mat_rows.append(dict(period_s=T, model=m, tuned_under=X_, evaluated_under=E_,
                                         config_id=res[m]["chosen"][X_], n=n_, rmse=pt, bias=bias,
                                         **R.ci_row("rmse", rp), B=B,
                                         family_selected_under_objective=fam_obj[X_] == m))
        for X_ in OBJ:
            for E_ in EVALS:
                rr = rep_of("RidgePhysics", X_, E_)
                if rr[2] == 0:
                    continue
                for gname in C.GBDT + ["best_gbdt"]:
                    gm = gb_obj[X_] if gname == "best_gbdt" else gname
                    gg = rep_of(gm, X_, E_)
                    d = rr[0] - gg[0]
                    rep = rr[1] - gg[1]
                    p1, p2, _ = R.boot_p(-rep)  # one-sided H0: ridge >= GBDT (i.e. d >= 0)
                    con_rows.append(dict(period_s=T, contrast="ridge_minus_gbdt", tuned_under=X_, evaluated_under=E_,
                                         gbdt=gname, gbdt_family=gm, n=rr[2], d_rmse=d, **R.ci_row("d_rmse", rep),
                                         p_ridge_better_one_sided=p1, p_two_sided=p2, B=B,
                                         primary=(X_ == "double" and E_ == "double" and gname == "best_gbdt")))
            for m in C.MODELS:
                if X_ == "event":
                    continue
                for E_ in (X_, "locked_all", "locked_unseen"):
                    a1, a0 = rep_of(m, X_, E_), rep_of(m, "event", E_)
                    if a1[2] == 0:
                        continue
                    con_rows.append(dict(period_s=T, contrast="retune_gain", tuned_under=X_, evaluated_under=E_,
                                         gbdt=m, gbdt_family=m, n=a1[2], d_rmse=a1[0] - a0[0],
                                         **R.ci_row("d_rmse", a1[1] - a0[1]), B=B, primary=False))
        # ---- predictions
        out = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        nk, no = len(yk), len(yo)
        for m in C.MODELS:
            for X_ in OBJ:
                e = res[m]["ev"][res[m]["chosen"][X_]]
                for E_ in OBJ:
                    out[f"{E_[:2]}_{m}_{X_}"] = np.concatenate([e[E_], np.full(nk + no, np.nan)])
                out[f"fit_{m}_{X_}"] = np.concatenate([np.full(nd, np.nan), e["kseq"], e["oth23"]])
        out.to_csv(C.PREDS / f"O_T{T:g}{tag}.csv.gz", index=False)
        pm = pd.DataFrame([r_ for r_ in mat_rows if r_["period_s"] == T and r_["evaluated_under"] in OBJ])
        L.log(f"T={T} 3x3 (rows tuned, cols evaluated):\n" +
              pm.pivot_table(index=["model", "tuned_under"], columns="evaluated_under", values="rmse").round(4).to_string())
        L.log(f"T={T} family by objective {fam_obj}; best GBDT {gb_obj}; {time.time() - tT:.1f}s")

    outs = []
    for name, rows in (("O_tuning", tun_rows), ("O_chosen", cho_rows), ("O_matrix", mat_rows),
                       ("O_contrasts", con_rows), ("O_repro_checks", checks)):
        p = C.RES / f"{name}{tag}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        outs.append(p)
    cn = pd.DataFrame(con_rows)
    L.log(cn[cn.primary.astype(bool)][["period_s", "gbdt_family", "d_rmse", "d_rmse_ci_lo", "d_rmse_ci_hi"]].round(4).to_string())
    ck = pd.DataFrame(checks)
    nbad = int((~ck.ok & ck.blocking).sum())
    L.log(f"reproduction checks: {len(ck)} run, {nbad} blocking failed, {int((~ck.ok & ~ck.blocking).sum())} non-blocking notes")
    C.write_stamp("s16_station_tuning" + tag, 0, t0, outs + [C.PREDS / f"O_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, K=K, n_configs=n_configs, B=B, fit_units=round(units, 2), n_jobs=C.N_JOBS,
                             repro_failed=nbad))
    L.log(f"total {time.time() - t0:.1f}s; full-size-equivalent fit units {units:.1f}")


if __name__ == "__main__":
    main()
