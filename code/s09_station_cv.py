"""Round 2, referee item 1: does event-grouped CV leak stations?

Per period, for the CV-selected model, LightGBM and RidgePhysics (round-1 best configurations from
A_best_configs.json, seed 0, NO re-tuning):
  (a) station-grouped CV      GroupKFold(5) by STID on D_dev
  (b) double-grouped CV       2-D block design: event folds (the s01 GroupKFold by EQID) x station folds
                              (GroupKFold by STID); cell (i, j) predicted by a model trained on records with
                              event not in E_i AND station not in S_j (25 fits; each dev record tested once)
      size-matched control    same cells, trained on event not in E_i AND station not in S_(j+1 mod 5):
                              the training set is reduced by the same amount but the test stations are seen
  (d) composition-restricted event-grouped CV RMSE: dev records at the stations that recorded the locked
      sequence ('at_lock_stations'), dev events within 50 km of a K-seq epicentre ('region'), both.
Gap decomposition (selected model and LightGBM; event and two-way bootstrap, B):
  R0 = event-CV RMSE
  R1 = sqrt(MSE_ev + w_unseen (MSE_double - MSE_control))      station-novelty-adjusted CV
  R2 = sqrt(w_seen MSE_ev[at_lock_stations] + w_unseen (MSE_ev + MSE_double - MSE_control)[region])
  RL = locked RMSE;  station_novelty = R1 - R0, composition = R2 - R1, residual_sequence = RL - R2
  (w_unseen = share of locked records at stations without pre-2023 records).
(c) feature ablation, LightGBM RE-TUNED on the same 25 candidate configurations as s01 (same sampler seed):
  noelev (drop Stat_Elevation), vs30bin (Vs30 -> 4 classes <300/300-500/500-760/>760 m/s),
  noelev_vs30bin (both). Scored by event-grouped CV (tuned OOF, as s01), station-grouped CV, and on
  K-seq (all / seen / unseen) and other-2023; paired event-bootstrap differences vs the base LightGBM.
Per-period checkpoints (results/cache/s09_ckpt{tag}) make a killed run resumable without changing results.
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C

REGION_KM = 50.0
ARMS = ["noelev", "vs30bin", "noelev_vs30bin"]
SCHEMES = ["event_cv_s0", "event_cv_s1", "station_cv", "double_cv", "control_cv"]


def _fit(model, params, seed, Xtr, ytr, Xte_list):
    ps, _ = C.fit_predict(model, params, seed, Xtr, ytr, Xte_list, n_jobs=1)
    return ps


def arm_X(d, arm):
    X = d[C.CORE].copy()
    if arm in ("vs30bin", "noelev_vs30bin"):
        X["Vs30"] = np.digitize(d["Vs30"].to_numpy(float), [300.0, 500.0, 760.0]).astype(float)
        X = X.rename(columns={"Vs30": "Vs30_class"})
    if arm in ("noelev", "noelev_vs30bin"):
        X = X.drop(columns="Stat_Elevation")
    return X


def haversine_min(lat1, lon1, lat2, lon2):
    la1, lo1 = np.radians(lat1)[:, None], np.radians(lon1)[:, None]
    la2, lo2 = np.radians(lat2)[None, :], np.radians(lon2)[None, :]
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return (2 * 6371.0 * np.arcsin(np.sqrt(np.clip(d, 0, 1)))).min(1)


def boot_rows(T, model, values, masks, ev, st, B, seed, ref, tagcols):
    """RMSE / bias of every (value, mask) and paired differences to `ref`, event and two-way CIs."""
    rows = []
    bt = {mode: C.cluster_bootstrap(values, masks, ev, st, B=B, seed=seed, mode=mode) for mode in ("event", "two_way")}
    for v, x in values.items():
        for mk, m in masks.items():
            mm = m & np.isfinite(x)
            if mm.sum() == 0:
                continue
            r = x[mm]
            row = dict(period_s=T, model=model, scheme=v, subset=mk, n=int(mm.sum()), n_events=int(len(np.unique(ev[mm]))),
                       n_stations=int(len(np.unique(st[mm]))), rmse=float(np.sqrt(np.mean(r ** 2))), bias=float(r.mean()),
                       **tagcols)
            for mode, out in bt.items():
                row[f"rmse_ci_lo_{mode}"], row[f"rmse_ci_hi_{mode}"] = C.ci_nan(out[(v, mk)][1])
                if v != ref:
                    xr = values[ref]
                    rr = xr[mm]
                    row["d_rmse_vs_ref"] = row["rmse"] - float(np.sqrt(np.mean(rr ** 2)))
                    lo, hi = C.ci_nan(out[(v, mk)][1] - out[(ref, mk)][1])
                    row[f"d_rmse_ci_lo_{mode}"], row[f"d_rmse_ci_hi_{mode}"] = lo, hi
            rows.append(row)
    return rows, bt


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, n_configs, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s09_station_cv" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    sel = C.load_selected(tag)
    cfg = C.load_best_configs(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    L.log("periods", periods, "n_configs(ablation)", n_configs, "B", B, "n_jobs", C.N_JOBS)
    kev = df[df.part == "kseq"].groupby("EQID")[["EQ_Lat", "EQ_Lon"]].first()
    lock_st = set(df.loc[df.part == "kseq", "STID"])
    ck_dir = C.CACHE / f"s09_ckpt{tag}"
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck_sig = dict(n_configs=n_configs, B=B, smoke=bool(a.smoke), arms=ARMS, region_km=REGION_KM, v=1)
    cv_rows, gap_rows, abl_rows, tun_rows = [], [], [], []
    for T in periods:
        tT = time.time()
        ck = ck_dir / f"T{T:g}.pkl"
        if ck.exists() and (C.PREDS / f"H_T{T:g}{tag}.csv.gz").exists():
            saved = pickle.loads(ck.read_bytes())
            if saved["sig"] == ck_sig:
                cv_rows += saved["cv"]; gap_rows += saved["gap"]; abl_rows += saved["abl"]; tun_rows += saved["tun"]
                L.log(f"T={T} restored from checkpoint")
                continue
        n0 = (len(cv_rows), len(gap_rows), len(abl_rows), len(tun_rows))
        P = C.load_A_preds(T, df, tag)
        dev = C.subset(df, T, "dev").reset_index(drop=True)
        tests = {p: C.subset(df, T, p).reset_index(drop=True) for p in ("kseq", "oth23")}
        Pd = P[P.part == "dev"].reset_index(drop=True)
        assert (Pd.WFID.to_numpy() == dev.WFID.to_numpy()).all(), "A preds dev rows not aligned with subset"
        for p in ("kseq", "oth23"):
            assert (P[P.part == p].WFID.to_numpy() == tests[p].WFID.to_numpy()).all()
        y, g, st = dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
        ev_f = C.grouped_folds(g)
        st_f = C.station_folds(st)
        fe, fs = C.double_folds(g, st)
        for tr, va in st_f:
            assert not set(st[tr]) & set(st[va]), "station folds not station-disjoint"
        cells = [(i, j) for i in range(5) for j in range(5) if ((fe == i) & (fs == j)).any()]
        # masks for composition-restricted CV
        dmin = haversine_min(dev.EQ_Lat.to_numpy(float), dev.EQ_Lon.to_numpy(float),
                             kev.EQ_Lat.to_numpy(float), kev.EQ_Lon.to_numpy(float))
        m_lockst = dev.STID.isin(lock_st).to_numpy()
        m_region = dmin <= REGION_KM
        masks = {"all": np.ones(len(dev), bool), "at_lock_stations": m_lockst, "region": m_region,
                 "both": m_lockst & m_region}
        K = tests["kseq"]
        w_un = float((~K.seen_station).mean())
        rk_by = {}
        store = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        nd = len(dev)
        models = list(dict.fromkeys([sel[T], "LightGBM", "RidgePhysics"]))
        for model in models:
            tm = time.time()
            params = cfg[str(float(T))][model]
            X = dev[C.CORE]
            tasks = [("st", k, st_f[k][0], st_f[k][1]) for k in range(5)]
            for i, j in cells:
                te = np.flatnonzero((fe == i) & (fs == j))
                tasks.append(("dbl", (i, j), np.flatnonzero((fe != i) & (fs != j)), te))
                tasks.append(("ctl", (i, j), np.flatnonzero((fe != i) & (fs != (j + 1) % 5)), te))
            outs = par(delayed(_fit)(model, params, 0, X.iloc[tr], y[tr], [X.iloc[te]]) for _, _, tr, te in tasks)
            oof = {k: np.full(nd, np.nan) for k in ("st", "dbl", "ctl")}
            for (kind, _, _, te), (p,) in zip(tasks, outs):
                oof[kind][te] = p
            for k in oof:
                assert np.isfinite(oof[k]).all(), f"{model} {k}: missing OOF predictions"
            ev0 = Pd[f"pred_{model}_s0"].to_numpy()
            values = {"event_cv_s0": y - ev0, "station_cv": y - oof["st"], "double_cv": y - oof["dbl"],
                      "control_cv": y - oof["ctl"]}
            if f"pred_{model}_s1" in Pd:
                values["event_cv_s1"] = y - Pd[f"pred_{model}_s1"].to_numpy()
            rows, bt = boot_rows(T, model, values, masks, g, st, B, seed=91, ref="event_cv_s0",
                                 tagcols=dict(selected=model == sel[T]))
            cv_rows += rows
            for k, nm in (("st", "stcv"), ("dbl", "dbl"), ("ctl", "ctl")):
                store[f"{nm}_{model}"] = np.concatenate([oof[k], np.full(len(store) - nd, np.nan)])
            # ---- gap decomposition
            if model in (sel[T], "LightGBM"):
                rk = K[C.ycol(T)].to_numpy() - P.loc[P.part == "kseq", f"pred_{model}_s0"].to_numpy()
                rk_by[model] = rk
                kb = {"event": C.event_bootstrap(rk, K.EQID.to_numpy(), B=B, seed=11)[1],
                      "two_way": C.cluster_bootstrap({"r": rk}, {"all": np.ones(len(rk), bool)}, K.EQID.to_numpy(),
                                                     K.STID.to_numpy(), B=B, seed=92, mode="two_way")[("r", "all")][1]}
                ms = lambda v, mk: float(np.mean(values[v][masks[mk]] ** 2))
                def comps(MS, RL):
                    R0 = np.sqrt(MS("event_cv_s0", "all"))
                    nov_all = MS("double_cv", "all") - MS("control_cv", "all")
                    R1 = np.sqrt(np.maximum(MS("event_cv_s0", "all") + w_un * nov_all, 0))
                    un_reg = MS("event_cv_s0", "region") + MS("double_cv", "region") - MS("control_cv", "region")
                    R2 = np.sqrt(np.maximum((1 - w_un) * MS("event_cv_s0", "at_lock_stations") + w_un * un_reg, 0))
                    return dict(R0_event_cv=R0, R1_novelty_adjusted_cv=R1, R2_composition_adjusted_cv=R2, RL_locked=RL,
                                station_novelty=R1 - R0, regional_composition=R2 - R1, residual_sequence=RL - R2,
                                gap_total=RL - R0)
                pt = comps(ms, float(np.sqrt(np.mean(rk ** 2))))
                bs = {mode: comps(lambda v, mk, o=bt[mode]: o[(v, mk)][1] ** 2, kb[mode]) for mode in bt}
                for comp, val in pt.items():
                    row = dict(period_s=T, model=model, selected=model == sel[T], component=comp, estimate=float(val),
                               w_unseen=w_un, n_dev=nd, n_kseq=len(rk), B=B)
                    for mode in bs:
                        row[f"ci_lo_{mode}"], row[f"ci_hi_{mode}"] = C.ci_nan(bs[mode][comp])
                    gap_rows.append(row)
            L.log(f"T={T} {model}: event {np.sqrt(np.mean(values['event_cv_s0'] ** 2)):.4f} station "
                  f"{np.sqrt(np.mean(values['station_cv'] ** 2)):.4f} double {np.sqrt(np.mean(values['double_cv'] ** 2)):.4f} "
                  f"control {np.sqrt(np.mean(values['control_cv'] ** 2)):.4f} ({len(tasks)} fits, {time.time() - tm:.1f}s)")
        # ---- (c) ablation, LightGBM re-tuned on s01's candidate configurations
        cfgs = C.sample_configs("LightGBM", n_configs, seed=1000 + int(T * 100) + C.MODELS.index("LightGBM"))
        base_params = cfg[str(float(T))]["LightGBM"]
        if n_configs == 25 or a.smoke or a.preflight:
            assert base_params in cfgs, "s01 LightGBM best config not among the regenerated candidates"
        Kt, Ot = tests["kseq"], tests["oth23"]
        seen_k = Kt.seen_station.to_numpy()
        arm_pred = {"base": (Pd["pred_LightGBM_s0"].to_numpy(), store["stcv_LightGBM"].to_numpy()[:nd],
                             P.loc[P.part == "kseq", "pred_LightGBM_s0"].to_numpy(),
                             P.loc[P.part == "oth23", "pred_LightGBM_s0"].to_numpy(), int(cfgs.index(base_params))
                             if base_params in cfgs else -1)}
        for arm in ARMS:
            ta = time.time()
            Xa = arm_X(dev, arm)
            tasks = [(c, k) for c in range(len(cfgs)) for k in range(5)]
            outs = par(delayed(_fit)("LightGBM", cfgs[c], 0, Xa.iloc[ev_f[k][0]], y[ev_f[k][0]], [Xa.iloc[ev_f[k][1]]])
                       for c, k in tasks)
            res = []
            for c in range(len(cfgs)):
                o = np.full(nd, np.nan)
                for (c2, k), (p,) in zip(tasks, outs):
                    if c2 == c:
                        o[ev_f[k][1]] = p
                rm = float(np.sqrt(np.mean((y - o) ** 2)))
                res.append((rm, o))
                tun_rows.append(dict(period_s=T, arm=arm, config_id=c, params=json.dumps(cfgs[c]), n=nd, cv_rmse_grouped=rm))
            cb = int(np.argmin([r[0] for r in res]))
            pa = cfgs[cb]
            jobs = [("st", st_f[k][0], [Xa.iloc[st_f[k][1]]]) for k in range(5)]
            jobs.append(("full", np.arange(nd), [arm_X(Kt, arm), arm_X(Ot, arm)]))
            outs = par(delayed(_fit)("LightGBM", pa, 0, Xa.iloc[tr], y[tr], xt) for _, tr, xt in jobs)
            ost = np.full(nd, np.nan)
            for k in range(5):
                ost[st_f[k][1]] = outs[k][0]
            pk, po = outs[5]
            arm_pred[arm] = (res[cb][1], ost, pk, po, cb)
            store[f"pred_{arm}"] = np.concatenate([res[cb][1], pk, po])
            store[f"stcv_{arm}"] = np.concatenate([ost, np.full(len(pk) + len(po), np.nan)])
            L.log(f"T={T} ablation {arm}: best cid={cb} evCV={res[cb][0]:.4f} stCV={np.sqrt(np.mean((y - ost) ** 2)):.4f} "
                  f"K-seq={np.sqrt(np.mean((Kt[C.ycol(T)].to_numpy() - pk) ** 2)):.4f} ({time.time() - ta:.1f}s)")
        yk, yo = Kt[C.ycol(T)].to_numpy(), Ot[C.ycol(T)].to_numpy()
        # paired event bootstrap on K-seq (all / seen / unseen) and on dev (event and station CV)
        kvals = {arm: yk - v[2] for arm, v in arm_pred.items()}
        kmasks = {"all": np.ones(len(yk), bool), "seen_pre2023": seen_k, "unseen_pre2023": ~seen_k}
        kb = C.cluster_bootstrap(kvals, kmasks, Kt.EQID.to_numpy(), Kt.STID.to_numpy(), B=B, seed=93, mode="event")
        kb2 = C.cluster_bootstrap(kvals, kmasks, Kt.EQID.to_numpy(), Kt.STID.to_numpy(), B=B, seed=94, mode="two_way",
                                  st_strata=seen_k)
        dvals = {f"{arm}|ev": y - v[0] for arm, v in arm_pred.items()}
        dvals.update({f"{arm}|st": y - v[1] for arm, v in arm_pred.items()})
        db = C.cluster_bootstrap(dvals, {"all": np.ones(nd, bool)}, g, st, B=B, seed=95, mode="event")
        db2 = C.cluster_bootstrap(dvals, {"all": np.ones(nd, bool)}, g, st, B=B, seed=96, mode="two_way")
        ovals = {arm: yo - v[3] for arm, v in arm_pred.items()}
        ob = C.cluster_bootstrap(ovals, {"all": np.ones(len(yo), bool)}, Ot.EQID.to_numpy(), Ot.STID.to_numpy(), B=B,
                                 seed=97, mode="event")
        for arm in ["base"] + ARMS:
            ent = []
            for cond, key, bo, bo2, r in (("dev_event_cv", f"{arm}|ev", db, db2, dvals[f"{arm}|ev"]),
                                          ("dev_station_cv", f"{arm}|st", db, db2, dvals[f"{arm}|st"])):
                ent.append((cond, "all", bo, bo2, key, "all", r, dvals[key.replace(arm, "base", 1)]))
            for gname, gm in kmasks.items():
                ent.append(("kseq", gname, kb, kb2, arm, gname, kvals[arm][gm], kvals["base"][gm]))
            ent.append(("oth23", "all", ob, None, arm, "all", ovals[arm], ovals["base"]))
            for cond, gname, bo, bo2, key, mk, r, rb in ent:
                if len(r) == 0:
                    continue
                bkey = key.replace(arm, "base", 1) if "|" in key else "base"
                row = dict(period_s=T, arm=arm, best_config_id=arm_pred[arm][4], condition=cond, station_group=gname,
                           n=len(r), rmse=float(np.sqrt(np.mean(r ** 2))), bias=float(np.mean(r)),
                           d_rmse_vs_base=float(np.sqrt(np.mean(r ** 2)) - np.sqrt(np.mean(rb ** 2))), B=B)
                row["d_rmse_ci_lo_event"], row["d_rmse_ci_hi_event"] = C.ci_nan(bo[(key, mk)][1] - bo[(bkey, mk)][1])
                if bo2 is not None:
                    row["d_rmse_ci_lo_two_way"], row["d_rmse_ci_hi_two_way"] = C.ci_nan(bo2[(key, mk)][1] - bo2[(bkey, mk)][1])
                abl_rows.append(row)
        store.to_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz", index=False)
        saved = dict(sig=ck_sig, cv=cv_rows[n0[0]:], gap=gap_rows[n0[1]:], abl=abl_rows[n0[2]:], tun=tun_rows[n0[3]:])
        tmp = ck.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(saved))
        os.replace(tmp, ck)
        L.log(f"T={T} done {time.time() - tT:.1f}s (checkpoint saved)")
    outs = []
    for name, rows in (("H_cv_schemes", cv_rows), ("H_gap_decomposition", gap_rows), ("H_ablation", abl_rows),
                       ("H_ablation_tuning", tun_rows)):
        p = C.RES / f"{name}{tag}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        outs.append(p)
    cv = pd.DataFrame(cv_rows)
    L.log(cv[cv.subset == "all"][["period_s", "model", "scheme", "n", "rmse", "d_rmse_vs_ref", "d_rmse_ci_lo_two_way",
                                  "d_rmse_ci_hi_two_way"]].round(4).to_string())
    L.log(pd.DataFrame(gap_rows)[["period_s", "model", "component", "estimate", "ci_lo_event", "ci_hi_event"]].round(4).to_string())
    ab = pd.DataFrame(abl_rows)
    L.log(ab[ab.station_group == "all"][["period_s", "arm", "condition", "rmse", "d_rmse_vs_base", "d_rmse_ci_lo_event",
                                         "d_rmse_ci_hi_event"]].round(4).to_string())
    C.write_stamp("s09_station_cv" + tag, 0, t0, outs + [C.PREDS / f"H_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, n_configs=n_configs, B=B, arms=ARMS, region_km=REGION_KM))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
