"""Round 4, E3 (external reviewer majors 4, 5, 6; essential 3): shift CONFOUNDERS of the locked gap.

(a)/(b) Subset arms (per period; every arm re-tuned and refitted on its own dev records):
  full_ref  all records, CORE predictors                         (reference; must reproduce s01, FAIL check)
  mw_only   dev AND locked/other-2023 restricted to Mag_Type == 'Mw'
  ff_rhyp   records with database finite-fault distances: Rrup and RJB present (FD_flag in {0, 1};
            FD_flag = -999 <=> no rupture model, Rrup/RJB missing; 0 = rupture dimensions from the literature,
            incl. the two 2023 mainshocks; 1 = Wells & Coppersmith-scaled). CORE predictors (Rhyp).
  ff_rrup   same records, Rrup in the distance slot (column 'Rhyp' := Rrup, so the GBDTs and the ridge design
            ln sqrt(R^2 + h^2) use Rrup).
  Grid per family: s01 winner + first K-1 (default K = 10) other s01 candidates (same for every arm; checked
  against A_tuning_log); family + configuration selected by seed-0 event-grouped CV RMSE (GroupKFold(5) by EQID on
  the arm's dev). Evaluated roles: 'selected', 'ridge', 'best_gbdt' (deduplicated): event CV (tuning OOF),
  station CV (GroupKFold(5) by STID), refit on the arm's dev (seed 0) -> locked (all / seen / unseen; FF arms also
  FD_flag 0 / 1) and other-2023. full_ref takes its tuning RMSEs from A_tuning_log and recomputes the OOF.
  Views 'full_ref_on_mw' / 'full_ref_on_ff' = the full-set models scored on the subset records (composition
  vs retraining). Paired two-way bootstrap (dev and locked separately; locked stations stratified seen/unseen):
  gap = locked - event CV, station - event CV, and contrasts ff_rrup - ff_rhyp, mw_only - full_ref_on_mw,
  ff_rhyp - full_ref_on_ff (same records).
(c) Station identification (period-independent; all dev records; 5 event-grouped folds): decision-tree
  classifier STID ~ descriptor set, top-1 accuracy on all test records and on records whose station is in the
  training folds; dev -> locked accuracy on seen-station records; exact-match identifiability of dev stations and
  share of unseen locked stations whose descriptors equal a dev station's. Descriptor sets: (Vs30, elevation),
  Vs30, elevation, (Vs30, 0.5 deg cell), (Vs30, province), (Vs30, elevation, Rhyp).
  Ablation 'elev_to_cell05' (LightGBM, s09 machinery): Stat_Elevation replaced by the 0.5 deg cell centre (lat, lon)
  of the station, re-tuned over s01's LightGBM candidates by event CV; scored by event CV, station CV, locked
  all/seen/unseen, other-2023; paired event and two-way differences vs the base LightGBM (s01 / s09 predictions).
Checkpoints: results/cache/s17_ckpt<tag>/T<T>_<arm>.pkl, T<T>_ablation.pkl, station_id.pkl.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel
from sklearn.tree import DecisionTreeClassifier

import common as C
import r4lib as R

K_E3 = 10
ARMS = ["full_ref", "mw_only", "ff_rhyp", "ff_rrup"]
ROLES = ["selected", "ridge", "best_gbdt"]
SEED_DEV, SEED_KSEQ, SEED_OTH = 1701, 1702, 1703
SEED_ABL = (1711, 1712, 1713, 1714, 1715)


def load_extra(df):
    md = pd.read_csv(C.RAW / "Metadata/Metadata.csv", low_memory=False, encoding="utf-8-sig",
                     usecols=["WFID", "FD_flag", "Province"])
    d = df.merge(md, on="WFID", how="left", validate="1:1")
    d["cell_lat"] = np.floor(d.Stat_Lat / 0.5) * 0.5 + 0.25
    d["cell_lon"] = np.floor(d.Stat_Lon / 0.5) * 0.5 + 0.25
    d["province_code"] = d.Province.astype("category").cat.codes.astype(float)
    return d


def arm_mask(d, arm):
    if arm == "full_ref":
        return np.ones(len(d), bool)
    if arm == "mw_only":
        return (d.Mag_Type == "Mw").to_numpy()
    return (d.Rrup.notna() & d.RJB.notna() & d.FD_flag.isin([0, 1])).to_numpy()


def arm_X(d, arm):
    X = d[C.CORE].copy()
    if arm == "ff_rrup":
        X["Rhyp"] = d["Rrup"].to_numpy(float)
    return X


def abl_X(d):
    X = d[C.CORE].drop(columns="Stat_Elevation").copy()
    X["cell_lat"], X["cell_lon"] = d.cell_lat.to_numpy(float), d.cell_lon.to_numpy(float)
    return X


def station_id(dev_all, kseq_all, L):
    """Classifier and identifiability tables (period-independent)."""
    sets = {"vs30_elev": ["Vs30", "Stat_Elevation"], "vs30": ["Vs30"], "elev": ["Stat_Elevation"],
            "vs30_cell05": ["Vs30", "cell_lat", "cell_lon"], "vs30_province": ["Vs30", "province_code"],
            "vs30_elev_rhyp": ["Vs30", "Stat_Elevation", "Rhyp"]}
    acc_rows, idf_rows = [], []
    g = dev_all.EQID.to_numpy()
    sid = dev_all.STID.to_numpy()
    folds = C.grouped_folds(g)
    dev_st = dev_all.groupby("STID").first()
    lk = kseq_all
    seen = lk.seen_station.to_numpy()
    for name, cols in sets.items():
        # identifiability (exact descriptor match) of dev stations
        key = dev_st[cols].round(6).astype(str).agg("|".join, axis=1)
        cnt = key.map(key.value_counts())
        lk_st = lk.groupby("STID").first()
        lkey = lk_st[cols].round(6).astype(str).agg("|".join, axis=1)
        unseen_st = lk_st.index[~lk_st.seen_station.astype(bool)]
        un_match = int(lkey.loc[unseen_st].isin(set(key)).sum())
        idf_rows.append(dict(descriptor_set=name, features="+".join(cols), n_dev_stations=len(key),
                             n_distinct_combos=int(key.nunique()), n_stations_unique=int((cnt == 1).sum()),
                             share_unique=float((cnt == 1).mean()), mean_stations_per_combo=float(cnt.mean()),
                             n_unseen_locked_stations=len(unseen_st), n_unseen_matching_a_dev_station=un_match))
        # classifier under event-grouped folds
        Xd = dev_all[cols].to_numpy(float)
        pred = np.empty(len(sid), dtype=sid.dtype)
        inid = np.zeros(len(sid), bool)
        for tr, te in folds:
            clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=6000).fit(Xd[tr], sid[tr])
            pred[te] = clf.predict(Xd[te])
            inid[te] = np.isin(sid[te], np.unique(sid[tr]))
        ok = pred == sid
        # dev -> locked
        clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=6000).fit(Xd, sid)
        pl = clf.predict(lk[cols].to_numpy(float))
        okl = pl == lk.STID.to_numpy()
        acc_rows.append(dict(descriptor_set=name, features="+".join(cols), n_dev_records=len(sid),
                             top1_dev_all=float(ok.mean()), top1_dev_identifiable=float(ok[inid].mean()),
                             share_identifiable=float(inid.mean()), n_locked_seen_records=int(seen.sum()),
                             top1_locked_seen=float(okl[seen].mean()) if seen.any() else np.nan,
                             n_leaves_full_fit=int(clf.get_n_leaves())))
        L.log(f"  station-id {name}: top1 dev {ok.mean():.3f} (identifiable {ok[inid].mean():.3f}), locked seen "
              f"{okl[seen].mean():.3f}; unique dev stations {(cnt == 1).sum()}/{len(key)}")
    return dict(acc=acc_rows, idf=idf_rows)


def main():
    ap = C.parse_common_args(__doc__)
    ap.add_argument("--k-grid", type=int, default=K_E3)
    a = ap.parse_args()
    periods, n_configs, _, B, tag = C.resolve_args(a)
    K = min(a.k_grid, n_configs)
    t0 = time.time()
    RT = R.refit_threads(tag)
    L = C.Logger("s17_confounders" + tag)
    df = C.load_data()
    if a.smoke:
        df = C.smoke_subsample(df)
    df = load_extra(df)
    sel = C.load_selected(tag)
    tun = R.tuning_log(tag)
    par = Parallel(n_jobs=C.N_JOBS, backend="loky")
    L.log("periods", periods, "K", K, "n_configs(s01)", n_configs, "B", B, "n_jobs", C.N_JOBS)
    ck_dir = C.CACHE / f"s17_ckpt{tag}"
    sig = dict(K=K, n_configs=n_configs, smoke=bool(a.smoke), v=1, refit_threads=RT, code=R.code_sig(__file__))
    tun_rows, met_rows, con_rows, abl_rows, abl_tun, checks = [], [], [], [], [], []
    units = 0.0

    def chk(name, ours, ref, tol, blocking=True, detail=""):
        ok = bool(np.isfinite(ours) and np.isfinite(ref) and abs(ours - ref) <= tol)
        checks.append(dict(check=name, ours=float(ours), ref=float(ref), abs_diff=float(abs(ours - ref)), tol=tol, ok=ok,
                           blocking=blocking, detail=detail))
        if not ok:
            L.log(f"CHECK {'FAILED' if blocking else 'note'} {name}: ours {ours} ref {ref} {detail}")

    # ---------------- (c) station identification (once)
    sid_sig = dict(smoke=bool(a.smoke), v=1, code=R.code_sig(__file__))
    SID = R.ckpt(ck_dir, "station_id", sid_sig,
                 lambda: station_id(df[df.part == "dev"].reset_index(drop=True),
                                    df[df.part == "kseq"].reset_index(drop=True), L), L)

    for T in periods:
        tT = time.time()
        dev0 = C.subset(df, T, "dev").reset_index(drop=True)
        tst0 = {p: C.subset(df, T, p).reset_index(drop=True) for p in ("kseq", "oth23")}
        P = C.load_A_preds(T, df, tag)
        Pd = P[P.part == "dev"].reset_index(drop=True)
        assert (Pd.WFID.to_numpy() == dev0.WFID.to_numpy()).all()
        H = pd.read_csv(C.PREDS / f"H_T{T:g}{tag}.csv.gz")
        assert (H.WFID.to_numpy() == P.WFID.to_numpy()).all()
        Hd = H[H.part == "dev"].reset_index(drop=True)
        grids, cfgs = {}, {}
        for m in C.MODELS:
            b01 = R.s01_best_id(tun, T, m)
            grids[m] = R.grid(m, T, n_configs, K, include=b01)
            cfgs[m], bad = R.check_candidates(tun, T, m, n_configs, grids[m])
            chk(f"candidates_equal_s01_T{T:g}_{m}", float(len(bad)), 0.0, 0)
        A = {}  # arm -> dict of record frames and per-role predictions
        for arm in ARMS:
            md, mk = arm_mask(dev0, arm), arm_mask(tst0["kseq"], arm)
            mo = arm_mask(tst0["oth23"], arm)
            dev, K_, O_ = dev0[md].reset_index(drop=True), tst0["kseq"][mk].reset_index(drop=True), tst0["oth23"][mo].reset_index(drop=True)
            X, y, g, st = arm_X(dev, arm), dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
            if arm == "mw_only":
                chk(f"mw_subset_rule_T{T:g}", float((dev.Mag_Type != "Mw").sum() + (K_.Mag_Type != "Mw").sum()), 0.0, 0)
            if arm.startswith("ff"):
                nbad = int(dev.Rrup.isna().sum() + K_.Rrup.isna().sum() + (~dev.FD_flag.isin([0, 1])).sum())
                chk(f"ff_subset_rule_T{T:g}_{arm}", float(nbad), 0.0, 0)
                viol = int((dev.Rrup > dev.Rhyp + 0.5).sum() + (K_.Rrup > K_.Rhyp + 0.5).sum())
                if arm == "ff_rrup":  # informational count of a database property, never a failure
                    chk(f"info_n_rrup_gt_rhyp_T{T:g}", float(viol), float(viol), 0, blocking=False,
                        detail="database records (dev + locked, usable at T) with Rrup > Rhyp + 0.5 km")
            assert np.isfinite(X.to_numpy(float)).all(), f"{arm}: non-finite predictors"
            ev_f, st_f = C.grouped_folds(g), C.station_folds(st)

            def run_arm(arm=arm, X=X, y=y, ev_f=ev_f, st_f=st_f, K_=K_, O_=O_):
                rm, oofs = {}, {}
                for m in C.MODELS:
                    if arm == "full_ref":
                        q = tun[np.isclose(tun.period_s, T) & (tun.model == m)].set_index("config_id").cv_rmse_grouped
                        for c in grids[m]:
                            rm[(m, c)] = float(q.loc[c])
                    else:
                        o = R.tune_many(par, m, cfgs[m], grids[m], X, y, ev_f)
                        for c in grids[m]:
                            rm[(m, c)] = R.pooled_rmse(y, o[c])
                        bc = min(grids[m], key=lambda c: (rm[(m, c)], c))
                        oofs[m] = o[bc]
                fam_best = {m: min(grids[m], key=lambda c: (rm[(m, c)], c)) for m in C.MODELS}
                fsel = min(C.MODELS, key=lambda m: (rm[(m, fam_best[m])], C.MODELS.index(m)))
                gbest = min(C.GBDT, key=lambda m: (rm[(m, fam_best[m])], C.MODELS.index(m)))
                roles = {"selected": fsel, "ridge": "RidgePhysics", "best_gbdt": gbest}
                ev = {}
                for m in sorted(set(roles.values())):
                    c = fam_best[m]
                    o_ev = oofs[m] if m in oofs else R.oof_from(X, y, m, cfgs[m][c], 0, ev_f, par)
                    jobs = [(m, cfgs[m][c], 0, X.iloc[tr], y[tr], [X.iloc[te]]) for tr, te in st_f]
                    outs = R.run_jobs(par, jobs)
                    o_st = np.full(len(y), np.nan)
                    for (tr, te), (p,) in zip(st_f, outs):
                        o_st[te] = p
                    pk, po = R.refit(m, cfgs[m][c], 0, X, y, [arm_X(K_, arm), arm_X(O_, arm)], RT)
                    ev[m] = dict(event=o_ev, station=o_st, kseq=pk, oth23=po, cid=c)
                return dict(rm=rm, fam_best=fam_best, roles=roles, ev=ev)
            r = R.ckpt(ck_dir, f"T{T:g}_{arm}", sig, run_arm, L)
            nd = len(y)
            if arm != "full_ref":
                units += sum(len(grids[m]) for m in C.GBDT) * 5 * 0.8 * nd / 31321
            units += sum(1 for m in set(r["roles"].values()) if m in C.GBDT) * (5 * 0.8 + 1 + (4 if arm == "full_ref" else 0)) * nd / 31321
            for (m, c), v in r["rm"].items():
                tun_rows.append(dict(period_s=T, arm=arm, model=m, config_id=c, params=json.dumps(cfgs[m][c]), n=nd,
                                     cv_rmse_grouped=v, chosen=c == r["fam_best"][m]))
            A[arm] = dict(dev=dev, K=K_, O=O_, y=y, r=r)
            if arm == "full_ref":
                for m, e in r["ev"].items():
                    ref = Pd[f"pred_{m}_s0"].to_numpy()
                    chk(f"full_ref_event_oof_equals_s01_T{T:g}_{m}", float(np.max(np.abs(e["event"] - ref))), 0.0, 1e-6)
                    chk(f"full_ref_event_rmse_equals_tuning_log_T{T:g}_{m}", R.rmse(y - e["event"]), r["rm"][(m, e["cid"])], 1e-9)
                    chk(f"full_ref_locked_equals_s01_T{T:g}_{m}", float(np.max(np.abs(
                        e["kseq"] - P.loc[P.part == "kseq", f"pred_{m}_s0"].to_numpy()))), 0.0, 1e-9)
                    if f"stcv_{m}" in Hd:
                        chk(f"full_ref_station_oof_equals_s09_T{T:g}_{m}", R.rmse(y - e["station"]),
                            R.rmse(y - Hd[f"stcv_{m}"].to_numpy()), 1e-9)
                chk(f"full_ref_selected_equals_s01_T{T:g}", float(r["roles"]["selected"] == sel[T]), 1.0, 0, blocking=False,
                    detail=f"full_ref selects {r['roles']['selected']} by seed-0 CV; s01 {sel[T]} by 3-seed mean")
            L.log(f"T={T} {arm}: n_dev {nd}, n_kseq {len(K_)}; roles {r['roles']}; "
                  + ", ".join(f"{m} ev {R.rmse(y - e['event']):.4f} st {R.rmse(y - e['station']):.4f} "
                              f"lock {R.rmse(K_[C.ycol(T)].to_numpy() - e['kseq']):.4f}" for m, e in r["ev"].items()))
        pa = [A["ff_rrup"]["r"]["ev"][m]["kseq"] for m in A["ff_rrup"]["r"]["ev"]]
        pb = [A["ff_rhyp"]["r"]["ev"][m]["kseq"] for m in A["ff_rhyp"]["r"]["ev"]]
        same = any(np.allclose(x, z) for x in pa for z in pb if len(x) == len(z))
        chk(f"ff_arms_differ_T{T:g}", float(same), 0.0, 0)

        # ---------------- views on record sets, paired bootstrap per record set
        def view(arm, role, on=None):
            """residual vectors of arm/role restricted to the records of arm `on` (default: own records)."""
            a_ = A[arm]
            m = a_["r"]["roles"][role]
            e = a_["r"]["ev"][m]
            rd = {s: a_["y"] - e[s] for s in ("event", "station")}
            yk = a_["K"][C.ycol(T)].to_numpy()
            rk = yk - e["kseq"]
            if on is None:
                return m, rd, rk, a_["dev"], a_["K"]
            b_ = A[on]
            idd = pd.Index(a_["dev"].WFID).get_indexer(b_["dev"].WFID)
            idk = pd.Index(a_["K"].WFID).get_indexer(b_["K"].WFID)
            assert (idd >= 0).all() and (idk >= 0).all()
            return m, {s: v[idd] for s, v in rd.items()}, rk[idk], b_["dev"], b_["K"]
        recsets = {"all": [("full_ref", None)], "mw": [("mw_only", None), ("full_ref", "mw_only")],
                   "ff": [("ff_rhyp", None), ("ff_rrup", None), ("full_ref", "ff_rhyp")]}
        for rs, members in recsets.items():
            dv, kv, meta = {}, {}, {}
            for arm, on in members:
                vname = arm if on is None else f"full_ref_on_{rs}"
                for role in ROLES:
                    m, rd, rk, dev, K_ = view(arm, role, on)
                    for s, v in rd.items():
                        dv[f"{vname}|{role}|{s}"] = v
                    kv[f"{vname}|{role}"] = rk
                    meta[(vname, role)] = m
            nd, nk = len(dev), len(K_)
            seen = K_.seen_station.to_numpy()
            kmask = {"all": np.ones(nk, bool), "seen": seen, "unseen": ~seen}
            if rs == "ff":
                kmask.update(fd0=(K_.FD_flag == 0).to_numpy(), fd1=(K_.FD_flag == 1).to_numpy())
            bd = R.two_way(dv, nd, dev.EQID.to_numpy(), dev.STID.to_numpy(), B, SEED_DEV)
            bk = R.two_way(kv, nk, K_.EQID.to_numpy(), K_.STID.to_numpy(), B, SEED_KSEQ, masks=kmask, st_strata=seen)
            stat = {}
            for (vname, role), m in meta.items():
                ev_, st_ = dv[f"{vname}|{role}|event"], dv[f"{vname}|{role}|station"]
                rep_ev, rep_st = bd[(f"{vname}|{role}|event", "all")][1], bd[(f"{vname}|{role}|station", "all")][1]
                row = dict(period_s=T, record_set=rs, view=vname, role=role, model=m, n_dev=nd,
                           n_ev_dev=int(dev.EQID.nunique()), n_st_dev=int(dev.STID.nunique()), n_kseq=nk,
                           n_ev_kseq=int(K_.EQID.nunique()), event_cv_rmse=R.rmse(ev_), station_cv_rmse=R.rmse(st_),
                           event_cv_bias=float(np.mean(ev_)), B=B)
                row["station_minus_event"] = row["station_cv_rmse"] - row["event_cv_rmse"]
                row.update(R.ci_row("station_minus_event", rep_st - rep_ev))
                for mk, msk in kmask.items():
                    r_ = kv[f"{vname}|{role}"][msk]
                    row[f"locked_rmse_{mk}"] = R.rmse(r_) if msk.any() else np.nan
                    row[f"locked_bias_{mk}"] = float(np.mean(r_)) if msk.any() else np.nan
                    row[f"n_kseq_{mk}"] = int(msk.sum())
                rep_gap = bk[(f"{vname}|{role}", "all")][1] - rep_ev
                row["gap"] = row["locked_rmse_all"] - row["event_cv_rmse"]
                row.update(R.ci_row("gap", rep_gap))
                row["gap_p_one_sided"], row["gap_p_two_sided"], _ = R.boot_p(rep_gap)
                met_rows.append(row)
                stat[(vname, role)] = dict(ev=rep_ev, st=rep_st, k={mk: bk[(f"{vname}|{role}", mk)][1] for mk in kmask},
                                           row=row)
            pairs = {"mw": [("mw_only", "full_ref_on_mw")], "ff": [("ff_rrup", "ff_rhyp"), ("ff_rhyp", "full_ref_on_ff")]}
            for va, vb in pairs.get(rs, []):
                for role in ROLES:
                    sa, sb = stat[(va, role)], stat[(vb, role)]
                    ent = [("event_cv", sa["row"]["event_cv_rmse"] - sb["row"]["event_cv_rmse"], sa["ev"] - sb["ev"]),
                           ("station_cv", sa["row"]["station_cv_rmse"] - sb["row"]["station_cv_rmse"], sa["st"] - sb["st"]),
                           ("gap", sa["row"]["gap"] - sb["row"]["gap"], (sa["k"]["all"] - sa["ev"]) - (sb["k"]["all"] - sb["ev"]))]
                    for mk in kmask:
                        if sa["row"][f"n_kseq_{mk}"]:
                            ent.append((f"locked_{mk}", sa["row"][f"locked_rmse_{mk}"] - sb["row"][f"locked_rmse_{mk}"],
                                        sa["k"][mk] - sb["k"][mk]))
                    for q_, est, rep in ent:
                        p1, p2, _ = R.boot_p(rep)
                        con_rows.append(dict(period_s=T, record_set=rs, contrast=f"{va}_minus_{vb}", role=role,
                                             model_a=sa["row"]["model"], model_b=sb["row"]["model"], quantity=q_,
                                             d_rmse=est, **R.ci_row("d_rmse", rep), p_two_sided=p2, B=B))

        # ---------------- (c) ablation: elevation -> 0.5 deg cell centre (LightGBM, s09 machinery)
        dev, Kt, Ot = dev0, tst0["kseq"], tst0["oth23"]
        y, g, st = dev[C.ycol(T)].to_numpy(), dev.EQID.to_numpy(), dev.STID.to_numpy()
        ev_f, st_f = C.grouped_folds(g), C.station_folds(st)
        lcfg = R.s01_candidates("LightGBM", T, n_configs)
        Xa = abl_X(dev)

        def run_abl():
            o = R.tune_many(par, "LightGBM", lcfg, list(range(len(lcfg))), Xa, y, ev_f)
            rm = [R.pooled_rmse(y, o[c]) for c in range(len(lcfg))]
            cb = int(np.argmin(rm))
            jobs = [("LightGBM", lcfg[cb], 0, Xa.iloc[tr], y[tr], [Xa.iloc[te]]) for tr, te in st_f]
            outs = R.run_jobs(par, jobs)
            ost = np.full(len(y), np.nan)
            for (tr, te), (p,) in zip(st_f, outs):
                ost[te] = p
            pk, po = R.refit("LightGBM", lcfg[cb], 0, Xa, y, [abl_X(Kt), abl_X(Ot)], RT)
            return dict(rm=rm, cb=cb, ev=o[cb], st=ost, kseq=pk, oth23=po)
        ab = R.ckpt(ck_dir, f"T{T:g}_ablation", sig, run_abl, L)
        units += (len(lcfg) * 5 * 0.8 + 5 * 0.8 + 1) * len(y) / 31321
        for c, v in enumerate(ab["rm"]):
            abl_tun.append(dict(period_s=T, arm="elev_to_cell05", config_id=c, params=json.dumps(lcfg[c]), n=len(y),
                                cv_rmse_grouped=v))
        yk, yo = Kt[C.ycol(T)].to_numpy(), Ot[C.ycol(T)].to_numpy()
        seen = Kt.seen_station.to_numpy()
        base = dict(ev=Pd["pred_LightGBM_s0"].to_numpy(), st=Hd["stcv_LightGBM"].to_numpy() if "stcv_LightGBM" in Hd else None,
                    kseq=P.loc[P.part == "kseq", "pred_LightGBM_s0"].to_numpy(), oth23=P.loc[P.part == "oth23", "pred_LightGBM_s0"].to_numpy())
        if base["st"] is None:  # s09 always runs LightGBM; guard only
            raise SystemExit("H preds lack stcv_LightGBM")
        dvals = {"base|ev": y - base["ev"], "base|st": y - base["st"], "abl|ev": y - ab["ev"], "abl|st": y - ab["st"]}
        kvals = {"base": yk - base["kseq"], "abl": yk - ab["kseq"]}
        ovals = {"base": yo - base["oth23"], "abl": yo - ab["oth23"]}
        km = {"all": np.ones(len(yk), bool), "seen_pre2023": seen, "unseen_pre2023": ~seen}
        bt = {"event": (C.cluster_bootstrap(dvals, {"all": np.ones(len(y), bool)}, g, st, B=B, seed=SEED_ABL[0], mode="event"),
                        C.cluster_bootstrap(kvals, km, Kt.EQID.to_numpy(), Kt.STID.to_numpy(), B=B, seed=SEED_ABL[1], mode="event"),
                        C.cluster_bootstrap(ovals, {"all": np.ones(len(yo), bool)}, Ot.EQID.to_numpy(), Ot.STID.to_numpy(), B=B,
                                            seed=SEED_ABL[2], mode="event")),
              "two_way": (R.two_way(dvals, len(y), g, st, B, SEED_ABL[3]),
                          R.two_way(kvals, len(yk), Kt.EQID.to_numpy(), Kt.STID.to_numpy(), B, SEED_ABL[4], masks=km, st_strata=seen),
                          None)}
        ents = [("dev_event_cv", "all", 0, "abl|ev", "base|ev", "all", dvals), ("dev_station_cv", "all", 0, "abl|st", "base|st", "all", dvals)]
        ents += [("kseq", mk, 1, "abl", "base", mk, kvals) for mk in km]
        ents += [("oth23", "all", 2, "abl", "base", "all", ovals)]
        for cond, grp, ix, ka, kb, mk, vals in ents:
            msk = km[mk] if cond == "kseq" else np.ones(len(vals[ka]), bool)
            if not msk.any():
                continue
            ra, rb = vals[ka][msk], vals[kb][msk]
            row = dict(period_s=T, arm="elev_to_cell05", best_config_id=ab["cb"], condition=cond, station_group=grp, n=int(msk.sum()),
                       rmse=R.rmse(ra), bias=float(np.mean(ra)), base_rmse=R.rmse(rb), d_rmse_vs_base=R.rmse(ra) - R.rmse(rb), B=B)
            for mode, trip in bt.items():
                o = trip[ix]
                if o is None:
                    continue
                row[f"d_rmse_ci_lo_{mode}"], row[f"d_rmse_ci_hi_{mode}"] = C.ci_nan(o[(ka, mk)][1] - o[(kb, mk)][1])
            abl_rows.append(row)
        L.log(f"T={T} ablation elev_to_cell05: evCV {R.rmse(dvals['abl|ev']):.4f} (base {R.rmse(dvals['base|ev']):.4f}) "
              f"stCV {R.rmse(dvals['abl|st']):.4f} (base {R.rmse(dvals['base|st']):.4f}) K-seq {R.rmse(kvals['abl']):.4f} "
              f"(base {R.rmse(kvals['base']):.4f})")
        # ---------------- predictions
        out = P[["WFID", "EQID", "STID", "part", "y"]].copy()
        for arm in ARMS:
            a_ = A[arm]
            for role in ROLES:
                m = a_["r"]["roles"][role]
                e = a_["r"]["ev"][m]
                s = pd.Series(np.nan, index=out.WFID)
                for col, ids, vals in (("ev", a_["dev"].WFID, e["event"]), ("st", a_["dev"].WFID, e["station"]),
                                       ("fit", a_["K"].WFID, e["kseq"]), ("fit", a_["O"].WFID, e["oth23"])):
                    c_ = f"{col}_{arm}_{role}"
                    if c_ not in out:
                        out[c_] = np.nan
                    pos = pd.Index(out.WFID).get_indexer(ids)
                    out.loc[out.index[pos], c_] = vals
        nd_ = len(y)
        out["ev_elev_to_cell05"] = np.concatenate([ab["ev"], np.full(len(out) - nd_, np.nan)])
        out["st_elev_to_cell05"] = np.concatenate([ab["st"], np.full(len(out) - nd_, np.nan)])
        out["fit_elev_to_cell05"] = np.concatenate([np.full(nd_, np.nan), ab["kseq"], ab["oth23"]])
        out.to_csv(C.PREDS / f"Q_T{T:g}{tag}.csv.gz", index=False)
        L.log(f"T={T} done {time.time() - tT:.1f}s")

    outs = []
    for name, rows in (("Q_tuning", tun_rows), ("Q_subset_metrics", met_rows), ("Q_subset_contrasts", con_rows),
                       ("Q_ablation", abl_rows), ("Q_ablation_tuning", abl_tun), ("Q_station_id", SID["acc"]),
                       ("Q_identifiability", SID["idf"]), ("Q_repro_checks", checks)):
        p = C.RES / f"{name}{tag}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        outs.append(p)
    M = pd.DataFrame(met_rows)
    L.log(M[M.role == "selected"][["period_s", "view", "model", "n_dev", "n_kseq", "event_cv_rmse", "station_cv_rmse",
                                   "locked_rmse_all", "gap", "gap_ci_lo", "gap_ci_hi"]].round(4).to_string())
    ck = pd.DataFrame(checks)
    nbad = int((~ck.ok & ck.blocking).sum())
    L.log(f"checks: {len(ck)} run, {nbad} blocking failed")
    C.write_stamp("s17_confounders" + tag, 0, t0, outs + [C.PREDS / f"Q_T{T:g}{tag}.csv.gz" for T in periods],
                  extra=dict(periods=periods, K=K, n_configs=n_configs, B=B, fit_units=round(units, 2), n_jobs=C.N_JOBS,
                             repro_failed=nbad))
    L.log(f"total {time.time() - t0:.1f}s; full-size-equivalent fit units {units:.1f}")


if __name__ == "__main__":
    main()
