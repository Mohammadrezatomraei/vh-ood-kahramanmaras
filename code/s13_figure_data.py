"""Round 2, referee item 16: data for the map, residual-trend and spectra figures (pgfplots reads the CSVs).

  L_map_events      K-seq earthquakes (lat, lon, M, depth, time, mainshock flag, n records)
  L_map_stations    K-seq stations per period: seen/unseen, proxy Vs30 flag, n, station-mean total and
                    within-event residual of the selected model (from s07 F_station_residuals)
  L_residual_trends binned between-event terms dB vs M (dev OOF, K-seq, other-2023; s04 C_event_terms) and
                    within-event residuals r - c - dB vs Rhyp and Vs30 by dataset and station group (mean, SE, n)
  L_residual_points record-level within-event residuals (K-seq all; dev random 3,000 per period) and event terms
  L_spectra         observed ln(V/H) at all SMD-TR periods for the 3 smallest-RJB records of each mainshock
                    (usable range flagged), ML predictions at the 7 model periods (selected model and
                    LightGBM, seed 0), BC16 / SBSA16 / GA11 / ZEA18 on a dense period grid (OpenQuake, same
                    context rules as s03), 2/3 rule and TBDY-2018 (T_B = 0.3 / 0.5 / 0.8 s)
No basemap and no rupture traces are produced (not available locally; see notes/eksik-kod-teklifi-tur2.md).
"""
import subprocess
import time

import numpy as np
import pandas as pd

import common as C
from s03_empirical_vh import GMMS, build_context
from s12_gmm_domain import TB_GRID, tbdy_vh

DENSE = [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]
R_BINS = [0, 10, 20, 50, 100, 200, 400, 1e9]
V_BINS = [0, 300, 400, 500, 760, 1e9]
M_BINS = [2.5, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0]


def binned(d, x, edges, val, keys):
    d = d.copy()
    d["bin"] = pd.cut(d[x], edges, right=False)
    g = d.groupby(keys + ["bin"], observed=True)
    out = g.agg(n=(val, "size"), mean=(val, "mean"), sd=(val, "std"), x_median=(x, "median")).reset_index()
    out["se"] = out["sd"] / np.sqrt(out["n"])
    out["bin_lo"] = out["bin"].map(lambda b: b.left).astype(float)
    out["bin_hi"] = out["bin"].map(lambda b: b.right).astype(float)
    return out.drop(columns="bin").assign(x=x, value=val)


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s13_figure_data" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    k = df[df.part == "kseq"]
    # ---- map
    ev = k.groupby("EQID").agg(EQ_Lat=("EQ_Lat", "first"), EQ_Lon=("EQ_Lon", "first"), Mag=("Mag", "first"),
                               Mag_Type=("Mag_Type", "first"), Depth=("Depth", "first"), UTC_Time=("UTC_Time", "first"),
                               mainshock=("mainshock", "first"), AllClusterIdx=("AllClusterIdx", "first"),
                               n_records=("WFID", "size")).reset_index()
    fs = pd.read_csv(C.RES / f"F_station_residuals{tag}.csv")
    stf = k.groupby("STID").agg(Vs30_Flag=("Vs30_Flag", "first"), Vs30=("Vs30", "first")).reset_index()
    ms = fs.merge(stf, on="STID", how="left")
    ms["proxy_vs30"] = ms.Vs30_Flag == 4
    # ---- residual trends (selected model; s04 event terms and variance components, s01 predictions)
    et = pd.read_csv(C.RES / f"C_event_terms{tag}.csv")
    vc = pd.read_csv(C.RES / f"C_variance_components{tag}.csv")
    trend, pts = [], []
    et_sel = et.merge(pd.DataFrame(dict(period_s=list(sel), model=list(sel.values()))), on=["period_s", "model"])
    trend.append(binned(et_sel, "Mag", M_BINS, "dB", ["period_s", "model", "dataset"]))
    pts.append(et_sel.assign(kind="event_term").rename(columns={"dB": "value", "Mag": "x"})[
        ["period_s", "model", "dataset", "kind", "EQID", "x", "value", "n"]])
    rng = np.random.default_rng(0)
    for T in periods:
        m = sel[T]
        P = C.load_A_preds(T, df, tag)
        P["r"] = P.y - P[f"pred_{m}_s0"]
        for part, name in (("dev", "dev_grouped_oof"), ("kseq", "kseq_locked"), ("oth23", "oth23")):
            d = P[P.part == part].copy()
            c = vc[(vc.period_s == T) & (vc.model == m) & (vc.dataset == name)].c
            e = et[(et.period_s == T) & (et.model == m) & (et.dataset == name)][["EQID", "dB"]]
            if c.empty or e.empty:
                continue
            d = d.merge(e, on="EQID", how="left")
            d["r_within"] = d.r - float(c.iloc[0]) - d.dB
            d["station_group"] = np.where(d.seen_station, "seen_pre2023", "unseen_pre2023")
            d["dataset"], d["period_s"], d["model"] = name, T, m
            for x, edges in (("Rhyp", R_BINS), ("Vs30", V_BINS)):
                trend.append(binned(d, x, edges, "r_within", ["period_s", "model", "dataset", "station_group"]))
            dd = d if part != "dev" else d.iloc[rng.choice(len(d), size=min(3000, len(d)), replace=False)]
            pts.append(dd.assign(kind="within_event")[["period_s", "model", "dataset", "kind", "WFID", "EQID", "STID",
                                                        "station_group", "Rhyp", "Vs30", "Mag", "r_within"]])
    # ---- spectra for near-fault mainshock records
    tgt = pd.read_csv(C.RAW / "Intensity Measures/TargetDataPeriodes.csv", encoding="utf-8-sig")
    pcols = [c for c in tgt.columns if c.startswith("T") and c.endswith("s")]
    pv = np.array([int(c[1:].split("_")[0]) + int(c.split("_")[1][:3]) / 1000 for c in pcols])
    kk = k[k.mainshock & (k.Usable_Period >= 2.0)].copy()
    kk["dist"] = kk.RJB.fillna(kk.Repi)
    pick = kk.sort_values("dist").groupby("EQID").head(3)
    spec = []
    obs = tgt.set_index("WFID").loc[pick.WFID, pcols]
    for _, r in pick.iterrows():
        o = obs.loc[r.WFID].to_numpy(float)
        spec.append(pd.DataFrame(dict(WFID=r.WFID, EQID=r.EQID, STID=r.STID, Mag=r.Mag, dist_km=r.dist, source="observed",
                                      period_s=pv, ln_vh=-np.log(o), usable=pv <= r.Usable_Period + 1e-12)))
        for T in periods:
            P = C.load_A_preds(T, df, tag).set_index("WFID")
            if r.WFID in P.index:
                for mdl in dict.fromkeys([sel[T], "LightGBM"]):
                    spec.append(pd.DataFrame(dict(WFID=[r.WFID], EQID=r.EQID, STID=r.STID, Mag=r.Mag, dist_km=r.dist,
                                                  source=f"ML_{mdl}{'_selected' if mdl == sel[T] else ''}", period_s=[T],
                                                  ln_vh=[float(P.loc[r.WFID, f'pred_{mdl}_s0'])], usable=True)))
        for TB in TB_GRID:
            spec.append(pd.DataFrame(dict(WFID=r.WFID, EQID=r.EQID, STID=r.STID, Mag=r.Mag, dist_km=r.dist,
                                          source=f"TBDY2018_TB{TB:g}", period_s=DENSE,
                                          ln_vh=[np.log(tbdy_vh(t, TB)) if np.isfinite(tbdy_vh(t, TB)) else np.nan for t in DENSE],
                                          usable=True)))
        spec.append(pd.DataFrame(dict(WFID=r.WFID, EQID=r.EQID, STID=r.STID, Mag=r.Mag, dist_km=r.dist, source="two_thirds_rule",
                                      period_s=DENSE, ln_vh=np.log(2 / 3), usable=True)))
    ctx, _ = build_context(df[df.WFID.isin(pick.WFID)])
    cpath, ppath = C.CACHE / f"L_spectra_context{tag}.csv", C.CACHE / f"L_spectra_gmm{tag}.csv"
    ctx.to_csv(cpath, index=False)
    rr = subprocess.run([str(C.OQ_PYTHON), str(C.CODE / "oq_vh.py"), "predict", "--ctx", str(cpath), "--out", str(ppath),
                         "--periods", ",".join("%g" % p for p in DENSE), "--models", ",".join(GMMS)],
                        capture_output=True, text=True)
    L.log(rr.stdout[-1500:], rr.stderr[-1500:] if rr.returncode else "")
    if rr.returncode != 0:
        raise SystemExit(f"OpenQuake predict FAILED rc={rr.returncode}")
    gp = pd.read_csv(ppath).merge(pick[["WFID", "EQID", "STID", "Mag", "dist"]], on="WFID")
    spec.append(pd.DataFrame(dict(WFID=gp.WFID, EQID=gp.EQID, STID=gp.STID, Mag=gp.Mag, dist_km=gp["dist"],
                                  source="GMM_" + gp.model, period_s=gp.period_s, ln_vh=gp.ln_vh_pred, usable=True,
                                  sigma=gp.sigma)))
    outs = []
    for name, obj in (("L_map_events", ev), ("L_map_stations", ms), ("L_residual_trends", pd.concat(trend, ignore_index=True)),
                      ("L_residual_points", pd.concat(pts, ignore_index=True)), ("L_spectra", pd.concat(spec, ignore_index=True))):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    L.log(pick[["WFID", "EQID", "STID", "Mag", "dist", "Usable_Period"]].to_string())
    C.write_stamp("s13_figure_data" + tag, 0, t0, outs, extra=dict(periods=periods, dense_periods=DENSE))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
