"""Item F: spatial structure of locked-test residuals (selected model, seed 0).

Within-event residuals come from the exact-REML crossed decomposition of the K-seq residuals
(dWS + dS2S = r - c - dB). Per station: mean within-event residual (lon, lat, n).
Global Moran's I with inverse-distance weights truncated at 50 km and 100 km (row-standardised),
999 permutations, for all stations and stations with >= 3 records. Residual vs RJB for each
mainshock (EQID with MainshockClusterIdx > 0). Mainshock epicentres saved.
"""
import time

import numpy as np
import pandas as pd

import common as C
import mixed

CUTOFFS = (50.0, 100.0)


def haversine(lat, lon):
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    d = np.sin((la - la.T) / 2) ** 2 + np.cos(la) * np.cos(la.T) * np.sin((lo - lo.T) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def morans_i(x, D, cutoff, n_perm=999, seed=0):
    W = np.where((D > 0) & (D <= cutoff), 1.0 / np.maximum(D, 1e-3), 0.0)
    has = W.sum(1) > 0
    x, W = x[has], W[np.ix_(has, has)]
    rs = W.sum(1, keepdims=True)
    rs[rs == 0] = 1
    W = W / rs
    n = len(x)
    if n < 5:
        return np.nan, np.nan, n, np.nan
    z = x - x.mean()
    I = (n / W.sum()) * (z @ W @ z) / (z @ z)
    rng = np.random.default_rng(seed)
    perm = np.array([(lambda zz: (n / W.sum()) * (zz @ W @ zz) / (zz @ zz))(rng.permutation(z)) for _ in range(n_perm)])
    p = (1 + np.sum(perm >= I)) / (n_perm + 1)
    return float(I), float(p), n, float(-1 / (n - 1))


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s07_spatial" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    st_rows, mi_rows, ms_rows = [], [], []
    n_perm = 199 if a.smoke else 999
    for T in periods:
        P = C.load_A_preds(T, df, tag)
        m = sel[T]
        k = P[P.part == "kseq"].copy()
        k["r"] = k.y - k[f"pred_{m}_s0"]
        D = mixed.decompose(k.r.to_numpy(), k.EQID.to_numpy(), k.STID.to_numpy())
        k["dB"] = D["dB_rec"]
        k["r_within"] = k.r - D["c"] - k.dB
        g = k.groupby("STID").agg(lon=("Stat_Lon", "first"), lat=("Stat_Lat", "first"), n=("r", "size"),
                                  mean_within=("r_within", "mean"), mean_total=("r", "mean"),
                                  seen=("seen_station", "first")).reset_index()
        g.insert(0, "period_s", T)
        g.insert(1, "model", m)
        st_rows.append(g)
        for minn in (1, 3):
            gg = g[g.n >= minn]
            Dm = haversine(gg.lat.to_numpy(), gg.lon.to_numpy())
            for cut in CUTOFFS:
                for var in ("mean_within", "mean_total"):
                    I, p, n, EI = morans_i(gg[var].to_numpy(), Dm, cut, n_perm=n_perm)
                    if not np.isfinite(I):  # fewer than 5 stations with neighbours: not estimable
                        L.log(f"T={T} Moran skipped (n={n}) cutoff={cut} min_records={minn}")
                        continue
                    mi_rows.append(dict(period_s=T, model=m, variable=var, min_records=minn, cutoff_km=cut,
                                        n_stations=n, morans_I=I, expected_I=EI, p_perm=p, n_perm=n_perm))
        ms = k[k.mainshock].copy()
        ms["cluster"] = ms.AllClusterIdx.map(C.KSEQ_CLUSTERS)
        ms_rows.append(ms[["EQID", "cluster", "Mag", "WFID", "STID", "RJB", "Rrup", "Rhyp", "Stat_Lon", "Stat_Lat",
                           "seen_station", "r", "r_within"]].assign(period_s=T, model=m))
        L.log(f"T={T} ({m}) stations={len(g)}; Moran:", [(r["cutoff_km"], r["min_records"], r["variable"],
                                                         round(r["morans_I"], 3), r["p_perm"]) for r in mi_rows[-8:]])
    ep = df[df.mainshock & (df.part == "kseq")].groupby("EQID").agg(
        Mag=("Mag", "first"), EQ_Lat=("EQ_Lat", "first"), EQ_Lon=("EQ_Lon", "first"), Depth=("Depth", "first"),
        UTC_Time=("UTC_Time", "first"), AllClusterIdx=("AllClusterIdx", "first"), n_records=("WFID", "size")).reset_index()
    ep["cluster"] = ep.AllClusterIdx.map(C.KSEQ_CLUSTERS)
    outs = []
    for name, obj in (("F_station_residuals", pd.concat(st_rows)), ("F_morans_I", pd.DataFrame(mi_rows)),
                      ("F_mainshock_residuals", pd.concat(ms_rows)), ("F_mainshock_epicentres", ep)):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    L.log(pd.DataFrame(mi_rows).round(4).to_string())
    L.log(ep.to_string())
    C.write_stamp("s07_spatial" + tag, 0, t0, outs, extra=dict(periods=periods, cutoffs=CUTOFFS))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
