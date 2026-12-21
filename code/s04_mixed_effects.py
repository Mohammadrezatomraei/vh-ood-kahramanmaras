"""Item C: mixed-effects decomposition of selected-model residuals (exact REML, crossed event/station).

Datasets: dev grouped-CV out-of-fold residuals, locked K-seq residuals, other-2023 residuals.
Outputs tau, phiS2S, phiSS, phi, sigma and the fixed offset c; event and station terms; the
correlation of dev vs K-seq station terms at seen stations; and the "site-term-corrected"
locked prediction (dev-derived station terms dS2S added to locked predictions at seen stations).
Also runs the REML implementation checks (statsmodels agreement, synthetic recovery).
"""
import time

import numpy as np
import pandas as pd

import common as C
import mixed


def main():
    ap = C.parse_common_args(__doc__)
    a = ap.parse_args()
    periods, _, _, B, tag = C.resolve_args(a)
    t0 = time.time()
    L = C.Logger("s04_mixed_effects" + tag)
    df = C.load_data()
    sel = C.load_selected(tag)
    # implementation checks
    chk = mixed.check_against_statsmodels()
    val = pd.DataFrame([mixed.validate_synthetic(seed=s) for s in range(3 if a.smoke else 10)])
    val["statsmodels_max_abs_diff"] = chk["max_abs_diff"]
    o_val = C.RES / f"C_reml_validation{tag}.csv"; val.to_csv(o_val, index=False)
    L.log("statsmodels check", chk)
    vc_rows, st_rows, ev_rows, corr_rows, fix_rows = [], [], [], [], []
    for T in periods:
        P = C.load_A_preds(T, df, tag)
        models = [sel[T]] + (["LightGBM"] if sel[T] != "LightGBM" else [])
        for model in models:
            col = f"pred_{model}_s0"
            P["r"] = P.y - P[col]
            dec = {}
            for part, name in (("dev", "dev_grouped_oof"), ("kseq", "kseq_locked"), ("oth23", "oth23")):
                d = P[P.part == part]
                tt = time.time()
                D = mixed.decompose(d.r.to_numpy(), d.EQID.to_numpy(), d.STID.to_numpy())
                dec[part] = (d, D)
                vc_rows.append(dict(period_s=T, model=model, selected=model == sel[T], dataset=name, n=len(d),
                                    n_events=len(D["events"]), n_stations=len(D["stations"]), c=D["c"],
                                    tau=D["tau"], phi_s2s=D["phi_s2s"], phi_ss=D["phi_ss"], phi=D["phi"],
                                    sigma=D["sigma"], rmse_total=float(np.sqrt(np.mean(d.r ** 2))),
                                    converged=D["converged"], method="exact REML (crossed event+station)"))
                if model == sel[T]:
                    mag = d.groupby("EQID").Mag.first()
                    ev_rows.append(pd.DataFrame(dict(period_s=T, model=model, dataset=name, EQID=D["events"],
                                                     Mag=mag.loc[D["events"]].values, n=D["n_e"], dB=D["dB"])))
                    st_rows.append(pd.DataFrame(dict(period_s=T, model=model, dataset=name, STID=D["stations"],
                                                     n=D["n_s"], dS2S=D["dS2S"])))
                L.log(f"T={T} {model} {name}: n={len(d)} tau={D['tau']:.3f} phiS2S={D['phi_s2s']:.3f} "
                      f"phiSS={D['phi_ss']:.3f} c={D['c']:+.3f} ({time.time() - tt:.1f}s)")
            # dev vs K-seq station terms at common stations
            sd = pd.DataFrame(dict(STID=dec["dev"][1]["stations"], dS_dev=dec["dev"][1]["dS2S"], n_dev=dec["dev"][1]["n_s"]))
            sk = pd.DataFrame(dict(STID=dec["kseq"][1]["stations"], dS_k=dec["kseq"][1]["dS2S"], n_k=dec["kseq"][1]["n_s"]))
            mm = sd.merge(sk, on="STID")
            for thr in (1, 3, 10):
                q = mm[(mm.n_dev >= thr) & (mm.n_k >= thr)]
                corr_rows.append(dict(period_s=T, model=model, min_records=thr, n_stations=len(q),
                                      pearson_r=float(np.corrcoef(q.dS_dev, q.dS_k)[0, 1]) if len(q) > 2 else np.nan,
                                      slope=float(np.polyfit(q.dS_dev, q.dS_k, 1)[0]) if len(q) > 2 else np.nan))
            # site-term-corrected locked prediction
            dk = dec["kseq"][0].merge(sd, on="STID", how="left")
            corr = dk.dS_dev.fillna(0.0).to_numpy()
            r0 = dk.r.to_numpy()
            r1 = r0 - corr
            for grp, m in (("all", np.ones(len(dk), bool)), ("seen_pre2023", dk.seen_station.to_numpy()),
                           ("unseen_pre2023", ~dk.seen_station.to_numpy())):
                for thr in (1, 5, 20):
                    mk = m & ((dk.n_dev.fillna(0).to_numpy() >= thr) | ~dk.seen_station.to_numpy())
                    if grp != "seen_pre2023" and thr > 1:  # thresholds only meaningful for seen stations
                        continue
                    if mk.sum() == 0:
                        continue
                    b0, rm0 = C.event_bootstrap(r0[mk], dk.EQID.to_numpy()[mk], B=B, seed=31)
                    b1, rm1 = C.event_bootstrap(r1[mk], dk.EQID.to_numpy()[mk], B=B, seed=31)
                    fix_rows.append(dict(period_s=T, model=model, station_group=grp, min_dev_records=thr,
                                         n=int(mk.sum()), rmse_before=float(np.sqrt(np.mean(r0[mk] ** 2))),
                                         rmse_after=float(np.sqrt(np.mean(r1[mk] ** 2))),
                                         bias_before=float(r0[mk].mean()), bias_after=float(r1[mk].mean()),
                                         delta_rmse=float(np.sqrt(np.mean(r1[mk] ** 2)) - np.sqrt(np.mean(r0[mk] ** 2))),
                                         delta_rmse_ci_lo=C.ci(rm1 - rm0)[0], delta_rmse_ci_hi=C.ci(rm1 - rm0)[1]))
    outs = []
    for name, obj in (("C_variance_components", pd.DataFrame(vc_rows)), ("C_event_terms", pd.concat(ev_rows)),
                      ("C_site_terms", pd.concat(st_rows)), ("C_site_term_correlation", pd.DataFrame(corr_rows)),
                      ("C_site_correction", pd.DataFrame(fix_rows))):
        p = C.RES / f"{name}{tag}.csv"
        obj.to_csv(p, index=False)
        outs.append(p)
    L.log(pd.DataFrame(fix_rows).round(4).to_string())
    L.log(pd.DataFrame(corr_rows).round(3).to_string())
    C.write_stamp("s04_mixed_effects" + tag, 0, t0, outs + [o_val], extra=dict(periods=periods))
    L.log(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
