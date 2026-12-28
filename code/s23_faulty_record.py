"""Sensitivity of the locked gap to one record with a faulty vertical channel (WFID 94103, station 213, M 4.8, R_hyp 138 km:
vertical PGA 0.63 g, horizontal PGA about 0.001 g; ln(V/H) = 5.5 at 0.1 s). Models and predictions are unchanged.
The two-way bootstrap, seeds and Holm adjustment are those of s14 (M_gap_holm), which is reproduced first.
Output: results/W_faulty_record.csv (arm = all / without_94103)."""
import numpy as np
import pandas as pd

import common as C
import s14_rev3_stats as S

WFID, B = 94103, 1000


def main():
    ref = pd.read_csv(C.RES / "M_gap_holm.csv").set_index("period_s")
    rows = []
    for T in C.PERIODS:
        m = ref.model[T]
        p = pd.read_csv(C.PREDS / f"A_T{T:g}.csv.gz", usecols=["WFID", "EQID", "STID", "part", "y", f"pred_{m}_s0"])
        p["r"] = p.y - p[f"pred_{m}_s0"]
        d, k = p[p.part == "dev"], p[p.part == "kseq"]
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        boot = lambda q, seed: C.cluster_bootstrap({"r": q.r.to_numpy()}, {"a": np.ones(len(q), bool)}, q.EQID.to_numpy(),
                                                   q.STID.to_numpy(), B=B, seed=seed, mode="two_way")[("r", "a")][1]
        bd = boot(d, S.GAP_SEED_DEV)
        for arm, q in (("all", k), ("without_94103", k[k.WFID != WFID])):
            g = boot(q, S.GAP_SEED_KSEQ) - bd
            lo, hi = C.ci_nan(g)
            p1, p2, _, _ = S.boot_p(g, B)
            rows.append(dict(arm=arm, period_s=T, model=m, n=len(q), rmse_locked=rms(q.r), rmse_cv=rms(d.r), bias_locked=q.r.mean(),
                             gap=rms(q.r) - rms(d.r), ci_lo=lo, ci_hi=hi, p_one_sided=p1, p_two_sided=p2))
    o = pd.DataFrame(rows)
    for a in o.arm.unique():
        i = o.arm == a
        o.loc[i, "holm_p_one_sided"], o.loc[i, "holm_p_two_sided"] = S.holm(o.p_one_sided[i]), S.holm(o.p_two_sided[i])
    a = o[o.arm == "all"].set_index("period_s")
    for x, y in (("gap", "gap_s0"), ("ci_lo", "ci_lo_two_way"), ("ci_hi", "ci_hi_two_way"), ("holm_p_one_sided",) * 2):
        assert np.allclose(a[x], ref[y], atol=1e-9), (x, a[x] - ref[y])
    print("published gap, CIs and Holm p-values reproduced")
    o.to_csv(C.RES / "W_faulty_record.csv", index=False)
    print(o.round(4).to_string())


if __name__ == "__main__":
    main()
