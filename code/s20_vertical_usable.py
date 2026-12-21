"""Sensitivity of the generalization gap to the vertical-component usable period.

SMD-TR's Usable_Period equals 0.8 / max(horizontal low-cut frequency) for most records, so it does
not reflect the vertical (UD) low-cut. This script re-scores the stored predictions of the CV-selected
model (earthquake-grouped CV out-of-fold on dev, frozen model on the locked set; no refitting) after
also requiring T <= 0.8 / f_UD, and reports the gap with and without that extra condition.
Output: results/S20_vertical_usable.csv
"""
import numpy as np
import pandas as pd

import common as c

md = pd.read_csv(c.RAW / "Metadata/Metadata.csv", low_memory=False, encoding="utf-8-sig").set_index("WFID")
fcol = ["Comp1_Low-cut_Freq_(Hz)", "Comp2_Low-cut_Freq_(Hz)", "Comp3_Low-cut_Freq_(Hz)"]
lc = md[fcol].replace(-999, np.nan)
tv = (0.8 / lc[fcol[2]]).rename("Tv")
th = (0.8 / lc[fcol[:2]].max(axis=1)).rename("Th")
sel = c.load_selected()
print(sel)

rows = []
for T in c.PERIODS:
    fam = sel[T]
    p = pd.read_csv(c.PREDS / f"A_T{T:g}.csv.gz")
    p = p.join(tv, on="WFID")
    seeds = [k for k in p.columns if k.startswith(f"pred_{fam}_s")]
    pred = p[seeds].mean(axis=1)
    r = p.y - pred
    ok = (p.Tv >= T - 1e-9) | p.Tv.isna()
    for tag, m in [("all", np.ones(len(p), bool)), ("vertical_ok", ok.values)]:
        rd = r[(p.part == "dev") & m]
        rl = r[(p.part == "kseq") & m]
        cv, lk = np.sqrt((rd ** 2).mean()), np.sqrt((rl ** 2).mean())
        rows.append(dict(T=T, model=fam, subset=tag, n_dev=len(rd), n_lock=len(rl),
                         rmse_cv=cv, rmse_lock=lk, gap=lk - cv))
out = pd.DataFrame(rows)
out.to_csv(c.RES / "S20_vertical_usable.csv", index=False)
print(out.round(4).to_string())
print("share of records whose Usable_Period is within 0.05 s of 0.8/max(f_horizontal):",
      round(float((abs(md["Usable_Period_(s)"] - th) < 0.051).mean()), 3))
