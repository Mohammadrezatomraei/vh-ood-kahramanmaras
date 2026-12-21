"""Empirical V/H GMM evaluation with OpenQuake hazardlib (item B, engine part).

Runs ONLY in the OpenQuake virtual environment:
    .venvs/openquake/Scripts/python.exe code/oq_vh.py verify  --out results/B_oq_verification.csv
    .venvs/openquake/Scripts/python.exe code/oq_vh.py predict --ctx results/cache/B_gmm_context.csv \
        --out results/cache/B_gmm_predictions.csv [--periods 0.1,1]

`verify` reproduces OpenQuake's own published verification tables (downloaded from the
oq-engine v3.26.2 repository, openquake/hazardlib/tests/gsim/data, into code/oq_verif_data/)
with the same tolerances used by the OpenQuake unit tests.
`predict` computes ln(V/H) mean, total/inter/intra sigma per record x period x model.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from openquake.hazardlib import contexts  # noqa: E402
from openquake.hazardlib.imt import from_string  # noqa: E402
from openquake.hazardlib.gsim.bozorgnia_campbell_2016_vh import BozorgniaCampbell2016VH  # noqa: E402
from openquake.hazardlib.gsim.stewart_2016_vh import StewartEtAl2016VH  # noqa: E402
from openquake.hazardlib.gsim.gulerce_abrahamson_2011 import GulerceAbrahamson2011  # noqa: E402
from openquake.hazardlib.gsim.zafarani_2018 import ZafaraniEtAl2018VHratio  # noqa: E402

CODE = Path(__file__).resolve().parent
VERIF = CODE / "oq_verif_data"

# Model label -> (constructor, max period in its coefficient table)
MODELS = {
    "BC16": (lambda: BozorgniaCampbell2016VH(), 10.0),
    "SBSA16": (lambda: StewartEtAl2016VH(), 10.0),
    # GA11 needs a horizontal model for PGA on rock (Vs30=1100); AS08 as in the original paper
    "GA11": (lambda: GulerceAbrahamson2011(gmpe_name="AbrahamsonSilva2008"), 10.0),
    "ZEA18": (lambda: ZafaraniEtAl2018VHratio(), 4.0),
}

# file, model, kwargs, tolerance (%) -- tolerances copied from the OpenQuake unit tests
VERIF_CASES = [
    ("BC15b_GLOBAL_MEAN.csv", "BC16", 0.1),
    ("BC15b_GLOBAL_STD_TOTAL.csv", "BC16", 0.1),
    ("SBSA15b_CAL_PERIOD_MEAN.csv", "SBSA16", 0.5),
    ("SBSA15b_CAL_PERIOD_TOTAL_STD.csv", "SBSA16", 0.1),
    ("GA11_Fig_7_8_MEAN.csv", "GA11", 4.0),
    ("GA11_Fig_9_10_MEAN.csv", "GA11", 0.5),
    ("Za18_MEAN_SS_V_H.csv", "ZEA18", 0.1),
    ("Za18_MEAN_T_V_H.csv", "ZEA18", 0.1),
    ("Za18_STD_TOT_SS_V_H.csv", "ZEA18", 0.1),
]


def _imt_name(col):
    c = col.strip().lower()
    if c in ("pga", "pgv"):
        return c.upper()
    return "SA(%s)" % float(c)


def compute(gsim, ctx_df, imt_names):
    """Return mean, sig, tau, phi arrays of shape (M, N) for a context DataFrame."""
    cmaker = contexts.simple_cmaker([gsim], imt_names)
    n = len(ctx_df)
    ctx = cmaker.new_ctx(n)
    for col in ctx_df.columns:
        if col in ctx.dtype.names:
            ctx[col] = ctx_df[col].to_numpy()
    ctx["sids"] = np.arange(n)
    ctx["rup_id"] = 0
    # split_by_mag=False: all GSIMs used here are vectorised over magnitude; verified identical
    # (max abs diff 0.0) to the default per-magnitude split on 3,000 SMD-TR contexts, ~1000x faster
    out = cmaker.get_mean_stds([ctx], split_by_mag=False)  # (4, G, M, N)
    return out[0, 0], out[1, 0], out[2, 0], out[3, 0]


def verify(out_csv):
    rows = []
    for fname, model, tol in VERIF_CASES:
        df = pd.read_csv(VERIF / fname)
        rt = str(df["result_type"].iloc[0])
        imt_cols = list(df.columns[list(df.columns).index("damping") + 1:])
        ren = {}
        for c in df.columns:
            for p in ("rup_", "dist_", "site_"):
                if c.startswith(p):
                    ren[c] = c[len(p):]
        cdf = df[list(ren)].rename(columns=ren)
        if "vs30measured" in cdf:
            cdf["vs30measured"] = cdf["vs30measured"].astype(bool)
        gsim = MODELS[model][0]()
        names = [_imt_name(c) for c in imt_cols]
        mean, sig, tau, phi = compute(gsim, cdf, names)
        for j, (c, nm) in enumerate(zip(imt_cols, names)):
            exp_ = df[c].to_numpy(float)
            calc = np.exp(mean[j]) if rt == "MEAN" else sig[j]
            ok = np.isfinite(exp_)
            disc = 100 * np.abs(calc[ok] - exp_[ok]) / np.abs(exp_[ok])
            rows.append(dict(model=model, file=fname, result_type=rt, imt=nm, n_cases=int(ok.sum()),
                             max_discrepancy_pct=float(disc.max()), mean_discrepancy_pct=float(disc.mean()),
                             tolerance_pct=tol, passed=bool(disc.max() <= tol)))
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    summ = res.groupby(["model", "file"]).agg(n_imt=("imt", "size"), max_disc=("max_discrepancy_pct", "max"),
                                              tol=("tolerance_pct", "first"), passed=("passed", "all"))
    print(summ.to_string())
    print("ALL_PASSED", bool(res.passed.all()))
    return bool(res.passed.all())


def predict(ctx_csv, out_csv, periods, models):
    cdf = pd.read_csv(ctx_csv)
    cdf["vs30measured"] = cdf["vs30measured"].astype(bool)
    vs = cdf["vs30"].to_numpy(float)
    # NGA-West2 global default basin depths (CY14 z1pt0 in m; CB14 z2pt5 in km), non-Japan branch
    c1, c2 = 571.0 ** 4, 1360.0 ** 4
    cdf["z1pt0"] = np.exp((-7.15 / 4.0) * np.log((vs ** 4 + c1) / (c2 + c1)))
    cdf["z2pt5"] = np.exp(7.089 - 1.144 * np.log(vs))
    out = []
    for model in models:
        ctor, tmax = MODELS[model]
        gsim = ctor()
        ps = [p for p in periods if p <= tmax + 1e-9]
        if not ps:
            continue
        t0 = time.time()
        mean, sig, tau, phi = compute(gsim, cdf, ["SA(%s)" % p for p in ps])
        for j, p in enumerate(ps):
            out.append(pd.DataFrame(dict(WFID=cdf["WFID"].to_numpy(), model=model, period_s=p,
                                         ln_vh_pred=mean[j], sigma=sig[j], tau=tau[j], phi=phi[j])))
        print(model, "periods", ps, "n", len(cdf), "%.1fs" % (time.time() - t0), flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(out_csv, index=False)
    print("rows", len(res), "nonfinite", int((~np.isfinite(res.ln_vh_pred)).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["verify", "predict"])
    ap.add_argument("--ctx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--periods", default="0.1,0.2,0.5,1,2,5,10")
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    if a.mode == "verify":
        ok = verify(a.out)
        sys.exit(0 if ok else 3)
    else:
        predict(a.ctx, a.out, [float(x) for x in a.periods.split(",")], a.models.split(","))
