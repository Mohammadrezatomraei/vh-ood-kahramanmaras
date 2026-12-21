"""Common utilities: data loading, partition, targets, features, models, metrics, stamps.

All experiment steps import from here so that partition/target/feature definitions are
identical everywhere. Raw data are read-only.

Verified facts (evidence/software_manifest.md):
  * TargetDataPeriodes.csv holds linear H/V = Sa_Geo/Sa_UD  ->  y(T) = ln(V/H) = -ln(value)
  * partition: dev = UTC year <= 2022; K-seq = 2023 & AllClusterIdx in {391, 394};
    other-2023 = remaining 2023 records
  * usable-period rule: record used at T iff T <= Usable_Period_(s)
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# SMD-TR v3 (DesignSafe PRJ-3950) folder containing "Metadata/" and "Intensity Measures/"; set SMDTR_DIR to override
RAW = Path(os.environ.get("SMDTR_DIR", "C:/Mohammadreza/Ostim/Ahmet_Hca/strongmotion_turkey/PRJ-3950v3_archive/PRJ-3950v3"))
CODE = Path(__file__).resolve().parent
WS = CODE.parent
RES = WS / "results"
LOGS = RES / "logs"
STAMPS = RES / "stamps"
CACHE = RES / "cache"
PREDS = RES / "preds"
for _d in (RES, LOGS, STAMPS, CACHE, PREDS):
    _d.mkdir(parents=True, exist_ok=True)

OQ_PYTHON = WS.parents[1] / ".venvs" / "openquake" / "Scripts" / "python.exe"

PERIODS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
SEEDS = [0, 1, 2]
KSEQ_CLUSTERS = {391: "Pazarcik_Mw7.8_cluster391", 394: "Elbistan_Mw7.7_cluster394"}
CORE = ["Mag", "Depth", "Rhyp", "Vs30", "Stat_Elevation"]
# richer predictors (sensitivity only), native missing handling (NaN); SoF/Slope categorical codes
RICH_EXTRA = ["RJB", "Rrup", "Ztor", "SoF_code", "f0", "Z1", "Slope_code", "Vs30_Flag"]
RICH = CORE + RICH_EXTRA
RICH_CATEGORICAL = ["SoF_code", "Slope_code"]
MODELS = ["RidgePhysics", "XGBoost", "LightGBM", "CatBoost"]
GBDT = ["XGBoost", "LightGBM", "CatBoost"]
N_JOBS = int(os.environ.get("VH_NJOBS", "8"))

# bin edges identical to source/serious_2023_residual_diagnostics.csv (reverse-engineered:
# distance = Rhyp, right-inclusive; magnitude/Vs30 left-closed; Vs30 'missing' = metadata Vs30 <= 0)
DIST_BINS = ([-1, 20, 50, 100, 200, 1e9], ["<=20", "20-50", "50-100", "100-200", ">200"])
MAG_BINS = ([0, 4, 5, 6, 7, 10], ["<4", "4-5", "5-6", "6-7", ">=7"])
VS30_BINS = ([0, 300, 500, 760, 1e9], ["<300", "300-500", "500-760", ">760"])


def tcol(T: float) -> str:
    """Target column name, e.g. 0.1 -> T0_100s, 10 -> T10_000s."""
    i = int(T)
    return "T%d_%03ds" % (i, int(round((T - i) * 1000)))


def ycol(T: float) -> str:
    return "y_%g" % T


def _num(s):
    v = pd.to_numeric(s, errors="coerce").astype(float)
    return v.where(v != -999)


def load_data(use_cache: bool = True) -> pd.DataFrame:
    """One row per record (38,504) with partition, targets y_T = ln(V/H), predictors, metadata."""
    cache = CACHE / "data.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    md = pd.read_csv(RAW / "Metadata/Metadata.csv", low_memory=False, encoding="utf-8-sig")
    inp = pd.read_csv(RAW / "Intensity Measures/Inputdata.csv", encoding="utf-8-sig")
    tgt = pd.read_csv(RAW / "Intensity Measures/TargetDataPeriodes.csv", encoding="utf-8-sig")
    assert inp.WFID.is_unique and tgt.WFID.is_unique and md.WFID.is_unique
    df = inp.merge(tgt[["WFID", "EQID"] + [tcol(T) for T in PERIODS]], on="WFID", how="inner", validate="1:1")
    m = md.set_index("WFID").loc[df.WFID].reset_index()
    assert (m.EQID.values == df.EQID.values).all()
    t = pd.to_datetime(m.UTC_Time, utc=True, errors="coerce")
    df["year"] = t.dt.year.values
    df["UTC_Time"] = m.UTC_Time.values
    df["AllClusterIdx"] = m.AllClusterIdx.values
    df["MainshockClusterIdx"] = m.MainshockClusterIdx.values
    df["Aftershock_Flag"] = m.Aftershock_Flag.values
    ks = (df.year == 2023) & df.AllClusterIdx.isin(list(KSEQ_CLUSTERS))
    df["part"] = np.where(df.year <= 2022, "dev", np.where(ks, "kseq", "oth23"))
    # targets
    for T in PERIODS:
        df[ycol(T)] = -np.log(df[tcol(T)].astype(float))
    df["Usable_Period"] = m["Usable_Period_(s)"].astype(float).values
    # metadata predictors / context
    df["Repi"] = m["Repi_(km)"].astype(float).values
    for a, b in [("RJB", "RJB_(km)"), ("Rrup", "Rrup_(km)"), ("Rx", "Rxx_(km)"), ("Ry", "Ryy_(km)"),
                 ("Ztor", "Ztor_(km)"), ("RW", "RW_(km)"), ("RDL", "RDL_(km)"), ("Dip", "Dip_P1"),
                 ("Rake", "Rake_P1"), ("f0", "f0_(Hz)"), ("Z1", "Z1_(m)")]:
        df[a] = _num(m[b]).values
    df["SoF"] = m.SoF.values
    df["SoF_code"] = m.SoF.map({"SS": 0, "NM": 1, "RV": 2}).astype(float).values
    df["Slope"] = m.Slope.values
    df["Slope_code"] = m.Slope.map({"S0": 0, "S1": 1, "S3": 3, "S4": 4, "T0": 5}).astype(float).values
    df["Vs30_Flag"] = m.Vs30_Flag.astype(float).values
    v = m["Vs30_(m/s)"].astype(float)
    df["Vs30_meta"] = v.where(v > 0).values
    df["Mag_Type"] = m.Mag_Type.values
    df["EQ_Lat"], df["EQ_Lon"] = m.EQ_Lat.values, m.EQ_Lon.values
    df["Stat_Lat"], df["Stat_Lon"] = m.Stat_Latitude.values, m.Stat_Longitude.values
    seen = set(df.loc[df.part == "dev", "STID"])
    df["seen_station"] = df.STID.isin(seen)
    df["mainshock"] = df.MainshockClusterIdx > 0
    df["dist_bin"] = pd.cut(df.Rhyp, DIST_BINS[0], labels=DIST_BINS[1], right=True).astype(str)
    df["mag_bin"] = pd.cut(df.Mag, MAG_BINS[0], labels=MAG_BINS[1], right=False).astype(str)
    vb = pd.cut(df.Vs30_meta, VS30_BINS[0], labels=VS30_BINS[1], right=False).astype(object)
    df["vs30_bin"] = vb.where(df.Vs30_meta.notna(), "missing").astype(str)
    df.to_pickle(cache)
    return df


def usable(df: pd.DataFrame, T: float, factor: float = 1.0) -> pd.Series:
    """Usable-period rule (factor=1) or stricter rule T <= factor * Usable_Period."""
    return (df.Usable_Period * factor >= T - 1e-12) & df[ycol(T)].notna()


def subset(df, T, part, factor=1.0):
    return df[(df.part == part) & usable(df, T, factor)]


# ------------------------------------------------------------------ features
H_FIX = 6.0  # km, fixed pseudo-depth of the ridge distance term


def ridge_features(X: pd.DataFrame) -> np.ndarray:
    """Physics-informed design matrix (before standardisation)."""
    M = X["Mag"].to_numpy(float)
    R = X["Rhyp"].to_numpy(float)
    lnR = np.log(np.sqrt(R ** 2 + H_FIX ** 2))
    cols = [M, (M - 6.0) ** 2, lnR, R, M * lnR, np.log(X["Vs30"].to_numpy(float)),
            X["Depth"].to_numpy(float), X["Stat_Elevation"].to_numpy(float)]
    return np.column_stack(cols)


RIDGE_FEATURE_NAMES = ["M", "(M-6)^2", "ln sqrt(R^2+h^2)", "R", "M*lnR", "ln Vs30", "Depth", "Elevation"]


# ------------------------------------------------------------------ models
def sample_configs(model: str, n: int, seed: int) -> list[dict]:
    """Random-search configurations (log-uniform where appropriate)."""
    rng = np.random.default_rng(seed)
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    out = []
    for _ in range(n):
        if model == "RidgePhysics":
            c = dict(alpha=lu(1e-3, 1e3))
        elif model == "LightGBM":
            c = dict(num_leaves=int(rng.integers(8, 128)), learning_rate=lu(0.01, 0.1),
                     n_estimators=int(rng.integers(200, 1501)), min_child_samples=int(rng.integers(10, 151)),
                     subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.6, 1.0)),
                     reg_lambda=lu(1e-3, 10.0))
        elif model == "XGBoost":
            c = dict(max_depth=int(rng.integers(3, 11)), learning_rate=lu(0.01, 0.1),
                     n_estimators=int(rng.integers(200, 1501)), min_child_weight=lu(1.0, 30.0),
                     subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.6, 1.0)),
                     reg_lambda=lu(1e-2, 10.0))
        elif model == "CatBoost":
            c = dict(depth=int(rng.integers(4, 9)), learning_rate=lu(0.02, 0.2),
                     iterations=int(rng.integers(300, 1201)), l2_leaf_reg=lu(1.0, 10.0))
        else:
            raise ValueError(model)
        out.append(c)
    return out


class RidgePhysics:
    """Standardised physics-informed ridge regression."""

    def __init__(self, alpha=1.0, **_):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.alpha = alpha
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y):
        self.pipe.fit(ridge_features(X), y)
        return self

    def predict(self, X):
        return self.pipe.predict(ridge_features(X))


def make_model(model: str, params: dict, seed: int, n_jobs: int = 1, categorical=None, objective=None):
    if model == "RidgePhysics":
        return RidgePhysics(**params)
    if model == "LightGBM":
        import lightgbm as lgb
        kw = dict(params)
        if objective is not None:
            kw.update(objective)
        return lgb.LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=n_jobs, verbose=-1, **kw)
    if model == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(tree_method="hist", random_state=seed, n_jobs=n_jobs, **params)
    if model == "CatBoost":
        import catboost as cb
        return cb.CatBoostRegressor(random_seed=seed, thread_count=n_jobs, verbose=0,
                                    allow_writing_files=False, **params)
    raise ValueError(model)


def fit_predict(model, params, seed, Xtr, ytr, Xte_list, n_jobs=1, categorical=None, objective=None):
    """Fit on (Xtr, ytr), return list of predictions for each X in Xte_list."""
    m = make_model(model, params, seed, n_jobs=n_jobs, objective=objective)
    if model == "LightGBM" and categorical:
        m.fit(Xtr, ytr, categorical_feature=[c for c in categorical if c in Xtr.columns])
    else:
        m.fit(Xtr, ytr)
    return [np.asarray(m.predict(X), float) for X in Xte_list], m


# ------------------------------------------------------------------ metrics
def metrics(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    r = y - p
    n = len(r)
    if n == 0:
        return dict(n=0, bias=np.nan, rmse=np.nan, mae=np.nan, r2=np.nan)
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=n, bias=float(r.mean()), rmse=float(np.sqrt(np.mean(r ** 2))),
                mae=float(np.mean(np.abs(r))), r2=float(1 - np.sum(r ** 2) / ss) if ss > 0 else np.nan)


def event_bootstrap(resid, groups, B=1000, seed=0):
    """Event-level bootstrap: returns (bias_b, rmse_b) arrays of length B (resampling events)."""
    resid = np.asarray(resid, float)
    codes, inv = np.unique(np.asarray(groups), return_inverse=True)
    E = len(codes)
    s1 = np.bincount(inv, weights=resid, minlength=E)
    s2 = np.bincount(inv, weights=resid ** 2, minlength=E)
    nn = np.bincount(inv, minlength=E).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, E, size=(B, E))
    S1, S2, N = s1[idx].sum(1), s2[idx].sum(1), nn[idx].sum(1)
    return S1 / N, np.sqrt(S2 / N)


def ci(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


# ------------------------------------------------------------------ round 2: multi-way cluster bootstrap
def cluster_bootstrap(values, masks, events, stations, B=1000, seed=0, mode="two_way", st_strata=None, chunk=50):
    """Cluster bootstrap of weighted means over crossed (event x station) data.

    values : dict name -> 1-D array (n,) (e.g. residuals of several arms on the SAME records, or 0/1
             coverage indicators); masks : dict name -> boolean (n,) record subsets.
    mode   : 'event'   resample events (records weighted by event multiplicity)
             'station' resample stations (weighted by station multiplicity)
             'two_way' pigeonhole bootstrap (McCullagh 2000; Owen 2007): events and stations
                       resampled independently, record weight = event mult. x station mult.
    st_strata : optional (n,) labels; stations are resampled WITHIN each stratum (e.g. seen /
             unseen), which keeps the number of stations per group fixed.
    Returns dict (value_name, mask_name) -> (mean_b, rms_b), arrays of length B (NaN where the
    replicate has zero weight in the mask)."""
    names_v, names_m = list(values), list(masks)
    n = len(next(iter(values.values())))
    eu, ei = np.unique(np.asarray(events), return_inverse=True)
    su, si = np.unique(np.asarray(stations), return_inverse=True)
    E, S = len(eu), len(su)
    if st_strata is not None:
        lab = pd.Series(np.asarray(st_strata)).groupby(si).first().to_numpy()
        strata = [np.flatnonzero(lab == g) for g in pd.unique(lab)]
    else:
        strata = [np.arange(S)]
    # design: columns = (value, mask) -> x*mask, x^2*mask, mask
    X1, X2, M0, keys = [], [], [], []
    for v in names_v:
        x = np.asarray(values[v], float)
        for mm in names_m:
            mk = np.asarray(masks[mm], bool) & np.isfinite(x)
            X1.append(np.where(mk, x, 0.0)); X2.append(np.where(mk, x * x, 0.0)); M0.append(mk.astype(float))
            keys.append((v, mm))
    X1, X2, M0 = np.column_stack(X1), np.column_stack(X2), np.column_stack(M0)
    rng = np.random.default_rng(seed)
    S0b, S1b, S2b = (np.zeros((B, len(keys))) for _ in range(3))
    for c0 in range(0, B, chunk):
        cb = min(chunk, B - c0)
        W = np.ones((cb, n))
        if mode in ("event", "two_way"):
            we = np.stack([np.bincount(rng.integers(0, E, E), minlength=E) for _ in range(cb)]).astype(float)
            W *= we[:, ei]
        if mode in ("station", "two_way"):
            ws = np.zeros((cb, S))
            for b in range(cb):
                for st_ in strata:
                    ws[b] += np.bincount(st_[rng.integers(0, len(st_), len(st_))], minlength=S)
            W *= ws[:, si]
        S0b[c0:c0 + cb], S1b[c0:c0 + cb], S2b[c0:c0 + cb] = W @ M0, W @ X1, W @ X2
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_b, rms_b = S1b / S0b, np.sqrt(S2b / S0b)
    for j, k in enumerate(keys):
        out[k] = (mean_b[:, j], rms_b[:, j])
    return out


def ci_nan(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan, np.nan
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


# ------------------------------------------------------------------ CV helpers
def grouped_folds(groups, k=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def station_folds(stations, k=5):
    """GroupKFold(k) by station (round 2, referee item 1a)."""
    return grouped_folds(stations, k)


def double_folds(events, stations, k=5):
    """2-D block design (round 2, item 1b): event fold id (the s01 GroupKFold by EQID) and station fold
    id (GroupKFold by STID) per record. Cell (i, j) = records with event fold i and station fold j."""
    fe, fs = np.full(len(events), -1), np.full(len(stations), -1)
    for i, (_, va) in enumerate(grouped_folds(events, k)):
        fe[va] = i
    for j, (_, va) in enumerate(grouped_folds(stations, k)):
        fs[va] = j
    return fe, fs


def random_folds(n, k=5, seed=0):
    from sklearn.model_selection import KFold
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n)))


# ------------------------------------------------------------------ provenance / stamps
def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(CODE.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def provenance() -> dict:
    return dict(code_sha=code_hash(), python=sys.version.split()[0], host=platform.node(),
                time=time.strftime("%Y-%m-%dT%H:%M:%S"))


def write_stamp(step: str, rc: int, t0: float, outputs: list, extra: dict | None = None):
    rows = {}
    for o in outputs:
        p = Path(o)
        if p.exists() and p.suffix in (".csv", ".gz"):
            try:
                rows[p.name] = int(len(pd.read_csv(p)))
            except Exception:
                rows[p.name] = None
        else:
            rows[p.name] = None if not p.exists() else "exists"
    d = dict(step=step, rc=rc, duration_s=round(time.time() - t0, 1), outputs=[str(Path(o).relative_to(WS))
             if str(o).startswith(str(WS)) else str(o) for o in outputs], n_rows=rows, **provenance())
    if extra:
        d.update(extra)
    (STAMPS / f"{step}.done").write_text(json.dumps(d, indent=2))
    return d


class Logger:
    def __init__(self, step):
        self.f = open(LOGS / f"{step}.log", "a", encoding="utf-8")
        self.log(f"=== {step} start {provenance()}")

    def log(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def parse_common_args(desc):
    import argparse
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 periods, 2 configs, 1 seed, subsample")
    ap.add_argument("--preflight", action="store_true",
                    help="pre-flight: full data, periods 1 s and 10 s, 4 configs, seeds 0-1, B=200")
    ap.add_argument("--periods", default=None, help="comma list, overrides default")
    ap.add_argument("--n-configs", type=int, default=25)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    return ap


def resolve_args(a):
    if a.smoke:
        periods = [1.0, 5.0]
        n_configs, seeds, boot = 2, [0], 100
    elif getattr(a, "preflight", False):
        periods = [1.0, 10.0]
        n_configs, seeds, boot = 4, [0, 1], 200
    else:
        periods, n_configs, seeds, boot = PERIODS, a.n_configs, SEEDS, a.boot
    if a.periods:
        periods = [float(x) for x in a.periods.split(",")]
    if a.seeds:
        seeds = [int(x) for x in a.seeds.split(",")]
    tag = "_smoke" if a.smoke else ("_preflight" if getattr(a, "preflight", False) else "")
    return periods, n_configs, seeds, boot, tag


def smoke_subsample(df, frac=0.25, seed=0):
    """Event-level subsample of dev for smoke tests (locked/other-2023 kept whole)."""
    ev = df.loc[df.part == "dev", "EQID"].unique()
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(ev, size=int(len(ev) * frac), replace=False))
    return df[(df.part != "dev") | df.EQID.isin(keep)].copy()


# ------------------------------------------------------------------ step-A artefacts
def load_selected(tag=""):
    p = RES / f"A_selected{tag}.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}: run s01_reproduce first")
    s = pd.read_csv(p)
    return {float(r.period_s): r.selected_model for r in s.itertuples()}


def load_best_configs(tag=""):
    return json.loads((RES / f"A_best_configs{tag}.json").read_text())


def load_A_preds(T, df, tag=""):
    """Step-A predictions for period T joined with record attributes.
    pred_{model}_s{seed}: grouped-CV OOF on dev rows, refit-on-dev prediction on kseq/oth23 rows."""
    p = pd.read_csv(PREDS / f"A_T{T:g}{tag}.csv.gz")
    cols = ["WFID", "Mag", "Depth", "Rhyp", "Repi", "RJB", "Rrup", "Vs30", "Vs30_Flag", "Stat_Elevation",
            "seen_station", "mainshock", "AllClusterIdx", "EQ_Lat", "EQ_Lon", "Stat_Lat", "Stat_Lon", "UTC_Time"]
    return p.merge(df[cols], on="WFID", how="left", validate="1:1")
