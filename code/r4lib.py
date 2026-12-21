"""Round-4 shared helpers (s15-s18): candidate grids that are subsets of s01's random search, generic parallel
fit runner, per-unit checkpoints, seeded grouped folds, two-way gap bootstrap, Holm. No experiment logic here.
"""
from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import delayed

import common as C


def rmse(x) -> float:
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="mergesort")
    m = len(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def boot_p(rep):
    """One-sided (H0: value <= 0) and two-sided percentile p-values, (1 + #) / (B + 1) (as s14)."""
    rep = np.asarray(rep, float)
    rep = rep[np.isfinite(rep)]
    nb = len(rep)
    p1 = (1 + np.sum(rep <= 0)) / (nb + 1)
    p2 = min(1.0, 2 * min(1 + np.sum(rep <= 0), 1 + np.sum(rep >= 0)) / (nb + 1))
    return float(p1), float(p2), nb


# ------------------------------------------------------------------ candidate grids (subsets of s01's search)
def s01_seed(model: str, T: float) -> int:
    return 1000 + int(T * 100) + C.MODELS.index(model)  # identical expression to s01_reproduce.py


def s01_candidates(model: str, T: float, n_configs: int) -> list[dict]:
    return C.sample_configs(model, n_configs, seed=s01_seed(model, T))


def grid(model: str, T: float, n_configs: int, K: int, include: int | None = None) -> list[int]:
    """Indices (s01 config ids) of the reduced grid: the first K s01 candidates, or, with `include`, the s01
    candidate `include` plus the first K-1 others (so the grid always contains it)."""
    K = min(K, n_configs)
    if include is None:
        return list(range(K))
    others = [i for i in range(n_configs) if i != include][:K - 1]
    return sorted([include] + others)


def tuning_log(tag: str) -> pd.DataFrame:
    t = pd.read_csv(C.RES / f"A_tuning_log{tag}.csv")
    t["period_s"] = t.period_s.astype(float)
    return t


def s01_best_id(tun: pd.DataFrame, T: float, model: str) -> int:
    q = tun[np.isclose(tun.period_s, T) & (tun.model == model)]
    return int(q.config_id.iloc[int(np.argmin(q.cv_rmse_grouped.to_numpy()))])


def check_candidates(tun, T, model, n_configs, cids):
    """Regenerated candidate parameters must equal the s01 tuning-log parameters (string identity)."""
    cfgs = s01_candidates(model, T, n_configs)
    q = tun[np.isclose(tun.period_s, T) & (tun.model == model)].set_index("config_id")
    bad = [c for c in cids if c not in q.index or q.loc[c, "params"] != json.dumps(cfgs[c])]
    return cfgs, bad


# ------------------------------------------------------------------ generic fitting
def _fit(model, params, seed, Xtr, ytr, Xte_list):
    ps, _ = C.fit_predict(model, params, seed, Xtr, ytr, Xte_list, n_jobs=1)
    return ps


# XGBoost 'hist' with row subsampling depends on the thread count (verified on the smoke data: n_jobs 1/2/8 differ from
# 4 by up to 0.4 ln units per record; LightGBM and CatBoost are thread-count invariant). s01 refitted its locked models
# with VH_NJOBS threads: 4 in the full and the current smoke run, 8 in the pre-flight run (results/logs/s01_reproduce*.log).
# Full-dev refits here use the SAME thread count as the s01 run of that tag, independent of VH_NJOBS, so identical
# configurations reproduce s01's locked predictions bit for bit. CV fold fits use 1 thread, as in s01/s09.
S01_REFIT_THREADS = {"": 4, "_smoke": 4, "_preflight": 8}


def refit_threads(tag: str) -> int:
    return int(os.environ.get("VH_REFIT_THREADS", S01_REFIT_THREADS.get(tag, 4)))


def refit(model, params, seed, X, y, Xte_list, threads):
    ps, _ = C.fit_predict(model, params, seed, X, y, Xte_list, n_jobs=threads)
    return ps


def run_jobs(par, jobs):
    """jobs: list of (model, params, seed, Xtr, ytr, [Xte...]) -> list of prediction lists (n_jobs=1 per fit)."""
    if not jobs:
        return []
    return par(delayed(_fit)(*j) for j in jobs)


def oof_from(X, y, model, params, seed, folds, par, extra=None):
    """Pooled OOF over `folds` (list of (tr, te) index arrays into X); returns oof (nan where untested)."""
    jobs = [(model, params, seed, X.iloc[tr], y[tr], [X.iloc[te]]) for tr, te in folds]
    outs = run_jobs(par, jobs)
    o = np.full(len(y), np.nan)
    for (tr, te), (p,) in zip(folds, outs):
        o[te] = p
    return o


def tune_many(par, model, cfgs, cids, X, y, folds, seed=0):
    """OOF for every candidate cid over `folds` in one parallel batch. Returns {cid: oof}."""
    tasks = [(c, k) for c in cids for k in range(len(folds))]
    outs = run_jobs(par, [(model, cfgs[c], seed, X.iloc[folds[k][0]], y[folds[k][0]], [X.iloc[folds[k][1]]])
                          for c, k in tasks])
    res = {c: np.full(len(y), np.nan) for c in cids}
    for (c, k), (p,) in zip(tasks, outs):
        res[c][folds[k][1]] = p
    return res


def pooled_rmse(y, oof):
    m = np.isfinite(oof)
    return rmse(y[m] - oof[m])


# ------------------------------------------------------------------ folds
def seeded_group_folds(groups, k=5, seed=0):
    """Seeded random group-to-fold assignment, balanced in records: groups in a random order, each to the
    currently lightest fold (GroupKFold assigns in size order deterministically). Returns list of (tr, te)."""
    groups = np.asarray(groups)
    u, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    order = np.random.default_rng(seed).permutation(len(u))
    load = np.zeros(k)
    fold_of = np.empty(len(u), int)
    for gi in order:
        f = int(np.argmin(load))
        fold_of[gi] = f
        load[f] += sizes[gi]
    rec = fold_of[inv]
    return [(np.flatnonzero(rec != f), np.flatnonzero(rec == f)) for f in range(k)]


def fold_ids(folds, n):
    f = np.full(n, -1)
    for i, (_, te) in enumerate(folds):
        f[te] = i
    return f


# ------------------------------------------------------------------ bootstrap helpers
def two_way(values, n, ev, st, B, seed, masks=None, st_strata=None):
    masks = masks or {"all": np.ones(n, bool)}
    return C.cluster_bootstrap(values, masks, ev, st, B=B, seed=seed, mode="two_way", st_strata=st_strata)


def ci_row(prefix, reps):
    lo, hi = C.ci_nan(reps)
    return {f"{prefix}_ci_lo": lo, f"{prefix}_ci_hi": hi}


# ------------------------------------------------------------------ checkpoints
def ckpt(dirpath, name, sig, fn, L=None):
    """Return fn() result, cached in dirpath/name.pkl under signature `sig` (atomic write)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / f"{name}.pkl"
    if p.exists():
        try:
            saved = pickle.loads(p.read_bytes())
            if saved.get("sig") == sig:
                if L:
                    L.log(f"  {name}: restored from checkpoint")
                return saved["val"]
        except Exception:
            pass
    t0 = time.time()
    val = fn()
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(dict(sig=sig, val=val)))
    os.replace(tmp, p)
    if L:
        L.log(f"  {name}: computed in {time.time() - t0:.1f}s (checkpoint saved)")
    return val


def code_sig(step_file) -> str:
    """Hash of the step file + r4lib + common: a code change invalidates that step's checkpoints."""
    import hashlib
    from pathlib import Path
    h = hashlib.sha256()
    for f in (Path(step_file), C.CODE / "r4lib.py", C.CODE / "common.py"):
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:12]


def size_units(n_train, n_ref=31321):
    """Full-size-equivalent fit units (for runtime estimates)."""
    return n_train / n_ref
