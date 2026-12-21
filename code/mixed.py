"""Crossed random-effects decomposition of residuals:  r_es = c + dB_e + dS2S_s + dWS_es.

Method (documented for the paper): exact restricted maximum likelihood (REML) for a linear
mixed model with one fixed intercept and two crossed random effects (event, station):
    r = c 1 + Zb b + Zs s + e,  b ~ N(0, tau^2 I), s ~ N(0, phiS2S^2 I), e ~ N(0, phiSS^2 I).
With gamma_b = tau^2/phiSS^2, gamma_s = phiS2S^2/phiSS^2 and M = G^-1 + Z'Z, the REML criterion
is evaluated with the matrix-determinant lemma and Woodbury identity; because the event block of
M is diagonal, M is handled through the Schur complement on the (small) station block, which makes
the evaluation exact and fast. phiSS^2 and c are profiled out; (log gamma_b, log gamma_s) are
optimised with Nelder-Mead. Random-effect estimates are the BLUPs M^-1 Z'(r - c).
`check_against_statsmodels` compares with statsmodels MixedLM (crossed variance components)
on a small synthetic data set; `validate_synthetic` checks parameter recovery.
"""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


class _Crossed:
    def __init__(self, r, ev, st):
        self.r = np.asarray(r, float)
        self.ue, self.ie = np.unique(np.asarray(ev), return_inverse=True)
        self.us, self.is_ = np.unique(np.asarray(st), return_inverse=True)
        self.n = len(self.r)
        self.ne = np.bincount(self.ie).astype(float)
        self.ns = np.bincount(self.is_).astype(float)
        N = sp.coo_matrix((np.ones(self.n), (self.ie, self.is_)), shape=(len(self.ue), len(self.us))).tocsr()
        N.sum_duplicates()
        self.N = N

    def Zt(self, x):
        return np.bincount(self.ie, weights=x, minlength=len(self.ue)), np.bincount(self.is_, weights=x, minlength=len(self.us))

    def factor(self, gb, gs):
        mbb = 1.0 / gb + self.ne
        D = sp.diags(1.0 / mbb)
        S = (sp.diags(1.0 / gs + self.ns) - self.N.T @ D @ self.N).toarray()
        cf = cho_factor(S, lower=True, check_finite=False)
        logdetM = np.sum(np.log(mbb)) + 2 * np.sum(np.log(np.diag(cf[0])))
        logdetG = len(self.ue) * np.log(gb) + len(self.us) * np.log(gs)
        return mbb, cf, logdetM + logdetG

    def Msolve(self, mbb, cf, vb, vs):
        us = cho_solve(cf, vs - self.N.T @ (vb / mbb), check_finite=False)
        ub = (vb - self.N @ us) / mbb
        return ub, us

    def Hinv_quad(self, mbb, cf, x, y):
        xb, xs = self.Zt(x)
        yb, ys = self.Zt(y)
        ub, us = self.Msolve(mbb, cf, yb, ys)
        return float(x @ y - (xb @ ub + xs @ us))

    def reml(self, theta):
        gb, gs = np.exp(theta)
        mbb, cf, logdetH = self.factor(gb, gs)
        one = np.ones(self.n)
        a11 = self.Hinv_quad(mbb, cf, one, one)
        c = self.Hinv_quad(mbb, cf, one, self.r) / a11
        e = self.r - c
        Q = self.Hinv_quad(mbb, cf, e, e)
        s2 = Q / (self.n - 1)
        return (self.n - 1) * np.log(s2) + logdetH + np.log(a11), c, s2, mbb, cf


def decompose(r, ev, st, return_model=False):
    """Crossed REML decomposition. return_model=True (round 2) additionally returns the fitted
    design object and theta = (log gamma_b, log gamma_s) so that SEs / CIs can be computed;
    the estimates themselves are unchanged."""
    m = _Crossed(r, ev, st)
    best = None
    for x0 in ([np.log(0.5), np.log(0.5)], [np.log(0.1), np.log(1.0)], [np.log(1.0), np.log(0.1)]):
        o = minimize(lambda t: m.reml(t)[0], x0, method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=2000))
        if best is None or o.fun < best.fun:
            best = o
    crit, c, s2, mbb, cf = m.reml(best.x)
    gb, gs = np.exp(best.x)
    e = m.r - c
    vb, vs = m.Zt(e)
    dB, dS = m.Msolve(mbb, cf, vb, vs)
    dWS = e - dB[m.ie] - dS[m.is_]
    tau2, s2s2, ss2 = gb * s2, gs * s2, s2
    out = dict(c=float(c), tau=np.sqrt(tau2), phi_s2s=np.sqrt(s2s2), phi_ss=np.sqrt(ss2),
               phi=np.sqrt(s2s2 + ss2), sigma=np.sqrt(tau2 + s2s2 + ss2), reml_crit=float(crit),
               converged=bool(best.success), n_iter=int(best.nit),
               events=m.ue, dB=dB, n_e=m.ne, stations=m.us, dS2S=dS, n_s=m.ns,
               dB_rec=dB[m.ie], dS2S_rec=dS[m.is_], dWS=dWS)
    if return_model:
        out.update(theta=np.asarray(best.x, float), s2=float(s2), _m=m)
    return out


# ---------------------------------------------------------------- round-2 additions (uncertainty)
def random_effect_se(D):
    """Conditional SEs (posterior SD given the variance parameters) of the event and station BLUPs:
    Var(u | r) = s2 * M^-1, M = G^-1 + Z'Z.  D = decompose(..., return_model=True)."""
    m, s2 = D["_m"], D["s2"]
    gb, gs = np.exp(D["theta"])
    mbb, cf, _ = m.factor(gb, gs)
    # station block of M^-1 = S^-1 (S = Schur complement)
    Sinv = cho_solve(cf, np.eye(len(m.us)), check_finite=False)
    var_s = np.diag(Sinv).copy()
    # event block: 1/mbb + (N_e/mbb_e) S^-1 (N_e/mbb_e)'
    U = (sp.diags(1.0 / mbb) @ m.N).toarray()  # (ne, ns)
    var_b = 1.0 / mbb + np.einsum("ij,jk,ik->i", U, Sinv, U)
    return np.sqrt(s2 * var_b), np.sqrt(s2 * var_s)


def _full_m2ll(m, eta):
    """Unprofiled REML criterion -2 l_R (up to a constant) at eta = (log tau^2, log phiS2S^2, log phiSS^2);
    c is profiled (GLS) as in REML."""
    l_t, l_s, l_e = eta
    gb, gs = np.exp(l_t - l_e), np.exp(l_s - l_e)
    mbb, cf, logdetH = m.factor(gb, gs)
    one = np.ones(m.n)
    a11 = m.Hinv_quad(mbb, cf, one, one)
    c = m.Hinv_quad(mbb, cf, one, m.r) / a11
    e = m.r - c
    Q = m.Hinv_quad(mbb, cf, e, e)
    return (m.n - 1) * l_e + logdetH + np.log(a11) + Q * np.exp(-l_e)


def wald_cov(D, h=1e-3):
    """Covariance of eta = (log tau^2, log phiS2S^2, log phiSS^2) from the observed REML information
    (central-difference Hessian of -l_R = f/2)."""
    m = D["_m"]
    eta0 = np.log([D["tau"] ** 2, D["phi_s2s"] ** 2, D["phi_ss"] ** 2])
    f = lambda e: _full_m2ll(m, e)
    H = np.zeros((3, 3))
    f0 = f(eta0)
    for i in range(3):
        for j in range(i, 3):
            ei, ej = np.eye(3)[i] * h, np.eye(3)[j] * h
            if i == j:
                H[i, i] = (f(eta0 + ei) - 2 * f0 + f(eta0 - ei)) / h ** 2
            else:
                H[i, j] = H[j, i] = (f(eta0 + ei + ej) - f(eta0 + ei - ej) - f(eta0 - ei + ej)
                                     + f(eta0 - ei - ej)) / (4 * h ** 2)
    info = H / 2.0
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.full((3, 3), np.nan)
    return eta0, cov


def wald_ci(D, z=1.959964):
    """Wald CIs (log-variance scale, back-transformed) for tau, phi_s2s, phi_ss."""
    eta0, cov = wald_cov(D)
    out = {}
    for k, name in enumerate(("tau", "phi_s2s", "phi_ss")):
        sd = np.sqrt(cov[k, k]) if np.isfinite(cov[k, k]) and cov[k, k] > 0 else np.nan
        out[name] = (float(np.exp((eta0[k] - z * sd) / 2)), float(np.exp((eta0[k] + z * sd) / 2)), float(sd))
    return out, eta0, cov


def _fit_fast(m, x0):
    """Warm-started L-BFGS-B refit of the profiled REML criterion (used only for bootstrap refits)."""
    o = minimize(lambda t: m.reml(t)[0], x0, method="L-BFGS-B",
                 options=dict(ftol=1e-10, gtol=1e-6, maxiter=200))
    crit, c, s2, _, _ = m.reml(o.x)
    gb, gs = np.exp(o.x)
    return np.sqrt(gb * s2), np.sqrt(gs * s2), np.sqrt(s2), float(c), bool(o.success), o.x


def parametric_bootstrap(D, B=200, seed=0):
    """Simulate r* = c + b* + s* + e* from the fitted crossed model on the SAME design and refit.
    Returns array (B, 4): tau, phi_s2s, phi_ss, c; plus number of failed refits."""
    m0 = D["_m"]
    rng = np.random.default_rng(seed)
    m = _Crossed(np.zeros(m0.n), m0.ue[m0.ie], m0.us[m0.is_])
    out, fail = np.full((B, 4), np.nan), 0
    for b in range(B):
        r = (D["c"] + rng.normal(0, D["tau"], len(m0.ue))[m0.ie] + rng.normal(0, D["phi_s2s"], len(m0.us))[m0.is_]
             + rng.normal(0, D["phi_ss"], m0.n))
        m.r = r
        t, s, e, c, ok, _ = _fit_fast(m, D["theta"])
        out[b] = (t, s, e, c)
        fail += int(not ok)
    return out, fail


class _CrossedX(_Crossed):
    """Crossed model with a fixed-effect design X (n x p) instead of the intercept only."""

    def __init__(self, r, ev, st, X):
        super().__init__(r, ev, st)
        self.X = np.asarray(X, float)

    def reml(self, theta):
        gb, gs = np.exp(theta)
        mbb, cf, logdetH = self.factor(gb, gs)
        X, p = self.X, self.X.shape[1]
        A = np.array([[self.Hinv_quad(mbb, cf, X[:, i], X[:, j]) for j in range(p)] for i in range(p)])
        bvec = np.array([self.Hinv_quad(mbb, cf, X[:, i], self.r) for i in range(p)])
        beta = np.linalg.solve(A, bvec)
        e = self.r - X @ beta
        Q = self.Hinv_quad(mbb, cf, e, e)
        s2 = Q / (self.n - p)
        sign, logdetA = np.linalg.slogdet(A)
        return (self.n - p) * np.log(s2) + logdetH + logdetA, beta, s2, A, (mbb, cf)


def decompose_fixed(r, ev, st, X, names=None):
    """REML for r = X beta + dB_e + dS2S_s + dWS_es (crossed event/station random effects).
    Returns beta, SE(beta) = sqrt(diag(s2 * (X'H^-1 X)^-1)), tau, phi_s2s, phi_ss.
    With X = ones(n, 1) this is the same model (and optimiser) as decompose()."""
    m = _CrossedX(r, ev, st, X)
    best = None
    for x0 in ([np.log(0.5), np.log(0.5)], [np.log(0.1), np.log(1.0)], [np.log(1.0), np.log(0.1)]):
        o = minimize(lambda t: m.reml(t)[0], x0, method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=2000))
        if best is None or o.fun < best.fun:
            best = o
    crit, beta, s2, A, _ = m.reml(best.x)
    gb, gs = np.exp(best.x)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A)))
    names = names or [f"x{i}" for i in range(m.X.shape[1])]
    return dict(beta=dict(zip(names, beta.tolist())), se=dict(zip(names, se.tolist())),
                tau=float(np.sqrt(gb * s2)), phi_s2s=float(np.sqrt(gs * s2)), phi_ss=float(np.sqrt(s2)),
                reml_crit=float(crit), converged=bool(best.success), n=int(m.n),
                n_events=len(m.ue), n_stations=len(m.us))


def check_fixed_against_statsmodels(seed=2):
    """Synthetic check of decompose_fixed (intercept + binary station-level covariate) vs statsmodels."""
    import pandas as pd
    import statsmodels.formula.api as smf
    r, ev, st = simulate(seed, n_ev=60, n_st=40, rec_per_ev=8)
    grp = (st % 5 == 0).astype(float)  # station-level binary covariate
    r = r + 0.2 * grp
    d = decompose_fixed(r, ev, st, np.column_stack([np.ones(len(r)), grp]), ["c", "g"])
    df = pd.DataFrame(dict(r=r, ev=ev, st=st, g=grp, one=1))
    md = smf.mixedlm("r ~ g", df, groups="one", re_formula="0",
                     vc_formula={"ev": "0 + C(ev)", "st": "0 + C(st)"})
    f = md.fit(reml=True, method="lbfgs")
    vc = dict(zip(md.exog_vc.names, f.vcomp))
    sm = dict(beta_g=float(f.fe_params["g"]), se_g=float(f.bse_fe["g"]), tau=np.sqrt(vc["ev"]),
              phi_s2s=np.sqrt(vc["st"]), phi_ss=np.sqrt(f.scale))
    ours = dict(beta_g=d["beta"]["g"], se_g=d["se"]["g"], tau=d["tau"], phi_s2s=d["phi_s2s"], phi_ss=d["phi_ss"])
    return dict(statsmodels=sm, ours=ours, max_abs_diff=float(max(abs(sm[k] - ours[k]) for k in sm)))


def simulate(seed=0, n_ev=400, n_st=150, rec_per_ev=12, tau=0.15, s2s=0.25, ss=0.30, c=0.05):
    rng = np.random.default_rng(seed)
    ev = np.repeat(np.arange(n_ev), rec_per_ev)
    w = rng.gamma(1.0, 1.0, n_st)  # unbalanced station sampling
    st = rng.choice(n_st, size=len(ev), p=w / w.sum())
    r = c + rng.normal(0, tau, n_ev)[ev] + rng.normal(0, s2s, n_st)[st] + rng.normal(0, ss, len(ev))
    return r, ev, st


def validate_synthetic(seed=0, **kw):
    r, ev, st = simulate(seed, **kw)
    d = decompose(r, ev, st)
    t = (kw.get("tau", 0.15), kw.get("s2s", 0.25), kw.get("ss", 0.30))
    return dict(seed=seed, tau_true=t[0], tau_est=d["tau"], phi_s2s_true=t[1], phi_s2s_est=d["phi_s2s"],
                phi_ss_true=t[2], phi_ss_est=d["phi_ss"], converged=d["converged"])


def check_against_statsmodels(seed=1):
    """Small synthetic case: compare our REML with statsmodels MixedLM (crossed VCs, REML)."""
    import pandas as pd
    import statsmodels.formula.api as smf
    r, ev, st = simulate(seed, n_ev=60, n_st=40, rec_per_ev=8)
    d = decompose(r, ev, st)
    df = pd.DataFrame(dict(r=r, ev=ev, st=st, g=1))
    md = smf.mixedlm("r ~ 1", df, groups="g", re_formula="0",
                     vc_formula={"ev": "0 + C(ev)", "st": "0 + C(st)"})
    f = md.fit(reml=True, method="lbfgs")
    vc = dict(zip(md.exog_vc.names, f.vcomp))
    sm = dict(tau=np.sqrt(vc["ev"]), phi_s2s=np.sqrt(vc["st"]), phi_ss=np.sqrt(f.scale), c=float(f.fe_params.iloc[0]))
    ours = dict(tau=d["tau"], phi_s2s=d["phi_s2s"], phi_ss=d["phi_ss"], c=d["c"])
    maxdiff = max(abs(sm[k] - ours[k]) for k in sm)
    return dict(statsmodels=sm, ours=ours, max_abs_diff=float(maxdiff))


if __name__ == "__main__":
    import time
    t = time.time()
    print(check_against_statsmodels())
    for s in range(3):
        print(validate_synthetic(seed=s))
    print(validate_synthetic(seed=6, n_ev=200, n_st=300, rec_per_ev=25, tau=0.1, s2s=0.3, ss=0.25))
    print("%.1fs" % (time.time() - t))
