"""Estimators for the causal ladder: influence functions, equivalent human sample size, PPI gain,
multi-group IRT/CFA invariance, causal mediation, persona-intervention contrasts."""
import numpy as np, pandas as pd
from scipy import optimize, stats
from numpy.polynomial.hermite_e import hermegauss

EPS_E = 1e-5      # floor for B^2/sigma^2 (n_eq cap 100,000)


# ------------------------------------------------------------------ basic influence functions
def if_mean(y):
    y = np.asarray(y, float)
    return y.mean(), y - y.mean()


def if_dm(y, t):
    """Difference in means E[y|t=1]-E[y|t=0]; returns estimate and per-unit influence function."""
    y = np.asarray(y, float); t = np.asarray(t, float)
    p = t.mean()
    m1 = y[t == 1].mean(); m0 = y[t == 0].mean()
    psi = t / p * (y - m1) - (1 - t) / (1 - p) * (y - m0)
    return m1 - m0, psi


def if_dm_group(y, t, gmask):
    """Subgroup difference in means and its influence function on the full sample."""
    y = np.asarray(y, float); t = np.asarray(t, float); gm = np.asarray(gmask, bool)
    pi = gm.mean()
    yg, tg = y[gm], t[gm]
    p = tg.mean()
    m1 = yg[tg == 1].mean(); m0 = yg[tg == 0].mean()
    psi = np.zeros_like(y)
    psi[gm] = (tg / p * (yg - m1) - (1 - tg) / (1 - p) * (yg - m0)) / pi
    return m1 - m0, psi


def if_corr(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    zx = (x - x.mean()) / x.std(); zz = (z - z.mean()) / z.std()
    r = np.mean(zx * zz)
    psi = zx * zz - r / 2 * (zx ** 2 + zz ** 2)
    return r, psi


def ols_if(y, X):
    """OLS coefficients and per-unit influence functions (n x k)."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    XtX = X.T @ X / len(y)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ b
    Ainv = np.linalg.inv(XtX)
    psi = (X * e[:, None]) @ Ainv.T
    return b, psi


def se_from_if(psi):
    psi = np.asarray(psi, float)
    return psi.std(ddof=1) / np.sqrt(len(psi))


def rho_ppi(psi_h, psi_s):
    a = np.asarray(psi_h, float); b = np.asarray(psi_s, float)
    ok = np.isfinite(a) & np.isfinite(b)
    # Treat numerically constant influence functions (e.g. OLS residuals of a constant answer) as undefined
    if ok.sum() < 10 or a[ok].std() <= 1e-9 * max(1.0, np.abs(a[ok]).max()) or b[ok].std() <= 1e-9 * max(1.0, np.abs(b[ok]).max()):
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def neq_row(theta_h, se_h, n_h, theta_s, se_s):
    sigma2 = n_h * se_h ** 2
    B2 = (theta_s - theta_h) ** 2 - se_h ** 2 - se_s ** 2
    e = max(B2 / sigma2, 0.0) if sigma2 > 0 else np.nan
    neq = min(sigma2 / B2, 1e5) if B2 > 0 else 1e5
    return dict(sigma2=sigma2, B2=B2, e=e, n_eq=neq)


def rung_neq(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]
    m = np.mean(np.maximum(e, 0))
    return min(1 / m, 1e5) if m > 0 else 1e5


# ------------------------------------------------------------------ multi-group 2PL (binary items)
GH_X, GH_W = hermegauss(31)
GH_W = GH_W / GH_W.sum()


def _patterns(Y):
    Y = np.asarray(Y, int)
    pats, counts = np.unique(Y, axis=0, return_counts=True)
    return pats, counts


def _ll_2pl(a, c, mu, sd, pats, counts):
    th = mu + sd * GH_X                                         # Q
    eta = th[:, None] * a[None, :] + c[None, :]                 # Q x J
    lp1 = -np.logaddexp(0, -eta); lp0 = -np.logaddexp(0, eta)
    L = pats @ lp1.T + (1 - pats) @ lp0.T                       # P x Q
    m = L.max(1, keepdims=True)
    lik = np.log((np.exp(L - m) * GH_W[None, :]).sum(1)) + m[:, 0]
    return float((counts * lik).sum())


def fit_mg_2pl(Ys, level):
    """Ys: list of (n_g x J) binary arrays. level: 'configural' | 'metric' | 'scalar'.
    Group 0 latent N(0,1). Returns dict(ll, k, params)."""
    G = len(Ys); J = Ys[0].shape[1]
    data = [_patterns(Y) for Y in Ys]

    def unpack(x):
        i = 0
        if level == 'configural':
            a = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
            c = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
            mu = [0.0] * G; sd = [1.0] * G
        elif level == 'metric':
            a0 = x[i:i + J]; i += J
            c = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
            a = [a0] * G
            mu = [0.0] * G
            sd = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]; i += G - 1
        else:
            a0 = x[i:i + J]; i += J
            c0 = x[i:i + J]; i += J
            a = [a0] * G; c = [c0] * G
            mu = [0.0] + [x[i + g] for g in range(G - 1)]; i += G - 1
            sd = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]; i += G - 1
        return a, c, mu, sd

    if level == 'configural':
        x0 = np.r_[np.ones(G * J), np.zeros(G * J)]
    elif level == 'metric':
        x0 = np.r_[np.ones(J), np.zeros(G * J), np.zeros(G - 1)]
    else:
        x0 = np.r_[np.ones(J), np.zeros(J), np.zeros(G - 1), np.zeros(G - 1)]

    def nll(x):
        a, c, mu, sd = unpack(x)
        a = [np.clip(ai, -15, 15) for ai in a]
        return -sum(_ll_2pl(a[g], c[g], mu[g], sd[g], *data[g]) for g in range(G))
    best = None
    for start in [x0, x0 * 1.5]:
        r = optimize.minimize(nll, start, method='L-BFGS-B', options=dict(maxiter=5000))
        if best is None or r.fun < best.fun:
            best = r
    a, c, mu, sd = unpack(best.x)
    a = [np.clip(ai, -15, 15) for ai in a]      # report the bounded parameters used in the likelihood
    return dict(ll=-best.fun, k=len(best.x), a=[list(map(float, ai)) for ai in a], c=[list(map(float, ci)) for ci in c],
                mu=[float(m) for m in mu], sd=[float(s) for s in sd], n=[len(Y) for Y in Ys], converged=bool(best.success))


# ------------------------------------------------------------------ multi-group one-factor linear CFA (ML)
def _cfa_parts(x, level, G, J):
    i = 0
    if level == 'configural':
        lam = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
        nu = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
        kap = [0.0] * G; phi = [1.0] * G
    elif level == 'metric':
        l0 = x[i:i + J]; i += J
        lam = [l0] * G
        nu = [x[i + g * J:i + (g + 1) * J] for g in range(G)]; i += G * J
        kap = [0.0] * G
        phi = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]; i += G - 1
    else:
        l0 = x[i:i + J]; i += J
        n0 = x[i:i + J]; i += J
        lam = [l0] * G; nu = [n0] * G
        kap = [0.0] + [x[i + g] for g in range(G - 1)]; i += G - 1
        phi = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]; i += G - 1
    th = [np.exp(x[i + g * J:i + (g + 1) * J]) for g in range(G)]
    return lam, nu, kap, phi, th


def _ml_disc(S, m, n, Sig, mu):
    p = len(m)
    try:
        sgn, ld = np.linalg.slogdet(Sig)
        if sgn <= 0:
            return 1e10
        Si = np.linalg.inv(Sig)
    except np.linalg.LinAlgError:
        return 1e10
    sgnS, ldS = np.linalg.slogdet(S)
    d = m - mu
    return n * (ld + np.trace(S @ Si) - ldS - p + d @ Si @ d)


def fit_mg_cfa(Xs, level):
    """Xs: list of (n_g x J) arrays (complete cases). Returns chi2, df, CFI, RMSEA, loadings."""
    G = len(Xs); J = Xs[0].shape[1]
    Ss = [np.cov(X, rowvar=False, bias=True) for X in Xs]
    ms = [X.mean(0) for X in Xs]
    ns = [len(X) for X in Xs]

    def obj(x):
        lam, nu, kap, phi, th = _cfa_parts(x, level, G, J)
        f = 0.0
        for g in range(G):
            Sig = phi[g] * np.outer(lam[g], lam[g]) + np.diag(th[g])
            mu = nu[g] + lam[g] * kap[g]
            f += _ml_disc(Ss[g], ms[g], ns[g], Sig, mu)
        return f
    sd0 = np.sqrt(np.mean([np.diag(S) for S in Ss], 0))
    m0 = np.mean(ms, 0)
    lv = sd0 * 0.6
    tv = np.log(np.maximum((sd0 ** 2) * 0.6, 1e-3))
    if level == 'configural':
        x0 = np.r_[np.tile(lv, G), np.concatenate(ms), np.tile(tv, G)]
    elif level == 'metric':
        x0 = np.r_[lv, np.concatenate(ms), np.zeros(G - 1), np.tile(tv, G)]
    else:
        x0 = np.r_[lv, m0, np.zeros(G - 1), np.zeros(G - 1), np.tile(tv, G)]
    r = optimize.minimize(obj, x0, method='L-BFGS-B', options=dict(maxiter=20000))
    chi2 = float(r.fun)
    k = len(x0)
    df = G * (J * (J + 1) / 2 + J) - k
    # independence baseline: diagonal covariance, free means per group
    chi0 = sum(_ml_disc(Ss[g], ms[g], ns[g], np.diag(np.diag(Ss[g])), ms[g]) for g in range(G))
    df0 = G * (J * (J + 1) / 2 + J) - G * 2 * J
    cfi = 1 - max(chi2 - df, 0) / max(chi0 - df0, chi2 - df, 1e-12)
    N = sum(ns)
    rmsea = np.sqrt(max(chi2 - df, 0) / (df * N)) * np.sqrt(G) if df > 0 else np.nan
    lam, nu, kap, phi, th = _cfa_parts(r.x, level, G, J)
    return dict(chi2=chi2, df=float(df), cfi=float(cfi), rmsea=float(rmsea), lam=[list(map(float, l)) for l in lam],
                nu=[list(map(float, v)) for v in nu], kappa=[float(v) for v in kap], phi=[float(v) for v in phi], converged=bool(r.success))


def tucker(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def alpha(X):
    X = np.asarray(X, float)
    if X.sum(1).var(ddof=1) == 0:
        return np.nan
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1)))


def first_eig_share(X):
    X = np.asarray(X, float)
    X = X[:, X.std(0) > 0]
    if X.shape[1] < 2:
        return np.nan
    R = np.corrcoef(X, rowvar=False)
    if not np.isfinite(R).all():
        return np.nan
    w = np.linalg.eigvalsh(R)
    return float(w[-1] / w.sum())


def corr_rmsd(X1, X2):
    with np.errstate(all='ignore'):
        R1 = np.corrcoef(X1, rowvar=False); R2 = np.corrcoef(X2, rowvar=False)
    iu = np.triu_indices(R1.shape[0], 1)
    d = (R1[iu] - R2[iu]); d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan


# ------------------------------------------------------------------ mediation (product of coefficients, linear)
def mediation_point(y, m, t, X):
    """Returns a, b, ADE (c'), ACME=a*b, total, and influence functions for ACME and ADE."""
    n = len(y)
    Xm = np.column_stack([np.ones(n), t, X])
    bm, psim = ols_if(m, Xm)
    Xy = np.column_stack([np.ones(n), m, t, X])
    by, psiy = ols_if(y, Xy)
    a = bm[1]; b = by[1]; c = by[2]
    psi_acme = b * psim[:, 1] + a * psiy[:, 1]
    psi_ade = psiy[:, 2]
    # sensitivity: correlation of mediator residuals with residuals of y ~ t + X
    em = m - Xm @ bm
    Xr = np.column_stack([np.ones(n), t, X])
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    er = y - Xr @ br
    rho0 = float(np.corrcoef(em, er)[0, 1])
    return dict(a=a, b=b, ade=c, acme=a * b, total=a * b + c, psi_acme=psi_acme, psi_ade=psi_ade, rho0=rho0)
