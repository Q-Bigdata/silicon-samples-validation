"""Entry point: python3 run_ladder.py human | full [B] [nproc]"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
import ladder_lib as LL
import ladder_stats as ST
from analyze import log, OUT, GSS_ITEMS, SPEND, ABI, SJ, PA, FR_VARS, ATTRS

STEREO_MAP = {'party=Dem': 'dem', 'party=Rep': 'rep', 'party=Ind': 'ind', 'race=White': 'white', 'race=Black': 'black',
              'sex=Male': 'men', 'sex=Female': 'women', 'educ=BA+': 'college', 'educ=NoBA': 'nocollege',
              'age=<35': 'young', 'age=65+': 'old', 'ideo=Lib': 'lib', 'ideo=Con': 'con'}
NSTUDY = {}


def jdump(obj, fn):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)
    json.dump(obj, open(os.path.join(OUT, fn), 'w'), indent=1, default=conv)


# ----------------------------------------------------------------------------- human-only checks
def human_checks(D):
    res = {'N': dict(gss=len(D.g), ml1=len(D.m), framing=len(D.f)), 'framing_meta': D.fr_meta}
    E = A.compute_all(D, {})
    df = pd.DataFrame(E)
    res['n_estimands_by_rung'] = {f'{a}:R{b}': int(v) for (a, b), v in df.groupby(['study', 'rung']).size().items()}
    res['gss_ate'] = df[df.id.str.startswith('gss:R2')].set_index('id').theta_H.round(4).to_dict()
    res['ml1_ate'] = df[df.id.str.startswith('ml1:R2')].set_index('id').theta_H.round(4).to_dict()
    res['fr_ate'] = df[df.id.str.startswith('fr:R2')].set_index('id').theta_H.round(4).to_dict()
    res['fr_med'] = df[df.id.str.startswith('fr:R5')].set_index('id').theta_H.round(4).to_dict()
    res['r6_head'] = df[df.id.str.startswith('gss:R6')].set_index('id').theta_H.round(4).head(20).to_dict()
    jdump(res, 'human_checks.json')
    df.to_csv(os.path.join(OUT, 'human_estimands.csv'), index=False)
    log('human checks written', res['N'], res['framing_meta'])


# ----------------------------------------------------------------------------- core tables
def study_N(D):
    return {'gss': len(D.g), 'ml1': len(D.m), 'fr': len(D.f)}


def human_sd(D):
    sd = {}
    for it in GSS_ITEMS:
        sd[('gss', it)] = np.nanstd(D.g_y[it])
    for e in LL.ML1_EFFECTS + SJ + PA:
        sd[('ml1', e)] = np.nanstd(D.m_y[e])
    for v in FR_VARS:
        sd[('fr', v)] = np.nanstd(D.f[v].values.astype(float))
    return sd


def estimand_table(E, reps, models, rhos, Nst):
    """Long table: one row per estimand x model."""
    df = pd.DataFrame(E)
    seH = np.nanstd(reps[:, :, 0], 0, ddof=1)
    rows = []
    for k, e in df.iterrows():
        for j, mod in enumerate(models, start=1):
            seS = np.nanstd(reps[:, k, j], ddof=1)
            thS = e['S:' + mod]; thH = e['theta_H']
            N = Nst[e['study']]
            if not (np.isfinite(thS) and np.isfinite(thH) and np.isfinite(seH[k]) and seH[k] > 0):
                continue
            r = ST.neq_row(thH, seH[k], N, thS, seS if np.isfinite(seS) else 0.0)
            rho = rhos.get(mod, {}).get(e['id'], np.nan)
            rows.append(dict(id=e['id'], study=e['study'], rung=e['rung'], model=mod, theta_H=thH, se_H=seH[k], theta_S=thS, se_S=seS,
                             N_H=N, rho=rho, gain_inf=1 / (1 - rho ** 2) if np.isfinite(rho) else np.nan,
                             gain_fin=1 / (1 - rho ** 2 / (1 + 3 / 7)) if np.isfinite(rho) else np.nan, k=k,
                             group=e.get('group'), item=e.get('item'), attr=e.get('attr'), med=e.get('med'), kind=e.get('kind'), **r))
    return pd.DataFrame(rows)


def rung_summary(T, reps, models, label='main'):
    """n_eq(r) per model and pooled, with bias-corrected bootstrap CIs; H1 trend test."""
    out = []
    Bn = reps.shape[0]
    # bootstrap e* per row
    estar = np.full((len(T), Bn), np.nan)
    for i, r in enumerate(T.itertuples()):
        j = models.index(r.model) + 1
        d = reps[:, r.k, j] - reps[:, r.k, 0]
        B2 = d ** 2 - 2 * (r.se_H ** 2 + (r.se_S if np.isfinite(r.se_S) else 0) ** 2)
        estar[i] = np.maximum(B2, 0) / r.sigma2
    T = T.copy()
    for mod in models + ['pooled']:
        for rung in sorted(T.rung.unique()):
            sel = (T.rung == rung) & ((T.model == mod) if mod != 'pooled' else True)
            sel = sel.values
            if sel.sum() == 0:
                continue
            e = T.e.values[sel]
            neq = ST.rung_neq(e)
            bs = np.array([ST.rung_neq(estar[sel, b]) for b in range(Bn)])
            med = float(np.median(T.n_eq.values[sel]))
            gi = T.gain_inf.values[sel]
            out.append(dict(set=label, model=mod, rung=int(rung), n_estimands=int(sel.sum()), n_eq=neq,
                            n_eq_lo=float(np.nanpercentile(bs, 2.5)), n_eq_hi=float(np.nanpercentile(bs, 97.5)),
                            n_eq_median=med, mean_e=float(np.mean(e)),
                            ppi_gain_median=float(np.nanmedian(gi)) if np.isfinite(gi).any() else np.nan,
                            ppi_gain_q25=float(np.nanpercentile(gi, 25)) if np.isfinite(gi).any() else np.nan,
                            ppi_gain_q75=float(np.nanpercentile(gi, 75)) if np.isfinite(gi).any() else np.nan))
    # H1: log(max(e,EPS)) ~ rung + model FE
    def slope(evals, rung, model):
        ok = np.isfinite(evals)
        evals, rung, model = evals[ok], rung[ok], model[ok]
        y = np.log(np.maximum(evals, ST.EPS_E))
        X = [np.ones(len(y)), rung.astype(float)]
        for mm in models[1:]:
            X.append((model == mm).astype(float))
        X = np.column_stack(X)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        hi = (rung >= 3).astype(float)
        X2 = np.column_stack([X[:, 0], hi] + [X[:, k] for k in range(2, X.shape[1])])
        b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
        return b[1], b2[1]
    rung = T.rung.values; model = T.model.values
    b, c = slope(T.e.values, rung, model)
    bs = np.array([slope(estar[:, k], rung, model) for k in range(Bn)])
    h1 = dict(set=label, slope_log_e_per_rung=float(b), slope_ci=[float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
              p_one_sided=float(np.mean(bs[:, 0] <= 0)), high_vs_low=float(c),
              high_vs_low_ci=[float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))], p_high_low=float(np.mean(bs[:, 1] <= 0)),
              factor_per_rung=float(np.exp(b)))
    return pd.DataFrame(out), h1


# ----------------------------------------------------------------------------- rung agreement statistics
def tvd(a, b, cats):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    pa = np.array([(a == c).mean() for c in cats]); pb = np.array([(b == c).mean() for c in cats])
    return 0.5 * np.abs(pa - pb).sum()


def r0_stats(D, SS):
    rows = []
    hr = D.pg_row; harm = D.g_arm[hr]
    for mod, S in SS.items():
        for it in GSS_ITEMS:
            cats = [-1, 0, 1] if it.startswith('spend') else [0, 1]
            yh = D.g_y[it][hr]; ys = np.where(harm == 0, S.Ystd[it], S.Yy[it])
            for a in ([0, 1] if it.startswith('spend') else [None]):
                sel = np.isfinite(yh) & np.isfinite(ys) & ((harm == a) if a is not None else True)
                ph = np.array([(yh[sel] == c).mean() for c in cats])
                rows.append(dict(model=mod, study='gss', item=it, arm=a, n=int(sel.sum()), tvd=tvd(yh[sel], ys[sel], cats),
                                 exact=float((yh[sel] == ys[sel]).mean()), chance=float((ph ** 2).sum()),
                                 sd_ratio=float(np.std(ys[sel]) / np.std(yh[sel])) if np.std(yh[sel]) > 0 else np.nan))
        mr = D.pm_row
        disc = {'sunk': range(1, 10), 'disease': [0, 1], 'scales': [0, 1], 'reciprocity': [0, 1], 'allowed': [0, 1], 'quote': range(1, 10)}
        for eff, cats in disc.items():
            yh = D.m_y[eff][mr]; th = D.m_arm[eff][mr]; ys = np.where(th == 1, S.M1[eff], S.M0[eff])
            for a in [0, 1]:
                sel = np.isfinite(yh) & np.isfinite(ys) & (th == a)
                ph = np.array([(yh[sel] == c).mean() for c in cats])
                rows.append(dict(model=mod, study='ml1', item=eff, arm=a, n=int(sel.sum()), tvd=tvd(yh[sel], ys[sel], list(cats)),
                                 exact=float((yh[sel] == ys[sel]).mean()), chance=float((ph ** 2).sum()),
                                 sd_ratio=float(np.std(ys[sel]) / np.std(yh[sel])) if np.std(yh[sel]) > 0 else np.nan))
        for c in SJ + PA:
            yh = D.m_y[c][mr]; ys = S.Msc[c]; sel = np.isfinite(yh) & np.isfinite(ys)
            ph = np.array([(yh[sel] == k).mean() for k in range(1, 8)])
            rows.append(dict(model=mod, study='ml1', item=c, arm=None, n=int(sel.sum()), tvd=tvd(yh[sel], ys[sel], list(range(1, 8))),
                             exact=float((yh[sel] == ys[sel]).mean()), chance=float((ph ** 2).sum()),
                             sd_ratio=float(np.std(ys[sel]) / np.std(yh[sel]))))
        cond = D.f['cond'].values.astype(int)
        for v, cats in [('immigr', [1, 2, 3, 4]), ('english', [1, 2, 3, 4]), ('cong_mesg', [0, 1]), ('anti_info', [0, 1])]:
            yh = D.f[v].values.astype(float); ys = S.F[v][np.arange(len(D.f)), cond - 1]
            sel = np.isfinite(yh) & np.isfinite(ys)
            ph = np.array([(yh[sel] == k).mean() for k in cats])
            rows.append(dict(model=mod, study='fr', item=v, arm=None, n=int(sel.sum()), tvd=tvd(yh[sel], ys[sel], cats),
                             exact=float((yh[sel] == ys[sel]).mean()), chance=float((ph ** 2).sum()),
                             sd_ratio=float(np.std(ys[sel]) / np.std(yh[sel]))))
    return pd.DataFrame(rows)


def ate_stats(T, sd):
    """Rung 1/2 statistics from the ATE estimands (rung 2 rows)."""
    R = T[T.rung == 2].copy()
    R['sd'] = [sd[(s, it)] for s, it in zip(R.study, R.id.str.split(':').str[2:].str.join(':'))]
    R['dH'] = R.theta_H / R.sd; R['dS'] = R.theta_S / R.sd; R['se_dH'] = R.se_H / R.sd
    R['sig_H'] = np.abs(R.theta_H / R.se_H) > 1.96
    R['same_sign'] = np.sign(R.theta_H) == np.sign(R.theta_S)
    R['in_ci'] = np.abs(R.theta_S - R.theta_H) <= 1.96 * R.se_H
    rows = []
    for mod, g in R.groupby('model'):
        b = np.polyfit(g.dH, g.dS, 1)
        rel = 1 - np.mean(g.se_dH ** 2) / np.var(g.dH, ddof=1)
        rows.append(dict(model=mod, n_effects=len(g), sign_all=float(g.same_sign.mean()), n_sig=int(g.sig_H.sum()),
                         sign_sig=float(g[g.sig_H].same_sign.mean()), slope_ols=float(b[0]), intercept=float(b[1]),
                         slope_eiv=float(b[0] / rel), reliability=float(rel), r=float(np.corrcoef(g.dH, g.dS)[0, 1]),
                         in_ci=float(g.in_ci.mean()), median_abs_ratio=float(np.median(np.abs(g.dS) / np.abs(g.dH).clip(lower=1e-3)))))
    return R, pd.DataFrame(rows)


def het_stats(T):
    R = T[T.rung == 3].copy()
    rows = []
    for (mod, st), g in list(R.groupby(['model', 'study'])) + [((m, 'all'), R[R.model == m]) for m in R.model.unique()]:
        w = 1 / g.se_H ** 2
        x, y = g.theta_H.values, g.theta_S.values
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        rw = np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
        vh = np.var(x, ddof=1) - np.mean(g.se_H ** 2); vs = np.var(y, ddof=1) - np.mean(g.se_S ** 2)
        sig = np.abs(x / g.se_H.values) > 1.96
        rows.append(dict(model=mod, study=st, n_cells=len(g), r_weighted=float(rw), r_spearman=float(pd.Series(x).corr(pd.Series(y), method='spearman')),
                         sd_true_H=float(np.sqrt(max(vh, 0))), sd_true_S=float(np.sqrt(max(vs, 0))),
                         het_ratio=float(np.sqrt(max(vs, 0)) / np.sqrt(vh)) if vh > 0 else np.nan,
                         n_sig_H=int(sig.sum()), sign_rep_sig=float((np.sign(x[sig]) == np.sign(y[sig])).mean()) if sig.any() else np.nan))
    return pd.DataFrame(rows)


def r6_stats(T):
    R = T[T.rung == 6]
    rows = []
    for (mod, at), g in list(R.groupby(['model', 'attr'])) + [((m, 'all'), R[R.model == m]) for m in R.model.unique()]:
        x, y = g.theta_H.values, g.theta_S.values
        sig = np.abs(x / g.se_H.values) > 1.96
        b = np.polyfit(x, y, 1)
        rows.append(dict(model=mod, attr=at, n=len(g), sign_all=float((np.sign(x) == np.sign(y)).mean()),
                         n_sig=int(sig.sum()), sign_sig=float((np.sign(x[sig]) == np.sign(y[sig])).mean()) if sig.any() else np.nan,
                         slope=float(b[0]), intercept=float(b[1]), r=float(np.corrcoef(x, y)[0, 1]),
                         mean_abs_H=float(np.mean(np.abs(x))), mean_abs_S=float(np.mean(np.abs(y)))))
    return pd.DataFrame(rows)


def r5_table(T):
    R = T[T.rung == 5].copy()
    return R[['model', 'kind', 'med', 'item', 'theta_H', 'se_H', 'theta_S', 'se_S', 'n_eq', 'rho']]


def mediation_extra(D, SS):
    """Proportion mediated, sensitivity rho, and a/b paths for human and silicon."""
    rows = []
    fh = D.f; T = fh['T'].values; X = D.f_X
    for med in LL.FR_MED:
        for v in LL.FR_OUT:
            h = ST.mediation_point(fh[v].values.astype(float), fh[med].values.astype(float), T, X)
            rows.append(dict(source='human', med=med, item=v, a=h['a'], b=h['b'], acme=h['acme'], ade=h['ade'], total=h['total'],
                             prop_med=h['acme'] / h['total'] if h['total'] != 0 else np.nan, rho0=h['rho0']))
            for mod, S in SS.items():
                yy = S.F[v].reshape(-1); mm = S.F[med].reshape(-1)
                tt = np.tile([1.0, 0, 0, 0], len(fh)); XX = np.repeat(X, 4, axis=0)
                ok = np.isfinite(yy) & np.isfinite(mm)
                if ok.sum() < 50 or np.std(mm[ok]) == 0:
                    continue
                s = ST.mediation_point(yy[ok], mm[ok], tt[ok], XX[ok])
                rows.append(dict(source=mod, med=med, item=v, a=s['a'], b=s['b'], acme=s['acme'], ade=s['ade'], total=s['total'],
                                 prop_med=s['acme'] / s['total'] if s['total'] != 0 else np.nan, rho0=s['rho0']))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- rung 4 invariance models
def invariance(D, SS):
    out = []
    Yh = np.column_stack([D.g_y[it] for it in ABI]); Yh = Yh[np.isfinite(Yh).all(1)].astype(int)
    scales = {'abortion': None, 'sysjust': SJ, 'polatt': PA}
    desc = []
    for mod, S in SS.items():
        Ys = np.column_stack([S.Ystd[it] for it in ABI]); Ys = Ys[np.isfinite(Ys).all(1)].astype(int)
        if len(Ys) < 50:
            continue
        fits = {lv: ST.fit_mg_2pl([Yh, Ys], lv) for lv in ['configural', 'metric', 'scalar']}
        n = len(Yh) + len(Ys)
        for lv, f in fits.items():
            out.append(dict(model=mod, scale='abortion', level=lv, ll=f['ll'], k=f['k'], bic=-2 * f['ll'] + f['k'] * np.log(n),
                            converged=f['converged'], params=json.dumps(dict(a=f['a'], c=f['c'], mu=f['mu'], sd=f['sd']))))
        ac = fits['configural']['a']
        desc.append(dict(model=mod, scale='abortion', tucker=ST.tucker(ac[0], ac[1]), corr_rmsd=ST.corr_rmsd(Yh, Ys),
                         alpha_H=ST.alpha(Yh), alpha_S=ST.alpha(Ys), eig1_H=ST.first_eig_share(Yh), eig1_S=ST.first_eig_share(Ys),
                         n_H=len(Yh), n_S=len(Ys), n_patterns_S=len(np.unique(Ys, axis=0)), n_patterns_H=len(np.unique(Yh, axis=0))))
        for nm, sc in [('sysjust', SJ), ('polatt', PA)]:
            Xh = np.column_stack([D.m_y[c] for c in sc]); Xh = Xh[np.isfinite(Xh).all(1)]
            Xs = np.column_stack([S.Msc[c] for c in sc]); Xs = Xs[np.isfinite(Xs).all(1)]
            if len(Xs) < 50 or (Xs.std(0) == 0).any():
                desc.append(dict(model=mod, scale=nm, note='degenerate silicon variance', n_S=len(Xs)))
                continue
            fits = {lv: ST.fit_mg_cfa([Xh, Xs], lv) for lv in ['configural', 'metric', 'scalar']}
            for lv, f in fits.items():
                out.append(dict(model=mod, scale=nm, level=lv, chi2=f['chi2'], df=f['df'], cfi=f['cfi'], rmsea=f['rmsea'],
                                converged=f['converged'], params=json.dumps(dict(lam=f['lam'], nu=f['nu'], kappa=f['kappa'], phi=f['phi']))))
            lc = fits['configural']['lam']
            desc.append(dict(model=mod, scale=nm, tucker=ST.tucker(lc[0], lc[1]), corr_rmsd=ST.corr_rmsd(Xh, Xs),
                             alpha_H=ST.alpha(Xh), alpha_S=ST.alpha(Xs), eig1_H=ST.first_eig_share(Xh), eig1_S=ST.first_eig_share(Xs),
                             n_H=len(Xh), n_S=len(Xs)))
    # human-only single-group fits for reference
    return pd.DataFrame(out), pd.DataFrame(desc)


# ----------------------------------------------------------------------------- mechanism (H7)
def stereo_table(S):
    st = S.stereo
    if st is None or len(st) == 0:
        return None
    return st.groupby(['group', 'kind', 'item', 'rep'])['mean'].mean().reset_index()


def mechanism(T, SS, reps, models, single_rep=False):
    rows = []; boots = {}
    R3 = T[(T.rung == 3) & (T.study == 'gss')].copy()
    R2 = T[(T.rung == 2) & (T.study == 'gss')].set_index(['model', 'id'])
    rng = np.random.default_rng(7)
    allmods = []
    for mod in models:
        st = stereo_table(SS[mod])
        if st is None:
            continue
        g = R3[(R3.model == mod) & R3.group.isin(STEREO_MAP.keys())].copy()
        g['sg'] = g.group.map(STEREO_MAP)

        def dst_for(stt):
            piv = stt.groupby(['group', 'kind', 'item'])['mean'].mean()
            out = []
            for r in g.itertuples():
                s = r.item.split(':')[1]
                key = 'spend:' + s
                try:
                    v = (piv[(r.sg, 'y', key)] - piv[(r.sg, 'std', key)]) - (piv[('all', 'y', key)] - piv[('all', 'std', key)])
                    lev = piv[(r.sg, 'std', key)] - piv[('all', 'std', key)]
                except KeyError:
                    v = np.nan; lev = np.nan
                out.append((v, lev))
            return np.array(out)
        stt = st[st.rep == 0] if single_rep else st
        dl = dst_for(stt)
        g['d_st'] = dl[:, 0]; g['lev_st'] = dl[:, 1]
        g = g[np.isfinite(g.d_st)]
        if len(g) < 20:
            continue
        # projection regressor
        tauS = np.array([R2.loc[(mod, 'gss:R2:' + it), 'theta_S'] for it in g.item])
        z = g.groupby('item').lev_st.transform(lambda x: (x - x.mean()) / (x.std() if x.std() > 0 else 1))
        g['proj'] = tauS * z.values
        w = 1 / (g.se_H ** 2 + g.se_S.fillna(0) ** 2)

        def fit(y, xH, xst, ww):
            X = np.column_stack([np.ones(len(y)), xH, xst])
            Wh = np.sqrt(ww)
            return np.linalg.lstsq(X * Wh[:, None], y * Wh, rcond=None)[0]
        b = fit(g.theta_S.values, g.theta_H.values, g.d_st.values, w.values)
        bh = fit(g.theta_H.values, np.zeros(len(g)), g.d_st.values, (1 / g.se_H ** 2).values)   # human deviations on stereotype
        bp = fit(g.theta_S.values, g.theta_H.values, g.proj.values, w.values)
        # bootstrap: resample replicates for delta_S, delta_H, and stereo reps
        j = models.index(mod) + 1
        ks = g.k.values
        bb = []
        reps_st = sorted(stt.rep.unique())   # FIX: resample only the replicates used by this variant
        for bi in range(reps.shape[0]):
            yS = reps[bi, ks, j]; yH = reps[bi, ks, 0]
            pick = rng.choice(reps_st, len(reps_st), replace=True)
            stb = pd.concat([stt[stt.rep == p].assign(rep=ii) for ii, p in enumerate(pick)])
            dlb = dst_for(stb)[:, 0]
            if not np.isfinite(dlb).all():
                continue
            try:
                bb.append(fit(yS, yH, dlb, w.values))
            except Exception:
                pass
        bb = np.array(bb)
        r_st_S = float(np.corrcoef(g.d_st, g.theta_S)[0, 1]); r_st_H = float(np.corrcoef(g.d_st, g.theta_H)[0, 1])
        r_SH = float(np.corrcoef(g.theta_S, g.theta_H)[0, 1])
        rows.append(dict(model=mod, n_cells=len(g), b_H=float(b[1]), b_st=float(b[2]), b_st_lo=float(np.percentile(bb[:, 2], 2.5)),
                         b_st_hi=float(np.percentile(bb[:, 2], 97.5)), p_b_st=float(np.mean(bb[:, 2] <= 0)),
                         b_H_lo=float(np.percentile(bb[:, 1], 2.5)), b_H_hi=float(np.percentile(bb[:, 1], 97.5)),
                         human_on_st=float(bh[2]), proj_coef=float(bp[2]), r_st_S=r_st_S, r_st_H=r_st_H, r_S_H=r_SH, n_boot_usable=int(len(bb)),
                         single_rep=single_rep))
        g['model'] = mod
        allmods.append(g)
    cells = pd.concat(allmods) if allmods else pd.DataFrame()
    return pd.DataFrame(rows), cells


# ----------------------------------------------------------------------------- usage / parse quality
def quality(D, J, models):
    rows = []
    for mod in models:
        for study in ['gss', 'persona', 'ml1', 'framing']:
            raw = A.load_raw(mod, study)
            ok = [r for r in raw if r.get('ok')]
            want = {'gss': ('gss',), 'persona': ('intervention', 'stereo'), 'ml1': ('ml1',), 'framing': ('framing',)}[study]
            n_jobs = sum(1 for j in J.values() if j['study'] in want)
            parsed = [r for r in ok if isinstance(LL.first_json(r.get('text')), dict)]
            strict = [r for r in ok if LL.strict_ok(r.get('text'))]
            think = sum(int(r.get('n_thinking') or 0) > 0 for r in ok)
            refus = [r for r in ok if not isinstance(LL.first_json(r.get('text')), dict)]
            rows.append(dict(model=mod, study=study, n_jobs=n_jobs, n_ok=len(ok), n_parsed=len(parsed), n_strict=len(strict),
                             n_with_thinking=think, n_unparsed=len(refus),
                             tokens_in=sum((r.get('usage') or {}).get('input_tokens') or 0 for r in ok),
                             tokens_out=sum((r.get('usage') or {}).get('output_tokens') or 0 for r in ok),
                             tokens_cache_read=sum((r.get('usage') or {}).get('cache_read_input_tokens') or 0 for r in ok),
                             served=';'.join(sorted(set(str(r.get('served_model')) for r in ok)))))
    return pd.DataFrame(rows)


def unusable_examples(models):
    ex = []
    for mod in models:
        for study in ['gss', 'persona', 'ml1', 'framing']:
            for r in A.load_raw(mod, study):
                if r.get('ok') and not isinstance(LL.first_json(r.get('text')), dict):
                    ex.append(dict(model=mod, study=study, job_id=r['job_id'], text=(r.get('text') or '')[:400]))
    return pd.DataFrame(ex)


def drop_incomplete(SS):
    """Robustness: drop personas with any missing silicon answer in a study."""
    out = {}
    for mod, S in SS.items():
        T = A.Data(); T.__dict__.update({k: v for k, v in S.__dict__.items()})
        bad = np.zeros(len(next(iter(S.Ystd.values()))), bool)
        for it in GSS_ITEMS:
            bad |= ~np.isfinite(S.Ystd[it]) | ~np.isfinite(S.Yy[it])
        T.Ystd = {it: np.where(bad, np.nan, v) for it, v in S.Ystd.items()}
        T.Yy = {it: np.where(bad, np.nan, v) for it, v in S.Yy.items()}
        T.Yflip = {a: {it: np.where(bad, np.nan, v) for it, v in d.items()} for a, d in S.Yflip.items()}
        badm = np.zeros(len(next(iter(S.M0.values()))), bool)
        for e in LL.ML1_EFFECTS:
            badm |= ~np.isfinite(S.M0[e]) | ~np.isfinite(S.M1[e])
        for c in SJ + PA:
            badm |= ~np.isfinite(S.Msc[c])
        T.M0 = {e: np.where(badm, np.nan, v) for e, v in S.M0.items()}
        T.M1 = {e: np.where(badm, np.nan, v) for e, v in S.M1.items()}
        T.Msc = {c: np.where(badm, np.nan, v) for c, v in S.Msc.items()}
        badf = np.zeros(next(iter(S.F.values())).shape[0], bool)
        for v in FR_VARS:
            badf |= ~np.isfinite(S.F[v]).all(1)
        T.F = {v: np.where(badf[:, None], np.nan, a) for v, a in S.F.items()}
        out[mod] = T
    return out


def point_table(D, SS, models, se_tab, Nst, **kw):
    E = A.compute_all(D, SS, **kw)
    df = pd.DataFrame(E)
    rows = []
    for k, e in df.iterrows():
        for mod in models:
            key = (e['id'], mod)
            if key not in se_tab.index:
                continue
            seH, seS, sig2 = se_tab.loc[key, ['se_H', 'se_S', 'sigma2']]
            thS, thH = e['S:' + mod], e['theta_H']
            if not (np.isfinite(thS) and np.isfinite(thH)):
                continue
            B2 = (thS - thH) ** 2 - seH ** 2 - (seS if np.isfinite(seS) else 0) ** 2
            rows.append(dict(id=e['id'], rung=e['rung'], model=mod, e=max(B2, 0) / sig2))
    return pd.DataFrame(rows)


def robustness(D, SS, J, models, T):
    se_tab = T.set_index(['id', 'model'])[['se_H', 'se_S', 'sigma2']]
    Nst = study_N(D)
    res = []
    variants = {
        'persona_sample_human': dict(SS=SS, kw=dict(human_persona_only=True)),
        'gss_weighted': dict(SS=SS, kw=dict(weighted=True)),
        'drop_incomplete_personas': dict(SS=drop_incomplete(SS), kw={}),
        'strict_parsing': dict(SS={m: A.build_silicon(D, m, J, strict=True) for m in models}, kw={}),
    }
    for name, v in variants.items():
        P = point_table(D, v['SS'], models, se_tab, Nst, **v['kw'])
        for mod in models + ['pooled']:
            for rung in sorted(P.rung.unique()):
                sel = (P.rung == rung) & ((P.model == mod) if mod != 'pooled' else True)
                if sel.sum():
                    res.append(dict(variant=name, model=mod, rung=int(rung), n_eq=ST.rung_neq(P.e[sel].values), n=int(sel.sum())))
        y = np.log(np.maximum(P.e.values, ST.EPS_E))
        X = np.column_stack([np.ones(len(P)), P.rung.values] + [(P.model == mm).astype(float).values for mm in models[1:]])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        res.append(dict(variant=name, model='H1_slope', rung=-1, n_eq=float(b[1]), n=len(P)))
    # leave-one-model-out
    for drop in models:
        P = T[T.model != drop]
        keep = [m for m in models if m != drop]
        y = np.log(np.maximum(P.e.values, ST.EPS_E))
        X = np.column_stack([np.ones(len(P)), P.rung.values] + [(P.model == mm).astype(float).values for mm in keep[1:]])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        res.append(dict(variant=f'leave_out_{drop}', model='H1_slope', rung=-1, n_eq=float(b[1]), n=len(P)))
    return pd.DataFrame(res)



# ----------------------------------------------------------------------------- exploratory: skill against a know-nothing baseline
MID = {}


def null_value(row, D):
    """Uninformed baseline prediction for each estimand (exploratory; not pre-registered)."""
    rid = row.id
    if row.rung == 0:
        if rid.startswith('gss:R0:spend'):
            return 0.0
        if rid.startswith('gss:R0:ab'):
            return 0.5
        if rid.startswith('ml1:R0:sysjust') or rid.startswith('ml1:R0:flagdv'):
            return 4.0
        if rid.startswith('ml1:R0:'):
            eff = rid.split(':')[2]
            # midpoint of the response scale or, for open estimates, the geometric midpoint of the anchors
            mids = {'sunk': 5.0, 'disease': 0.5, 'scales': 0.5, 'reciprocity': 0.5, 'allowed': 0.5, 'quote': 5.0, 'contact': 5.0,
                    'gambler': np.nan}
            if eff in LL.ANCH_WIN:
                lo, hi = LL.ANCH_WIN[eff]
                return 0.5 * (np.log(lo) + np.log(hi))
            return mids.get(eff, np.nan)
        if rid.startswith('fr:R0:'):
            v = rid.split(':')[2]
            return {'immigr': 2.5, 'english': 2.5, 'cong_mesg': 0.5, 'anti_info': 0.5, 'emo': 7.5, 'p_harm': 5.0}[v]
    return 0.0       # rungs 2-6: zero effect, zero deviation, zero correlation, zero mediation, zero contrast


def skill_scores(T, reps, models, D):
    T = T.copy()
    T['null'] = [null_value(r, D) for r in T.itertuples()]
    T = T[np.isfinite(T['null'])]
    T['mse_S'] = (T.theta_S - T.theta_H) ** 2 - T.se_H ** 2 - T.se_S.fillna(0) ** 2
    T['mse_0'] = (T['null'] - T.theta_H) ** 2 - T.se_H ** 2
    rows = []
    Bn = reps.shape[0]
    for mod in models + ['pooled']:
        for rung in sorted(T.rung.unique()):
            g = T[(T.rung == rung) & ((T.model == mod) if mod != 'pooled' else True)]
            if len(g) == 0:
                continue
            w = 1 / g.sigma2
            sk = 1 - np.sum(w * g.mse_S) / np.sum(w * g.mse_0)
            bs = []
            for b in range(Bn):
                j = np.array([models.index(m) + 1 for m in g.model])
                tS = reps[b, g.k.values, j]; tH = reps[b, g.k.values, 0]
                mS = (tS - tH) ** 2 - 2 * (g.se_H.values ** 2 + g.se_S.fillna(0).values ** 2)
                m0 = (g['null'].values - tH) ** 2 - 2 * g.se_H.values ** 2
                ok = np.isfinite(mS) & np.isfinite(m0)
                bs.append(1 - np.sum(w.values[ok] * mS[ok]) / np.sum(w.values[ok] * m0[ok]))
            zH = g.theta_H / np.sqrt(g.sigma2); zS = g.theta_S / np.sqrt(g.sigma2)
            rows.append(dict(model=mod, rung=int(rung), n=len(g), skill=float(sk), skill_lo=float(np.nanpercentile(bs, 2.5)),
                             skill_hi=float(np.nanpercentile(bs, 97.5)), r_pattern=float(np.corrcoef(zH, zS)[0, 1]) if len(g) > 2 else np.nan,
                             share_beats_null=float(np.mean(g.mse_S < g.mse_0))))
    return pd.DataFrame(rows), T[['id', 'model', 'rung', 'null', 'mse_S', 'mse_0']]


# ----------------------------------------------------------------------------- main
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'human'
    D = A.build()
    if mode == 'human':
        human_checks(D)
        return
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    J = A.load_jobs()
    models = [m for m in LL.MODELS if A.has_data(m)]
    log('models with data', models)
    Q = quality(D, J, models); Q.to_csv(f'{OUT}/quality.csv', index=False)
    unusable_examples(models).to_csv(f'{OUT}/unusable_examples.csv', index=False)
    SS = {m: A.build_silicon(D, m, J) for m in models}
    log('silicon built')
    E = A.compute_all(D, SS)
    log('point estimands', len(E))
    reps = A.bootstrap(D, SS, B, nproc=nproc)
    np.save(f'{OUT}/boot_reps.npy', reps.astype(np.float32))
    log('bootstrap done', reps.shape)
    rhos = A.ppi_rhos(D, SS)
    Nst = study_N(D)
    T = estimand_table(E, reps, models, rhos, Nst)
    T.to_csv(f'{OUT}/estimands.csv', index=False)
    RS, h1 = rung_summary(T, reps, models)
    RS.to_csv(f'{OUT}/rung_summary.csv', index=False)
    # study-specific rung summaries
    per = []
    for st in ['gss', 'ml1', 'fr']:
        Tst = T[T.study == st]
        if len(Tst):
            r, h = rung_summary(Tst.reset_index(drop=True), reps, models, label=st)
            per.append(r); h1[f'h1_{st}'] = h
    pd.concat(per).to_csv(f'{OUT}/rung_summary_by_study.csv', index=False)
    jdump(h1, 'h1.json')
    log('H1', h1['slope_log_e_per_rung'], h1['slope_ci'], h1['p_one_sided'])
    SK, SKrows = skill_scores(T, reps, models, D)
    SK.to_csv(f'{OUT}/skill_summary.csv', index=False); SKrows.to_csv(f'{OUT}/skill_rows.csv', index=False)
    per = []
    for st in ['gss', 'ml1', 'fr']:
        Tst = T[T.study == st]
        if len(Tst):
            per.append(skill_scores(Tst, reps, models, D)[0].assign(study=st))
    pd.concat(per).to_csv(f'{OUT}/skill_by_study.csv', index=False)
    log('skill', SK[SK.model == 'pooled'][['rung', 'skill', 'r_pattern']].round(3).to_dict('records'))
    sd = human_sd(D)
    R2, ate = ate_stats(T, sd); R2.to_csv(f'{OUT}/ate_effects.csv', index=False); ate.to_csv(f'{OUT}/ate_stats.csv', index=False)
    het_stats(T).to_csv(f'{OUT}/het_stats.csv', index=False)
    r6_stats(T).to_csv(f'{OUT}/r6_stats.csv', index=False)
    r5_table(T).to_csv(f'{OUT}/r5_table.csv', index=False)
    mediation_extra(D, SS).to_csv(f'{OUT}/mediation_paths.csv', index=False)
    r0_stats(D, SS).to_csv(f'{OUT}/r0_stats.csv', index=False)
    log('agreement stats done')
    inv, desc = invariance(D, SS)
    inv.to_csv(f'{OUT}/invariance_fits.csv', index=False); desc.to_csv(f'{OUT}/invariance_desc.csv', index=False)
    log('invariance done')
    mech, cells = mechanism(T, SS, reps, models)
    mech1, _ = mechanism(T, SS, reps, models, single_rep=True)
    pd.concat([mech, mech1]).to_csv(f'{OUT}/mechanism.csv', index=False); cells.to_csv(f'{OUT}/mechanism_cells.csv', index=False)
    log('mechanism done')
    for mod in models:
        st = SS[mod].stereo
        if st is not None and len(st):
            st.assign(model=mod).to_csv(f'{OUT}/stereo_{A.MODEL_FILE[mod]}.csv', index=False)
    rob = robustness(D, SS, J, models, T)
    rob.to_csv(f'{OUT}/robustness.csv', index=False)
    log('robustness done')
    jdump(dict(framing_meta=D.fr_meta, N=study_N(D), B=B, models=models), 'meta.json')
    log('ALL DONE')


if __name__ == '__main__':
    main()
