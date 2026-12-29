"""Supplementary diagnostic analyses (reads production outputs and rebuilt silicon tables -> out_diag1/).
Writes out_diag1/*.csv|json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import optimize, stats
import analyze as A, ladder_lib as LL, ladder_stats as ST
import run_ladder as RL
from analyze import ABI
OUTR = 'out_diag1'; os.makedirs(OUTR, exist_ok=True)
log = A.log
D = A.build(); J = A.load_jobs()
models = [m for m in LL.MODELS if A.has_data(m)]
SS = {m: A.build_silicon(D, m, J) for m in models}
T = pd.read_csv('out/estimands.csv'); reps = np.load('out/boot_reps.npy').astype(float); Bn = reps.shape[0]
res = {}

# ---------------------------------------------------------------- 1. IRT refit (warm starts, constant items, LR tests)
def fit2pl(Ys, level, starts):
    G = len(Ys); Jn = Ys[0].shape[1]; data = [ST._patterns(Y) for Y in Ys]
    def unpack(x):
        i = 0
        if level == 'configural':
            a = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(G)]; i += G * Jn
            c = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(G)]; i += G * Jn
            mu = [0.0] * G; sd = [1.0] * G
        elif level == 'metric':
            a0 = x[i:i + Jn]; i += Jn
            c = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(G)]; i += G * Jn
            a = [a0] * G; mu = [0.0] * G; sd = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]
        else:
            a0 = x[i:i + Jn]; i += Jn; c0 = x[i:i + Jn]; i += Jn
            a = [a0] * G; c = [c0] * G
            mu = [0.0] + [x[i + g] for g in range(G - 1)]; i += G - 1
            sd = [1.0] + [np.exp(x[i + g]) for g in range(G - 1)]
        return a, c, mu, sd
    def nll(x):
        a, c, mu, sd = unpack(x)
        a = [np.clip(ai, -15, 15) for ai in a]
        return -sum(ST._ll_2pl(a[g], c[g], mu[g], sd[g], *data[g]) for g in range(G))
    best = None
    for s0 in starts:
        r = optimize.minimize(nll, s0, method='L-BFGS-B', options=dict(maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    a, c, mu, sd = unpack(best.x)
    a = [np.clip(ai, -15, 15) for ai in a]      # bounded parameters as used in the likelihood
    return dict(ll=-best.fun, k=len(best.x), x=best.x, a=a, c=c, mu=mu, sd=sd, conv=bool(best.success))

rows = []
Yh_all = np.column_stack([D.g_y[it] for it in ABI]); okh = np.isfinite(Yh_all).all(1); Yh_all = Yh_all[okh].astype(int)
for mod, S in SS.items():
    Ys_all = np.column_stack([S.Ystd[it] for it in ABI]); Ys_all = Ys_all[np.isfinite(Ys_all).all(1)].astype(int)
    const = [ABI[j] for j in range(len(ABI)) if Ys_all[:, j].std() == 0 or Yh_all[:, j].std() == 0]
    for variant, items in [('all7', list(ABI)), ('drop_constant', [it for it in ABI if it not in const])]:
        idx = [ABI.index(it) for it in items]; Yh = Yh_all[:, idx]; Ys = Ys_all[:, idx]; Jn = len(idx); n = len(Yh) + len(Ys)
        # scalar first, then metric warm-started from scalar, configural warm-started from metric
        xs0 = np.r_[np.ones(Jn), np.zeros(Jn), 0.0, 0.0]
        fs = fit2pl([Yh, Ys], 'scalar', [xs0, xs0 * 1.5])
        a0 = fs['a'][0]; c0 = fs['c'][0]; mu1 = fs['mu'][1]; s1 = fs['sd'][1]
        xm_w = np.r_[a0, c0, c0 + a0 * mu1, np.log(s1)]
        xm0 = np.r_[np.ones(Jn), np.zeros(2 * Jn), 0.0]
        fm = fit2pl([Yh, Ys], 'metric', [xm0, xm0 * 1.5, xm_w])
        am = fm['a'][0]; sm = fm['sd'][1]
        xc_w = np.r_[am, am * sm, fm['c'][0], fm['c'][1]]
        xc0 = np.r_[np.ones(2 * Jn), np.zeros(2 * Jn)]
        fc = fit2pl([Yh, Ys], 'configural', [xc0, xc0 * 1.5, xc_w])
        for lv, f in [('configural', fc), ('metric', fm), ('scalar', fs)]:
            rows.append(dict(model=mod, variant=variant, items=len(idx), dropped=';'.join(const) if variant != 'all7' else '',
                             level=lv, ll=f['ll'], k=f['k'], bic=-2 * f['ll'] + f['k'] * np.log(n), converged=f['conv'],
                             max_abs_a=float(max(np.abs(np.r_[f['a'][0], f['a'][1]]))), n_H=len(Yh), n_S=len(Ys)))
        lr_m = 2 * (fc['ll'] - fm['ll']); df_m = fc['k'] - fm['k']
        lr_s = 2 * (fm['ll'] - fs['ll']); df_s = fm['k'] - fs['k']
        rows[-3].update(lr=np.nan); rows[-2].update(lr=lr_m, lr_df=df_m, lr_p=float(stats.chi2.sf(max(lr_m, 0), df_m)))
        rows[-1].update(lr=lr_s, lr_df=df_s, lr_p=float(stats.chi2.sf(max(lr_s, 0), df_s)))
    log('irt', mod, const)
pd.DataFrame(rows).to_csv(f'{OUTR}/irt_refit.csv', index=False)

# ---------------------------------------------------------------- 2. H1 floor sensitivity
estar = np.full((len(T), Bn), np.nan)
for i, r in enumerate(T.itertuples()):
    j = models.index(r.model) + 1
    d = reps[:, r.k, j] - reps[:, r.k, 0]
    B2 = d ** 2 - 2 * (r.se_H ** 2 + (r.se_S if np.isfinite(r.se_S) else 0) ** 2)
    estar[i] = np.maximum(B2, 0) / r.sigma2
def h1(evals, rung, model, eps, keep=None):
    ok = np.isfinite(evals) if keep is None else (np.isfinite(evals) & keep)
    y = np.log(np.maximum(evals[ok], eps)); X = [np.ones(ok.sum()), rung[ok].astype(float)] + [(model[ok] == mm).astype(float) for mm in models[1:]]
    X = np.column_stack(X); b = np.linalg.lstsq(X, y, rcond=None)[0]
    hi = (rung[ok] >= 3).astype(float); X2 = X.copy(); X2[:, 1] = hi; b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
    return b[1], b2[1]
rung = T.rung.values; model = T.model.values
pos = T.e.values > 0
h1rows = []
for name, eps, keep in [('floor_1e-3', 1e-3, None), ('floor_1e-5 (main)', 1e-5, None), ('floor_1e-7', 1e-7, None), ('positive_B2_only', 1e-12, pos)]:
    b, c = h1(T.e.values, rung, model, eps, keep)
    bs = np.array([h1(estar[:, k], rung, model, eps, keep) for k in range(Bn)])
    h1rows.append(dict(variant=name, n=int(np.isfinite(T.e.values).sum() if keep is None else keep.sum()), slope=b, lo=np.percentile(bs[:, 0], 2.5), hi=np.percentile(bs[:, 0], 97.5),
                       high_vs_low=c, hl_lo=np.percentile(bs[:, 1], 2.5), hl_hi=np.percentile(bs[:, 1], 97.5)))
share0 = T.assign(z=T.e <= 0).groupby('rung').z.mean().to_dict()
pd.DataFrame(h1rows).to_csv(f'{OUTR}/h1_floor.csv', index=False); res['share_e_zero_by_rung'] = share0
log('h1 floor', h1rows)

# ---------------------------------------------------------------- 3. framing refusals by condition; complete-case sensitivity
rr = []
for mod in models:
    raw = A.load_raw(mod, 'framing'); got = {}
    for r in raw:
        cnd = int(r['job_id'].split('_c')[-1]); usable = bool(r.get('ok')) and isinstance(LL.first_json(r.get('text')), dict)
        got.setdefault(cnd, [0, 0]); got[cnd][0] += 1; got[cnd][1] += (not usable)
    for cnd, (n, u) in sorted(got.items()):
        rr.append(dict(model=mod, cond=cnd, n=n, unusable=u))
pd.DataFrame(rr).to_csv(f'{OUTR}/framing_refusals_by_cond.csv', index=False)
SS_cc = {}; cc_n = {}
for mod, S in SS.items():
    comp = np.ones(S.F['immigr'].shape[0], bool)
    for v in list(LL.FR_OUT) + list(LL.FR_MED):
        comp &= np.isfinite(S.F[v]).all(1)
    S2 = A.Data(); S2.__dict__.update(S.__dict__)
    S2.F = {v: np.where(comp[:, None], a, np.nan) for v, a in S.F.items()}
    SS_cc[mod] = S2; cc_n[mod] = int(comp.sum())
res['framing_complete_personas'] = cc_n
fr_rows = []
for tag, SSx in [('all', SS), ('complete_case', SS_cc)]:
    for mod, S in SSx.items():
        for v in LL.FR_OUT:
            Am = S.F[v]; dd = Am[:, 0] - np.nanmean(Am[:, 1:], 1)
            fr_rows.append(dict(sample=tag, model=mod, item=v, ate_S=float(np.nanmean(dd)), n=int(np.isfinite(dd).sum())))
pd.DataFrame(fr_rows).to_csv(f'{OUTR}/framing_ate_complete_case.csv', index=False)
med_cc = RL.mediation_extra(D, SS_cc); med_cc.to_csv(f'{OUTR}/mediation_complete_case.csv', index=False)
log('framing done', cc_n)

# ---------------------------------------------------------------- 4. bootstrap intervals for per-model summaries
sd = RL.human_sd(D)
R2 = T[T.rung == 2].copy(); R2['sd'] = [sd[(s, it)] for s, it in zip(R2.study, R2.id.str.split(':').str[2:].str.join(':'))]
ci = []
def pct(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)
for mod in models:
    g = R2[R2.model == mod]; j = models.index(mod) + 1
    bs = [np.polyfit(reps[b, g.k.values, 0] / g.sd.values, reps[b, g.k.values, j] / g.sd.values, 1)[0] for b in range(Bn)]
    lo, hi = pct(bs); ci.append(dict(model=mod, stat='ate_slope', est=float(np.polyfit(g.theta_H / g.sd, g.theta_S / g.sd, 1)[0]), lo=lo, hi=hi))
    R3 = T[(T.rung == 3) & (T.model == mod)]
    for st in ['gss', 'ml1', 'fr']:
        g = R3[R3.study == st]
        def ratio(x, y):
            vh = np.var(x, ddof=1) - np.mean(g.se_H ** 2); vs = np.var(y, ddof=1) - np.mean(g.se_S ** 2)
            return np.sqrt(max(vs, 0)) / np.sqrt(vh) if vh > 0 else np.nan
        bs = [ratio(reps[b, g.k.values, 0], reps[b, g.k.values, j]) for b in range(Bn)]
        # replicate deviations carry extra sampling noise: subtract 2x the noise variance in the bootstrap world
        def ratio_b(x, y):
            vh = np.var(x, ddof=1) - 2 * np.mean(g.se_H ** 2); vs = np.var(y, ddof=1) - 2 * np.mean(g.se_S ** 2)
            return np.sqrt(max(vs, 0)) / np.sqrt(vh) if vh > 0 else np.nan
        bs = [ratio_b(reps[b, g.k.values, 0], reps[b, g.k.values, j]) for b in range(Bn)]
        lo, hi = pct(bs); ci.append(dict(model=mod, stat=f'het_ratio_{st}', est=float(ratio(g.theta_H.values, g.theta_S.values)), lo=lo, hi=hi))
    R6 = T[(T.rung == 6) & (T.model == mod)]
    for at in ['all', 'party', 'race', 'sex', 'educ']:
        g = R6 if at == 'all' else R6[R6.attr == at]
        bs = [np.polyfit(reps[b, g.k.values, 0], reps[b, g.k.values, j], 1)[0] for b in range(Bn)]
        lo, hi = pct(bs); ci.append(dict(model=mod, stat=f'r6_slope_{at}', est=float(np.polyfit(g.theta_H, g.theta_S, 1)[0]), lo=lo, hi=hi))
        bs = [np.corrcoef(reps[b, g.k.values, 0], reps[b, g.k.values, j])[0, 1] for b in range(Bn)]
        lo, hi = pct(bs); ci.append(dict(model=mod, stat=f'r6_r_{at}', est=float(np.corrcoef(g.theta_H, g.theta_S)[0, 1]), lo=lo, hi=hi))
pd.DataFrame(ci).to_csv(f'{OUTR}/bootstrap_cis.csv', index=False)
log('cis done')

# ---------------------------------------------------------------- 5. mechanism: EIV correction and placebo tests
MC = pd.read_csv('out/mechanism_cells.csv')
def wfit(y, xH, xst, w, se2H=None):
    X = np.column_stack([np.ones(len(y)), xH, xst]); W = w
    XtX = (X * W[:, None]).T @ X; Xty = (X * W[:, None]).T @ y
    if se2H is not None:
        XtX = XtX.copy(); XtX[1, 1] -= np.sum(W * se2H)
    return np.linalg.solve(XtX, Xty)
mrow = []; rng = np.random.default_rng(11)
STEREO = {m: pd.read_csv(f'out/stereo_{A.MODEL_FILE[m]}.csv') for m in models}
def dst_vec(g, st):
    piv = st.groupby(['group', 'kind', 'item'])['mean'].mean(); out = []
    for r in g.itertuples():
        key = 'spend:' + r.item.split(':')[1]
        try:
            out.append((piv[(r.sg, 'y', key)] - piv[(r.sg, 'std', key)]) - (piv[('all', 'y', key)] - piv[('all', 'std', key)]))
        except KeyError:
            out.append(np.nan)
    return np.array(out)
for mod in models:
    g = MC[MC.model == mod].copy()
    if not len(g):
        continue
    j = models.index(mod) + 1
    w = (1 / (g.se_H ** 2 + g.se_S.fillna(0) ** 2)).values; se2 = (g.se_H ** 2).values
    y, xH, xs = g.theta_S.values, g.theta_H.values, g.d_st.values
    b_naive = wfit(y, xH, xs, w); b_eiv = wfit(y, xH, xs, w, se2)
    # reliability of human deviations (precision-weighted)
    mx = np.average(xH, weights=w); rel = 1 - np.sum(w * se2) / np.sum(w * (xH - mx) ** 2)
    st = STEREO[mod]; reps_st = sorted(st.rep.unique()); bb = []
    for b in range(Bn):
        pick = rng.choice(reps_st, len(reps_st), replace=True)
        stb = pd.concat([st[st.rep == p].assign(rep=ii) for ii, p in enumerate(pick)])
        dl = dst_vec(g, stb)
        if not np.isfinite(dl).all():
            continue
        # bootstrap-world human deviations carry noise var 2*se2 relative to truth
        bb.append(wfit(reps[b, g.k.values, j], reps[b, g.k.values, 0], dl, w, 2 * se2))
    bb = np.array(bb)
    # placebo A: other models' stereotypes
    plac = {}
    for om in models:
        if om == mod:
            continue
        dl = dst_vec(g, STEREO[om])
        okp = np.isfinite(dl)
        if okp.sum() > 20:
            plac[om] = float(wfit(y[okp], xH[okp], dl[okp], w[okp], se2[okp])[2])
    # placebo B: permute stereotyped deviations across groups within item
    perm = []
    items = g.item.values
    for _ in range(2000):
        xp = xs.copy()
        for it in np.unique(items):
            m_ = items == it; xp[m_] = rng.permutation(xp[m_])
        perm.append(wfit(y, xH, xp, w, se2)[2])
    perm = np.array(perm)
    mrow.append(dict(model=mod, n=len(g), reliability_H=float(rel), b_H_naive=b_naive[1], b_st_naive=b_naive[2], b_H_eiv=b_eiv[1], b_st_eiv=b_eiv[2],
                     b_st_eiv_lo=np.percentile(bb[:, 2], 2.5), b_st_eiv_hi=np.percentile(bb[:, 2], 97.5), p_eiv=float(np.mean(bb[:, 2] <= 0)),
                     b_H_eiv_lo=np.percentile(bb[:, 1], 2.5), b_H_eiv_hi=np.percentile(bb[:, 1], 97.5),
                     perm_p=float(np.mean(perm >= b_eiv[2])), perm_q95=float(np.percentile(perm, 95)), n_boot_usable=int(len(bb)),
                     placebo_other_models=json.dumps(plac)))
pd.DataFrame(mrow).to_csv(f'{OUTR}/mechanism_eiv_placebo.csv', index=False)

# ---------------------------------------------------------------- 6. small facts
fl = []
for mod in models:
    raw = A.load_raw(mod, 'persona'); n_by = {}
    for r in raw:
        jj = J.get(r['job_id'])
        if jj and jj['study'] == 'intervention':
            n_by[jj['attr']] = n_by.get(jj['attr'], 0) + 1
    fl.append(dict(model=mod, **n_by))
pd.DataFrame(fl).to_csv(f'{OUTR}/intervention_counts.csv', index=False)
res['rung0_pattern_by_study'] = pd.read_csv('out/skill_by_study.csv').query('rung == 0')[['model', 'study', 'skill', 'r_pattern']].to_dict('records')
json.dump(res, open(f'{OUTR}/diag_facts.json', 'w'), indent=1, default=float)
log('DIAGNOSTICS PART 1 DONE')
