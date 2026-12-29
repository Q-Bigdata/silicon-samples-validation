"""Extended validation, sensitivity, and psychometric diagnostics (-> out_diag2/).

Runs after run_ladder.py full and diagnostics_part1.py, in the same working directory. Reads out/ and writes out_diag2/.
None of these analyses was pre-registered. Each section is a function; main() runs them all.
Usage: python3 code/diagnostics_part2.py [section ...]
"""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats, optimize
import analyze as A, ladder_lib as LL, ladder_stats as ST
import run_ladder as RL
from analyze import GSS_ITEMS, SPEND, ABI, SJ, PA, FR_VARS, ATTRS

OUT2 = 'out_diag2'
os.makedirs(OUT2, exist_ok=True)
log = A.log
MODELS = [m for m in LL.MODELS if A.has_data(m)]
MLAB = LL.MLAB
FACTS = {}


def save(df, name):
    df.to_csv(f'{OUT2}/{name}.csv', index=False)
    return df


def load_state():
    G = {}
    G['D'] = A.build(); G['J'] = A.load_jobs()
    G['SS'] = {m: A.build_silicon(G['D'], m, G['J']) for m in MODELS}
    G['T'] = pd.read_csv('out/estimands.csv')
    G['reps'] = np.load('out/boot_reps.npy').astype(float)
    G['sd'] = RL.human_sd(G['D'])
    return G


def pct(x, q=(2.5, 97.5)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))) if len(x) else (np.nan, np.nan)


# ============================================================================ 1. distributions (rung 0)
def _bins_from_human(yh_all, k=5):
    q = np.nanpercentile(yh_all, np.linspace(0, 100, k + 1)[1:-1])
    return np.unique(q)


def _hist(y, cats=None, edges=None):
    y = y[np.isfinite(y)]
    if cats is not None:
        return np.array([(y == c).mean() for c in cats]) if len(y) else None
    idx = np.searchsorted(edges, y, side='right')
    return np.bincount(idx, minlength=len(edges) + 1) / len(y) if len(y) else None


def _tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def distributions(G, n_draw=200, seed=3):
    """Arm-specific TVD between silicon and persona-matched human answers, with two references:
    (i) a uniform distribution over the response categories (the distributional analogue of the midpoint);
    (ii) the sampling floor: TVD between the persona-matched human answers and an equal-size random draw of
    other human respondents in the same arm (what a perfect proxy drawing from the human population would score)."""
    D, SS = G['D'], G['SS']; rng = np.random.default_rng(seed)
    rows = []
    cells = []   # (study, item, arm, yh_matched, ys_by_model, yh_pool, cats, edges, type)
    hr = D.pg_row; harm = D.g_arm[hr]
    for it in GSS_ITEMS:
        cats = [-1, 0, 1] if it.startswith('spend') else [0, 1]
        for a in ([0, 1] if it.startswith('spend') else [0]):
            selp = (harm == a) if it.startswith('spend') else np.ones(len(hr), bool)
            yh = D.g_y[it][hr][selp]
            ys = {m: (np.where(harm == 0, S.Ystd[it], S.Yy[it]) if it.startswith('spend') else S.Ystd[it])[selp] for m, S in SS.items()}
            pool_mask = np.ones(len(D.g), bool); pool_mask[hr] = False
            if it.startswith('spend'):
                pool_mask &= D.g_arm == a
            cells.append(('gss', it, a, yh, ys, D.g_y[it][pool_mask], cats, None, 'categorical'))
    mr = D.pm_row
    disc = {'sunk': list(range(1, 10)), 'disease': [0, 1], 'scales': [0, 1], 'reciprocity': [0, 1], 'allowed': [0, 1], 'quote': list(range(1, 10))}
    for eff in LL.ML1_EFFECTS:
        th = D.m_arm[eff][mr]
        for a in [0, 1]:
            yh = D.m_y[eff][mr][th == a]
            ys = {m: np.where(th == 1, S.M1[eff], S.M0[eff])[th == a] for m, S in SS.items()}
            pool_mask = np.ones(len(D.m), bool); pool_mask[mr] = False; pool_mask &= D.m_arm[eff] == a
            pool = D.m_y[eff][pool_mask]
            if eff in disc:
                cells.append(('ml1', eff, a, yh, ys, pool, disc[eff], None, 'categorical'))
            else:
                cells.append(('ml1', eff, a, yh, ys, pool, None, _bins_from_human(D.m_y[eff][D.m_arm[eff] == a]), 'binned quintiles'))
    for c in SJ + PA:
        yh = D.m_y[c][mr]; ys = {m: S.Msc[c] for m, S in SS.items()}
        pool_mask = np.ones(len(D.m), bool); pool_mask[mr] = False
        cells.append(('ml1', c, 0, yh, ys, D.m_y[c][pool_mask], list(range(1, 8)), None, 'categorical'))
    cond = D.f['cond'].values.astype(int)
    frc = {'immigr': [1, 2, 3, 4], 'english': [1, 2, 3, 4], 'cong_mesg': [0, 1], 'anti_info': [0, 1],
           'emo': list(range(3, 13)), 'p_harm': list(range(2, 9))}
    for v, cats in frc.items():
        for c in [1, 2, 3, 4]:
            sel = cond == c
            yh = D.f[v].values.astype(float)[sel]
            ys = {m: S.F[v][sel, c - 1] for m, S in SS.items()}
            cells.append(('fr', v, c, yh, ys, None, cats, None, 'categorical'))
    for (study, it, a, yh, ys, pool, cats, edges, typ) in cells:
        for m in MODELS:
            ok = np.isfinite(yh) & np.isfinite(ys[m])
            if ok.sum() < 10:
                continue
            h = _hist(yh[ok], cats, edges); s = _hist(ys[m][ok], cats, edges)
            ncat = len(cats) if cats is not None else len(edges) + 1
            uni = np.full(ncat, 1 / ncat)
            n = int(ok.sum())
            if pool is not None and np.isfinite(pool).sum() > n:
                pp = pool[np.isfinite(pool)]
                fl = [_tvd(h, _hist(rng.choice(pp, n, replace=False), cats, edges)) for _ in range(n_draw)]
                floor = float(np.mean(fl))
            else:
                # framing: no outside pool; parametric floor = expected TVD between the observed human histogram and a
                # multinomial sample of the same size drawn from it
                fl = [_tvd(h, rng.multinomial(n, h) / n) for _ in range(n_draw)]
                floor = float(np.mean(fl))
            rows.append(dict(model=m, study=study, item=it, arm=a, type=typ, n=n, tvd_S=_tvd(h, s), tvd_uniform=_tvd(h, uni),
                             tvd_floor=floor, sd_ratio=float(np.std(ys[m][ok]) / np.std(yh[ok])) if np.std(yh[ok]) > 0 else np.nan,
                             mean_err_sd=float((np.mean(ys[m][ok]) - np.mean(yh[ok])) / np.std(yh[ok])) if np.std(yh[ok]) > 0 else np.nan,
                             modal_share_S=float(s.max()), modal_share_H=float(h.max())))
    R = save(pd.DataFrame(rows), 'r0_distributions')
    # framing floor: within-arm split-half of humans (two halves of n/2 each), rescaled to n by sqrt(2) (TVD ~ 1/sqrt(n))
    summ = []
    for (m, st), g in list(R.groupby(['model', 'study'])) + [((m, 'all'), R[R.model == m]) for m in MODELS] + \
            [(('pooled', st), R[R.study == st]) for st in ['gss', 'ml1', 'fr']] + [(('pooled', 'all'), R)]:
        summ.append(dict(model=m, study=st, cells=len(g), mean_tvd_S=g.tvd_S.mean(), median_tvd_S=g.tvd_S.median(),
                         mean_tvd_uniform=g.tvd_uniform.mean(), share_beats_uniform=float((g.tvd_S < g.tvd_uniform).mean()),
                         mean_tvd_floor=g.tvd_floor.mean(), median_sd_ratio=g.sd_ratio.median(),
                         share_compressed=float((g.sd_ratio < 1).mean())))
    S = save(pd.DataFrame(summ), 'r0_distributions_summary')
    # worked example: welfare vs assistance to the poor, category shares by form
    ex = []
    for a, form in [(0, 'welfare (standard)'), (1, 'assistance to the poor (Version Y)')]:
        yh = D.g_y['spend:fare'][D.g_arm == a]
        ex.append(dict(source='Human (all GSS)', form=form, **{k: float(np.mean(yh[np.isfinite(yh)] == v)) for k, v in [('too_little', 1), ('about_right', 0), ('too_much', -1)]}))
        for m, S_ in SS.items():
            y = (S_.Ystd if a == 0 else S_.Yy)['spend:fare']; y = y[np.isfinite(y)]
            ex.append(dict(source=MLAB[m], form=form, **{k: float(np.mean(y == v)) for k, v in [('too_little', 1), ('about_right', 0), ('too_much', -1)]}))
    save(pd.DataFrame(ex), 'r0_welfare_example')
    log('distributions', S[S.study == 'all'].round(3).to_dict('records'))
    return R


def personalization_shuffle(G, n_perm=200, seed=5):
    """Exact agreement of silicon twin with its source respondent versus the same silicon answers shuffled
    across personas within item and arm (preserves both marginals)."""
    D, SS = G['D'], G['SS']; rng = np.random.default_rng(seed)
    hr = D.pg_row; harm = D.g_arm[hr]; rows = []
    for m, S in SS.items():
        for it in GSS_ITEMS:
            for a in ([0, 1] if it.startswith('spend') else [0]):
                sel = (harm == a) if it.startswith('spend') else np.ones(len(hr), bool)
                yh = D.g_y[it][hr][sel]
                ys = (np.where(harm == 0, S.Ystd[it], S.Yy[it]) if it.startswith('spend') else S.Ystd[it])[sel]
                ok = np.isfinite(yh) & np.isfinite(ys)
                if ok.sum() < 20:
                    continue
                real = float(np.mean(yh[ok] == ys[ok]))
                sh = np.mean([np.mean(yh[ok] == rng.permutation(ys[ok])) for _ in range(n_perm)])
                rows.append(dict(model=m, study='gss', item=it, arm=a, n=int(ok.sum()), exact_real=real, exact_shuffled=float(sh)))
        mr = D.pm_row
        for eff in ['sunk', 'disease', 'scales', 'reciprocity', 'allowed', 'quote']:
            th = D.m_arm[eff][mr]
            for a in [0, 1]:
                yh = D.m_y[eff][mr][th == a]; ys = np.where(th == 1, S.M1[eff], S.M0[eff])[th == a]
                ok = np.isfinite(yh) & np.isfinite(ys)
                if ok.sum() < 20:
                    continue
                rows.append(dict(model=m, study='ml1', item=eff, arm=a, n=int(ok.sum()), exact_real=float(np.mean(yh[ok] == ys[ok])),
                                 exact_shuffled=float(np.mean([np.mean(yh[ok] == rng.permutation(ys[ok])) for _ in range(n_perm)]))))
        for c in SJ + PA:
            yh = D.m_y[c][mr]; ys = S.Msc[c]; ok = np.isfinite(yh) & np.isfinite(ys)
            rows.append(dict(model=m, study='ml1', item=c, arm=0, n=int(ok.sum()), exact_real=float(np.mean(yh[ok] == ys[ok])),
                             exact_shuffled=float(np.mean([np.mean(yh[ok] == rng.permutation(ys[ok])) for _ in range(n_perm)]))))
        cond = D.f['cond'].values.astype(int)
        for v in ['immigr', 'english', 'cong_mesg', 'anti_info']:
            for c in [1, 2, 3, 4]:
                sel = cond == c; yh = D.f[v].values.astype(float)[sel]; ys = S.F[v][sel, c - 1]
                ok = np.isfinite(yh) & np.isfinite(ys)
                if ok.sum() < 20:
                    continue
                rows.append(dict(model=m, study='fr', item=v, arm=c, n=int(ok.sum()), exact_real=float(np.mean(yh[ok] == ys[ok])),
                                 exact_shuffled=float(np.mean([np.mean(yh[ok] == rng.permutation(ys[ok])) for _ in range(n_perm)]))))
    R = save(pd.DataFrame(rows), 'personalization_shuffle')
    s = R.groupby(['model', 'study'])[['exact_real', 'exact_shuffled']].mean().reset_index()
    s2 = R.groupby('model')[['exact_real', 'exact_shuffled']].mean().reset_index().assign(study='all')
    out = save(pd.concat([s, s2]).assign(gain=lambda d: d.exact_real - d.exact_shuffled), 'personalization_shuffle_summary')
    log('shuffle', out[out.study == 'all'].round(3).to_dict('records'))
    return out


# ============================================================================ 2. levels versus contrasts (rungs 0 and 2 on the same items)
def levels_vs_contrasts(G):
    """For every two-arm experiment: silicon-minus-human arm-mean errors e0, e1 in human outcome SD units,
    computed on silicon personas with both arms observed so that e1 - e0 equals the ATE error exactly.
    Framing: arm 1 = story 1, arm 0 = equal-weight mixture of stories 2-4 (as in the ATE)."""
    D, SS, sd = G['D'], G['SS'], G['sd']; rows = []
    for m, S in SS.items():
        for it in SPEND:
            yh = D.g_y[it]; s = sd[('gss', it)]
            mh1 = np.nanmean(yh[D.g_arm == 1]); mh0 = np.nanmean(yh[D.g_arm == 0])
            ok = np.isfinite(S.Ystd[it]) & np.isfinite(S.Yy[it])
            ms1, ms0 = S.Yy[it][ok].mean(), S.Ystd[it][ok].mean()
            rows.append(dict(model=m, study='gss', item=it, paradigm='gss:' + it, mid=0.0, sd=s, mH0=mh0, mH1=mh1, mS0=ms0, mS1=ms1, n_pairs=int(ok.sum())))
        for eff in LL.ML1_EFFECTS:
            yh = D.m_y[eff]; t = D.m_arm[eff]; s = sd[('ml1', eff)]
            mh1 = np.nanmean(yh[t == 1]); mh0 = np.nanmean(yh[t == 0])
            ok = np.isfinite(S.M1[eff]) & np.isfinite(S.M0[eff])
            par = 'ml1:anchoring' if eff.startswith('anch') else 'ml1:' + eff
            mid = RL.null_value(type('r', (), dict(id=f'ml1:R0:{eff}:arm0', rung=0))(), D)
            rows.append(dict(model=m, study='ml1', item=eff, paradigm=par, mid=mid, sd=s, mH0=mh0, mH1=mh1, mS0=S.M0[eff][ok].mean(), mS1=S.M1[eff][ok].mean(), n_pairs=int(ok.sum())))
        Tm = D.f['T'].values
        for v in LL.FR_OUT:
            yh = D.f[v].values.astype(float); s = sd[('fr', v)]
            Am = S.F[v]; ok = np.isfinite(Am[:, 0]) & np.isfinite(np.nanmean(Am[:, 1:], 1))
            mid = {'immigr': 2.5, 'english': 2.5, 'cong_mesg': 0.5, 'anti_info': 0.5}[v]
            rows.append(dict(model=m, study='fr', item=v, paradigm='fr:framing', mid=mid, sd=s, mH0=yh[Tm == 0].mean(), mH1=yh[Tm == 1].mean(),
                             mS0=np.nanmean(Am[ok, 1:], 1).mean(), mS1=Am[ok, 0].mean(), n_pairs=int(ok.sum())))
    R = pd.DataFrame(rows)
    R['e0'] = (R.mS0 - R.mH0) / R.sd; R['e1'] = (R.mS1 - R.mH1) / R.sd
    R['level_err'] = (R.e0 + R.e1) / 2; R['contrast_err'] = R.e1 - R.e0
    R['dH'] = (R.mH1 - R.mH0) / R.sd; R['dS'] = (R.mS1 - R.mS0) / R.sd
    R['mid_level_err'] = ((R.mid - R.mH0) + (R.mid - R.mH1)) / 2 / R.sd
    R['mean_sq_arm_err'] = (R.e0 ** 2 + R.e1 ** 2) / 2
    R['check_identity'] = R.mean_sq_arm_err - (R.level_err ** 2 + R.contrast_err ** 2 / 4)
    save(R, 'levels_vs_contrasts')
    summ = []
    for (m, st), g in list(R.groupby(['model', 'study'])) + [((m, 'all'), R[R.model == m]) for m in MODELS] + \
            [(('pooled', st), R[R.study == st]) for st in ['gss', 'ml1', 'fr']] + [(('pooled', 'all'), R)]:
        g2 = g[np.isfinite(g.mid)]
        summ.append(dict(model=m, study=st, n=len(g), rms_level_err=float(np.sqrt(np.mean(g.level_err ** 2))),
                         rms_contrast_err=float(np.sqrt(np.mean(g.contrast_err ** 2))), rms_dH=float(np.sqrt(np.mean(g.dH ** 2))),
                         rms_mid_level_err=float(np.sqrt(np.mean(g2.mid_level_err ** 2))) if len(g2) else np.nan,
                         share_contrast_gt_level=float(np.mean(np.abs(g.contrast_err) > np.abs(g.level_err))),
                         share_level_ok_contrast_bad=float(np.mean((np.abs(g.level_err) < 0.2) & (np.abs(g.contrast_err) > 0.2))),
                         share_level_ok=float(np.mean(np.abs(g.level_err) < 0.2)),
                         corr_e0_e1=float(np.corrcoef(g.e0, g.e1)[0, 1]) if len(g) > 2 else np.nan))
    S = save(pd.DataFrame(summ), 'levels_vs_contrasts_summary')
    log('levels', S[S.model == 'pooled'].round(3).to_dict('records'))
    return R


# ============================================================================ 3. task composition: calibration, skill and signs
PARADIGM = lambda study, item: ('ml1:anchoring' if item.startswith('anch') else f'{study}:{item}') if study != 'fr' else 'fr:framing'


def _skill_rows(T, D):
    T = T.copy()
    T['null'] = [RL.null_value(r, D) for r in T.itertuples()]
    T = T[np.isfinite(T['null'])].copy()
    T['mse_S'] = (T.theta_S - T.theta_H) ** 2 - T.se_H ** 2 - T.se_S.fillna(0) ** 2
    T['mse_0'] = (T['null'] - T.theta_H) ** 2 - T.se_H ** 2
    T['w'] = 1 / T.sigma2
    return T


def _skill(g, wcol='w'):
    return 1 - np.sum(g[wcol] * g.mse_S) / np.sum(g[wcol] * g.mse_0)


def _boot_skill(g, reps, wcol='w'):
    j = np.array([MODELS.index(m) + 1 for m in g.model]); k = g.k.values; w = g[wcol].values
    out = []
    for b in range(reps.shape[0]):
        tS = reps[b, k, j]; tH = reps[b, k, 0]
        mS = (tS - tH) ** 2 - 2 * (g.se_H.values ** 2 + g.se_S.fillna(0).values ** 2)
        m0 = (g['null'].values - tH) ** 2 - 2 * g.se_H.values ** 2
        ok = np.isfinite(mS) & np.isfinite(m0)
        num, den = np.sum(w[ok] * mS[ok]), np.sum(w[ok] * m0[ok])
        out.append((1 - num / den, num, den, den - num))
    return np.array(out)


def task_composition(G):
    D, T, reps, sd = G['D'], G['T'], G['reps'], G['sd']
    R2 = _skill_rows(T[T.rung == 2], D)
    R2['item'] = R2.id.str.split(':', n=2).str[2]
    R2['paradigm'] = [PARADIGM(s, i) for s, i in zip(R2.study, R2.item)]
    R2['sd'] = [sd[(s, i)] for s, i in zip(R2.study, R2.item)]
    R2['dH'] = R2.theta_H / R2.sd; R2['dS'] = R2.theta_S / R2.sd
    # equal-paradigm weights: within each model, weights rescaled so that every paradigm has the same total weight
    R2['w_eqpar'] = R2.w / R2.groupby(['model', 'paradigm']).w.transform('sum')
    rows = []
    variants = [('all 27', lambda g: g), ('omit anchoring', lambda g: g[g.paradigm != 'ml1:anchoring']),
                ('omit TV response scale', lambda g: g[g.paradigm != 'ml1:scales']),
                ('omit anchoring and TV scale', lambda g: g[~g.paradigm.isin(['ml1:anchoring', 'ml1:scales'])]),
                ('omit reciprocity', lambda g: g[g.paradigm != 'ml1:reciprocity']),
                ('GSS only', lambda g: g[g.study == 'gss']), ('ML1 only', lambda g: g[g.study == 'ml1']), ('framing only', lambda g: g[g.study == 'fr'])]
    for m in MODELS + ['pooled']:
        gm = R2 if m == 'pooled' else R2[R2.model == m]
        for name, f in variants:
            g = f(gm)
            bs = _boot_skill(g, reps)
            slope = np.polyfit(g.dH, g.dS, 1)[0] if m != 'pooled' else np.nan
            rows.append(dict(model=m, variant=name, n=len(g), skill=_skill(g), skill_lo=pct(bs[:, 0])[0], skill_hi=pct(bs[:, 0])[1],
                             loss_reduction=float(np.sum(g.w * (g.mse_0 - g.mse_S))), slope=slope,
                             mae_skill=float(1 - np.mean(np.abs(g.dS - g.dH)) / np.mean(np.abs(g.dH))),
                             beats_null=float(np.mean(g.mse_S < g.mse_0))))
        g = gm
        bs = _boot_skill(g, reps, 'w_eqpar')
        rows.append(dict(model=m, variant='equal paradigm weights', n=len(g), skill=_skill(g, 'w_eqpar'), skill_lo=pct(bs[:, 0])[0], skill_hi=pct(bs[:, 0])[1]))
        if m != 'pooled':
            # anchoring averaged into one point (paradigm-level sensitivity)
            g1 = gm.copy(); an = g1.paradigm == 'ml1:anchoring'
            avg = g1[an][['dH', 'dS']].mean()
            g2 = pd.concat([g1[~an], pd.DataFrame([dict(dH=avg.dH, dS=avg.dS)])])
            rows.append(dict(model=m, variant='anchoring averaged to one point', n=len(g2), slope=np.polyfit(g2.dH, g2.dS, 1)[0]))
    V = save(pd.DataFrame(rows), 'ate_task_composition')
    # leave-one-paradigm-out
    lo = []
    for m in MODELS + ['pooled']:
        gm = R2 if m == 'pooled' else R2[R2.model == m]
        for p in sorted(gm.paradigm.unique()):
            g = gm[gm.paradigm != p]
            lo.append(dict(model=m, omitted=p, skill=_skill(g), slope=np.polyfit(g.dH, g.dS, 1)[0] if m != 'pooled' else np.nan))
    L = save(pd.DataFrame(lo), 'ate_leave_one_paradigm_out')
    # signs by study with benchmarks
    sg = []
    for m in MODELS:
        g = R2[R2.model == m].copy()
        g['sig'] = np.abs(g.theta_H / g.se_H) > 1.96
        for st in ['gss', 'ml1', 'fr', 'all']:
            h = g if st == 'all' else g[g.study == st]
            for subset, hh in [('all', h), ('significant', h[h.sig])]:
                if not len(hh):
                    continue
                same = np.sign(hh.dS) == np.sign(hh.dH)
                band = np.abs(hh.dS) >= 0.05
                # study-wise majority-sign benchmark (uses the human signs: an upper bound for a constant rule)
                maj = hh.groupby('study').dH.transform(lambda x: np.sign(np.sign(x).sum()) if np.sign(x).sum() != 0 else 1.0)
                sg.append(dict(model=m, study=st, subset=subset, n=len(hh), sign_agree=float(same.mean()), n_agree=int(same.sum()),
                               n_near_zero=int((~band).sum()), sign_agree_outside_band=float(same[band].mean()) if band.any() else np.nan,
                               n_outside_band=int(band.sum()),
                               constant_positive=float(np.mean(hh.dH > 0)), study_majority_rule=float(np.mean(np.sign(hh.dH) == maj))))
    S = save(pd.DataFrame(sg), 'ate_signs_by_study')
    log('ate composition', V[V.model == 'pooled'].round(3).to_dict('records'))
    return V, L, S


# ============================================================================ 4. skill: components, denominators, truncation, covariance
def skill_components(G):
    D, T, reps = G['D'], G['T'], G['reps']
    Tk = _skill_rows(T, D); rows = []
    for m in MODELS + ['pooled']:
        for rung in sorted(Tk.rung.unique()):
            g = Tk[(Tk.rung == rung) & ((Tk.model == m) if m != 'pooled' else True)]
            bs = _boot_skill(g, reps)
            num, den = float(np.sum(g.w * g.mse_S)), float(np.sum(g.w * g.mse_0))
            rows.append(dict(model=m, rung=int(rung), n=len(g), skill=1 - num / den, weighted_loss_S=num, weighted_loss_null=den,
                             loss_difference=den - num, loss_diff_lo=pct(bs[:, 3])[0], loss_diff_hi=pct(bs[:, 3])[1],
                             share_boot_den_nonpos=float(np.mean(bs[:, 2] <= 0)), share_boot_skill_gt1=float(np.mean(bs[:, 0] > 1)),
                             skill_lo=pct(bs[:, 0])[0], skill_hi=pct(bs[:, 0])[1],
                             skill_raw_uncorrected=float(1 - np.sum(g.w * (g.theta_S - g.theta_H) ** 2) / np.sum(g.w * (g['null'] - g.theta_H) ** 2)),
                             beats_null=float(np.mean(g.mse_S < g.mse_0)),
                             mae_ratio_skill=float(1 - np.sum(np.sqrt(g.w) * np.abs(g.theta_S - g.theta_H)) / np.sum(np.sqrt(g.w) * np.abs(g['null'] - g.theta_H)))))
    C = save(pd.DataFrame(rows), 'skill_components')
    # n_eq: truncated (as implemented) vs signed (as written in the plan, SI S8 section 6)
    ne = []
    for m in MODELS + ['pooled']:
        for rung in sorted(T.rung.unique()):
            g = T[(T.rung == rung) & ((T.model == m) if m != 'pooled' else True)]
            e_signed = (g.B2 / g.sigma2).values
            ne.append(dict(model=m, rung=int(rung), n_eq_truncated=ST.rung_neq(g.e.values),
                           n_eq_signed=(1 / np.mean(e_signed)) if np.mean(e_signed) > 0 else np.inf,
                           share_nonpositive=float(np.mean(g.B2 <= 0))))
    save(pd.DataFrame(ne), 'neq_truncation')
    log('skill components', C[C.model == 'pooled'].round(3).to_dict('records'))
    return C


def _boot_linked_one(seed):
    D, SS = A._G['D'], A._G['SS']
    rng = np.random.default_rng(seed)
    ig = rng.integers(0, len(D.g), len(D.g)); im = rng.integers(0, len(D.m), len(D.m)); ifr = rng.integers(0, len(D.f), len(D.f))
    # personas follow their source respondents: each persona enters as often as its source row was drawn
    cg = np.bincount(ig, minlength=len(D.g)); cm = np.bincount(im, minlength=len(D.m))
    ipg = np.repeat(np.arange(len(D.pg)), cg[D.pg_row]); ipm = np.repeat(np.arange(len(D.pm)), cm[D.pm_row])
    if len(ipg) < 50 or len(ipm) < 50:
        return None
    E = A.compute_all(D, SS, ig, ipg, im, ipm, ifr)
    cols = ['theta_H'] + ['S:' + m for m in SS]
    return np.array([[e[c] for c in cols] for e in E], float)


def linked_covariance(G, B=200, nproc=2):
    """Linked bootstrap in which personas are resampled together with their source respondents (all studies).
    Estimates Cov(theta_S, theta_H) and the covariance-corrected excess error B2 + 2 Cov, then recomputes skill."""
    from multiprocessing import Pool
    A._G['D'] = G['D']; A._G['SS'] = G['SS']; A._G['kw'] = {}
    with Pool(nproc) as pool:
        out = pool.map(_boot_linked_one, list(range(5000, 5000 + B)), chunksize=4)
    reps = np.stack([o for o in out if o is not None])
    np.save(f'{OUT2}/boot_linked.npy', reps.astype(np.float32))
    T = G['T'].copy(); D = G['D']
    cov = []
    for r in T.itertuples():
        j = MODELS.index(r.model) + 1
        x, y = reps[:, r.k, 0], reps[:, r.k, j]; ok = np.isfinite(x) & np.isfinite(y)
        cov.append(np.cov(x[ok], y[ok])[0, 1] if ok.sum() > 20 else 0.0)
    T['cov_SH'] = cov
    Tk = _skill_rows(T, D)
    Tk['mse_S_cov'] = Tk.mse_S + 2 * Tk.cov_SH
    rows = []
    for m in MODELS + ['pooled']:
        for rung in sorted(Tk.rung.unique()):
            g = Tk[(Tk.rung == rung) & ((Tk.model == m) if m != 'pooled' else True)]
            rows.append(dict(model=m, rung=int(rung), skill_main=_skill(g), skill_cov_corrected=float(1 - np.sum(g.w * g.mse_S_cov) / np.sum(g.w * g.mse_0)),
                             median_abs_corr=float(np.median(np.abs(g.cov_SH / (g.se_H * g.se_S.replace(0, np.nan))))),
                             mean_2cov_over_noise=float(np.mean(2 * g.cov_SH / (g.se_H ** 2 + g.se_S.fillna(0) ** 2)))))
    C = save(pd.DataFrame(rows), 'skill_linked_covariance')
    save(T[['id', 'model', 'rung', 'study', 'cov_SH']], 'linked_covariance_rows')
    log('linked cov', C[C.model == 'pooled'].round(3).to_dict('records'))
    return C


def skill_robustness(G):
    """Skill under the Table S9 variants (persona-subsample human estimands, GSS weights, complete personas, strict parsing,
    replies without thinking blocks). Standard errors and sigma2 are held at the main analysis values (fixed-variance check)."""
    D, J, SS, T = G['D'], G['J'], G['SS'], G['T']
    se_tab = T.set_index(['id', 'model'])[['se_H', 'se_S', 'sigma2', 'k']]

    def no_thinking(m):
        orig = A.load_raw
        def lr(model, study):
            rows = orig(model, study)
            return [r for r in rows if not (int(r.get('n_thinking') or 0) > 0)]
        A.load_raw = lr
        try:
            return A.build_silicon(D, m, J)
        finally:
            A.load_raw = orig
    variants = {
        'main': dict(SS=SS, kw={}),
        'persona_sample_human': dict(SS=SS, kw=dict(human_persona_only=True)),
        'gss_weighted': dict(SS=SS, kw=dict(weighted=True)),
        'complete_personas': dict(SS=RL.drop_incomplete(SS), kw={}),
        'strict_parsing': dict(SS={m: A.build_silicon(D, m, J, strict=True) for m in MODELS}, kw={}),
        'no_thinking_replies': dict(SS={m: no_thinking(m) for m in MODELS}, kw={}),
    }
    rows = []
    for name, v in variants.items():
        E = pd.DataFrame(A.compute_all(D, v['SS'], **v['kw']))
        recs = []
        for _, e in E.iterrows():
            for m in MODELS:
                if (e['id'], m) not in se_tab.index:
                    continue
                seH, seS, s2, k = se_tab.loc[(e['id'], m)]
                thS, thH = e['S:' + m], e['theta_H']
                if not (np.isfinite(thS) and np.isfinite(thH)):
                    continue
                recs.append(dict(id=e['id'], study=e['study'], rung=e['rung'], model=m, theta_H=thH, theta_S=thS, se_H=seH, se_S=seS, sigma2=s2, k=k))
        P = _skill_rows(pd.DataFrame(recs), D)
        for m in MODELS + ['pooled']:
            for rung in sorted(P.rung.unique()):
                g = P[(P.rung == rung) & ((P.model == m) if m != 'pooled' else True)]
                if len(g):
                    rows.append(dict(variant=name, model=m, rung=int(rung), n=len(g), skill=_skill(g)))
    R = save(pd.DataFrame(rows), 'skill_robustness')
    log('skill robustness', R[R.model == 'pooled'].pivot(index='variant', columns='rung', values='skill').round(3).to_dict())
    return R


# ============================================================================ 5. heterogeneity units and plan definitions
def heterogeneity_units(G):
    D, T, reps, sd = G['D'], G['T'], G['reps'], G['sd']
    R3 = T[T.rung == 3].copy(); rows = []
    R3['sdk'] = [sd[(s, it)] for s, it in zip(R3.study, R3['item'])]
    for m in MODELS:
        j = MODELS.index(m) + 1
        for st in ['gss', 'ml1', 'fr']:
            g = R3[(R3.model == m) & (R3.study == st)]
            for units in ['original', 'human_sd']:
                f = (1 / g.sdk.values) if units == 'human_sd' else np.ones(len(g))
                x, y = g.theta_H.values * f, g.theta_S.values * f; seH, seS = g.se_H.values * f, g.se_S.fillna(0).values * f

                def both(x, y, c=1):
                    vh = np.var(x, ddof=1) - c * np.mean(seH ** 2); vs = np.var(y, ddof=1) - c * np.mean(seS ** 2)
                    return np.sqrt(max(vs, 0)) / np.sqrt(vh) if vh > 0 else np.nan

                def human_only(x, y, c=1):
                    vh = np.var(x, ddof=1) - c * np.mean(seH ** 2)
                    return np.std(y, ddof=1) / np.sqrt(vh) if vh > 0 else np.nan
                bs = np.array([both(reps[b, g.k.values, 0] * f, reps[b, g.k.values, j] * f, 2) for b in range(reps.shape[0])])
                bs2 = np.array([human_only(reps[b, g.k.values, 0] * f, reps[b, g.k.values, j] * f, 2) for b in range(reps.shape[0])])
                rows.append(dict(model=m, study=st, units=units, n_cells=len(g), ratio_both_corrected=both(x, y), lo=pct(bs)[0], hi=pct(bs)[1],
                                 n_finite_draws=int(np.isfinite(bs).sum()),
                                 ratio_planned_human_only=human_only(x, y), lo_planned=pct(bs2)[0], hi_planned=pct(bs2)[1]))
    H = save(pd.DataFrame(rows), 'het_units_definitions')
    # GSS: one contrast per binary split and leave-one-item-out
    gss = R3[R3.study == 'gss']
    keep_levels = {'sex=Female', 'race=Black', 'educ=BA+', 'party=Dem', 'party=Rep', 'ideo=Lib', 'ideo=Con', 'age=<35', 'age=65+'}
    rr = []
    for m in MODELS:
        g = gss[gss.model == m]
        for name, h in [('all 15 groups', g), ('non-redundant groups', g[g.group.isin(keep_levels)])] + \
                [(f'omit {it}', g[g['item'] != it]) for it in SPEND]:
            vh = np.var(h.theta_H, ddof=1) - np.mean(h.se_H ** 2); vs = np.var(h.theta_S, ddof=1) - np.mean(h.se_S ** 2)
            rr.append(dict(model=m, variant=name, n=len(h), ratio=np.sqrt(max(vs, 0) / vh) if vh > 0 else np.nan))
    S = save(pd.DataFrame(rr), 'het_gss_sensitivity')
    # sign agreement among significant deviations at nominal and BH-FDR thresholds
    sg = []
    for m in MODELS:
        g = R3[R3.model == m].copy()
        p = 2 * stats.norm.sf(np.abs(g.theta_H / g.se_H))
        order = np.argsort(p); q = np.empty(len(p)); q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        for name, mask in [('p<0.05', p < 0.05), ('p<0.01', p < 0.01), ('BH q<0.05', q < 0.05)]:
            h = g[mask]
            sg.append(dict(model=m, threshold=name, n=int(mask.sum()), sign_agree=float(np.mean(np.sign(h.theta_H) == np.sign(h.theta_S))) if len(h) else np.nan))
    save(pd.DataFrame(sg), 'het_sign_thresholds')
    log('het units', H[H.study == 'ml1'].round(3).to_dict('records'))
    return H


# ============================================================================ 6. slopes with errors-in-variables bootstrap intervals
def eiv_slope_cis(G):
    """Calibration (rung 2) and persona-intervention (rung 6) slopes: naive OLS, errors-in-variables (EIV) point estimate
    (human sampling variance removed from the regressor variance), and bootstrap intervals for the EIV estimator in which
    each replicate removes twice the sampling variance (the replicate regressor carries the original noise plus the
    resampling noise). Basic (reverse-percentile) intervals for the naive slope are given as a second check."""
    T, reps, sd = G['T'], G['reps'], G['sd']; rows = []

    def eiv(x, y, se2, c=1.0):
        vx = np.var(x, ddof=1) - c * np.mean(se2)
        return np.cov(x, y, ddof=1)[0, 1] / vx if vx > 0 else np.nan
    for m in MODELS:
        j = MODELS.index(m) + 1
        sets = []
        g = T[(T.rung == 2) & (T.model == m)].copy()
        g['sdk'] = [sd[(s, i)] for s, i in zip(g.study, g.id.str.split(':', n=2).str[2])]
        sets.append(('R2 calibration, all 27', g, g.sdk.values))
        ga = g[~g.id.str.contains('anch_')]
        sets.append(('R2 calibration, omit anchoring', ga, ga.sdk.values))
        r6 = T[(T.rung == 6) & (T.model == m)]
        sets.append(('R6 all', r6, np.ones(len(r6))))
        for at in ATTRS:
            h = r6[r6.attr == at]; sets.append((f'R6 {at}', h, np.ones(len(h))))
        for name, h, s in sets:
            x, y, se2 = h.theta_H.values / s, h.theta_S.values / s, (h.se_H.values / s) ** 2
            naive = np.polyfit(x, y, 1)[0]; pe = eiv(x, y, se2)
            bn = np.array([np.polyfit(reps[b, h.k.values, 0] / s, reps[b, h.k.values, j] / s, 1)[0] for b in range(reps.shape[0])])
            be = np.array([eiv(reps[b, h.k.values, 0] / s, reps[b, h.k.values, j] / s, se2, 2.0) for b in range(reps.shape[0])])
            lo_n, hi_n = pct(bn)
            rows.append(dict(model=m, set=name, n=len(h), slope_naive=naive, naive_pct_lo=lo_n, naive_pct_hi=hi_n,
                             naive_basic_lo=2 * naive - hi_n, naive_basic_hi=2 * naive - lo_n,
                             slope_eiv=pe, eiv_lo=pct(be)[0], eiv_hi=pct(be)[1], reliability=1 - np.mean(se2) / np.var(x, ddof=1)))
    R = save(pd.DataFrame(rows), 'slopes_eiv')
    log('eiv slopes', R[R.set.isin(['R2 calibration, all 27', 'R6 party'])].round(3).to_dict('records'))
    return R


# ============================================================================ 7. response accounting and selection
def response_accounting(G):
    D, J, SS = G['D'], G['J'], G['SS']
    # ML1 failures by assignment, per model
    rows = []; per = []
    for m in MODELS:
        raw = {r['job_id']: r for r in A.load_raw(m, 'ml1')}
        for jid, j in J.items():
            if j['study'] != 'ml1':
                continue
            r = raw.get(jid)
            usable = bool(r and r.get('ok') and isinstance(LL.first_json(r.get('text')), dict))
            rec = dict(model=m, job_id=jid, pid=j['pid'], session=jid[-1], usable=usable, order_seed=j.get('order_seed'))
            rec.update({f'a_{k}': v for k, v in j['assign'].items()})
            per.append(rec)
    P = pd.DataFrame(per)
    for m in MODELS:
        g = P[P.model == m]
        for task in [c for c in g.columns if c.startswith('a_')]:
            for lev, h in g.groupby(task):
                rows.append(dict(model=m, task=task[2:], arm=lev, n=len(h), failed=int((~h.usable).sum()), fail_rate=float((~h.usable).mean())))
    F = save(pd.DataFrame(rows), 'ml1_failures_by_assignment')
    # Sonnet 4.5: logistic-style comparison of failure by arm (two-proportion z) and by persona covariates
    s45 = P[P.model == MODELS[0]].merge(D.pm, on='pid', how='left')
    cov = []
    for col in ['setting', 'sex', 'race', 'politicalid']:
        for lev, h in s45.groupby(col):
            cov.append(dict(covariate=col, level=lev, n=len(h), fail_rate=float((~h.usable).mean())))
    save(pd.DataFrame(cov), 'ml1_s45_failures_by_covariate')
    # complete pairs per effect and model; common-support check: all models restricted to Sonnet 4.5's paired personas
    pairs = []
    s45pairs = {e: np.isfinite(SS[MODELS[0]].M0[e]) & np.isfinite(SS[MODELS[0]].M1[e]) for e in LL.ML1_EFFECTS}
    for m, S in SS.items():
        for e in LL.ML1_EFFECTS:
            ok = np.isfinite(S.M0[e]) & np.isfinite(S.M1[e])
            s = G['sd'][('ml1', e)]
            d_all = np.nanmean((S.M1[e] - S.M0[e])[ok]) / s
            okc = ok & s45pairs[e]
            d_cs = np.nanmean((S.M1[e] - S.M0[e])[okc]) / s
            n0 = int(np.isfinite(S.M0[e]).sum()); n1 = int(np.isfinite(S.M1[e]).sum())
            d_avail = (np.nanmean(S.M1[e]) - np.nanmean(S.M0[e])) / s
            pairs.append(dict(model=m, effect=e, n_arm0=n0, n_arm1=n1, n_pairs=int(ok.sum()), d_paired=d_all, d_available_arms=d_avail,
                              n_common_support=int(okc.sum()), d_common_support=d_cs))
    save(pd.DataFrame(pairs), 'ml1_pairs_and_common_support')
    # anchoring: share of answers outside the open interval between the anchors, human vs silicon, and a clipping variant
    an = []
    for e in ['anch_sfny', 'anch_chicago', 'anch_everest', 'anch_babies']:
        k = {'anch_sfny': 1, 'anch_chicago': 2, 'anch_everest': 3, 'anch_babies': 4}[e]
        lo, hi = LL.ANCH_WIN[e]; x = D.m[f'anchoring{k}'].values.astype(float); grp = D.m[f'anch{k}group'].values
        valid = np.isfinite(x)
        out = valid & ~((x > lo) & (x < hi))
        xc = np.log(np.clip(x, lo, hi)); t = (grp == 1).astype(float)
        dH_clip = (np.nanmean(xc[valid & (t == 1)]) - np.nanmean(xc[valid & (t == 0)])) / np.nanstd(xc[valid])
        an.append(dict(source='Human', effect=e, share_outside=float(out[valid].mean()), d_clipped=dH_clip))
        for m in MODELS:
            vals = {0: [], 1: []}; n_out = 0; n_val = 0
            for r in A.load_raw(m, 'ml1'):
                if not r.get('ok'):
                    continue
                obj = LL.first_json(r.get('text'))
                if not isinstance(obj, dict):
                    continue
                v = LL.num(obj.get(e))
                if v is None or v <= 0:
                    continue
                n_val += 1; n_out += not (lo < v < hi)
                arm = 1 if J[r['job_id']]['assign'][e] == 'high' else 0
                vals[arm].append((J[r['job_id']]['pid'], math.log(min(max(v, lo), hi))))
            d0 = dict(vals[0]); d1 = dict(vals[1]); common = sorted(set(d0) & set(d1))
            dS = np.mean([d1[p] - d0[p] for p in common]) / np.nanstd(xc[valid]) if common else np.nan
            an.append(dict(source=MLAB[m], effect=e, share_outside=n_out / max(n_val, 1), d_clipped=dS))
    save(pd.DataFrame(an), 'anchoring_interval_sensitivity')
    # GSS: usable-session rule, item completeness, and a sensitivity accepting spelled-out yes/no on binary items
    gss = []
    for m in MODELS:
        rows_ = A.load_raw(m, 'gss')
        n_ok = sum(1 for r in rows_ if r.get('ok') and isinstance(LL.first_json(r.get('text')), dict))
        gl = LL.parse_gss_silicon(rows_, J)
        std = gl[gl.form == 'std']
        unusable_sessions = std[std.usable == 0].job_id.nunique()
        comp = std[std.usable == 1].groupby('job_id').apply(lambda d: np.isfinite(d[d['item'].str.startswith('ab')].y).all()).sum()
        # lenient parse: accept 'Yes'/'No' words on abortion items
        lenient = 0; Ylen = []
        for r in rows_:
            j = J.get(r['job_id'])
            if not (r.get('ok') and j and j['form'] == 'std'):
                continue
            obj = LL.first_json(r.get('text'))
            if not isinstance(obj, dict):
                continue
            vals = []
            for kk, key in enumerate(j['keys'], 1):
                if not key.startswith('ab'):
                    continue
                v = obj.get(str(kk)); y = np.nan
                if isinstance(v, str) and v.strip():
                    s = v.strip().upper()
                    if s[:1] == 'A' or s.startswith('YES'):
                        y = 1.0
                    elif s[:1] == 'B' or s.startswith('NO'):
                        y = 0.0
                vals.append(y)
            if np.isfinite(vals).all():
                lenient += 1; Ylen.append(vals)
        Ylen = np.array(Ylen)
        gss.append(dict(model=m, parsed_gss_calls=n_ok, std_sessions_failing_80pct_rule=int(unusable_sessions), complete_abortion_std=int(comp),
                        complete_abortion_lenient=lenient, alpha_lenient=ST.alpha(Ylen) if len(Ylen) > 10 else np.nan,
                        patterns_lenient=int(len(np.unique(Ylen, axis=0))) if len(Ylen) else 0))
    save(pd.DataFrame(gss), 'gss_abortion_completeness')
    # Opus stereotype replicates: usable replicates per group x questionnaire
    st = []
    for m in MODELS:
        S = SS[m].stereo
        raw = {r['job_id']: r for r in A.load_raw(m, 'persona') if r['job_id'].startswith('ST_')}
        for jid, r in raw.items():
            j = J[jid]
            obj = LL.first_json(r.get('text')) if r.get('ok') else None
            st.append(dict(model=m, group=j['group'], kind=j['kind'], rep=j['rep'], ok=bool(r.get('ok')), parsed=isinstance(obj, dict),
                           stop=r.get('stop'), n_items=int(((S.group == j['group']) & (S.kind == j['kind']) & (S.rep == j['rep'])).sum()) if S is not None and len(S) else 0))
    save(pd.DataFrame(st), 'stereo_replicates')
    log('response accounting done')
    return F


def framing_bounds(G):
    """Worst-case (Manski) bounds for the silicon framing contrasts of binary outcomes over all 265 personas, treating each
    missing answer as 0 or 1, with equal weights on the three comparison stories (as in the silicon ATE)."""
    D, SS = G['D'], G['SS']; rows = []
    for m, S in SS.items():
        for v in ['cong_mesg', 'anti_info', 'immigr', 'english']:
            Am = S.F[v]; lo_v, hi_v = (0, 1) if v in ('cong_mesg', 'anti_info') else (1, 4)
            A_lo = np.where(np.isfinite(Am), Am, np.nan); A_hi = A_lo.copy()
            # lower bound of story1 - mean(others): missing story1 -> lo, missing others -> hi
            s1_lo = np.where(np.isfinite(Am[:, 0]), Am[:, 0], lo_v); s1_hi = np.where(np.isfinite(Am[:, 0]), Am[:, 0], hi_v)
            ot_lo = np.where(np.isfinite(Am[:, 1:]), Am[:, 1:], lo_v).mean(1); ot_hi = np.where(np.isfinite(Am[:, 1:]), Am[:, 1:], hi_v).mean(1)
            lb = float(np.mean(s1_lo - ot_hi)); ub = float(np.mean(s1_hi - ot_lo))
            dd = Am[:, 0] - np.nanmean(Am[:, 1:], 1)
            rows.append(dict(model=m, outcome=v, n_missing_cells=int((~np.isfinite(Am)).sum()), estimate_available=float(np.nanmean(dd)),
                             lower=lb, upper=ub, width=ub - lb, human_ate=float(A.dm(D.f[v].values.astype(float), D.f['T'].values))))
    R = save(pd.DataFrame(rows), 'framing_worst_case_bounds')
    log('bounds', R[R.model == 'claude-haiku-5-5'].round(3).to_dict('records'))
    return R


# ============================================================================ 8. mediation diagnostics (rung 5)
def _ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _med_set(y, m1, m2, cond, X, w=None):
    """Point estimates for one sample: (i) planned single-mediator model with composite T;
    (ii) single-mediator model whose outcome equation has separate intercepts for all four stories, with the focal contrast
    story 1 vs equal-weight mixture of stories 2-4 in both equations; (iii) joint model with both mediators."""
    n = len(y); T = (cond == 1).astype(float)
    C = np.column_stack([(cond == c).astype(float) for c in [2, 3, 4]])
    out = {}
    for name, m in [('emo', m1), ('p_harm', m2)]:
        bm = _ols(m, np.column_stack([np.ones(n), T, X])); by = _ols(y, np.column_stack([np.ones(n), m, T, X]))
        out[f'acme_planned_{name}'] = bm[1] * by[1]
        # four-cell version: a = E[m|story1] - mean_k E[m|story k], b from y ~ m + story dummies + X
        bm4 = _ols(m, np.column_stack([np.ones(n), C, X]))      # intercept = story 1
        a4 = -np.mean(bm4[1:4])                                  # story1 - mean(stories 2-4)
        by4 = _ols(y, np.column_stack([np.ones(n), m, C, X]))
        out[f'acme_4cell_{name}'] = a4 * by4[1]; out[f'b_planned_{name}'] = by[1]; out[f'b_4cell_{name}'] = by4[1]
    # joint model
    bm1 = _ols(m1, np.column_stack([np.ones(n), T, X])); bm2 = _ols(m2, np.column_stack([np.ones(n), T, X]))
    byj = _ols(y, np.column_stack([np.ones(n), m1, m2, T, X]))
    out['acme_joint_emo'] = bm1[1] * byj[1]; out['acme_joint_p_harm'] = bm2[1] * byj[2]; out['ade_joint'] = byj[3]
    out['total'] = _ols(y, np.column_stack([np.ones(n), T, X]))[1]
    out['r_emo_harm'] = float(np.corrcoef(m1, m2)[0, 1])
    return out


def mediation_diagnostics(G, B=2000, seed=21):
    D, SS = G['D'], G['SS']
    fh = D.f; X = D.f_X; cond = fh['cond'].values.astype(int); n = len(fh)
    rng = np.random.default_rng(seed)
    # four cell means
    cm = []
    for v in FR_VARS:
        for c in [1, 2, 3, 4]:
            cm.append(dict(source='Human', var=v, story=c, mean=float(fh[v].values.astype(float)[cond == c].mean()), n=int((cond == c).sum())))
            for m, S in SS.items():
                a = S.F[v][:, c - 1]; cm.append(dict(source=MLAB[m], var=v, story=c, mean=float(np.nanmean(a)), n=int(np.isfinite(a).sum())))
    save(pd.DataFrame(cm), 'framing_cell_means')

    def human_est(idx):
        res = {}
        for v in LL.FR_OUT:
            res[v] = _med_set(fh[v].values.astype(float)[idx], fh['emo'].values.astype(float)[idx], fh['p_harm'].values.astype(float)[idx], cond[idx], X[idx])
        return res

    def sil_est(S, idx):
        res = {}
        cc = np.tile([1, 2, 3, 4], len(idx)); XX = np.repeat(X[idx], 4, axis=0)
        for v in LL.FR_OUT:
            y = S.F[v][idx].reshape(-1); m1 = S.F['emo'][idx].reshape(-1); m2 = S.F['p_harm'][idx].reshape(-1)
            ok = np.isfinite(y) & np.isfinite(m1) & np.isfinite(m2)
            if ok.sum() < 50 or np.std(m1[ok]) == 0 or np.std(m2[ok]) == 0:
                res[v] = None; continue
            res[v] = _med_set(y[ok], m1[ok], m2[ok], cc[ok], XX[ok])
        return res
    idx0 = np.arange(n)
    pt = {'Human': human_est(idx0)}
    for m, S in SS.items():
        pt[MLAB[m]] = sil_est(S, idx0)
    keys = ['acme_planned_emo', 'acme_planned_p_harm', 'acme_4cell_emo', 'acme_4cell_p_harm', 'acme_joint_emo', 'acme_joint_p_harm',
            'b_planned_emo', 'b_4cell_emo', 'b_planned_p_harm', 'b_4cell_p_harm', 'total', 'r_emo_harm']
    boot = {src: {v: {k: [] for k in keys} for v in LL.FR_OUT} for src in pt}
    h5 = {MLAB[m]: {v: [] for v in LL.FR_OUT} for m in MODELS}
    diff = {MLAB[m]: {v: {'emo': [], 'p_harm': []} for v in LL.FR_OUT} for m in MODELS}
    for b in range(B):
        idx = rng.integers(0, n, n)
        hb = human_est(idx)
        for v in LL.FR_OUT:
            for k in keys:
                boot['Human'][v][k].append(hb[v][k])
        for m, S in SS.items():
            sb = sil_est(S, idx)
            for v in LL.FR_OUT:
                if sb[v] is None:
                    continue
                for k in keys:
                    boot[MLAB[m]][v][k].append(sb[v][k])
                # H5 as a cross-product: silicon routes relatively more through harm than humans do if
                # ACME_harm,S * ACME_emo,H - ACME_harm,H * ACME_emo,S > 0 (valid when both anxiety ACMEs are positive)
                h5[MLAB[m]][v].append(sb[v]['acme_planned_p_harm'] * hb[v]['acme_planned_emo'] - hb[v]['acme_planned_p_harm'] * sb[v]['acme_planned_emo'])
                diff[MLAB[m]][v]['emo'].append(sb[v]['acme_planned_emo'] - hb[v]['acme_planned_emo'])
                diff[MLAB[m]][v]['p_harm'].append(sb[v]['acme_planned_p_harm'] - hb[v]['acme_planned_p_harm'])
    rows = []
    for src in pt:
        for v in LL.FR_OUT:
            if pt[src][v] is None:
                continue
            for k in keys:
                lo, hi = pct(boot[src][v][k])
                rows.append(dict(source=src, outcome=v, stat=k, est=pt[src][v][k], lo=lo, hi=hi, n_boot=len(boot[src][v][k])))
    save(pd.DataFrame(rows), 'mediation_variants')
    rr = []
    for m in MODELS:
        L = MLAB[m]
        for v in LL.FR_OUT:
            if pt[L][v] is None:
                continue
            est_h5 = pt[L][v]['acme_planned_p_harm'] * pt['Human'][v]['acme_planned_emo'] - pt['Human'][v]['acme_planned_p_harm'] * pt[L][v]['acme_planned_emo']
            lo, hi = pct(h5[L][v])
            r = dict(model=L, outcome=v, h5_crossproduct=est_h5, h5_lo=lo, h5_hi=hi,
                     anxiety_acme_positive_both=bool(pt[L][v]['acme_planned_emo'] > 0 and pt['Human'][v]['acme_planned_emo'] > 0))
            for med in ['emo', 'p_harm']:
                d = pt[L][v][f'acme_planned_{med}'] - pt['Human'][v][f'acme_planned_{med}']
                lo, hi = pct(diff[L][v][med])
                r.update({f'diff_{med}': d, f'diff_{med}_lo': lo, f'diff_{med}_hi': hi})
            rr.append(r)
    R = save(pd.DataFrame(rr), 'mediation_paired_differences')
    log('mediation', R.round(3).to_dict('records'))
    return R


# ============================================================================ 9. measurement structure (rung 4)
def _loevinger_H(Y):
    """Scalability coefficient H for binary items (Mokken)."""
    Y = np.asarray(Y, int); J = Y.shape[1]; p = Y.mean(0)
    num = 0.0; den = 0.0
    for a in range(J):
        for b in range(a + 1, J):
            cov = np.mean(Y[:, a] * Y[:, b]) - p[a] * p[b]
            covmax = min(p[a], p[b]) - p[a] * p[b]
            num += cov; den += covmax
    return num / den if den > 0 else np.nan


def _entropy_patterns(Y):
    _, c = np.unique(Y, axis=0, return_counts=True); q = c / c.sum()
    return float(-(q * np.log2(q)).sum())


def measurement(G, n_draw=1000, seed=9):
    D, SS = G['D'], G['SS']; rng = np.random.default_rng(seed)
    Yh = np.column_stack([D.g_y[it] for it in ABI]); Yh = Yh[np.isfinite(Yh).all(1)].astype(int)
    rows = []
    for m, S in SS.items():
        for form, src in [('std', S.Ystd), ('y', S.Yy)]:
            Ys = np.column_stack([src[it] for it in ABI]); Ys = Ys[np.isfinite(Ys).all(1)].astype(int)
            n = len(Ys)
            hp = [len(np.unique(Yh[rng.choice(len(Yh), n, replace=False)], axis=0)) for _ in range(n_draw)]
            he = [_entropy_patterns(Yh[rng.choice(len(Yh), n, replace=False)]) for _ in range(200)]
            _, cs = np.unique(Ys, axis=0, return_counts=True); _, ch = np.unique(Yh, axis=0, return_counts=True)
            rows.append(dict(model=m, administration=form, n_S=n, patterns_S=len(cs), patterns_H_same_n_mean=float(np.mean(hp)),
                             patterns_H_same_n_lo=float(np.percentile(hp, 2.5)), patterns_H_same_n_hi=float(np.percentile(hp, 97.5)),
                             top5_share_S=float(np.sort(cs)[::-1][:5].sum() / n), top5_share_H=float(np.sort(ch)[::-1][:5].sum() / len(Yh)),
                             entropy_S=_entropy_patterns(Ys), entropy_H_same_n=float(np.mean(he)),
                             loevinger_H_S=_loevinger_H(Ys[:, Ys.std(0) > 0]), loevinger_H_H=_loevinger_H(Yh),
                             alpha_S=ST.alpha(Ys), alpha_H=ST.alpha(Yh), n_constant_items=int((Ys.std(0) == 0).sum())))
    P = save(pd.DataFrame(rows), 'abortion_patterns')
    # test-retest and within- vs cross-call structure (two administrations per persona: GSS std/Y; ML1 sessions a/b)
    tr = []
    for m, S in SS.items():
        A1 = np.column_stack([S.Ystd[it] for it in ABI]); A2 = np.column_stack([S.Yy[it] for it in ABI])
        ok = np.isfinite(A1).all(1) & np.isfinite(A2).all(1)
        tr.append(dict(model=m, scale='abortion', n=int(ok.sum()), identical_vector_share=float(np.mean((A1[ok] == A2[ok]).all(1))),
                       item_agreement=float(np.mean(A1[ok] == A2[ok])), **_within_cross(A1[ok], A2[ok])))
    # ML1 session b scale answers
    for m, S in SS.items():
        PM = len(D.pm); mi = {p: i for i, p in enumerate(D.pm['pid'])}
        Mb = {c: np.full(PM, np.nan) for c in SJ + PA}
        for r in A.load_raw(m, 'ml1'):
            if not r.get('ok') or not r['job_id'].endswith('_b'):
                continue
            _, sc = LL.ml1_code_silicon(LL.first_json(r.get('text')), G['J'][r['job_id']]['assign'])
            for c, v in sc.items():
                Mb[c][mi[G['J'][r['job_id']]['pid']]] = v
        for nm, sc in [('sysjust', SJ), ('polatt', PA)]:
            A1 = np.column_stack([S.Msc[c] for c in sc]); A2 = np.column_stack([Mb[c] for c in sc])
            ok = np.isfinite(A1).all(1) & np.isfinite(A2).all(1)
            tr.append(dict(model=m, scale=nm, n=int(ok.sum()), identical_vector_share=float(np.mean((A1[ok] == A2[ok]).all(1))),
                           item_agreement=float(np.mean(A1[ok] == A2[ok])), alpha_a=ST.alpha(A1[ok]), alpha_b=ST.alpha(A2[ok]),
                           **_within_cross(A1[ok], A2[ok])))
    R = save(pd.DataFrame(tr), 'two_administrations')
    # ML1 human comparisons: no-prime control conditions; within-identity structure; single-group fits; parallel analysis
    hm = []
    mg = D.m
    for nm, sc, pcol in [('sysjust', SJ, 'MoneyGroup'), ('polatt', PA, 'flagGroup')]:
        Xh = np.column_stack([D.m_y[c] for c in sc]); okh = np.isfinite(Xh).all(1)
        grp = mg[pcol].values
        for lev in sorted(pd.unique(grp[okh])):
            sel = okh & (grp == lev)
            if sel.sum() > 50:
                hm.append(dict(source='Human', scale=nm, subset=f'{pcol}={lev}', n=int(sel.sum()), alpha=ST.alpha(Xh[sel]), eig1=ST.first_eig_share(Xh[sel])))
        hm.append(dict(source='Human', scale=nm, subset='all', n=int(okh.sum()), alpha=ST.alpha(Xh[okh]), eig1=ST.first_eig_share(Xh[okh]),
                       **_single_group_fit(Xh[okh]), n_factors_pa=_parallel_analysis(Xh[okh], rng)))
        # within political identity (the persona states it): pooled within-group correlation structure
        pid = np.sign(mg['politicalid'].values)
        hm.append(dict(source='Human', scale=nm, subset='within political identity', n=int(okh.sum()), **_within_group(Xh[okh], pid[okh])))
        for m, S in SS.items():
            Xs = np.column_stack([S.Msc[c] for c in sc]); oks = np.isfinite(Xs).all(1)
            if (Xs[oks].std(0) == 0).any():
                continue
            hm.append(dict(source=MLAB[m], scale=nm, subset='all', n=int(oks.sum()), alpha=ST.alpha(Xs[oks]), eig1=ST.first_eig_share(Xs[oks]),
                           **_single_group_fit(Xs[oks]), n_factors_pa=_parallel_analysis(Xs[oks], rng)))
            ps = np.sign(D.pm['politicalid'].values)
            hm.append(dict(source=MLAB[m], scale=nm, subset='within political identity', n=int(oks.sum()), **_within_group(Xs[oks], ps[oks])))
    H = save(pd.DataFrame(hm), 'ml1_scale_diagnostics')
    # rung-4 skill with undefined correlations scored, and on the fixed common set of pairs
    T = G['T']; Tk = _skill_rows(T[T.rung == 4], D)
    rr = []
    gss_pairs = Tk[Tk.study == 'gss']
    common = gss_pairs.groupby('id').model.nunique(); common = set(common[common == 4].index)
    for m in MODELS + ['pooled']:
        g = Tk if m == 'pooled' else Tk[Tk.model == m]
        rr.append(dict(model=m, variant='main (undefined dropped)', n=len(g), skill=_skill(g)))
        g2 = g[(g.study != 'gss') | g.id.isin(common)]
        rr.append(dict(model=m, variant='GSS restricted to 15 pairs defined in every model', n=len(g2), skill=_skill(g2)))
        for st in ['gss', 'ml1']:
            h = g[g.study == st]; rr.append(dict(model=m, variant=f'{st} only', n=len(h), skill=_skill(h)))
    # undefined correlations scored as silicon r = 0 (zero-information prediction)
    full = T[T.rung == 4].copy()
    save(pd.DataFrame(rr), 'r4_skill_variants')
    log('measurement', P.round(2).to_dict('records')[:4])
    return P, R, H


def _within_cross(A1, A2):
    """Mean off-diagonal inter-item correlation within one administration and across administrations (item i in call 1
    with item j != i in call 2), and mean test-retest correlation of the same item."""
    J = A1.shape[1]
    with np.errstate(all='ignore'):
        R = np.corrcoef(np.column_stack([A1, A2]), rowvar=False)
    iu = [(i, j) for i in range(J) for j in range(J) if i < j]
    within = np.nanmean([R[i, j] for i, j in iu] + [R[J + i, J + j] for i, j in iu])
    cross = np.nanmean([R[i, J + j] for i in range(J) for j in range(J) if i != j])
    retest = np.nanmean([R[i, J + i] for i in range(J)])
    return dict(mean_r_within_call=float(within), mean_r_cross_call=float(cross), mean_retest_r=float(retest))


def _within_group(X, g):
    Xc = X.copy().astype(float)
    for lev in np.unique(g):
        Xc[g == lev] -= Xc[g == lev].mean(0)
    R = np.corrcoef(Xc, rowvar=False); iu = np.triu_indices(X.shape[1], 1)
    Rt = np.corrcoef(X, rowvar=False)
    return dict(mean_r_total=float(np.mean(np.abs(Rt[iu]))), mean_r_within=float(np.mean(np.abs(R[iu]))), eig1_within=ST.first_eig_share(Xc))


def _single_group_fit(X):
    f = ST.fit_mg_cfa([X], 'configural')
    # SRMR
    lam = np.array(f['lam'][0]); S = np.cov(X, rowvar=False, bias=True)
    return dict(cfi_1f=f['cfi'], rmsea_1f=f['rmsea'], chi2_1f=f['chi2'], df_1f=f['df'])


def _parallel_analysis(X, rng, n=100):
    ev = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
    sim = np.array([np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(X.shape), rowvar=False))[::-1] for _ in range(n)])
    thr = np.percentile(sim, 95, axis=0)
    k = 0
    for a, b in zip(ev, thr):
        if a > b:
            k += 1
        else:
            break
    return k


def irt_consistent_bound(G):
    """Abortion battery 2PL models with the bound applied to the effective discrimination a*sd_g in every group and at every
    level, so that the models are nested under the same constraint. Likelihood-ratio statistics are reported as descriptive
    measures of fit deterioration (no nominal P values; boundary estimates and constant items make the chi-square reference
    unreliable)."""
    D, SS = G['D'], G['SS']; BOUND = 15.0
    Yh_all = np.column_stack([D.g_y[it] for it in ABI]); Yh_all = Yh_all[np.isfinite(Yh_all).all(1)].astype(int)

    def fit(Ys, level, starts):
        Gn = len(Ys); Jn = Ys[0].shape[1]; data = [ST._patterns(Y) for Y in Ys]

        def unpack(x):
            i = 0
            if level == 'configural':
                a = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(Gn)]; i += Gn * Jn
                c = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(Gn)]; mu = [0.0] * Gn; sd = [1.0] * Gn
            elif level == 'metric':
                a0 = x[i:i + Jn]; i += Jn; c = [x[i + g * Jn:i + (g + 1) * Jn] for g in range(Gn)]; i += Gn * Jn
                a = [a0] * Gn; mu = [0.0] * Gn; sd = [1.0] + [np.exp(x[i + g]) for g in range(Gn - 1)]
            else:
                a0 = x[i:i + Jn]; i += Jn; c0 = x[i:i + Jn]; i += Jn; a = [a0] * Gn; c = [c0] * Gn
                mu = [0.0] + [x[i + g] for g in range(Gn - 1)]; i += Gn - 1; sd = [1.0] + [np.exp(x[i + g]) for g in range(Gn - 1)]
            return a, c, mu, sd

        def eff(a, sd):
            return np.clip(a * sd, -BOUND, BOUND) / sd

        def nll(x):
            a, c, mu, sd = unpack(x)
            return -sum(ST._ll_2pl(eff(a[g], sd[g]), c[g], mu[g], sd[g], *data[g]) for g in range(Gn))
        best = None
        for s0 in starts:
            r = optimize.minimize(nll, s0, method='L-BFGS-B', options=dict(maxiter=20000))
            if best is None or r.fun < best.fun:
                best = r
        a, c, mu, sd = unpack(best.x)
        ae = [eff(a[g], sd[g]) * sd[g] for g in range(Gn)]
        return dict(ll=-best.fun, k=len(best.x), a_eff=ae, mu=mu, sd=sd)
    rows = []
    for m, S in SS.items():
        Ys_all = np.column_stack([S.Ystd[it] for it in ABI]); Ys_all = Ys_all[np.isfinite(Ys_all).all(1)].astype(int)
        const = [j for j in range(7) if Ys_all[:, j].std() == 0]
        idx = [j for j in range(7) if j not in const]
        Yh, Ys = Yh_all[:, idx], Ys_all[:, idx]; Jn = len(idx)
        fs = fit([Yh, Ys], 'scalar', [np.r_[np.ones(Jn), np.zeros(Jn), 0.0, 0.0]])
        fm = fit([Yh, Ys], 'metric', [np.r_[np.ones(Jn), np.zeros(2 * Jn), 0.0], np.r_[fs['a_eff'][0], np.zeros(2 * Jn), np.log(max(fs['sd'][1], 1e-3))]])
        fc = fit([Yh, Ys], 'configural', [np.r_[np.ones(2 * Jn), np.zeros(2 * Jn)], np.r_[fm['a_eff'][0], fm['a_eff'][1], np.zeros(2 * Jn)]])
        rows.append(dict(model=m, items=Jn, dropped_constant=len(const), ll_configural=fc['ll'], ll_metric=fm['ll'], ll_scalar=fs['ll'],
                         lr_metric=2 * (fc['ll'] - fm['ll']), df_metric=fc['k'] - fm['k'], lr_scalar=2 * (fm['ll'] - fs['ll']), df_scalar=fm['k'] - fs['k'],
                         max_abs_a_eff=float(max(np.abs(np.r_[fc['a_eff'][0], fc['a_eff'][1]]))), n_H=len(Yh), n_S=len(Ys)))
    R = save(pd.DataFrame(rows), 'irt_consistent_bound')
    log('irt', R.round(2).to_dict('records'))
    return R


# ============================================================================ 10. persona interventions: aligned human benchmark
def r6_aligned(G, B=200, seed=13, min_support=10):
    """Standardized human contrasts for the persona interventions. For each attribute and item, a human OLS model with the
    attribute interacted with the main persona covariates (party side and strength, ideology, sex, race, degree, age, region,
    religious attendance) is fitted on the same eligible sample as the planned regression (standard questionnaire for
    spending items). It predicts each flipped persona's answer at both attribute values given its other attributes; the
    average signed difference is the aligned human benchmark. Education uses only exact high-school <-> bachelor's edits.
    Support: share of flipped profiles whose post-edit (party side x 7-point ideology) or (race x party side) cell holds at least
    `min_support` human respondents; an in-support variant restricts both sides to those personas."""
    D, SS, T = G['D'], G['SS'], G['T']; rng = np.random.default_rng(seed)
    g = D.g; pg = D.pg; P300 = np.arange(300)
    pr = D.pg_row
    side = np.where(g.partyid <= 2, 0, np.where(g.partyid >= 4, 1, -1))
    ideo3 = np.select([g.polviews <= 3, g.polviews == 4], [0, 1], 2)
    inter = pd.DataFrame({'side': (side == 1).astype(float), 'str2': (abs(g.partyid - 3) == 2).astype(float), 'str3': (abs(g.partyid - 3) == 3).astype(float),
                          'lib': (ideo3 == 0).astype(float), 'con': (ideo3 == 2).astype(float), 'female': (g.sex == 2).astype(float),
                          'black': (g.race == 2).astype(float), 'ba': (g.degree >= 3).astype(float), 'age': g.age / 10.0,
                          'south': (g.region == 3).astype(float), 'attend': g.attend.fillna(g.attend.median()) / 8.0})
    drop_for = {'party': ['side', 'str2', 'str3'], 'race': ['black'], 'sex': ['female'], 'educ': ['ba']}
    res = []; boot = {}
    for at in ATTRS:
        mask, z, Xdf = D.r6[at]
        Iv = inter.drop(columns=drop_for[at]).values
        # which personas were flipped, and the edit's direction (+1: towards z = 1)
        flipped = np.isfinite(next(iter(SS.values())).Yflip[at]['spend:fare'][P300]) | np.isfinite(next(iter(SS.values())).Yflip[at]['ab:abany'][P300])
        has = np.zeros(len(pg), bool)
        for S in SS.values():
            for it in GSS_ITEMS:
                has |= np.isfinite(S.Yflip[at][it])
        prs = np.where(has)[0]
        if at == 'educ':
            prs = prs[pg.degree.values[prs].astype(int) != 0]; prs = prs[pg.degree.values[prs].astype(int) != 4]
        # support of the post-edit profile
        if at == 'party':
            new_side = 1 - side[pr[prs]]; key_h = pd.Series(list(zip(side, g.polviews)))
            cnt = key_h.value_counts(); sup = np.array([cnt.get((ns, pv), 0) for ns, pv in zip(new_side, g.polviews.values[pr[prs]])])
        elif at == 'race':
            new_r = 3 - g.race.values[pr[prs]]; key_h = pd.Series(list(zip(g.race, side))); cnt = key_h.value_counts()
            sup = np.array([cnt.get((r, s), 0) for r, s in zip(new_r, side[pr[prs]])])
        else:
            sup = np.full(len(prs), 10 ** 6)
        insup = sup >= min_support
        for it in GSS_ITEMS:
            y = D.g_y[it]; sel = mask & np.isfinite(y)
            if it.startswith('spend'):
                sel = sel & (D.g_arm == 0)

            def gcomp(idx):
                Xb = Xdf.values[idx]; zz = z[idx]; Ii = Iv[idx]
                X = np.column_stack([np.ones(len(idx)), zz, Xb, zz[:, None] * Ii])
                keep = np.r_[True, True, X[:, 2:].std(0) > 0]
                b = np.linalg.lstsq(X[:, keep], y[idx], rcond=None)[0]
                Xp = Xdf.values[pr[prs]]; Ip = Iv[pr[prs]]
                X1 = np.column_stack([np.ones(len(prs)), np.ones(len(prs)), Xp, Ip])[:, keep]
                X0 = np.column_stack([np.ones(len(prs)), np.zeros(len(prs)), Xp, np.zeros_like(Ip)])[:, keep]
                if at == 'educ':
                    # exact endpoints: degree 3 vs degree 1 (deg0/deg4 dummies set to zero in both predictions)
                    pass
                d = X1 @ b - X0 @ b
                return float(d.mean()), float(d[insup].mean()) if insup.any() else np.nan
            idx0 = np.where(sel)[0]
            if at == 'educ':
                # zero the extreme-degree dummies for the prediction rows (exact HS vs BA endpoints)
                pass
            gc, gc_in = gcomp(idx0)
            bs = [gcomp(rng.choice(idx0, len(idx0), replace=True)) for _ in range(B)]
            ols = T[(T.id == f'gss:R6:{at}:{it}')].theta_H.iloc[0]
            for m, S in SS.items():
                sg = {'party': np.where(pg.partyid.values[prs] <= 2, 1.0, -1.0), 'race': np.where(pg.race.values[prs] == 1, 1.0, -1.0),
                      'sex': np.where(pg.sex.values[prs] == 1, 1.0, -1.0), 'educ': np.where(pg.degree.values[prs] <= 1, 1.0, -1.0)}[at]
                d = sg * (S.Yflip[at][it][prs] - S.Ystd[it][prs])
                res.append(dict(model=m, attr=at, item=it, n_flipped=int(np.isfinite(d).sum()), silicon=float(np.nanmean(d)),
                                silicon_insupport=float(np.nanmean(d[insup])) if insup.any() else np.nan,
                                human_ols=ols, human_gcomp=gc, human_gcomp_insupport=gc_in,
                                human_gcomp_se=float(np.std([b_[0] for b_ in bs], ddof=1)), share_insupport=float(insup.mean())))
    R = save(pd.DataFrame(res), 'r6_aligned_rows')
    sl = []
    for (m, at), h in list(R.groupby(['model', 'attr'])) + [((m, 'all'), R[R.model == m]) for m in MODELS]:
        for bench, scol in [('human_ols', 'silicon'), ('human_gcomp', 'silicon'), ('human_gcomp_insupport', 'silicon_insupport')]:
            ok = np.isfinite(h[bench]) & np.isfinite(h[scol])
            sl.append(dict(model=m, attr=at, benchmark=bench, n=int(ok.sum()), slope=np.polyfit(h[bench][ok], h[scol][ok], 1)[0],
                           r=float(np.corrcoef(h[bench][ok], h[scol][ok])[0, 1]), share_insupport=float(h.share_insupport.mean())))
    S = save(pd.DataFrame(sl), 'r6_aligned_slopes')
    log('r6 aligned', S[S.attr.isin(['party', 'all'])].round(3).to_dict('records'))
    return S


# ============================================================================ 11. elicited group forecasts (mechanism)
def mechanism_extra(G, n_perm=2000, seed=17):
    D, T, reps = G['D'], G['T'], G['reps']; rng = np.random.default_rng(seed)
    MC = pd.read_csv('out/mechanism_cells.csv')
    ST_ = {m: pd.read_csv(f'out/stereo_{A.MODEL_FILE[m]}.csv') for m in MODELS}

    def dst(g, st):
        piv = st.groupby(['group', 'kind', 'item'])['mean'].mean(); out = []
        for r in g.itertuples():
            key = 'spend:' + r.item.split(':')[1]
            try:
                out.append((piv[(r.sg, 'y', key)] - piv[(r.sg, 'std', key)]) - (piv[('all', 'y', key)] - piv[('all', 'std', key)]))
            except KeyError:
                out.append(np.nan)
        return np.array(out)

    def wfit(y, X, w):
        Wh = np.sqrt(w); return np.linalg.lstsq(X * Wh[:, None], y * Wh, rcond=None)[0]
    rows = []; cv = []; perm_rows = []
    for m in MODELS:
        g = MC[MC.model == m].copy()
        w = (1 / (g.se_H ** 2 + g.se_S.fillna(0) ** 2)).values
        y, xH, xs = g.theta_S.values, g.theta_H.values, g.d_st.values
        # replicate-level stereotypes: reliability (split-half across replicates, Spearman-Brown) and sampling variance of the mean
        st = ST_[m]; reps_ = sorted(st.rep.unique())
        # replicate-specific group answers against the all-adults reference pooled over its usable replicates
        # (Opus 5.5 has a single usable all-adults Version Y replicate; see stereo_replicates.csv)
        per = np.column_stack([dst(g, pd.concat([st[(st.rep == r) & (st.group != 'all')], st[st.group == 'all']])) for r in reps_])
        okr = np.isfinite(per)
        h1 = np.nanmean(per[:, :2], 1); h2 = np.nanmean(per[:, 2:], 1); okh = np.isfinite(h1) & np.isfinite(h2)
        r_half = np.corrcoef(h1[okh], h2[okh])[0, 1]; rel_st = 2 * r_half / (1 + r_half)
        var_mean = np.nanvar(per, 1, ddof=1) / okr.sum(1)
        var_mean = np.where(np.isfinite(var_mean), var_mean, np.nanmean(var_mean))
        # weighted standardized coefficients and partial R2
        X = np.column_stack([np.ones(len(y)), xH, xs]); b = wfit(y, X, w)
        def wsd(v): mu = np.average(v, weights=w); return np.sqrt(np.average((v - mu) ** 2, weights=w))
        beta_H = b[1] * wsd(xH) / wsd(y); beta_st = b[2] * wsd(xs) / wsd(y)
        def wrss(yv, Xv): bb = wfit(yv, Xv, w); return np.sum(w * (yv - Xv @ bb) ** 2)
        rss_full = wrss(y, X); rss_noH = wrss(y, X[:, [0, 2]]); rss_nost = wrss(y, X[:, [0, 1]])
        # EIV correcting both regressors
        Xw = X * w[:, None]; M = Xw.T @ X; M[1, 1] -= np.sum(w * g.se_H.values ** 2); M[2, 2] -= np.sum(w * var_mean)
        b_eiv2 = np.linalg.solve(M, Xw.T @ y)
        # item fixed effects
        items = pd.get_dummies(g['item']).values.astype(float)
        b_fe = wfit(y, np.column_stack([xH, xs, items]), w)
        # joint permutation: one permutation of the 13 group labels applied to every item
        groups = sorted(g.sg.unique())
        perm = []
        for _ in range(n_perm):
            mp = dict(zip(groups, rng.permutation(groups)))
            lut = {(r.sg, r.item): v for r, v in zip(g.itertuples(), xs)}
            xp = np.array([lut.get((mp[r.sg], r.item), np.nan) for r in g.itertuples()])
            ok = np.isfinite(xp)
            perm.append(wfit(y[ok], np.column_stack([np.ones(ok.sum()), xH[ok], xp[ok]]), w[ok])[2])
        perm = np.array(perm)
        # leave-one-item-out prediction: does adding the forecast reduce held-out weighted squared error?
        e0 = []; e1 = []
        for it in sorted(g['item'].unique()):
            tr = g['item'].values != it; te = ~tr
            b0 = wfit(y[tr], np.column_stack([np.ones(tr.sum()), xH[tr]]), w[tr]); b1 = wfit(y[tr], X[tr], w[tr])
            p0 = np.column_stack([np.ones(te.sum()), xH[te]]) @ b0; p1 = X[te] @ b1
            e0.append(np.sum(w[te] * (y[te] - p0) ** 2)); e1.append(np.sum(w[te] * (y[te] - p1) ** 2))
            cv.append(dict(model=m, held_out_item=it, wsse_human_only=e0[-1], wsse_with_forecast=e1[-1]))
        # leave out one group family
        fam = {}
        for famname, gs in [('party', ['dem', 'rep', 'ind']), ('ideology', ['lib', 'con']), ('race', ['white', 'black']), ('sex', ['men', 'women']),
                            ('education', ['college', 'nocollege']), ('age', ['young', 'old'])]:
            keep = ~g.sg.isin(gs).values
            fam[famname] = float(wfit(y[keep], X[keep], w[keep])[2])
        rows.append(dict(model=m, n_cells=len(g), b_H=b[1], b_st=b[2], beta_H=beta_H, beta_st=beta_st,
                         partial_r2_H=1 - rss_full / rss_noH, partial_r2_st=1 - rss_full / rss_nost,
                         sd_d_st=float(np.std(xs)), sd_d_H=float(np.std(xH)), reliability_st_splithalf=float(rel_st),
                         b_st_eiv_both=b_eiv2[2], b_H_eiv_both=b_eiv2[1], b_st_item_fe=b_fe[1],
                         joint_perm_p=float(np.mean(perm >= b[2])), joint_perm_q95=float(np.percentile(perm, 95)),
                         loio_wsse_human_only=float(np.sum(e0)), loio_wsse_with_forecast=float(np.sum(e1)),
                         loio_reduction=float(1 - np.sum(e1) / np.sum(e0)), loio_items_improved=int(np.sum(np.array(e1) < np.array(e0))),
                         n_items=len(e0), **{f'b_st_omit_{k}': v for k, v in fam.items()}))
    R = save(pd.DataFrame(rows), 'mechanism_extra')
    save(pd.DataFrame(cv), 'mechanism_leave_one_item_out')
    # effective bootstrap counts and Monte Carlo SE of the reported tail fractions (EIV analysis in diagnostics_part1.py)
    E = pd.read_csv('out_diag1/mechanism_eiv_placebo.csv')
    log('mechanism extra', R[['model', 'b_st', 'beta_H', 'beta_st', 'partial_r2_st', 'reliability_st_splithalf', 'b_st_eiv_both', 'joint_perm_p', 'loio_reduction']].round(3).to_dict('records'))
    return R


# ============================================================================ 12. PPI: human covariate oracle and finite-sample gains
def ppi_oracle(G, folds=5, seed=19):
    """Ceiling for prediction-powered inference from the persona attributes: a cross-fitted human OLS model predicting each
    respondent's answer from the attributes stated in the persona (and arm, with arm interactions). Gains 1/(1-rho^2) are
    computed exactly as for the silicon twins (arm-matched predictions in the influence function of a mean or a
    difference in means). Compared with the silicon gains on the same estimands (rungs 0 and 2)."""
    D, SS = G['D'], G['SS']; rng = np.random.default_rng(seed)
    g = D.g
    Xg = pd.get_dummies(pd.DataFrame({'age': pd.cut(g.age, [0, 29, 44, 59, 74, 99]).astype(str), 'sex': g.sex.astype(str), 'race': g.race.astype(str),
                                      'reg': g.region.astype(str), 'born': g.born.astype(str), 'deg': g.degree.astype(str), 'mar': g.marital.astype(str),
                                      'rel': g.relig.fillna(-1).astype(int).astype(str), 'att': g.attend.fillna(-1).astype(int).astype(str),
                                      'pid': g.partyid.astype(str), 'pv': g.polviews.astype(str), 'yr': g.year.astype(str)}), drop_first=True).values.astype(float)
    m = D.m
    Xm = pd.get_dummies(pd.DataFrame({'age': pd.cut(m.age, [0, 20, 25, 35, 50, 99]).astype(str), 'sex': m.sex.astype(str), 'race': m.race.astype(str),
                                      'pol': m.politicalid.astype(str), 'set': np.where(m.referrer == 'mturk', 'mturk', np.where(m.referrer == 'pi', 'pi', 'student'))}),
                        drop_first=True).values.astype(float)
    f = D.f
    Xf = np.column_stack([D.f_X])

    def crossfit(y, X, arm=None):
        n = len(y); pred = np.full(n, np.nan); ok = np.isfinite(y)
        Z = X if arm is None else np.column_stack([X, arm, X * arm[:, None]])
        Z = np.column_stack([np.ones(n), Z])
        fold = rng.integers(0, folds, n)
        for k in range(folds):
            tr = ok & (fold != k); te = fold == k
            b = np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0] if tr.sum() > Z.shape[1] else None
            if b is not None:
                pred[te] = Z[te] @ b
        return pred
    rows = []
    # GSS: evaluate on the persona-matched respondents (same rows as the silicon twins)
    hr = D.pg_row; harm = D.g_arm[hr]
    for it in GSS_ITEMS:
        y = D.g_y[it]; arm = D.g_arm if it.startswith('spend') else None
        pred = crossfit(y, Xg, arm)
        for a in ([0, 1] if it.startswith('spend') else [None]):
            sel = np.isfinite(y[hr]) & ((harm == a) if a is not None else True)
            yh, yp = y[hr][sel], pred[hr][sel]
            rho_o = ST.rho_ppi(yh - yh.mean(), yp - yp.mean())
            # also the oracle on the full human sample (more precise)
            fs = np.isfinite(y) & ((D.g_arm == a) if a is not None else True)
            rho_full = ST.rho_ppi(y[fs] - y[fs].mean(), pred[fs] - np.nanmean(pred[fs]))
            eid = f'gss:R0:{it}:arm{a}' if a is not None else f'gss:R0:{it}'
            rows.append(dict(id=eid, study='gss', rung=0, rho_oracle=rho_o, rho_oracle_full=rho_full))
        if it.startswith('spend'):
            sel = np.isfinite(y[hr])
            _, ph = ST.if_dm(y[hr][sel], harm[sel]); _, po = ST.if_dm(pred[hr][sel], harm[sel])
            rows.append(dict(id=f'gss:R2:{it}', study='gss', rung=2, rho_oracle=ST.rho_ppi(ph, po)))
    mr = D.pm_row
    for eff in LL.ML1_EFFECTS:
        y = D.m_y[eff]; t = D.m_arm[eff]
        okk = np.isfinite(t)
        pred = crossfit(np.where(okk, y, np.nan), Xm, np.nan_to_num(t))
        for a in [0, 1]:
            sel = np.isfinite(y[mr]) & (t[mr] == a)
            rows.append(dict(id=f'ml1:R0:{eff}:arm{a}', study='ml1', rung=0, rho_oracle=ST.rho_ppi(y[mr][sel] - y[mr][sel].mean(), pred[mr][sel] - pred[mr][sel].mean())))
        sel = np.isfinite(y[mr]) & np.isfinite(t[mr])
        _, ph = ST.if_dm(y[mr][sel], t[mr][sel]); _, po = ST.if_dm(pred[mr][sel], t[mr][sel])
        rows.append(dict(id=f'ml1:R2:{eff}', study='ml1', rung=2, rho_oracle=ST.rho_ppi(ph, po)))
    for c in SJ + PA:
        y = D.m_y[c]; pred = crossfit(y, Xm)
        sel = np.isfinite(y[mr])
        rows.append(dict(id=f'ml1:R0:{c}', study='ml1', rung=0, rho_oracle=ST.rho_ppi(y[mr][sel] - y[mr][sel].mean(), pred[mr][sel] - pred[mr][sel].mean())))
    cond = f['cond'].values.astype(int); Tf = f['T'].values
    for v in FR_VARS:
        y = f[v].values.astype(float); C3 = np.column_stack([(cond == c).astype(float) for c in [2, 3, 4]])
        pred = crossfit(y, np.column_stack([Xf, C3]))
        for c in [1, 2, 3, 4]:
            sel = cond == c
            rows.append(dict(id=f'fr:R0:{v}:c{c}', study='fr', rung=0, rho_oracle=ST.rho_ppi(y[sel] - y[sel].mean(), pred[sel] - pred[sel].mean())))
        if v in LL.FR_OUT:
            _, ph = ST.if_dm(y, Tf); _, po = ST.if_dm(pred, Tf)
            rows.append(dict(id=f'fr:R2:{v}', study='fr', rung=2, rho_oracle=ST.rho_ppi(ph, po)))
    O = pd.DataFrame(rows)
    O['gain_oracle'] = 1 / (1 - O.rho_oracle ** 2)
    T = G['T'][G['T'].rung.isin([0, 2])][['id', 'model', 'rung', 'study', 'rho', 'gain_inf', 'gain_fin']]
    M = T.merge(O[['id', 'rho_oracle', 'gain_oracle']], on='id', how='left')
    save(M, 'ppi_oracle_rows')
    summ = M.groupby(['study', 'rung', 'model']).agg(gain_silicon=('gain_inf', 'median'), gain_oracle=('gain_oracle', 'median'),
                                                     gain_silicon_30_70=('gain_fin', 'median'), n=('id', 'size')).reset_index()
    summ2 = M.groupby(['rung', 'model']).agg(gain_silicon=('gain_inf', 'median'), gain_oracle=('gain_oracle', 'median'),
                                            gain_silicon_30_70=('gain_fin', 'median'), n=('id', 'size')).reset_index().assign(study='all')
    S = save(pd.concat([summ, summ2]), 'ppi_oracle_summary')
    # finite 30/70 gains for every rung
    fin = G['T'].groupby(['rung', 'model']).agg(gain_inf=('gain_inf', 'median'), gain_30_70=('gain_fin', 'median'), n_defined=('rho', lambda x: int(np.isfinite(x).sum())), n=('id', 'size')).reset_index()
    save(fin, 'ppi_finite_by_rung')
    log('ppi oracle', S[S.study == 'all'].round(3).to_dict('records'))
    return S


# ============================================================================ 13. rung-0 pattern correlation on a common scale
def r0_pattern_common_scale(G):
    D, T = G['D'], G['T']
    R0 = _skill_rows(T[T.rung == 0], D)
    # half-range of each response scale
    def half_range(rid):
        if rid.startswith('gss:R0:spend'): return 1.0
        if rid.startswith('gss:R0:ab'): return 0.5
        if rid.startswith('ml1:R0:sysjust') or rid.startswith('ml1:R0:flagdv'): return 3.0
        eff = rid.split(':')[2]
        if eff in LL.ANCH_WIN:
            lo, hi = LL.ANCH_WIN[eff]; return 0.5 * (np.log(hi) - np.log(lo))
        hr = {'sunk': 4.0, 'disease': 0.5, 'scales': 0.5, 'reciprocity': 0.5, 'allowed': 0.5, 'quote': 4.0, 'contact': 4.0}
        if rid.startswith('ml1:'): return hr.get(eff, np.nan)
        v = rid.split(':')[2]
        return {'immigr': 1.5, 'english': 1.5, 'cong_mesg': 0.5, 'anti_info': 0.5, 'emo': 4.5, 'p_harm': 3.0}[v]
    R0['hr'] = [half_range(i) for i in R0.id]
    R0['zH'] = (R0.theta_H - R0['null']) / R0.hr; R0['zS'] = (R0.theta_S - R0['null']) / R0.hr
    rows = []
    for m in MODELS + ['pooled']:
        g = R0 if m == 'pooled' else R0[R0.model == m]
        rows.append(dict(model=m, study='all', r_sigma_scaled=float(np.corrcoef(g.theta_H / np.sqrt(g.sigma2), g.theta_S / np.sqrt(g.sigma2))[0, 1]),
                         r_midpoint_centered=float(np.corrcoef(g.zH, g.zS)[0, 1])))
        for st in ['gss', 'ml1', 'fr']:
            h = g[g.study == st]
            rows.append(dict(model=m, study=st, r_sigma_scaled=float(np.corrcoef(h.theta_H / np.sqrt(h.sigma2), h.theta_S / np.sqrt(h.sigma2))[0, 1]),
                             r_midpoint_centered=float(np.corrcoef(h.zH, h.zS)[0, 1])))
    R = save(pd.DataFrame(rows), 'r0_pattern_common_scale')
    log('r0 pattern', R[R.model == 'pooled'].round(3).to_dict('records'))
    return R


# ============================================================================ 14. thinking blocks
def thinking_summary(G):
    rows = []
    for m in MODELS:
        for st in ['gss', 'persona', 'ml1', 'framing']:
            raw = A.load_raw(m, st)
            ok = [r for r in raw if r.get('ok')]
            th = [r for r in ok if int(r.get('n_thinking') or 0) > 0]
            rows.append(dict(model=m, study=st, n_ok=len(ok), n_thinking=len(th),
                             unparsed_thinking=sum(1 for r in th if not isinstance(LL.first_json(r.get('text')), dict)),
                             unparsed_nothinking=sum(1 for r in ok if int(r.get('n_thinking') or 0) == 0 and not isinstance(LL.first_json(r.get('text')), dict)),
                             served=';'.join(sorted(set(str(r.get('served_model')) for r in ok)))))
    return save(pd.DataFrame(rows), 'thinking_by_study')


def coupling(G):
    """Within-reply versus across-reply association of mediators and outcomes (framing) for the silicon samples. Each persona
    answered the four stories in four separate calls. If the mediator-outcome association arose from generating both answers in
    one reply, it would be much weaker across replies (mediator from one story, outcome from another) than within a reply."""
    D, SS = G['D'], G['SS']; rows = []
    for m, S in SS.items():
        for med in LL.FR_MED:
            for v in LL.FR_OUT:
                M_, Y_ = S.F[med], S.F[v]
                w = []; c = []
                for k in range(4):
                    ok = np.isfinite(M_[:, k]) & np.isfinite(Y_[:, k])
                    if ok.sum() > 20 and M_[ok, k].std() > 0 and Y_[ok, k].std() > 0:
                        w.append(np.corrcoef(M_[ok, k], Y_[ok, k])[0, 1])
                    for j in range(4):
                        if j == k:
                            continue
                        ok = np.isfinite(M_[:, k]) & np.isfinite(Y_[:, j])
                        if ok.sum() > 20 and M_[ok, k].std() > 0 and Y_[ok, j].std() > 0:
                            c.append(np.corrcoef(M_[ok, k], Y_[ok, j])[0, 1])
                rows.append(dict(model=m, mediator=med, outcome=v, r_within_reply=float(np.mean(w)) if w else np.nan,
                                 r_across_replies=float(np.mean(c)) if c else np.nan))
        # same mediator across stories: persona-level stability
    for med in LL.FR_MED:
        for v in LL.FR_OUT:
            y = D.f[v].values.astype(float); mm = D.f[med].values.astype(float); cond = D.f['cond'].values
            rows.append(dict(model='Human', mediator=med, outcome=v,
                             r_within_reply=float(np.mean([np.corrcoef(mm[cond == c], y[cond == c])[0, 1] for c in [1, 2, 3, 4]])),
                             r_across_replies=np.nan))
    R = save(pd.DataFrame(rows), 'framing_within_across_reply')
    log('coupling', R.round(2).to_dict('records')[:8])
    return R


def gss_form_counts(G):
    """Eligibility by questionnaire form and item for the analysed GSS sample (SI Table S2)."""
    g0 = pd.read_csv('data/gss_2010_2018.csv.gz')
    need = ['age', 'sex', 'race', 'region', 'born', 'degree', 'marital', 'partyid', 'polviews']
    g1 = g0.dropna(subset=need); g1 = g1[g1.age <= 89]
    stdv = ['nat' + s for s in LL.STEMS]; yv = [LL.YVAR[s] for s in LL.STEMS]
    ans = np.where(g1.form == 1, g1[stdv].notna().sum(1), g1[yv].notna().sum(1))
    g = g1[ans >= 6]
    rows = []
    for s_ in LL.STEMS:
        rows.append({'item': s_, 'Standard': int(LL.spend_code(g[g.form == 1]['nat' + s_]).notna().sum()),
                     'Version Y': int(LL.spend_code(g[g.form == 2][LL.YVAR[s_]]).notna().sum())})
    log('gss forms', {'raw': g0.form.value_counts().to_dict(), 'covariates': g1.form.value_counts().to_dict(), 'analysis': g.form.value_counts().to_dict()})
    return save(pd.DataFrame(rows), 'gss_form_counts')


SECTIONS = dict(forms=gss_form_counts, coupling=coupling, distributions=distributions, shuffle=personalization_shuffle, levels=levels_vs_contrasts, composition=task_composition,
                skill=skill_components, robust=skill_robustness, het=heterogeneity_units, eiv=eiv_slope_cis, accounting=response_accounting,
                bounds=framing_bounds, mediation=mediation_diagnostics, measurement=measurement, irt=irt_consistent_bound, r6=r6_aligned,
                mechanism=mechanism_extra, ppi=ppi_oracle, r0pattern=r0_pattern_common_scale, thinking=thinking_summary, linked=linked_covariance)


def main():
    G = load_state()
    which = sys.argv[1:] or list(SECTIONS)
    for s in which:
        log('section', s)
        SECTIONS[s](G)
    log('DIAGNOSTICS PART 2 DONE')


if __name__ == '__main__':
    main()
