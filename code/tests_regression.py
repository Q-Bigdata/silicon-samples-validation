"""Regression tests for the validation analysis. Run from the repository root: python3 code/tests_regression.py
Checks that result tables match manuscript headline values and, when controlled-access data are present,
that `english` correlates positively with immigration restriction."""
import os, sys
import numpy as np, pandas as pd

RES = os.environ.get('LADDER_RESULTS', 'results')
fails = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.4f} (expected {want} +/- {tol})")
    if not ok:
        fails.append(name)


sm = pd.read_csv(f'{RES}/out/skill_summary.csv')
pooled = sm[sm.model == 'pooled'].set_index('rung')
for rung, want in {0: 0.601, 2: -0.049, 3: -0.792, 4: 0.101, 5: 0.306, 6: -0.016}.items():
    check(f'pooled skill R{rung}', pooled.loc[rung, 'skill'], want, 0.002)
rs = pd.read_csv(f'{RES}/out/rung_summary.csv'); rs = rs[(rs.set == 'main') & (rs.model == 'pooled')].set_index('rung')
check('pooled n_eq R0', rs.loc[0, 'n_eq'], 7.66, 0.02)
check('pooled n_eq R3', rs.loc[3, 'n_eq'], 427.8, 0.5)
ds = pd.read_csv(f'{RES}/out_diag2/r0_distributions_summary.csv')
a = ds[(ds.model == 'pooled') & (ds.study == 'all')].iloc[0]
check('share of cells beating uniform', a.share_beats_uniform, 0.331, 0.002)
check('median SD ratio', a.median_sd_ratio, 0.529, 0.002)
sl = pd.read_csv(f'{RES}/out_diag2/slopes_eiv.csv')
x = sl[sl.set == 'R2 calibration, all 27'].slope_naive
check('min calibration slope, all 27', x.min(), 0.297, 0.002)
x = sl[sl.set == 'R2 calibration, omit anchoring'].slope_naive
check('max calibration slope, omit anchoring', x.max(), 1.953, 0.003)
hu = pd.read_csv(f'{RES}/out_diag2/het_units_definitions.csv')
g = hu[(hu.units == 'human_sd') & (hu.study == 'gss')]
check('GSS heterogeneity ratio min', g.ratio_both_corrected.min(), 1.461, 0.002)
check('GSS heterogeneity ratio max', g.ratio_both_corrected.max(), 3.422, 0.002)
a = pd.read_csv(f'{RES}/out/ate_effects.csv')
eng = a[a.id.str.endswith(':english')].dH.iloc[0]
check('human english effect (d, corrected coding)', eng, 0.14, 0.01)

# cross-developer extension (results/ext)
if os.path.exists(f'{RES}/ext/out/skill_summary.csv'):
    se = pd.read_csv(f'{RES}/ext/out/skill_summary.csv'); pe = se[se.model == 'pooled'].set_index('rung')
    for rung, want in {0: 0.628, 2: 0.029, 3: -0.715, 6: 0.205}.items():
        check(f'extension pooled skill R{rung}', pe.loc[rung, 'skill'], want, 0.002)
    he = pd.read_csv(f'{RES}/ext/out_diag2/het_units_definitions.csv'); g = he[(he.units == 'human_sd') & (he.study == 'gss')]
    check('extension GSS heterogeneity ratio min', g.ratio_both_corrected.min(), 2.52, 0.01)

# controlled-access data only
if os.path.exists('data/personas_framing.csv'):
    sys.path.insert(0, 'code')
    import ladder_lib as LL
    res = LL.fr_human_coded(pd.read_csv('data/personas_framing.csv'))
    d = res[0] if isinstance(res, tuple) else res
    r = float(np.corrcoef(d['english'], d['immigr'])[0, 1])
    check('corr(english, immigr) in human framing data (must be positive)', r, 0.397, 0.01)

print('\n%d check(s) failed' % len(fails) if fails else '\nall checks passed')
sys.exit(1 if fails else 0)
