"""Writes the LaTeX tables of the SI Appendix from the analysis outputs in out/, out_diag1/ and out_diag2/.
Run from the run directory: python code/make_si_tables.py <output dir>."""
import json, os, sys
import numpy as np, pandas as pd

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else 'si_tables'
os.makedirs(OUTDIR, exist_ok=True)
R = pd.read_csv
MODELS = ['claude-sonnet-4-5-20250929', 'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
LAB = {'claude-sonnet-4-5-20250929': 'Sonnet 4.5', 'claude-haiku-5-5': 'Haiku 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5',
       'claude-opus-5-5': 'Opus 5.5', 'pooled': 'Pooled', 'Human': 'Human'}
for k in ['Sonnet 4.5', 'Haiku 5.5', 'Sonnet 5.5', 'Opus 5.5']:
    LAB[k] = k
SLAB = {'gss': 'GSS', 'ml1': 'ML1', 'fr': 'Framing', 'framing': 'Framing', 'all': 'All', 'persona': 'Persona edits'}
ORDER = MODELS + ['pooled']


def f(x, d=2, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        s = '$-$' + s[1:]
    if s in ('$-$0.' + '0' * d, '$-$0'):
        s = s.replace('$-$', '')
    return s


def ci(lo, hi, d=2):
    return f'[{f(lo, d)}, {f(hi, d)}]'


def pct(x, d=0):
    return '--' if not np.isfinite(x) else f'{100 * x:.{d}f}'


def write(name, caption, label, header, rows, align, long=False, size='scriptsize', note=None):
    hdr = ' & '.join(header) + r' \\'
    lines = [r'\begin{table}[H]', r'\centering', r'\caption{%s}\label{%s}' % (caption, label), r'{\%s' % size,
             r'\begin{adjustbox}{max width=\textwidth, max totalheight=0.8\textheight}', r'\begin{tabular}{%s}' % align,
             r'\toprule', hdr, r'\midrule']
    lines += [' & '.join(map(str, r)) + r' \\' if r != 'MID' else r'\midrule' for r in rows]
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', '}', r'\end{table}']
    open(os.path.join(OUTDIR, name + '.tex'), 'w').write('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ S1 response accounting
q = R('out/quality.csv'); th = R('out_diag2/thinking_by_study.csv')
rows = []
for m in MODELS:
    for st in ['gss', 'persona', 'ml1', 'framing']:
        r = q[(q.model == m) & (q.study == st)].iloc[0]
        rows.append([LAB[m], SLAB[st], f'{r.n_jobs:,}', f'{r.n_ok:,}', f'{r.n_parsed:,}', f'{r.n_strict:,}', int(r.n_with_thinking),
                     pct(r.n_parsed / r.n_jobs, 1), r'\texttt{%s}' % r.served.replace('_', r'\_')])
    rows.append('MID')
rows = rows[:-1]
tot = q[['n_jobs', 'n_ok', 'n_parsed', 'n_strict']].sum()
write('S01_quality', 'Response accounting by model and study. Jobs are planned calls; replies are calls that returned text; parsed sessions yielded a complete JSON object (17,668 total, of which 17,648 met the 80\\%% valid-answer threshold for analysis; 11 Opus 5.5 GSS and 9 persona-edit sessions spelled out Yes/No on abortion items and fell below 80\\%%); strict sessions contain exactly one valid JSON object with no outside text (17,536 total; primary analyses decode the first complete object). Thinking: replies containing an extended-thinking block (Sonnet 5.5 and Opus 5.5 do not accept a disabled setting). Served: the model identifier returned by the interface. Totals: %s jobs, %s replies, %s parsed sessions, %s strict single-object sessions.' % (f'{tot.n_jobs:,}', f'{tot.n_ok:,}', f'{tot.n_parsed:,}', f'{tot.n_strict:,}'),
      'tab:quality', ['Model', 'Study', 'Jobs', 'Replies', 'Parsed', 'Strict', 'Thinking', 'Parsed \\%', 'Served'], rows, 'llrrrrrrl')

# ------------------------------------------------------------------ S2 GSS form counts
fc = R('out_diag2/gss_form_counts.csv')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'instruments')); import instruments as INS
names = {k: f'{INS.GSS_STD[k]} / {INS.GSS_Y[k]}'.replace("'", "'") for k in INS.GSS_STD}
rows = [[str(i + 1), names[r['item']], f'{int(r.Standard):,}', f'{int(r["Version Y"]):,}'] for i, r in fc.iterrows()]
write('S02_gss_forms', 'GSS spending battery in questionnaire order: standard wording / Version Y wording, and the number of analysed respondents with a valid answer to each item on each form. Of 11,771 respondents in the 2010--2018 waves, 11,171 had complete persona covariates (5,612 standard, 5,559 Version Y), and 11,067 answered at least six of the eleven items on their form (5,564 and 5,503; 0.9\\% and 1.0\\% excluded). The whole form is randomized, so each item contrast is the effect of form assignment on that item; the welfare item is last in both orders. 6,390 respondents (3,242 standard, 3,148 Version Y) answered all seven abortion items.',
      'tab:gssforms', ['Order', 'Item (standard / Version Y)', 'Standard', 'Version Y'], rows, 'rlrr')

# ------------------------------------------------------------------ S3 ML1 accounting
f1 = R('out_diag2/ml1_failures_by_assignment.csv'); f1 = f1[f1.model == 'claude-sonnet-4-5-20250929']
cov = R('out_diag2/ml1_s45_failures_by_covariate.csv')
pairs = R('out_diag2/ml1_pairs_and_common_support.csv')
rows = []
for eff, g in pairs.groupby('effect', sort=False):
    a = f1[f1.task == eff]
    fr = ' / '.join(f"{str(x.arm).replace('_', ' ')}: {pct(x.fail_rate)}" for _, x in a.iterrows()) if len(a) else '--'
    r = [eff.replace('_', ' '), fr]
    for m in MODELS:
        x = g[g.model == m].iloc[0]
        r.append(f'{f(x.d_available_arms)} / {f(x.d_paired)} / {f(x.d_common_support)}')
    rows.append(r)
cvt = '; '.join(f'{r.covariate} {r.level} {pct(r.fail_rate)}\\%' for _, r in cov.iterrows())
write('S03_ml1_accounting', 'Many Labs 1 response accounting. Column 2: share of Sonnet 4.5 sessions (of 400 per arm) that returned no reply, by the arm assigned for each task within the session (a whole session fails together, so a task with balanced failure rates is not the cause). Remaining columns: silicon standardized effects using all available sessions / complete pairs only / the 271 personas with both sessions in every model (common support). Complete pairs: Sonnet 4.5 271, Haiku 5.5 386--391, Sonnet 5.5 397, Opus 5.5 399--400. Sonnet 4.5 failure rates by persona covariate: %s.' % cvt,
      'tab:ml1acc', ['Effect', 'S4.5 failures by arm (\\%)', 'Sonnet 4.5', 'Haiku 5.5', 'Sonnet 5.5', 'Opus 5.5'], rows, 'llllll', size='tiny')

# ------------------------------------------------------------------ S4 framing accounting
rc = R('out_diag1/framing_refusals_by_cond.csv'); cc = R('out_diag1/framing_ate_complete_case.csv'); bd = R('out_diag2/framing_worst_case_bounds.csv')
rows = []
for m in MODELS:
    rr = rc[rc.model == m].sort_values('cond')
    ref = ' / '.join(str(int(x)) for x in rr.unusable)
    for it in ['immigr', 'english', 'cong_mesg', 'anti_info']:
        a = cc[(cc.model == m) & (cc.item == it)]
        av = a[a['sample'].str.contains('all')].ate_S.iloc[0] if (a['sample'].str.contains('all')).any() else np.nan
        cp = a[~a['sample'].str.contains('all')]
        b = bd[(bd.model == m) & (bd.outcome == it)].iloc[0]
        rows.append([LAB[m] if it == 'immigr' else '', ref if it == 'immigr' else '', it.replace('_', '\\_'), f(av, 3),
                     f(cp.ate_S.iloc[0], 3) if len(cp) else '--', f'{int(cp.n.iloc[0])}' if len(cp) else '--',
                     ci(b.lower, b.upper, 3), f(b.human_ate, 3)])
    rows.append('MID')
rows = rows[:-1]
write('S04_framing_accounting', 'Framing study response accounting. Unusable sessions by story (1 = negative/Latino, 2 = negative/European, 3 = positive/Latino, 4 = positive/European; 265 sessions per story). ATEs (raw outcome units, story 1 minus the mean of stories 2--4) using all usable sessions and using only personas with usable answers to all four stories (n). Bounds: worst-case (Manski) bounds that fill every missing session with the lowest or highest outcome value \\cite{manski1990nonparametric}.',
      'tab:fracc', ['Model', 'Unusable 1/2/3/4', 'Outcome', 'ATE all', 'ATE complete', 'n', 'Worst-case bounds', 'Human ATE'], rows, 'llllrrlr')

# ------------------------------------------------------------------ S5 targets by model
rs = R('out/rung_summary.csv'); rs = rs[rs.set == 'main']; sm = R('out/skill_summary.csv'); scp = R('out_diag2/skill_components.csv')
pf = R('out_diag2/ppi_finite_by_rung.csv')
rows = []
for m in ORDER:
    for rg in [0, 2, 3, 4, 5, 6]:
        a = rs[(rs.model == m) & (rs.rung == rg)].iloc[0]; b = sm[(sm.model == m) & (sm.rung == rg)].iloc[0]
        c = scp[(scp.model == m) & (scp.rung == rg)].iloc[0]
        rows.append([LAB[m] if rg == 0 else '', f'R{rg}', int(a.n_estimands), f'{f(a.n_eq, 1)} {ci(a.n_eq_lo, a.n_eq_hi, 1)}',
                     f'{f(b.skill)} {ci(b.skill_lo, b.skill_hi)}', f'{f(c.loss_difference, 3)} {ci(c.loss_diff_lo, c.loss_diff_hi, 3)}',
                     pct(b.share_beats_null), f(b.r_pattern), f(c.mae_ratio_skill), f(a.ppi_gain_median, 3)])
    rows.append('MID')
rows = rows[:-1]
write('S05_targets', 'Validation targets by model. $n_{\\mathrm{eq}}$: frozen equivalent human sample size. Skill: exploratory skill against the null predictor. Loss difference: weighted null loss minus weighted silicon loss (the numerator of skill times its denominator; positive favours the silicon sample), a bounded alternative when the denominator is small (R5). Beats null: share of estimands with lower noise-adjusted squared loss than the null value ($B^2_k < E^2_{0,k}$; at R3, raw proximity without noise adjustment is 40.4\\% [551/1,364] vs.\\ 54.0\\% noise-adjusted). $r$: correlation between silicon and human estimates (raw scales). $L_1$ skill: skill computed from absolute rather than squared errors. PPI: median asymptotic prediction-powered efficiency gain. Brackets are 95\\% bootstrap percentile intervals (500 replicates; estimands with undefined replicates are dropped from that replicate). At R5, 3.2\\% of bootstrap denominators were non-positive.',
      'tab:targets', ['Model', 'Target', '$k$', '$n_{\\mathrm{eq}}$', 'Skill', 'Loss difference', 'Beats null (\\%)', '$r$', '$L_1$ skill', 'PPI'], rows,
      'llrllllrrr', long=True, size='tiny')

# ------------------------------------------------------------------ S6 distributions
ds = R('out_diag2/r0_distributions_summary.csv'); ps = R('out_diag2/personalization_shuffle_summary.csv'); r0p = R('out_diag2/r0_pattern_common_scale.csv')
rows = []
for m in ORDER:
    for st in ['gss', 'ml1', 'fr', 'all']:
        a = ds[(ds.model == m) & (ds.study == st)]
        if not len(a):
            continue
        a = a.iloc[0]
        p = ps[(ps.model == m) & (ps.study == ('framing' if st == 'fr' else st))]
        p2 = ps[(ps.model == m) & (ps.study == st)] if not len(p) else p
        rp = r0p[(r0p.model == m) & (r0p.study == st)]
        rows.append([LAB[m] if st == 'gss' else '', SLAB[st], int(a.cells), f(a.mean_tvd_S), f(a.mean_tvd_uniform), f(a.mean_tvd_floor),
                     pct(a.share_beats_uniform), f(a.median_sd_ratio), pct(a.share_compressed),
                     f(p2.exact_real.iloc[0]) if len(p2) else '--', f(p2.exact_shuffled.iloc[0]) if len(p2) else '--',
                     f(rp.r_midpoint_centered.iloc[0]) if len(rp) else '--'])
    rows.append('MID')
rows = rows[:-1]
write('S06_distributions', 'Answer distributions (R0). TVD: mean total variation distance between silicon and human answer distributions over item-by-arm cells; uniform: TVD between the human distribution and a uniform distribution over the response options (for continuous ML1 outcomes, deciles of the human distribution); floor: expected TVD between two human samples of the realized sizes (multinomial draws). Beats uniform: share of cells where the silicon distribution is closer. SD ratio: median silicon/human standard deviation; compressed: share of cells with a smaller silicon SD. Exact: agreement between each persona and its own source respondent, and after shuffling personas within cell. $r$: correlation of midpoint-centred, human-SD-scaled means.',
      'tab:dist', ['Model', 'Study', 'Cells', 'TVD', 'Uniform', 'Floor', 'Beats unif. (\\%)', 'SD ratio', 'Compr. (\\%)', 'Exact', 'Shuffled', '$r$'], rows,
      'llrrrrrrrrrr', long=True, size='tiny')

# ------------------------------------------------------------------ S7 ATEs
a = R('out/ate_effects.csv'); a['item2'] = a.id.str.split(':', n=2).str[2]
rows = []
for (st, it), g in a.groupby(['study', 'item2'], sort=False):
    g = g.set_index('model'); r0 = g.iloc[0]
    rows.append([SLAB[st], it.replace('spend:', 'spend ').replace('_', ' '), f'{f(r0.dH)} ({f(r0.se_dH)})'] + [f(g.loc[m, 'dS']) for m in MODELS])
write('S07_ate', 'R2 average treatment effects in human-SD units. Human effects are between-subject differences in means with standard errors; silicon effects are within-persona differences. GSS rows: Version Y minus standard wording, spending coded $+1$ too little, 0 about right, $-1$ too much. ML1 rows: in the original project coding, which makes every predicted effect positive. Framing rows: negative-tone Latino story minus the mean of the other three; \\texttt{english} coded so that higher means more support for English as the official language.',
      'tab:ate', ['Study', 'Effect', 'Human $d$ (SE)'] + [LAB[m] for m in MODELS], rows, 'llrrrrr', long=True)

# ------------------------------------------------------------------ S8 ATE agreement and composition
st = R('out/ate_stats.csv').set_index('model'); sg = R('out_diag2/ate_signs_by_study.csv'); sl = R('out_diag2/slopes_eiv.csv'); tc = R('out_diag2/ate_task_composition.csv')
rows = []
for m in MODELS:
    s = st.loc[m]; x = sg[(sg.model == m)]
    gss = x[(x.study == 'gss') & (x.subset == 'all')].iloc[0]; ml = x[(x.study == 'ml1') & (x.subset == 'all')].iloc[0]
    a27 = sl[(sl.model == m) & (sl.set == 'R2 calibration, all 27')].iloc[0]; oa = sl[(sl.model == m) & (sl.set == 'R2 calibration, omit anchoring')].iloc[0]
    rows.append([LAB[m], pct(s.sign_all), pct(s.sign_sig), pct(gss.sign_agree), pct(ml.sign_agree), pct(s.in_ci),
                 f'{f(a27.slope_naive)} {ci(a27.naive_basic_lo, a27.naive_basic_hi)}', f'{f(a27.slope_eiv)} {ci(a27.eiv_lo, a27.eiv_hi)}',
                 f'{f(oa.slope_naive)} {ci(oa.naive_basic_lo, oa.naive_basic_hi)}', f(s.intercept)])
write('S08a_ate_agreement', 'Agreement of silicon and human ATEs. Signs: share of the 27 effects, of the 21 significant human effects, and within the GSS (11) and ML1 (12). Benchmarks: predicting a positive sign for every ML1 effect agrees in 100\\% of ML1 effects and in 67\\% of all 27; predicting for each GSS item the majority direction of the other items agrees in 73\\% of GSS effects. In CI: share of silicon effects inside the human 95\\% confidence interval. Slopes: ordinary least-squares calibration slope of silicon on human standardized effects with basic (pivotal) bootstrap intervals; errors-in-variables (EIV) slopes correct for sampling error in the human regressor. Intercept of the all-27 regression.',
      'tab:ateagree', ['Model', 'Sign all', 'Sign sig.', 'Sign GSS', 'Sign ML1', 'In CI', 'Slope, 27', 'EIV slope, 27', 'Slope, no anchoring', 'Intercept'],
      rows, 'lrrrrrlllr', size='tiny')
rows = []
var_order = ['all 27', 'omit anchoring', 'omit TV response scale', 'omit anchoring and TV scale', 'omit reciprocity', 'GSS only', 'ML1 only',
             'framing only', 'equal paradigm weights', 'anchoring averaged to one point']
for v in var_order:
    r = [v]
    for m in ORDER:
        x = tc[(tc.model == m) & (tc.variant == v)]
        if not len(x):
            r.append('--'); continue
        x = x.iloc[0]
        if v == 'anchoring averaged to one point':
            r.append(f'slope {f(x.slope)}' if m != 'pooled' else '--')
        else:
            r.append(f'{f(x.skill)}' + (f' / {f(x.slope)}' if m != 'pooled' and np.isfinite(x.slope) else ''))
    rows.append(r)
lo = R('out_diag2/ate_leave_one_paradigm_out.csv')
write('S08b_ate_composition', 'Dependence of R2 skill and calibration slope on the effects included. Entries are skill / slope (pooled: skill only). Equal paradigm weights give each ML1 paradigm (the four anchoring items share one weight), each GSS item and each framing outcome equal total weight. Leave-one-paradigm-out pooled skill ranged from %s to %s (omitting anchoring gives the minimum).' % (f(lo[lo.model == 'pooled'].skill.min()), f(lo[lo.model == 'pooled'].skill.max())),
      'tab:atecomp', ['Effects included'] + [LAB[m] for m in ORDER], rows, 'llllll', size='tiny')

# ------------------------------------------------------------------ S9 measurement
md = R('out_diag2/ml1_scale_diagnostics.csv'); tw = R('out_diag2/two_administrations.csv'); inv = R('out/invariance_desc.csv')
rows = []
for sc, nm in [('sysjust', 'System justification'), ('polatt', 'Political attitudes')]:
    h = md[(md.source == 'Human') & (md.scale == sc)]
    ha = h[h.subset == 'all'].iloc[0]; hw = h[h.subset == 'within political identity'].iloc[0]
    rows.append([nm, 'Human', f'{int(ha.n):,}', f(ha.alpha), f(ha.eig1), f(ha.cfi_1f), f(ha.rmsea_1f), int(ha.n_factors_pa), f(hw.mean_r_total), '--', f(hw.mean_r_within), '--', '--'])
    for m in MODELS:
        s = md[(md.source == LAB[m]) & (md.scale == sc)]
        sa = s[s.subset == 'all'].iloc[0]; sw = s[s.subset == 'within political identity'].iloc[0]
        t = tw[(tw.model == m) & (tw.scale == sc)].iloc[0]
        iv = inv[(inv.model == m) & (inv.scale == sc)].iloc[0]
        rows.append(['', LAB[m], f'{int(sa.n):,}', f(sa.alpha), f(sa.eig1), f(sa.cfi_1f), f(sa.rmsea_1f), int(sa.n_factors_pa), f(sw.mean_r_total),
                     f(t.mean_r_cross_call), f(sw.mean_r_within), f(t.mean_retest_r), f(iv.tucker)])
    rows.append('MID')
rows = rows[:-1]
write('S09a_ml1_scales', 'ML1 attitude scales (R4). $\\alpha$: Cronbach\'s alpha; Eig$_1$: share of variance on the first eigenvalue; CFI and RMSEA: fit of a single-group one-factor model (maximum likelihood); PA: factors retained by parallel analysis \\cite{horn1965rationale}. Mean inter-item $r$ when both items come from the same reply (silicon: first administration), from the two separate replies of the same persona, and within political-identity groups (liberal, moderate, conservative; pooled within-group correlation). Retest: mean correlation of the same item across the two replies. Tucker: congruence of first-factor loadings with the human loadings. Silicon $n$ is the number of personas with complete scales in the first administration.',
      'tab:ml1scales', ['Scale', 'Source', '$n$', '$\\alpha$', 'Eig$_1$', 'CFI', 'RMSEA', 'PA', '$r$ same reply', '$r$ two replies', '$r$ within identity', 'Retest', 'Tucker'],
      rows, 'llrrrrrrrrrrr', size='tiny')
ab = R('out_diag2/abortion_patterns.csv'); irt = R('out_diag2/irt_consistent_bound.csv'); comp = R('out_diag2/gss_abortion_completeness.csv')
rows = []
for m in MODELS:
    for adm in ['std', 'y']:
        x = ab[(ab.model == m) & (ab.administration == adm)].iloc[0]
        ii = irt[irt.model == m].iloc[0]; cp = comp[comp.model == m].iloc[0]
        rows.append([LAB[m] if adm == 'std' else '', 'Standard' if adm == 'std' else 'Version Y', int(x.n_S), f(x.alpha_S), int(x.patterns_S),
                     f'{f(x.patterns_H_same_n_mean, 1)} [{int(x.patterns_H_same_n_lo)}, {int(x.patterns_H_same_n_hi)}]', f(x.top5_share_S), f(x.entropy_S),
                     f(x.loevinger_H_S), int(x.n_constant_items),
                     (f'{f(ii.lr_metric, 1)} ({int(ii.df_metric)}); {f(ii.lr_scalar, 1)} ({int(ii.df_scalar)})') if adm == 'std' else '',
                     (f'{int(cp.complete_abortion_lenient)}') if adm == 'std' else ''])
hum = ab.iloc[0]
write('S09b_abortion', 'GSS abortion battery (R4). Silicon personas answered the battery after each questionnaire form; both administrations are shown. Human reference: $\\alpha$ = %s, 87 distinct patterns among 6,390 respondents, top-5 pattern share %s, entropy %s bits and Loevinger $H$ = %s; for equal-size human samples, the mean number of patterns and its 95\\%% range over 2,000 draws are given. Constant: items answered identically by every persona. LR: likelihood-ratio statistics (df) for equal discriminations and, given those, equal intercepts in multi-group two-parameter logistic models, with discriminations bounded at $|a| \\le 15$ in both fitting and reporting; constant items are dropped. With near-deterministic silicon patterns these statistics describe the difference and are not used as tests. Lenient: complete batteries when spelled-out answers are also parsed (main parser: 700, 700, 700 and 653).' % (f(hum.alpha_H), f(hum.top5_share_H), f(hum.entropy_H_same_n), f(hum.loevinger_H_H)),
      'tab:abortion', ['Model', 'Administration', '$n$', '$\\alpha$', 'Patterns', 'Human, same $n$', 'Top-5 share', 'Entropy', 'Loevinger $H$', 'Constant', 'LR metric; scalar', 'Lenient $n$'],
      rows, 'llrrrlrrrrlr', size='tiny')
r4 = R('out_diag2/r4_skill_variants.csv')
rows = [[v] + [f(r4[(r4.model == m) & (r4.variant == v)].skill.iloc[0]) for m in ORDER] for v in r4.variant.unique()]
write('S09c_r4skill', 'R4 skill by study and with the GSS restricted to the 15 item pairs defined (non-constant) in every model.', 'tab:r4skill',
      ['Variant'] + [LAB[m] for m in ORDER], rows, 'llllll')

# ------------------------------------------------------------------ S10 heterogeneity
hu = R('out_diag2/het_units_definitions.csv'); hs = R('out/het_stats.csv'); thr = R('out_diag2/het_sign_thresholds.csv'); gsen = R('out_diag2/het_gss_sensitivity.csv')
rows = []
for m in MODELS:
    for s in ['gss', 'ml1', 'fr']:
        a = hu[(hu.model == m) & (hu.study == s) & (hu.units == 'human_sd')].iloc[0]; b = hu[(hu.model == m) & (hu.study == s) & (hu.units == 'original')].iloc[0]
        c = hs[(hs.model == m) & (hs.study == s)].iloc[0]
        gsr = gsen[gsen.model == m]
        rows.append([LAB[m] if s == 'gss' else '', SLAB[s], int(a.n_cells), f'{f(a.ratio_both_corrected)} {ci(a.lo, a.hi)}', f'{f(a.ratio_planned_human_only)} {ci(a.lo_planned, a.hi_planned)}',
                     f'{f(b.ratio_both_corrected)} {ci(b.lo, b.hi)}', int(a.n_finite_draws), f(c.r_weighted), f'{pct(c.sign_rep_sig)} ({int(c.n_sig_H)})',
                     f'{f(gsr.ratio.min())}--{f(gsr.ratio.max())}' if s == 'gss' else ''])
    rows.append('MID')
rows = rows[:-1]
thr_s = '; '.join(f'{LAB[m]} ' + ', '.join(f"{r.threshold.replace('<', '$<$')} {pct(r.sign_agree)}" + f'\\% ({int(r.n)})' for _, r in thr[thr.model == m].iterrows()) for m in MODELS)
write('S10_het', 'R3 heterogeneity. Ratio of the standard deviations of silicon and human subgroup deviations $\\tau_g - \\tau$ in human-SD units with sampling noise removed from both (main), with noise removed from the human SD only as in the frozen plan, and in original outcome units (for scale comparison). Draws: bootstrap replicates with both corrected variances positive. $r$: precision-weighted correlation of silicon and human deviations. Sign: agreement for deviations significant in the human data (number). GSS sensitivity: range of the human-SD ratio with one non-redundant group per split and leaving out each spending item. Sign agreement by significance threshold: %s.' % thr_s,
      'tab:het', ['Model', 'Study', 'Cells', 'Ratio (main)', 'Ratio (plan)', 'Ratio (raw units)', 'Draws', '$r$', 'Sign (\\%)', 'GSS sensitivity'], rows,
      'llrlllrrll', size='tiny')

# ------------------------------------------------------------------ S11 mediation
mp = R('out/mediation_paths.csv'); mv = R('out_diag2/mediation_variants.csv'); pdif = R('out_diag2/mediation_paired_differences.csv')
src_map = {'human': 'Human', **{m: LAB[m] for m in MODELS}}
rows = []
for it in ['immigr', 'english', 'cong_mesg', 'anti_info']:
    for med in ['emo', 'p_harm']:
        for src in ['human'] + MODELS:
            x = mp[(mp.source == src) & (mp.med == med) & (mp.item == it)]
            if not len(x):
                continue
            x = x.iloc[0]; sl_ = src_map[src]
            v = mv[(mv.source == sl_) & (mv.outcome == it)].set_index('stat')
            gv = lambda k: v.loc[k] if k in v.index else None
            pl = gv(f'acme_planned_{med}'); c4 = gv(f'acme_4cell_{med}'); jt = gv(f'acme_joint_{med}')
            rows.append([it.replace('_', '\\_') if (med == 'emo' and src == 'human') else '', {'emo': 'Anxiety', 'p_harm': 'Harm'}[med] if src == 'human' else '', sl_,
                         f(x.a), f(x.b), f'{f(pl.est, 3)} {ci(pl.lo, pl.hi, 3)}' if pl is not None else f(x.acme, 3), f(x.ade, 3), f(x.total, 3), f(x.prop_med),
                         f(c4.est, 3) if c4 is not None else '--', f(jt.est, 3) if jt is not None else '--', f(x.rho0)])
        rows.append('MID')
rows = rows[:-1]
write('S11_mediation', 'R5 fitted mediation decompositions for the negative-tone, Latino-exemplar story. $a$: effect of the story on the mediator; $b$: mediator coefficient in the outcome model; ACME with 95\\% bootstrap interval (2,000 replicates; framing human and silicon units resampled jointly); ADE, total effect and proportion mediated from the single-mediator model with the pooled comparison (frozen specification). Four-cell: ACME when the outcome model has an intercept for each comparison story. Joint: ACME from a model with both mediators. $\\rho_0$: the mediator--outcome residual correlation at which the ACME would be zero (sequential-ignorability sensitivity) \\cite{imai2010identification}. Outcomes in raw units (immigr, english: 4-point; cong\\_mesg, anti\\_info: binary).',
      'tab:med', ['Outcome', 'Mediator', 'Source', '$a$', '$b$', 'ACME (frozen)', 'ADE', 'Total', 'Prop.', 'ACME 4-cell', 'ACME joint', '$\\rho_0$'],
      rows, 'lllrrlrrrrrr', long=True, size='tiny')
rows = []
for _, r in pdif.iterrows():
    rows.append([r.model, r.outcome.replace('_', '\\_'), f'{f(r.diff_emo, 3)} {ci(r.diff_emo_lo, r.diff_emo_hi, 3)}', f'{f(r.diff_p_harm, 3)} {ci(r.diff_p_harm_lo, r.diff_p_harm_hi, 3)}',
                 f'{f(r.h5_crossproduct, 3)} {ci(r.h5_lo, r.h5_hi, 3)}'])
co = R('out_diag2/framing_within_across_reply.csv')
write('S12_mediation_diff', 'Paired-bootstrap comparisons of silicon and human fitted decompositions (2,000 joint replicates). Differences are silicon minus human ACME. H5: the frozen comparison, $\\mathrm{ACME}^S_{\\mathrm{harm}}\\mathrm{ACME}^H_{\\mathrm{anx}} - \\mathrm{ACME}^H_{\\mathrm{harm}}\\mathrm{ACME}^S_{\\mathrm{anx}}$, which avoids ratios with weak denominators; positive values mean the silicon sample routes relatively more through harm. Within- versus across-reply mediator--outcome correlations, immigration attitude: ' + '; '.join(f'{LAB[m]} anxiety {f(co[(co.model == m) & (co.mediator == "emo") & (co.outcome == "immigr")].r_within_reply.iloc[0])} vs {f(co[(co.model == m) & (co.mediator == "emo") & (co.outcome == "immigr")].r_across_replies.iloc[0])}' for m in MODELS) + '; human (within) ' + f(co[(co.model == "Human") & (co.mediator == "emo") & (co.outcome == "immigr")].r_within_reply.iloc[0]) + '.',
      'tab:meddiff', ['Model', 'Outcome', 'Anxiety: S $-$ H', 'Harm: S $-$ H', 'H5 cross-product'], rows, 'lllll', size='tiny')

# ------------------------------------------------------------------ S13 persona edits
r6s = R('out_diag2/r6_aligned_slopes.csv'); cnt = R('out_diag1/intervention_counts.csv').iloc[0]
rows = []
for at in ['party', 'race', 'sex', 'educ', 'all']:
    r = [{'party': 'Party', 'race': 'Race', 'sex': 'Sex', 'educ': 'Education', 'all': 'All'}[at]]
    for m in MODELS:
        g = r6s[(r6s.model == m) & (r6s.attr == at)].set_index('benchmark')
        e = sl[(sl.model == m) & (sl.set == f'R6 {at}')].iloc[0]
        r.append(f"{f(g.loc['human_gcomp', 'slope'])} ({f(g.loc['human_gcomp', 'r'])}); {f(e.slope_eiv)} {ci(e.eiv_lo, e.eiv_hi)}")
    rows.append(r)
write('S13_persona', 'R6 persona edits. For each attribute and model: slope (correlation) of silicon edit effects on the human contrast standardized by g-computation to the edited personas\' profiles (standard-form respondents; attribute interacted with the main covariates); then the errors-in-variables slope and 95\\%% bootstrap interval against the unadjusted human association. Edits: party %d (party identification mirrored across the midpoint), race %d (white and Black switched), sex %d, education %d, of which 195 move exactly between high school and a bachelor\'s degree and are used for the education comparison (42 started below high school and 35 at graduate level). Every edited party and race profile had at least ten human respondents in its post-edit cell.' % (cnt.party, cnt.race, cnt.sex, cnt.educ),
      'tab:persona', ['Attribute'] + [LAB[m] for m in MODELS], rows, 'lllll', size='tiny')

# ------------------------------------------------------------------ S14 group forecasts
mc = R('out/mechanism.csv'); me = R('out_diag2/mechanism_extra.csv'); ep = R('out_diag1/mechanism_eiv_placebo.csv'); srep = R('out_diag2/stereo_replicates.csv')
rows = []
for m in MODELS:
    a = mc[(mc.model == m) & (~mc.single_rep)].iloc[0]; s1 = mc[(mc.model == m) & (mc.single_rep)].iloc[0]
    b = me[me.model == m].iloc[0]; c = ep[ep.model == m].iloc[0]
    rows.append([LAB[m], f'{f(a.b_st)} {ci(a.b_st_lo, a.b_st_hi)}', f(a.b_H), f(b.beta_st), f(b.beta_H), f(b.partial_r2_st), f(b.reliability_st_splithalf),
                 f'{f(c.b_st_eiv)} {ci(c.b_st_eiv_lo, c.b_st_eiv_hi)}', f(b.b_st_eiv_both), f(b.b_st_item_fe), f(b.joint_perm_p, 3), f'{b.loio_reduction * 100:+.1f}',
                 f(s1.b_st), int(a.n_boot_usable)])
pl = '; '.join(f'{LAB[m]}: ' + ', '.join(f'{LAB[k]} {f(v)}' for k, v in json.loads(ep[ep.model == m].placebo_other_models.iloc[0]).items()) for m in MODELS)
nonok = srep.groupby('model').apply(lambda d: int((~d.parsed.astype(bool)).sum())).to_dict()
write('S14_forecasts', 'Silicon subgroup deviations and the models\' group forecasts (143 group-by-item cells: 13 groups $\\times$ 11 GSS items; groups exclude the middle age and ideology categories, for which no forecast was elicited). $b_{\\mathrm{F}}$: precision-weighted coefficient on the forecast deviation (95\\%% bootstrap interval), $b_H$ on the human deviation; $\\beta$: standardized coefficients; partial $R^2$ of the forecast; split-half reliability of the forecast deviations (replicates 1--2 against 3--4, Spearman--Brown); EIV: coefficient correcting the human regressor only (interval) and both regressors; item FE: with item fixed effects; joint permutation $P$: group labels permuted jointly across items (2,000 permutations); LOIO: change in held-out weighted squared error when each item\'s silicon deviations are predicted from the other ten items with the forecast added (positive = reduction); single: one forecast replicate instead of four. Boot: usable bootstrap replicates (Opus 5.5 had truncated all-adult forecasts in three replicates). Forecasts from other models (coefficient when another model\'s forecast is used): %s. Unparsed forecast calls by model: %s.' % (pl, ', '.join(f'{LAB[k]} {v}' for k, v in nonok.items())),
      'tab:forecast', ['Model', '$b_{\\mathrm{F}}$', '$b_H$', '$\\beta_{\\mathrm{F}}$', '$\\beta_H$', 'Partial $R^2$', 'Reliab.', 'EIV (human)', 'EIV (both)', 'Item FE', 'Perm. $P$', 'LOIO \\%', 'Single', 'Boot'],
      rows, 'lllrrrrlrrrrrr', size='tiny')

# ------------------------------------------------------------------ S15 PPI
po = R('out_diag2/ppi_oracle_summary.csv')
rows = []
for s in ['gss', 'ml1', 'fr', 'all']:
    for rg in [0, 2]:
        x = po[(po.study == s) & (po.rung == rg)]
        if not len(x):
            continue
        rows.append([SLAB[s] if rg == 0 else '', f'R{rg}', f(x.gain_oracle.iloc[0], 3)] + [f'{f(x[x.model == m].gain_silicon.iloc[0], 3)} ({f(x[x.model == m].gain_silicon_30_70.iloc[0], 3)})' for m in MODELS])
pfr = []
for rg in [3, 4, 5, 6]:
    x = pf[pf.rung == rg]
    pfr.append([f'All', f'R{rg}', '--'] + [f'{f(x[x.model == m].gain_inf.iloc[0], 3)} ({f(x[x.model == m].gain_30_70.iloc[0], 3)})' for m in MODELS])
write('S15_ppi', 'Prediction-powered inference (PPI). Median asymptotic gain $1/(1-\\rho^2)$, the ratio of the human-only to the PPI variance with unlimited silicon data, and in parentheses the finite-sample gain $1/(1-0.7\\rho^2)$ for a 30\\%/70\\% split of a fixed budget between labelled and unlabelled units. $\\rho$ is the within-arm correlation of the human answer with the silicon twin\'s answer (R0, R2) or of the corresponding influence functions (R3--R6). Attribute model: the same gain when the silicon answer is replaced by a five-fold cross-fitted linear prediction of the human answer from the persona attributes. These gains assume the identifying assumptions of each target hold; PPI cannot remove, for example, mediator--outcome confounding at R5.',
      'tab:ppi', ['Study', 'Target', 'Attribute model'] + [LAB[m] for m in MODELS], rows + ['MID'] + pfr, 'llrllll', size='tiny')

# ------------------------------------------------------------------ S16 robustness
sr = R('out_diag2/skill_robustness.csv'); rob = R('out/robustness.csv')
vn = {'main': 'Main', 'persona_sample_human': 'Human benchmark from persona sample', 'gss_weighted': 'GSS weights (R0--R3)', 'complete_personas': 'Complete personas only',
      'strict_parsing': 'Strict parsing', 'no_thinking_replies': 'Excluding thinking replies'}
rows = []
for v in vn:
    x = sr[(sr.variant == v) & (sr.model == 'pooled')].set_index('rung')
    y = rob[(rob.variant == v) & (rob.model == 'pooled')].set_index('rung') if v in rob.variant.unique() else None
    rows.append([vn[v]] + [f(x.loc[rg, 'skill']) + (f' / {f(y.loc[rg, "n_eq"], 1)}' if y is not None and rg in y.index else '') for rg in [0, 2, 3, 4, 5, 6]])
write('S16_robustness', 'Robustness of pooled skill and, where computed in the frozen robustness set, $n_{\\mathrm{eq}}$ (skill / $n_{\\mathrm{eq}}$). The persona-sample variant uses human benchmarks computed only from the respondents who supplied personas but reuses the full-sample standard errors in the noise correction, so it is indicative only. The strict-parsing row reflects the initial brace-only filter; requiring a single JSON object excludes 115 double-JSON Opus 5.5 replies where the primary parser already decodes the first object (section S7, item xi).',
      'tab:rob', ['Variant', 'R0', 'R2', 'R3', 'R4', 'R5', 'R6'], rows, 'llllllll', size='tiny')

# ------------------------------------------------------------------ S17 linked covariance
lk = R('out_diag2/skill_linked_covariance.csv')
rows = [[LAB[m]] + [f"{f(lk[(lk.model == m) & (lk.rung == rg)].skill_main.iloc[0])} / {f(lk[(lk.model == m) & (lk.rung == rg)].skill_cov_corrected.iloc[0])}" for rg in [0, 2, 3, 4, 5, 6]] for m in ORDER]
write('S17_linked', 'Skill with and without the covariance term of the paired design (main / corrected). The corrected score subtracts $-2\\,\\widehat{\\mathrm{Cov}}(\\hat\\theta_S, \\hat\\theta_H)$ from the noise correction of each estimand, estimated from 200 linked bootstrap replicates that resample persona--source pairs jointly. In the framing study personas and respondents coincide and the main bootstrap already resamples them jointly.',
      'tab:linked', ['Model', 'R0', 'R2', 'R3', 'R4', 'R5', 'R6'], rows, 'lllllll', size='tiny')

# ------------------------------------------------------------------ S18 H1
h1 = R('out_diag1/h1_floor.csv'); nt = R('out_diag2/neq_truncation.csv')
rows = [[r.variant.replace('_', ' '), f'{int(r.n):,}', f'{f(r.slope, 3)} {ci(r.lo, r.hi, 3)}', f'{f(r.high_vs_low, 2)} {ci(r.hl_lo, r.hl_hi, 2)}'] for _, r in h1.iterrows()]
ntp = nt[nt.model == 'pooled']
trunc = '; '.join(f'R{int(r.rung)}: {f(r.n_eq_truncated, 1)} vs {f(r.n_eq_signed, 1)} ({pct(r.share_nonpositive)}\\% non-positive)' for _, r in ntp.iterrows())
write('S18_h1', 'The frozen H1 test: slope of $\\log\\max(e_k, \\text{floor})$ on rung with model fixed effects, and the supplementary contrast of R3--R6 with R0--R2, for different floors and with estimands with $B^2_k \\le 0$ dropped. The prediction was a positive slope. In the positive-$B^2$-only row, the bootstrap holds the point-estimate subset ($k=1{,}761$) fixed and floors replicate draws with $B^2_{\\mathrm{boot}} \\le 0$ at $10^{-12}$, which shifts the bootstrap interval below the point estimate. Pooled $n_{\\mathrm{eq}}$ with the positive part taken before averaging (main) versus the reciprocal of the mean signed $e_k$ written in the frozen plan, and the share of estimands with non-positive excess error: %s.' % trunc,
      'tab:h1', ['Variant', '$k$', 'Slope per rung', 'R3--R6 vs R0--R2'], rows, 'lrll')

# ------------------------------------------------------------------ S19-S21: cross-developer extension (if its results exist)
EXT_DIR = os.environ.get('LADDER_EXT_DIR')
EXT = ['gpt-6.2-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'gemini-4-neon', 'gemini-4-hydrogen']
LAB.update({'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna', 'gemini-4-neon': 'Gemini 4 Neon',
            'gemini-4-hydrogen': 'Gemini 4 Hydrogen'})
if EXT_DIR and os.path.exists(os.path.join(EXT_DIR, 'out/skill_summary.csv')):
    E = lambda p: pd.read_csv(os.path.join(EXT_DIR, p))
    settings = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'instruments', 'extension_settings.json')))
    q = E('out/quality.csv')
    rows = []
    for m in EXT:
        for st in ['gss', 'persona', 'ml1', 'framing']:
            r = q[(q.model == m) & (q.study == st)]
            if not len(r):
                continue
            r = r.iloc[0]
            st_set = settings[m].get('reasoning') or json.dumps(settings[m].get('thinking')).replace('"', '')
            rows.append([LAB[m] if st == 'gss' else '', SLAB[st], f'{r.n_jobs:,}', f'{r.n_ok:,}', f'{r.n_parsed:,}', int(r.n_with_thinking),
                         pct(r.n_parsed / r.n_jobs, 1), r'\texttt{%s}' % str(r.served).replace('_', r'\_'), st_set.replace('_', r'\_') if st == 'gss' else ''])
        rows.append('MID')
    rows = rows[:-1]
    write('S22_ext_quality', 'Cross-developer extension: response accounting. Same frozen jobs, system note and output caps as the main study; a reasoning allowance of 2,048 tokens was added to each cap because reasoning tokens count against it. Reasoning: the lowest setting each API accepted (OpenAI \\texttt{reasoning.effort}; Gemini \\texttt{thinkingConfig}). Thinking: replies with any reasoning or thought tokens; the Gemini models produced thought tokens even at a thinking budget of 0.',
          'tab:extquality', ['Model', 'Study', 'Jobs', 'Replies', 'Parsed', 'Thinking', 'Parsed \\%', 'Served', 'Reasoning'], rows, 'llrrrrrll', size='tiny')
    sm_e = E('out/skill_summary.csv'); rs_e = E('out/rung_summary.csv'); rs_e = rs_e[rs_e.set == 'main']
    rows = []
    for m in EXT + ['pooled']:
        r = [LAB.get(m, 'Pooled (extension)')]
        for rg in [0, 2, 3, 4, 5, 6]:
            b = sm_e[(sm_e.model == m) & (sm_e.rung == rg)]
            r.append(f'{f(b.skill.iloc[0])} {ci(b.skill_lo.iloc[0], b.skill_hi.iloc[0])}' if len(b) else '--')
        rows.append(r)
    rows.append('MID')
    for m in EXT + ['pooled']:
        r = [LAB.get(m, 'Pooled (extension)') + ', $n_{\\mathrm{eq}}$']
        for rg in [0, 2, 3, 4, 5, 6]:
            a = rs_e[(rs_e.model == m) & (rs_e.rung == rg)]
            r.append(f(a.n_eq.iloc[0], 1) if len(a) else '--')
        rows.append(r)
    write('S23_ext_targets', 'Cross-developer extension: skill against the null predictor (95\\% bootstrap interval, 500 replicates) and frozen $n_{\\mathrm{eq}}$ by target. Pooled values pool the five extension models only.',
          'tab:exttargets', ['Model', 'R0', 'R2', 'R3', 'R4', 'R5', 'R6'], rows, 'lllllll', size='tiny')
    # key diagnostics, all nine models
    def diag(d, models):
        R_ = lambda p: pd.read_csv(os.path.join(d, p))
        ds, ast, sl_, hu_, md_, ab_, r6_, me_, mv_, po_ = (R_('out_diag2/r0_distributions_summary.csv'), R_('out/ate_stats.csv'), R_('out_diag2/slopes_eiv.csv'),
            R_('out_diag2/het_units_definitions.csv'), R_('out_diag2/ml1_scale_diagnostics.csv'), R_('out_diag2/abortion_patterns.csv'),
            R_('out_diag2/r6_aligned_slopes.csv'), R_('out_diag2/mechanism_extra.csv'), R_('out_diag2/mediation_variants.csv'), R_('out_diag2/ppi_oracle_summary.csv'))
        out = []
        for m in models:
            g = lambda df, **kw: df[np.logical_and.reduce([df[k] == v for k, v in kw.items()])]
            a_pol = g(md_, source=LAB[m], scale='polatt', subset='all')
            acme = g(mv_, source=LAB[m], outcome='immigr', stat='acme_planned_emo')
            out.append([LAB[m], pct(g(ds, model=m, study='all').share_beats_uniform.iloc[0]), f(g(ds, model=m, study='all').median_sd_ratio.iloc[0]),
                        pct(g(ast, model=m).sign_sig.iloc[0]),
                        f(g(sl_, model=m, set='R2 calibration, all 27').slope_naive.iloc[0]), f(g(sl_, model=m, set='R2 calibration, omit anchoring').slope_naive.iloc[0]),
                        f(g(hu_, model=m, study='gss', units='human_sd').ratio_both_corrected.iloc[0]),
                        f(a_pol.alpha.iloc[0]) if len(a_pol) else '--', int(g(ab_, model=m, administration='std').patterns_S.iloc[0]),
                        f(acme.est.iloc[0]) if len(acme) else '--',
                        f(g(r6_, model=m, attr='party', benchmark='human_gcomp').slope.iloc[0]), f(g(me_, model=m).beta_st.iloc[0]),
                        f(g(po_, study='all', rung=0, model=m).gain_silicon.iloc[0], 3)])
        return out
    rows = diag('.', MODELS) + ['MID'] + diag(EXT_DIR, EXT)
    hm = R('out_diag2/ml1_scale_diagnostics.csv'); hm = hm[(hm.source == 'Human') & (hm.scale == 'polatt') & (hm.subset == 'all')].alpha.iloc[0]
    hacme = R('out_diag2/mediation_variants.csv'); hacme = hacme[(hacme.source == 'Human') & (hacme.outcome == 'immigr') & (hacme.stat == 'acme_planned_emo')].est.iloc[0]
    write('S24_ext_compare', 'Key diagnostics for all nine models. Beats uniform: share of item-by-arm cells where the silicon distribution is closer to the human one than a uniform guess; SD ratio: median silicon/human SD; signs: agreement for the 21 significant human effects; slopes: calibration slopes with all 27 effects and without the four anchoring effects; GSS heterogeneity: SD ratio of subgroup deviations in human-SD units (1 = human); $\\alpha$: political-attitudes scale (human %s); patterns: distinct abortion patterns (human samples of equal size: about 44); ACME: anxiety pathway, immigration attitude (human %s); party: persona-edit slope against the standardized human contrast; $\\beta_F$: standardized coefficient of the model\'s own group forecast; PPI: median R0 gain (attribute model 1.064).' % (f(hm), f(hacme)),
          'tab:extcompare', ['Model', 'Beats unif. (\\%)', 'SD ratio', 'Signs (\\%)', 'Slope 27', 'Slope no anch.', 'GSS het.', '$\\alpha$ pol.', 'Patterns', 'ACME anx.', 'Party', '$\\beta_F$', 'PPI'],
          rows, 'lrrrrrrrrrrrr', size='tiny')

print('tables written to', OUTDIR, sorted(os.listdir(OUTDIR)))
