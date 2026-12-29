"""Prints the numbers quoted in the manuscript's cross-developer extension paragraph, from the extension outputs.
Usage: python3 ext_numbers.py MAIN_DIR EXT_DIR"""
import json, os, sys
import numpy as np, pandas as pd

M, E = sys.argv[1], sys.argv[2]
EXT = ['gpt-6.2-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'gemini-4-neon', 'gemini-4-hydrogen']
R = lambda d, p: pd.read_csv(os.path.join(d, p))
out = {}


def rng(s, d=2):
    return f'{s.min():.{d}f} to {s.max():.{d}f}'


q = R(E, 'out/quality.csv'); q = q[q.model.isin(EXT)]
out['calls'] = int(q.n_jobs.sum()); out['replies'] = int(q.n_ok.sum()); out['parsed'] = int(q.n_parsed.sum())
out['parsed_by_model'] = (q.groupby('model').n_parsed.sum() / q.groupby('model').n_jobs.sum()).round(4).to_dict()
out['thinking_by_model'] = q.groupby('model').n_with_thinking.sum().to_dict()
sm = R(E, 'out/skill_summary.csv'); sc = R(E, 'out_diag2/skill_components.csv')
for rg in [0, 2, 3, 4, 5, 6]:
    x = sm[(sm.rung == rg) & sm.model.isin(EXT)]
    p = sm[(sm.rung == rg) & (sm.model == 'pooled')].iloc[0]
    c = sc[(sc.rung == rg) & (sc.model == 'pooled')].iloc[0]
    out[f'R{rg}'] = dict(models=rng(x.skill), pooled=f'{p.skill:.2f} [{p.skill_lo:.2f}, {p.skill_hi:.2f}]', r=round(p.r_pattern, 3),
                         beats=round(p.share_beats_null, 3), lossdiff=f'{c.loss_difference:.3f} [{c.loss_diff_lo:.3f}, {c.loss_diff_hi:.3f}]',
                         per_model={m: round(v, 3) for m, v in zip(x.model, x.skill)})
ds = R(E, 'out_diag2/r0_distributions_summary.csv'); d = ds[(ds.study == 'all') & ds.model.isin(EXT)]
out['beats_uniform'] = rng(d.share_beats_uniform); out['sd_ratio'] = rng(d.median_sd_ratio)
out['beats_uniform_pooled'] = round(ds[(ds.model == 'pooled') & (ds.study == 'all')].share_beats_uniform.iloc[0], 3)
st = R(E, 'out/ate_stats.csv'); st = st[st.model.isin(EXT)]
out['sign_sig'] = rng(st.sign_sig); out['sign_all'] = rng(st.sign_all)
sl = R(E, 'out_diag2/slopes_eiv.csv')
out['slope_all'] = rng(sl[sl.set == 'R2 calibration, all 27'].slope_naive); out['slope_noanch'] = rng(sl[sl.set == 'R2 calibration, omit anchoring'].slope_naive)
a = R(E, 'out/ate_effects.csv'); a = a[a.model.isin(EXT)]
out['anch_max_dS'] = round(a[a.id.str.contains('anch_')].dS.max(), 2)
hu = R(E, 'out_diag2/het_units_definitions.csv'); g = hu[(hu.units == 'human_sd') & (hu.study == 'gss')]
out['het_gss'] = rng(g.ratio_both_corrected); out['het_gss_lo_min'] = round(g.lo.min(), 2)
g = hu[(hu.units == 'human_sd') & (hu.study == 'ml1')]; out['het_ml1'] = rng(g.ratio_both_corrected)
md = R(E, 'out_diag2/ml1_scale_diagnostics.csv')
for sc_ in ['sysjust', 'polatt']:
    x = md[(md.scale == sc_) & (md.subset == 'all') & (md.source != 'Human')]
    out[f'alpha_{sc_}'] = rng(x.alpha)
    w = md[(md.scale == sc_) & (md.subset == 'within political identity') & (md.source != 'Human')]
    out[f'r_within_{sc_}'] = rng(w.mean_r_within)
tw = R(E, 'out_diag2/two_administrations.csv')
out['cross_vs_within_polatt'] = {m: (round(r.mean_r_cross_call, 2), round(r.mean_r_within_call, 2)) for m, r in tw[tw.scale == 'polatt'].set_index('model').iterrows()}
ab = R(E, 'out_diag2/abortion_patterns.csv'); ab = ab[ab.administration == 'std']
out['patterns'] = f'{int(ab.patterns_S.min())} to {int(ab.patterns_S.max())}'; out['top5'] = rng(ab.top5_share_S, 3)
mv = R(E, 'out_diag2/mediation_variants.csv')
x = mv[(mv.outcome == 'immigr') & (mv.stat == 'acme_planned_emo') & (mv.source != 'Human')]
out['acme_anx'] = rng(x.est); x = mv[(mv.outcome == 'immigr') & (mv.stat == 'acme_planned_p_harm') & (mv.source != 'Human')]; out['acme_harm'] = rng(x.est)
fc = R(E, 'out_diag2/framing_cell_means.csv')
pv = fc[fc['var'] == 'emo'].pivot_table(index='source', columns='story', values='mean')
out['ethnicity_gap_emo'] = (pv[1] - pv[2]).round(2).to_dict(); out['tone_gap_emo'] = ((pv[1] + pv[2]) / 2 - (pv[3] + pv[4]) / 2).round(2).to_dict()
r6 = R(E, 'out_diag2/r6_aligned_slopes.csv'); r6 = r6[r6.benchmark == 'human_gcomp']
out['party'] = rng(r6[r6.attr == 'party'].slope); out['party_by_model'] = r6[r6.attr == 'party'].set_index('model').slope.round(2).to_dict()
out['sex'] = rng(r6[r6.attr == 'sex'].slope); out['r6_r'] = rng(r6[r6.attr == 'all'].r)
me = R(E, 'out_diag2/mechanism_extra.csv')
out['beta_F'] = me.set_index('model').beta_st.round(2).to_dict(); out['perm_p'] = me.set_index('model').joint_perm_p.round(3).to_dict()
out['loio'] = me.set_index('model').loio_reduction.round(3).to_dict()
po = R(E, 'out_diag2/ppi_oracle_summary.csv'); x = po[(po.study == 'all') & (po.rung == 0)]
out['ppi_r0'] = rng(x.gain_silicon, 3); out['ppi_oracle'] = round(x.gain_oracle.iloc[0], 3)
rs = R(E, 'out/rung_summary.csv'); rs = rs[(rs.set == 'main') & (rs.model == 'pooled')]
out['neq'] = rs.set_index('rung').n_eq.round(1).to_dict()
# profile agreement between the two developer sets
smM = R(M, 'out/skill_summary.csv')
a_ = smM[smM.model == 'pooled'].set_index('rung').skill; b_ = sm[sm.model == 'pooled'].set_index('rung').skill
out['profile_pooled_main'] = a_.round(3).to_dict(); out['profile_pooled_ext'] = b_.round(3).to_dict()
print(json.dumps(out, indent=1, default=str))
