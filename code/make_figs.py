"""Figures for the manuscript and Supporting Information. Reads out/, out_diag1/, out_diag2/ in the working directory.
Each function returns a matplotlib figure; main() saves them as PDF in figs/.
Style is set with plain matplotlib so the script runs anywhere (Python 3.11+, matplotlib 3.8+)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG = 'figs'
S_BASE, S_SMALL, S_TICK = 8, 7, 7
STYLE = {'font.size': S_BASE, 'axes.titlesize': S_BASE, 'axes.labelsize': S_BASE, 'xtick.labelsize': S_TICK,
         'ytick.labelsize': S_TICK, 'legend.fontsize': S_SMALL, 'axes.spines.top': False, 'axes.spines.right': False,
         'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False, 'savefig.dpi': 400,
         'axes.titlelocation': 'left', 'axes.titleweight': 'normal', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
         'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'}
MODELS = ['claude-sonnet-4-5-20250929', 'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
LAB = {'claude-sonnet-4-5-20250929': 'Sonnet 4.5', 'claude-haiku-5-5': 'Haiku 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5',
       'claude-opus-5-5': 'Opus 5.5', 'pooled': 'All models', 'Human': 'Human'}
# Okabe-Ito colours plus a distinct marker per model (colour is never the only cue)
COL = {'claude-sonnet-4-5-20250929': '#CC79A7', 'claude-haiku-5-5': '#009E73', 'claude-sonnet-5-5': '#0072B2',
       'claude-opus-5-5': '#D55E00', 'pooled': '#222222', 'Human': '#000000'}
MRK = {'claude-sonnet-4-5-20250929': 'o', 'claude-haiku-5-5': 's', 'claude-sonnet-5-5': '^', 'claude-opus-5-5': 'v',
       'pooled': 'D', 'Human': 'D'}
BY_LAB = {LAB[k]: k for k in LAB}
SCOL = {'gss': '#4D4D4D', 'ml1': '#E69F00', 'fr': '#56B4E9'}
SMRK = {'gss': 'o', 'ml1': 's', 'fr': '^'}
SLAB = {'gss': 'GSS', 'ml1': 'Many Labs 1', 'fr': 'Framing'}
TARGETS = [(0, 'Item means (R0)'), (2, 'Effect sizes (R2)'), (3, 'Subgroup deviations (R3)'), (4, 'Inter-item correlations (R4)'),
           (5, 'Mediation effects (R5)'), (6, 'Persona-edit contrasts (R6)')]
GREY = '#6B6B6B'


def rd(p):
    return pd.read_csv(p)


def letter(ax, s, dx=-0.18, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=S_BASE + 1, fontweight='bold', va='bottom', ha='left')


def model_handles(models=MODELS, human=False, ms=4):
    h = [Line2D([], [], ls='none', marker=MRK[m], color=COL[m], ms=ms, label=LAB[m]) for m in models]
    if human:
        h.append(Line2D([], [], ls='none', marker='D', color='k', mfc='white', ms=ms, label='Human'))
    return h


# ============================================================================ Figure 1: validation profile
def fig1():
    plt.rcParams.update(STYLE)
    sk = rd('out/skill_by_study.csv'); sm = rd('out/skill_summary.csv'); rs = rd('out/rung_summary.csv')
    fig = plt.figure(figsize=(6.7, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 0.7], wspace=0.24)
    axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1], sharey=axA); axC = fig.add_subplot(gs[2], sharey=axA)
    ys = np.arange(len(TARGETS))[::-1]
    LO, HI = -2.0, 1.0
    # A: by study (pooled over models)
    for i, (r, lab) in enumerate(TARGETS):
        y = ys[i]; missing = []
        for j, st in enumerate(['gss', 'ml1', 'fr']):
            g = sk[(sk.model == 'pooled') & (sk.rung == r) & (sk.study == st)]
            yy = y + (1 - j) * 0.2
            if len(g) == 0:
                missing.append(SLAB[st].replace('Many Labs 1', 'ML1'))
                continue
            v = float(g.skill.iloc[0]); lo_, hi_ = float(g.skill_lo.iloc[0]), float(g.skill_hi.iloc[0])
            axA.plot([max(lo_, LO), min(hi_, HI)], [yy, yy], color=SCOL[st], lw=1.0)
            if lo_ < LO:
                axA.plot(LO, yy, marker='<', color=SCOL[st], ms=3, ls='none')
            if hi_ > HI:
                axA.plot(HI, yy, marker='>', color=SCOL[st], ms=3, ls='none')
            vv = min(max(v, LO), HI)
            axA.plot(vv, yy, marker=SMRK[st], color=SCOL[st], ms=4.5, ls='none', mfc=SCOL[st] if LO < v < HI else 'white')
            if v < LO:
                axA.text(LO + 0.12, yy + 0.02, f'({v:.1f})', fontsize=S_TICK, va='center', ha='left', color='k')
        if missing:
            axA.text(HI, y - 0.42, 'not measured: ' + ', '.join(missing), fontsize=S_TICK, color=GREY, va='center', ha='right')
    axA.axvline(0, color=GREY, lw=0.6, ls='--'); axA.set_xlim(LO - 0.08, HI + 0.08)
    axA.set_yticks(ys); axA.set_yticklabels([t[1] for t in TARGETS])
    axA.set_xlabel('Skill (pooled over models)')
    axA.set_title('Item means beat the null\nin every study')
    axA.legend(handles=[Line2D([], [], marker=SMRK[s], color=SCOL[s], ms=4.5, label=SLAB[s]) for s in SCOL],
               loc='upper left', bbox_to_anchor=(-0.05, -0.17), ncol=3, handletextpad=0.3, columnspacing=1.0)
    letter(axA, 'A', dx=-0.75)
    # B: by model (pooled over studies) with intervals
    for i, (r, lab) in enumerate(TARGETS):
        y = ys[i]
        for j, m in enumerate(MODELS + ['pooled']):
            g = sm[(sm.model == m) & (sm.rung == r)]
            if not len(g):
                continue
            yy = y + (2 - j) * 0.15
            v, lo_, hi_ = float(g.skill.iloc[0]), float(g.skill_lo.iloc[0]), float(g.skill_hi.iloc[0])
            axB.plot([max(lo_, LO), min(hi_, HI)], [yy, yy], color=COL[m], lw=0.9 if m != 'pooled' else 1.4)
            vv = min(max(v, LO), HI)
            axB.plot(vv, yy, marker=MRK[m], color=COL[m], ms=3.8 if m != 'pooled' else 4.5, ls='none',
                     mfc=COL[m] if LO <= v <= HI else 'white')
            if lo_ < LO:
                axB.plot(LO, yy, marker='<', color=COL[m], ms=3, ls='none')
            if hi_ > HI:
                axB.plot(HI, yy, marker='>', color=COL[m], ms=3, ls='none')
    axB.axvline(0, color=GREY, lw=0.6, ls='--'); axB.set_xlim(LO - 0.08, HI + 0.08)
    plt.setp(axB.get_yticklabels(), visible=False)
    axB.set_xlabel('Skill (pooled over studies)')
    axB.set_title('Beyond item means: mostly near zero,\nnegative or uncertain')
    axB.legend(handles=model_handles(MODELS + ['pooled']), loc='upper left', bbox_to_anchor=(-0.05, -0.17), ncol=3,
               handletextpad=0.2, columnspacing=0.6)
    letter(axB, 'B', dx=-0.13)
    # C: pre-specified equivalent sample size
    for i, (r, lab) in enumerate(TARGETS):
        y = ys[i]
        g = rs[(rs.model == 'pooled') & (rs.rung == r)]
        v, lo_, hi_ = float(g.n_eq.iloc[0]), float(g.n_eq_lo.iloc[0]), float(g.n_eq_hi.iloc[0])
        axC.plot([lo_, hi_], [y, y], color='k', lw=1.0); axC.plot(v, y, marker='D', color='k', ms=4, ls='none')
        axC.text(hi_ * 1.5, y, f'{v:.0f}' if v >= 10 else f'{v:.1f}', fontsize=S_TICK, va='center')
    axC.set_xscale('log'); axC.set_xlim(2, 4000)
    axC.set_xticks([3, 10, 100, 1000]); axC.set_xticklabels(['3', '10', '100', '1k'])
    plt.setp(axC.get_yticklabels(), visible=False)
    axC.set_xlabel('Equivalent human n')
    axC.set_title('Pre-specified n does\nnot fall as predicted')
    letter(axC, 'C', dx=-0.2)
    for ax in (axA, axB, axC):
        ax.set_ylim(-0.6, len(TARGETS) - 0.4)
    return fig


# ============================================================================ Figure 2: means, distributions and contrasts
def fig2():
    plt.rcParams.update(STYLE)
    d = rd('out_diag2/r0_distributions.csv'); ex = rd('out_diag2/r0_welfare_example.csv')
    lc = rd('out_diag2/levels_vs_contrasts.csv'); ate = rd('out/ate_effects.csv')
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 6.0), gridspec_kw=dict(wspace=0.42, hspace=0.62))
    # A: TVD silicon vs uniform
    ax = axs[0, 0]
    for st in ['gss', 'ml1', 'fr']:
        g = d[d.study == st]
        ax.scatter(g.tvd_uniform, g.tvd_S, s=7, marker=SMRK[st], facecolor='none' if st != 'gss' else SCOL[st],
                   edgecolor=SCOL[st], lw=0.5, alpha=0.75, label=SLAB[st])
    ax.plot([0, 0.6], [0, 0.6], color=GREY, lw=0.6, ls='--')
    ax.set_xlim(-0.02, 0.6); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel('Human answers vs uniform guess (TVD)')
    ax.set_ylabel('Human vs silicon answers (TVD)')
    share = (d.tvd_S < d.tvd_uniform).mean()
    ax.set_title(f'Silicon answers beat a uniform\nguess in only {share:.0%} of cells')
    ax.text(0.595, 1.02, 'above the line:\nsilicon worse\nthan uniform', fontsize=S_SMALL, color=GREY, ha='right', va='top')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.02, -0.2), ncol=3, handletextpad=0.2, markerscale=1.6, columnspacing=0.8)
    letter(ax, 'A', dx=-0.25, dy=1.14)
    # B: welfare example
    ax = axs[0, 1]
    order = ['Human (all GSS)', 'Sonnet 4.5', 'Haiku 5.5', 'Sonnet 5.5', 'Opus 5.5']
    cats = [('too_little', 'Too little', '#0072B2'), ('about_right', 'About right', '#BBBBBB'), ('too_much', 'Too much', '#E69F00')]
    forms = ['welfare (standard)', 'assistance to the poor (Version Y)']
    x = 0; ticks = []; tl = []; centres = []
    for fi, form in enumerate(forms):
        x0 = x
        for src in order:
            r = ex[(ex.source == src) & (ex.form == form)].iloc[0]
            b = 0
            for k, lab, c in cats:
                ax.bar(x, r[k], bottom=b, color=c, width=0.8, edgecolor='white', lw=0.4,
                       hatch='////' if (k == 'too_much') else None)
                b += r[k]
            ticks.append(x); tl.append('Human' if src.startswith('Human') else src)
            x += 1
        centres.append((x0 + x - 1) / 2)
        x += 0.8
    ax.set_xticks(ticks); ax.set_xticklabels(tl, rotation=90)
    ax.set_ylabel('Share of answers'); ax.set_ylim(0, 1.0)
    ax.text(centres[0], 1.03, '"Welfare"', ha='center', fontsize=S_SMALL)
    ax.text(centres[1], 1.03, '"Assistance to the poor"', ha='center', fontsize=S_SMALL)
    ax.set_title('Answer shares depart from the\nhuman distribution', pad=14)
    ax.legend(handles=[Patch(facecolor=c, label=l, hatch='////' if k == 'too_much' else None, edgecolor='white') for k, l, c in cats],
              loc='upper left', bbox_to_anchor=(1.0, 1.0), handlelength=1.2)
    letter(ax, 'B', dx=-0.25, dy=1.14)
    # C: arm-level errors e0 vs e1
    ax = axs[1, 0]
    for m in MODELS:
        g = lc[lc.model == m]
        ax.scatter(g.e0, g.e1, s=10, marker=MRK[m], color=COL[m], alpha=0.8, lw=0)
    lim = 2.05
    ax.plot([-lim, lim], [-lim, lim], color=GREY, lw=0.6, ls='--')
    ax.axhline(0, color='#DDDDDD', lw=0.5, zorder=0); ax.axvline(0, color='#DDDDDD', lw=0.5, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Error in control-arm mean (human SD)'); ax.set_ylabel('Error in treated-arm mean (human SD)')
    ax.set_title('Effect error is the distance\nfrom the diagonal')
    s = rd('out_diag2/levels_vs_contrasts_summary.csv'); p = s[(s.model == 'pooled') & (s.study == 'all')].iloc[0]
    ax.text(lim - 0.05, -lim + 0.08, f'RMS level error {p.rms_level_err:.2f}\nRMS effect error {p.rms_contrast_err:.2f}',
            fontsize=S_SMALL, va='bottom', ha='right')
    letter(ax, 'C', dx=-0.3, dy=1.14)
    # D: calibration with anchoring flagged
    ax = axs[1, 1]
    ate['anch'] = ate.id.str.contains('anch_')
    for m in MODELS:
        g = ate[ate.model == m]
        ax.scatter(g[~g.anch].dH, g[~g.anch].dS, s=12, marker=MRK[m], color=COL[m], lw=0, alpha=0.85)
        ax.scatter(g[g.anch].dH, g[g.anch].dS, s=14, marker=MRK[m], facecolor='white', edgecolor=COL[m], lw=0.8)
    ax.plot([-0.8, 1.75], [-0.8, 1.75], color=GREY, lw=0.6, ls='--')
    ax.axhline(0, color='#DDDDDD', lw=0.5, zorder=0); ax.axvline(0, color='#DDDDDD', lw=0.5, zorder=0)
    ax.set_xlim(-0.8, 1.75); ax.set_ylim(-1.9, 2.8)
    ax.set_xlabel('Human effect (human SD)'); ax.set_ylabel('Silicon effect (human SD)')
    ax.set_title('Calibration slope depends\non one paradigm')
    sl = rd('out_diag2/slopes_eiv.csv')
    a = sl[sl.set == 'R2 calibration, all 27'].slope_naive; b = sl[sl.set == 'R2 calibration, omit anchoring'].slope_naive
    ax.text(1.72, -1.85, f'slopes, all 27 effects: {a.min():.2f} to {a.max():.2f}\nwithout anchoring: {b.min():.2f} to {b.max():.2f}',
            fontsize=S_SMALL, ha='right', va='bottom')
    ax.annotate('anchoring\n(open)', xy=(1.45, 0.3), xytext=(1.45, 0.55), fontsize=S_SMALL, ha='center', va='bottom',
                arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY))
    letter(ax, 'D', dx=-0.3, dy=1.14)
    fig.legend(handles=model_handles(), loc='lower center', bbox_to_anchor=(0.5, -0.03), ncol=4, handletextpad=0.2, columnspacing=1.2)
    return fig


# ============================================================================ Figure 3: heterogeneity and measurement
def fig3():
    plt.rcParams.update(STYLE)
    from matplotlib.ticker import NullFormatter, NullLocator
    h = rd('out_diag2/het_units_definitions.csv'); h = h[h.units == 'human_sd']
    ab = rd('out_diag2/abortion_patterns.csv'); ab = ab[ab.administration == 'std']
    tw = rd('out_diag2/two_administrations.csv'); md = rd('out_diag2/ml1_scale_diagnostics.csv')
    fig = plt.figure(figsize=(6.8, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1, 1], wspace=0.35, hspace=0.75)
    # A: heterogeneity ratios (human SD units)
    ax = fig.add_subplot(gs[0, 0])
    for i, st in enumerate(['gss', 'ml1', 'fr']):
        for j, m in enumerate(MODELS):
            g = h[(h.model == m) & (h.study == st)].iloc[0]
            y = 2 - i + (1.5 - j) * 0.17
            lo_, hi_ = max(g.lo, 0.1), min(g.hi, 8)
            ax.plot([lo_, hi_], [y, y], color=COL[m], lw=0.9)
            if g.lo < 0.1:
                ax.plot(0.1, y, marker='<', color=COL[m], ms=3, ls='none')
            ax.plot(max(g.ratio_both_corrected, 0.1), y, marker=MRK[m], color=COL[m], ms=3.8, ls='none')
            if g.hi > 8:
                ax.plot(8, y, marker='>', color=COL[m], ms=3, ls='none')
    ax.axvline(1, color=GREY, lw=0.6, ls='--'); ax.set_xscale('log'); ax.set_xlim(0.09, 9)
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '5'])
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(['GSS', 'Many Labs 1', 'Framing'])
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel('SD of silicon / SD of human subgroup deviations')
    ax.set_title('Subgroup variation is overstated\nin the GSS by every model')
    letter(ax, 'A', dx=-0.3, dy=1.12)
    # B: abortion patterns vs equal-size human draws
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(MODELS))
    for i, m in enumerate(MODELS):
        g = ab[ab.model == m].iloc[0]
        ax.plot(i, g.patterns_S, marker=MRK[m], color=COL[m], ms=5, ls='none')
        ax.vlines(i, g.patterns_H_same_n_lo, g.patterns_H_same_n_hi, color='k', lw=1.0)
        ax.plot(i, g.patterns_H_same_n_mean, marker='D', mfc='white', color='k', ms=4, ls='none')
        ax.text(i + 0.18, g.patterns_S, f'{int(g.patterns_S)}', ha='left', fontsize=S_TICK, color='k', va='center')
    ax.set_xticks(xs); ax.set_xticklabels([LAB[m] for m in MODELS], rotation=90)
    ax.set_ylabel('Distinct answer patterns'); ax.set_ylim(0, 56); ax.set_xlim(-0.5, 3.6)
    ax.set_title('Abortion battery: far fewer\nanswer patterns than humans')
    letter(ax, 'B', dx=-0.3, dy=1.12)
    # C: ML1 scales: inter-item r within one reply, across two replies, within political identity
    ax = fig.add_subplot(gs[1, :])
    cats = [('sysjust', 'System justification'), ('polatt', 'Political attitudes')]
    conds = ['Same\nreply', 'Separate\nreplies', 'Within political\nidentity']
    xt = []; xl = []
    for k, (sc, lab) in enumerate(cats):
        base = k * 3.6
        hum = md[(md.source == 'Human') & (md.scale == sc) & (md.subset == 'within political identity')].iloc[0]
        for j, m in enumerate(MODELS):
            t = tw[(tw.model == m) & (tw.scale == sc)].iloc[0]
            w = md[(md.source == LAB[m]) & (md.scale == sc) & (md.subset == 'within political identity')].iloc[0]
            for c, val in enumerate([t.mean_r_within_call, t.mean_r_cross_call, w.mean_r_within]):
                ax.plot(base + c * 1.1 + (j - 1.5) * 0.13, val, marker=MRK[m], color=COL[m], ms=4, ls='none')
        ax.plot(base + 0 + 0.33, hum.mean_r_total, marker='D', mfc='white', color='k', ms=4.5, ls='none')
        ax.plot(base + 2.2 + 0.33, hum.mean_r_within, marker='D', mfc='white', color='k', ms=4.5, ls='none')
        ax.text(base + 1.1, 1.0, lab, ha='center', fontsize=S_BASE, va='bottom')
        for c in range(3):
            xt.append(base + c * 1.1); xl.append(conds[c])
    ax.set_xticks(xt); ax.set_xticklabels(xl)
    ax.axvline(2.9, color='#DDDDDD', lw=0.6)
    ax.set_xlim(-0.45, 7.2 + 0.05); ax.set_ylim(0, 1.06); ax.set_ylabel('Mean inter-item r')
    ax.set_title('Excess coherence persists across separate replies and within identity (three of four models)', pad=16)
    letter(ax, 'C', dx=-0.085, dy=1.14)
    fig.legend(handles=model_handles(human=True), loc='lower center', bbox_to_anchor=(0.5, -0.04), ncol=5, handletextpad=0.2,
               columnspacing=1.2)
    return fig


# ============================================================================ Figure 4: mediation, persona edits, group forecasts
def fig4():
    plt.rcParams.update(STYLE)
    mv = rd('out_diag2/mediation_variants.csv'); r6 = rd('out_diag2/r6_aligned_rows.csv')
    me = rd('out_diag2/mechanism_extra.csv')
    fig = plt.figure(figsize=(6.25, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.0], hspace=0.78, wspace=0.6)
    # A: ACME through anxiety and harm for immigration attitudes, three specifications
    ax = fig.add_subplot(gs[0, :])
    specs = [('planned', 'single mediator'), ('4cell', 'four story indicators'), ('joint', 'both mediators')]
    srcs = ['Human'] + [LAB[m] for m in MODELS]
    y = 0; yt = []; ytl = []
    for med, mlab in [('emo', 'Anxiety'), ('p_harm', 'Perceived harm')]:
        for sk_, slab in specs:
            for i, src in enumerate(srcs):
                g = mv[(mv.source == src) & (mv.outcome == 'immigr') & (mv.stat == f'acme_{sk_}_{med}')]
                if not len(g):
                    continue
                g = g.iloc[0]; key = BY_LAB.get(src, 'Human')
                yy = y + (2 - i) * 0.15
                ax.plot([g.lo, g.hi], [yy, yy], color=COL[key], lw=0.9 if src != 'Human' else 1.2)
                ax.plot(g.est, yy, marker=MRK[key], color=COL[key], ms=3.8 if src != 'Human' else 4.5, ls='none',
                        mfc='white' if src == 'Human' else COL[key])
            yt.append(y); ytl.append(f'{mlab}: {slab}'); y -= 1
        y -= 0.4
    ax.axvline(0, color=GREY, lw=0.6, ls='--'); ax.set_xlim(-0.1, 0.56)
    ax.set_yticks(yt); ax.set_yticklabels(ytl)
    ax.set_ylim(y + 0.75, 0.5)
    ax.set_xlabel('Indirect effect on immigration attitude (scale points)')
    ax.set_title('Silicon indirect effects differ from the human ones\nand shift with the specification')
    ax.legend(handles=model_handles(human=True), loc='upper center', bbox_to_anchor=(0.35, -0.2), ncol=5, handletextpad=0.2, columnspacing=1.0)
    letter(ax, 'A', dx=-0.42, dy=1.04)
    # B: persona-edit contrasts against aligned human benchmark (g-computation)
    ax = fig.add_subplot(gs[1, 0])
    for m in MODELS:
        g = r6[r6.model == m]
        o = g[g.attr != 'party']; p = g[g.attr == 'party']
        ax.scatter(o.human_gcomp, o.silicon, s=7, marker=MRK[m], facecolor='none', edgecolor=COL[m], lw=0.4, alpha=0.45)
        ax.scatter(p.human_gcomp, p.silicon, s=12, marker=MRK[m], color=COL[m], lw=0)
    ax.plot([-0.45, 0.5], [-0.45, 0.5], color=GREY, lw=0.6, ls='--')
    ax.axhline(0, color='#DDDDDD', lw=0.5, zorder=0); ax.axvline(0, color='#DDDDDD', lw=0.5, zorder=0)
    ax.set_xlim(-0.45, 0.5); ax.set_ylim(-0.95, 0.95)
    ax.set_xlabel('Human contrast, standardized\nto the edited personas')
    ax.set_ylabel('Change after editing the persona')
    ax.set_title('Party edits (filled) are amplified\nby three of four models')
    letter(ax, 'B', dx=-0.42, dy=1.08)
    # C: elicited group forecasts: standardized coefficients and held-out gain
    ax = fig.add_subplot(gs[1, 1])
    for i, m in enumerate(MODELS):
        g = me[me.model == m].iloc[0]
        ax.barh(i - 0.18, g.beta_H, height=0.34, color='#BBBBBB')
        ax.barh(i + 0.18, g.beta_st, height=0.34, color=COL[m])
        ax.text(max(g.beta_H, g.beta_st) + 0.03, i, f'{g.loio_reduction:+.0%}', fontsize=S_TICK, va='center')
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([LAB[m] for m in MODELS])
    ax.invert_yaxis(); ax.set_xlim(0, 0.8)
    ax.set_xlabel('Standardized coefficient')
    ax.set_title('Group forecasts add little\nout of sample')
    ax.legend(handles=[Patch(color='#BBBBBB', label='Human deviation'), Patch(facecolor='white', edgecolor='k', lw=0.6,
              label='Group forecast (model colour)')], loc='upper left', bbox_to_anchor=(-0.05, -0.27), handlelength=1.0)
    letter(ax, 'C', dx=-0.42, dy=1.08)
    return fig


# ============================================================================ SI figures
def figS1():
    plt.rcParams.update(STYLE)
    sk = rd('out/skill_by_study.csv')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for k, st in enumerate(['gss', 'ml1', 'fr']):
        ax = axs[k]
        for j, m in enumerate(MODELS + ['pooled']):
            g = sk[(sk.model == m) & (sk.study == st)].set_index('rung')
            for i, (r, lab) in enumerate(TARGETS):
                if r not in g.index:
                    continue
                v = g.loc[r, 'skill']; x = i + (j - 2) * 0.13
                vv = max(v, -3)
                ax.plot(x, vv, marker=MRK[m], color=COL[m], ms=3.6 if m != 'pooled' else 4.5, ls='none', mfc='white' if v < -3 else COL[m])
        ax.axhline(0, color=GREY, lw=0.6, ls='--')
        ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([f'R{t[0]}' for t in TARGETS])
        ax.set_title(SLAB[st]); ax.set_ylim(-3.3, 1.1)
    axs[0].set_ylabel('Skill against the null predictor')
    axs[0].text(5.4, -3.2, 'open: below \u22123,\ndrawn at \u22123', fontsize=S_TICK, color=GREY, va='bottom', ha='right')
    fig.legend(handles=model_handles(MODELS + ['pooled']), loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, handletextpad=0.2)
    return fig


def figS2():
    plt.rcParams.update(STYLE)
    po = rd('out_diag2/ppi_oracle_summary.csv'); po = po[po.study != 'all']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    for k, r in enumerate([0, 2]):
        ax = axs[k]
        for i, st in enumerate(['gss', 'ml1', 'fr']):
            for j, m in enumerate(MODELS):
                g = po[(po.study == st) & (po.rung == r) & (po.model == m)]
                if not len(g):
                    continue
                g = g.iloc[0]; x = i + (j - 1.5) * 0.15
                ax.plot(x, g.gain_silicon, marker=MRK[m], color=COL[m], ms=4, ls='none')
            g = po[(po.study == st) & (po.rung == r)].iloc[0]
            ax.plot([i - 0.35, i + 0.35], [g.gain_oracle] * 2, color='k', lw=1.2)
        ax.axhline(1, color=GREY, lw=0.6, ls='--')
        ax.set_xticks(range(3)); ax.set_xticklabels([SLAB[s] for s in ['gss', 'ml1', 'fr']])
        ax.set_title('Item means (R0)' if r == 0 else 'Effects (R2)')
    axs[0].set_ylabel('Median asymptotic PPI gain')
    axs[1].legend(handles=model_handles() + [Line2D([], [], color='k', lw=1.2, label='Human attribute model')], loc='upper right',
                  handletextpad=0.3)
    return fig


def figS3():
    plt.rcParams.update(STYLE)
    d = rd('out_diag2/r0_distributions.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.3))
    rng = np.random.default_rng(1)
    for k, (col, lab) in enumerate([('tvd_S', 'TVD, silicon vs human'), ('sd_ratio', 'Silicon SD / human SD')]):
        ax = axs[k]
        for i, st in enumerate(['gss', 'ml1', 'fr']):
            for j, m in enumerate(MODELS):
                g = d[(d.study == st) & (d.model == m)][col].dropna()
                x = i + (j - 1.5) * 0.2
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(g)), g, s=4, marker=MRK[m], color=COL[m], alpha=0.5, lw=0)
                ax.plot([x - 0.08, x + 0.08], [g.median()] * 2, color='k', lw=1.2)
        if col == 'sd_ratio':
            ax.axhline(1, color=GREY, lw=0.6, ls='--')
        else:
            for i, st in enumerate(['gss', 'ml1', 'fr']):
                u = d[d.study == st].tvd_uniform.mean(); fl = d[d.study == st].tvd_floor.mean()
                ax.plot([i - 0.4, i + 0.4], [u, u], color=GREY, lw=0.8, ls='--')
                ax.plot([i - 0.4, i + 0.4], [fl, fl], color=GREY, lw=0.8, ls=':')
        ax.set_xticks(range(3)); ax.set_xticklabels([SLAB[s] for s in ['gss', 'ml1', 'fr']]); ax.set_ylabel(lab)
    fig.legend(handles=model_handles() + [Line2D([], [], color='k', lw=1.2, label='median'),
               Line2D([], [], color=GREY, ls='--', label='uniform guess (A) / equal SD (B)'), Line2D([], [], color=GREY, ls=':', label='sampling floor')],
               loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, handletextpad=0.3)
    letter(axs[0], 'A'); letter(axs[1], 'B')
    return fig


ALL = dict(fig1_profile=fig1, fig2_means_contrasts=fig2, fig3_heterogeneity_structure=fig3, fig4_mechanisms=fig4,
           figS1_skill_by_study=figS1, figS2_ppi_oracle=figS2, figS3_marginals=figS3)


def main():
    os.makedirs(FIG, exist_ok=True)
    for name, f in ALL.items():
        fig = f()
        fig.savefig(f'{FIG}/{name}.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
