"""Figure 5 (cross-developer extension): the main Claude results next to five OpenAI and Google models.
Usage: python3 make_fig_ext.py MAIN_DIR EXT_DIR OUT.pdf   (each DIR holds out/, out_diag1/, out_diag2/)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S_BASE, S_SMALL, S_TICK = 8, 7, 7
STYLE = {'font.size': S_BASE, 'axes.titlesize': S_BASE, 'axes.labelsize': S_BASE, 'xtick.labelsize': S_TICK, 'ytick.labelsize': S_TICK,
         'legend.fontsize': S_SMALL, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400,
         'axes.titlelocation': 'left', 'axes.titleweight': 'normal', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'}
MAIN = ['claude-sonnet-4-5-20250929', 'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
EXT = ['gpt-6.2-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'gemini-4-neon', 'gemini-4-hydrogen']
LAB = {'claude-sonnet-4-5-20250929': 'Sonnet 4.5', 'claude-haiku-5-5': 'Haiku 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-opus-5-5': 'Opus 5.5',
       'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna', 'gemini-4-neon': 'Gemini 4 Neon',
       'gemini-4-hydrogen': 'Gemini 4 Hydrogen'}
DEV = {**{m: 'Anthropic' for m in MAIN}, **{m: 'OpenAI' for m in EXT[:3]}, **{m: 'Google' for m in EXT[3:]}}
DCOL = {'Anthropic': '#D55E00', 'OpenAI': '#0072B2', 'Google': '#009E73'}
DMRK = {'Anthropic': 'o', 'OpenAI': 's', 'Google': '^'}
GREY = '#6B6B6B'
TARGETS = [(0, 'Item\nmeans'), (2, 'Effect\nsizes'), (3, 'Subgroup\ndeviations'), (4, 'Inter-item\ncorrelations'), (5, 'Mediation'), (6, 'Persona\nedits')]


def read(d, p):
    return pd.read_csv(os.path.join(d, p))


def letter(ax, s, dx, dy):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=S_BASE + 1, fontweight='bold', va='bottom', ha='left')


def collect(main_dir, ext_dir):
    rows = []
    for d, models in [(main_dir, MAIN), (ext_dir, EXT)]:
        sm = read(d, 'out/skill_summary.csv'); ds = read(d, 'out_diag2/r0_distributions_summary.csv'); sl = read(d, 'out_diag2/slopes_eiv.csv')
        hu = read(d, 'out_diag2/het_units_definitions.csv'); tw = read(d, 'out_diag2/two_administrations.csv'); r6 = read(d, 'out_diag2/r6_aligned_slopes.csv')
        for m in [m for m in models if m in set(sm.model)]:
            r = {'model': m}
            for rg, _ in TARGETS:
                x = sm[(sm.model == m) & (sm.rung == rg)]
                r[f'skill{rg}'], r[f'lo{rg}'], r[f'hi{rg}'] = (x.skill.iloc[0], x.skill_lo.iloc[0], x.skill_hi.iloc[0]) if len(x) else (np.nan,) * 3
            r['beats_uniform'] = ds[(ds.model == m) & (ds.study == 'all')].share_beats_uniform.iloc[0]
            r['slope_all'] = sl[(sl.model == m) & (sl.set == 'R2 calibration, all 27')].slope_naive.iloc[0]
            r['slope_noanch'] = sl[(sl.model == m) & (sl.set == 'R2 calibration, omit anchoring')].slope_naive.iloc[0]
            r['het_gss'] = hu[(hu.model == m) & (hu.study == 'gss') & (hu.units == 'human_sd')].ratio_both_corrected.iloc[0]
            r['r_polatt'] = tw[(tw.model == m) & (tw.scale == 'polatt')].mean_r_cross_call.iloc[0]
            r['party'] = r6[(r6.model == m) & (r6.attr == 'party') & (r6.benchmark == 'human_gcomp')].slope.iloc[0]
            rows.append(r)
    return pd.DataFrame(rows)


def fig5(main_dir, ext_dir):
    plt.rcParams.update(STYLE)
    T = collect(main_dir, ext_dir)
    hum_r = read(main_dir, 'out_diag2/ml1_scale_diagnostics.csv')
    hum_r = hum_r[(hum_r.source == 'Human') & (hum_r.scale == 'polatt') & (hum_r.subset == 'within political identity')].mean_r_total.iloc[0]
    order = [m for m in MAIN + EXT if m in set(T.model)]
    fig = plt.figure(figsize=(7.0, 6.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.15], hspace=0.62, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    LO, HI = -2.0, 1.0
    for i, (rg, lab) in enumerate(TARGETS):
        for j, m in enumerate(order):
            r = T[T.model == m].iloc[0]; x = i + (j - (len(order) - 1) / 2) * 0.085; dv = DEV[m]
            v, lo, hi = r[f'skill{rg}'], r[f'lo{rg}'], r[f'hi{rg}']
            if not np.isfinite(v):
                continue
            ax.plot([x, x], [max(lo, LO), min(hi, HI)], color=DCOL[dv], lw=0.7, alpha=0.8)
            ax.plot(x, min(max(v, LO), HI), marker=DMRK[dv], color=DCOL[dv], ms=3.6, ls='none', mfc=DCOL[dv] if LO <= v <= HI else 'white')
    ax.axhline(0, color=GREY, lw=0.6, ls='--')
    ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([t[1] for t in TARGETS])
    ax.set_ylim(LO - 0.08, HI + 0.08); ax.set_ylabel('Skill against the null predictor')
    ax.set_title('The accuracy profile is similar across three developers')
    ax.legend(handles=[Line2D([], [], marker=DMRK[d], color=DCOL[d], ls='none', ms=4, label=d) for d in DCOL], loc='lower left', ncol=1,
              handletextpad=0.2, columnspacing=1.0)
    letter(ax, 'A', -0.07, 1.04)
    panels = [('beats_uniform', 'Distributions:\nshare beating\nuniform', None, (0, 1)),
              ('slope_all', 'Effect slope,\nall 27', 1.0, None), ('slope_noanch', 'Effect slope,\nno anchoring', 1.0, None),
              ('het_gss', 'GSS hetero-\ngeneity ratio', 1.0, None), ('r_polatt', 'Political attitudes:\ninter-item r,\nseparate replies', hum_r, (0, 1)),
              ('party', 'Party-edit\nslope', 1.0, None)]
    ys = np.arange(len(order))[::-1]
    for k, (col, title, ref, lim) in enumerate(panels):
        a = fig.add_subplot(gs[1, k])
        for y, m in zip(ys, order):
            v = T[T.model == m][col].iloc[0]; dv = DEV[m]
            a.plot(v, y, marker=DMRK[dv], color=DCOL[dv], ms=4, ls='none')
        if ref is not None:
            a.axvline(ref, color=GREY, lw=0.6, ls='--')
        if lim:
            a.set_xlim(*lim)
        else:
            vals = T[col].values; lo_, hi_ = min(np.nanmin(vals), ref or 0), max(np.nanmax(vals), ref or 0)
            pad = 0.1 * (hi_ - lo_ + 1e-9); a.set_xlim(lo_ - pad, hi_ + pad)
        a.set_ylim(-0.6, len(order) - 0.4)
        a.set_yticks(ys)
        a.set_yticklabels([LAB[m] for m in order] if k == 0 else [])
        a.set_title(title, fontsize=S_SMALL)
        a.tick_params(axis='x', labelsize=S_TICK)
        a.locator_params(axis='x', nbins=3)
        if k == 0:
            letter(a, 'B', -1.25, 1.18)
    return fig, T


if __name__ == '__main__':
    fig, T = fig5(sys.argv[1], sys.argv[2])
    fig.savefig(sys.argv[3])
    T.to_csv(os.path.splitext(sys.argv[3])[0] + '_values.csv', index=False)
