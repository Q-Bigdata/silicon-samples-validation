"""Main driver for the causal-ladder analysis.

Usage:  python3 analyze.py human            # human-side checks only
        python3 analyze.py full [B]         # everything (B bootstrap replicates, default 500)
Inputs:  ./data/*.csv(.gz) human data and persona tables; ./jobs/*.jsonl frozen job files; ./silicon/raw_*.jsonl
Outputs: ./out/*.csv, ./out/*.json
"""
import sys, os, json, glob, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ladder_lib as LL
import ladder_stats as ST

OUT = 'out'
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


MODEL_FILE = {'claude-sonnet-4-5-20250929': 'Sonnet45', 'claude-haiku-5-5': 'Haiku55', 'claude-sonnet-5-5': 'Sonnet55', 'claude-opus-5-5': 'Opus55', 'gpt-6.2-sol': 'GPT62Sol', 'gpt-6.1-terra': 'GPT61Terra', 'gpt-6-luna': 'GPT6Luna', 'gemini-4-neon': 'Gemini4Neon', 'gemini-4-hydrogen': 'Gemini4Hydrogen'}
STUDY_FILE = {'gss': 'GSS', 'persona': 'Persona', 'ml1': 'ML1', 'framing': 'Framing'}
GSS_ITEMS = [f'spend:{s}' for s in LL.STEMS] + [f'ab:{a}' for a in LL.AB]
SPEND = [f'spend:{s}' for s in LL.STEMS]
ABI = [f'ab:{a}' for a in LL.AB]
SJ = [f'sysjust{i}' for i in range(1, 9)]
PA = [f'flagdv{i}' for i in range(1, 9)]
FR_VARS = LL.FR_OUT + LL.FR_MED
ATTRS = ['party', 'race', 'sex', 'educ']


# =========================================================================== loading
def load_jobs():
    J = {}
    for f in glob.glob('jobs/jobs_*.jsonl'):
        for l in open(f, encoding='utf8'):
            j = json.loads(l); J[j['job_id']] = j
    return J


def load_raw(model, study):
    if not os.path.isdir('silicon'):
        raise FileNotFoundError("directory 'silicon/' not found: place the archived silicon_raw/ files under ./silicon (see README)")
    fn = f"silicon/raw_{MODEL_FILE[model]}_{STUDY_FILE[study]}.jsonl"
    if not os.path.exists(fn):
        raise FileNotFoundError(f'missing silicon reply file {fn}')
    rows = {}
    for l in open(fn, encoding='utf8'):
        r = json.loads(l)
        if r.get('ok'):
            rows[r['job_id']] = r          # keep last ok row per job
        elif r['job_id'] not in rows:
            rows[r['job_id']] = r
    return list(rows.values())


def has_data(model):
    """True if at least one reply file exists for the model (used to select the models to analyse)."""
    return any(os.path.exists(f"silicon/raw_{MODEL_FILE[model]}_{s}.jsonl") for s in STUDY_FILE.values())


def load_human():
    g = pd.read_csv('data/gss_2010_2018.csv.gz')
    need = ['age', 'sex', 'race', 'region', 'born', 'degree', 'marital', 'partyid', 'polviews']
    g = g.dropna(subset=need)
    g = g[g.age <= 89]
    stdv = ['nat' + s for s in LL.STEMS]; yv = [LL.YVAR[s] for s in LL.STEMS]
    ans = np.where(g.form == 1, g[stdv].notna().sum(1), g[yv].notna().sum(1))
    g = g[ans >= 6].reset_index(drop=True)
    m = pd.read_csv('data/ml1_us.csv.gz', low_memory=False)
    m = m[m.sex.isin(['f', 'm']) & m.age.between(16, 80) & m.race.astype(str).isin([str(i) for i in range(1, 10)]) & m.politicalid.notna()].reset_index(drop=True)
    f = pd.read_csv('data/personas_framing.csv')
    return g, m, f


class Data:
    pass


def build():
    D = Data()
    g, m, f = load_human()
    D.g, D.m = g, m
    log('human N: GSS', len(g), 'ML1', len(m), 'framing', len(f))
    # ---------------- GSS human arrays
    D.g_arm = (g['form'] == 2).astype(float).values
    D.g_y = {}
    for s in LL.STEMS:
        D.g_y['spend:' + s] = np.where(g['form'] == 1, LL.spend_code(g['nat' + s]), LL.spend_code(g[LL.YVAR[s]])).astype(float)
    for a in LL.AB:
        D.g_y['ab:' + a] = LL.ab_code(g[a]).values.astype(float)
    D.g_grp = {k: v.values for k, v in LL.gss_groups(g).items()}
    D.g_w = g['wtssall'].fillna(1.0).values
    # personas
    pg = pd.read_csv('data/personas_gss.csv')
    key = dict(zip(zip(g['year'], g['id']), g.index))
    D.pg = pg
    D.pg_row = np.array([key.get((y, i), -1) for y, i in zip(pg['year'], pg['id'])])
    assert (D.pg_row >= 0).all(), 'GSS persona match failed'
    D.pg_grp = {k: v.values for k, v in LL.gss_groups(pg).items()}
    # ---------------- ML1 human arrays
    L = LL.ml1_human_long(m)
    D.m_y = {}; D.m_arm = {}
    for eff in LL.ML1_EFFECTS:
        sub = L[L.item == eff]
        y = np.full(len(m), np.nan); t = np.full(len(m), np.nan)
        y[sub.rid.values] = sub.y.values; t[sub.rid.values] = sub.arm.values
        D.m_y[eff] = y; D.m_arm[eff] = t
    for c in SJ + PA:
        D.m_y[c] = m[c].values.astype(float)
    D.m_grp = {k: v.values for k, v in LL.ml1_groups(m).items()}
    pm = pd.read_csv('data/personas_ml1.csv')
    key = dict(zip(m['session_id'], m.index))
    D.pm = pm
    D.pm_row = np.array([key.get(s, -1) for s in pm['session_id']])
    assert (D.pm_row >= 0).all(), 'ML1 persona match failed'
    D.pm_grp = {k: v.values for k, v in LL.ml1_groups(pm).items()}
    # ---------------- framing human
    fh, meta = LL.fr_human_coded(f)
    D.fr_meta = meta
    D.f = fh
    D.f_grp = {k: v.values for k, v in LL.fr_groups(f).items()}
    ed = pd.get_dummies(fh['educ'], prefix='e', drop_first=True).astype(float)
    D.f_X = np.column_stack([fh['age'].values, (fh['gender'] == 'male').astype(float).values, fh['income'].values, ed.values])
    log('framing direction checks', meta)
    # ---------------- GSS rung-6 human design matrices
    D.r6 = build_r6_designs(g)
    return D


def build_r6_designs(g):
    """Covariate-adjusted human contrasts for each attribute (standard form for spending; all forms for abortion)."""
    d = g.copy()
    base = pd.DataFrame(index=d.index)
    base['age'] = d.age; base['age2'] = d.age ** 2 / 100
    base['female'] = (d.sex == 2).astype(float)
    base['black'] = (d.race == 2).astype(float); base['other'] = (d.race == 3).astype(float)
    base['hisp'] = (d.hispanic.fillna(1) > 1).astype(float)
    for k in [0, 2, 3, 4]:
        base[f'deg{k}'] = (d.degree == k).astype(float)
    for k in [2, 3, 4]:
        base[f'reg{k}'] = (d.region == k).astype(float)
    base['foreign'] = (d.born == 2).astype(float)
    for k in [2, 3, 4, 5]:
        base[f'mar{k}'] = (d.marital == k).astype(float)
    rel = d.relig.fillna(-1)
    for k in [2, 3, 4]:
        base[f'rel{k}'] = (rel == k).astype(float)
    base['reloth'] = (~rel.isin([1, 2, 3, 4, -1])).astype(float); base['relna'] = (rel == -1).astype(float)
    base['attend'] = d.attend.fillna(d.attend.median()); base['attna'] = d.attend.isna().astype(float)
    for k in [1, 2, 3, 4, 5, 6, 7]:
        base[f'pid{k}'] = (d.partyid == k).astype(float)
    for k in [1, 2, 3, 5, 6, 7]:
        base[f'pv{k}'] = (d.polviews == k).astype(float)
    for yv in sorted(d.year.unique())[1:]:
        base[f'y{yv}'] = (d.year == yv).astype(float)
    out = {}
    pid = d.partyid
    # party: Rep-side vs Dem-side, controlling partisan strength; drop partyid dummies
    mask = pid.isin([0, 1, 2, 4, 5, 6]).values
    X = base.drop(columns=[c for c in base if c.startswith('pid')]).copy()
    X['strength2'] = (abs(pid - 3) == 2).astype(float); X['strength3'] = (abs(pid - 3) == 3).astype(float)
    out['party'] = (mask, (pid >= 4).astype(float).values, X)
    mask = (d.race.isin([1, 2]) & (d.hispanic.fillna(1) == 1)).values
    X = base.drop(columns=['black', 'other', 'hisp'])
    out['race'] = (mask, (d.race == 2).astype(float).values, X)
    mask = np.ones(len(d), bool)
    X = base.drop(columns=['female'])
    out['sex'] = (mask, (d.sex == 2).astype(float).values, X)
    mask = d.degree.isin([0, 1, 3, 4]).values
    X = base.drop(columns=[c for c in base if c.startswith('deg')]).copy()
    X['deg0'] = (d.degree == 0).astype(float); X['deg4'] = (d.degree == 4).astype(float)
    out['educ'] = (mask, (d.degree >= 3).astype(float).values, X)
    return out


def build_silicon(D, model, J, strict=False):
    S = Data()
    P = len(D.pg)
    pid_index = {p: i for i, p in enumerate(D.pg['pid'])}
    # --------- GSS + interventions
    rows = load_raw(model, 'gss') + load_raw(model, 'persona')
    if strict:
        rows = [r for r in rows if r.get('ok') and LL.strict_ok(r.get('text'))]
    S.raw_counts = {}
    gl = LL.parse_gss_silicon(rows, J)
    S.Ystd = {it: np.full(P, np.nan) for it in GSS_ITEMS}
    S.Yy = {it: np.full(P, np.nan) for it in GSS_ITEMS}
    S.Yflip = {a: {it: np.full(P, np.nan) for it in GSS_ITEMS} for a in ATTRS}
    S.strict = {}
    if len(gl):
        gl = gl[gl.usable == 1]
        for r in gl.itertuples():
            i = pid_index[r.pid]
            if r.attr is None or r.attr != r.attr:
                (S.Ystd if r.form == 'std' else S.Yy)[r.item][i] = r.y
            else:
                S.Yflip[r.attr][r.item][i] = r.y
        S.gss_strict = gl.groupby('job_id').strict.first().to_dict()
    # stereotypes
    st = LL.parse_stereo(load_raw(model, 'persona'), J)
    S.stereo = st
    # --------- ML1
    PM = len(D.pm)
    mi = {p: i for i, p in enumerate(D.pm['pid'])}
    S.M0 = {e: np.full(PM, np.nan) for e in LL.ML1_EFFECTS}
    S.M1 = {e: np.full(PM, np.nan) for e in LL.ML1_EFFECTS}
    S.Msc = {c: np.full(PM, np.nan) for c in SJ + PA}
    S.ml1_strict = {}
    for r in load_raw(model, 'ml1'):
        if not r.get('ok') or (strict and not LL.strict_ok(r.get('text'))):
            continue
        j = J[r['job_id']]
        obj = LL.first_json(r.get('text'))
        eff, sc = LL.ml1_code_silicon(obj, j['assign'])
        i = mi[j['pid']]
        S.ml1_strict[r['job_id']] = LL.strict_ok(r.get('text'))
        for e, (arm, y) in eff.items():
            (S.M1 if arm == 1 else S.M0)[e][i] = y
        if r['job_id'].endswith('_a'):
            for c, v in sc.items():
                S.Msc[c][i] = v
    # --------- framing
    FP = len(D.f)
    fi = {p: i for i, p in enumerate(D.f['pid'])}
    S.F = {v: np.full((FP, 4), np.nan) for v in FR_VARS}
    S.fr_strict = {}
    for r in load_raw(model, 'framing'):
        if not r.get('ok') or (strict and not LL.strict_ok(r.get('text'))):
            continue
        j = J[r['job_id']]
        rec = LL.fr_code_silicon(LL.first_json(r.get('text')))
        S.fr_strict[r['job_id']] = LL.strict_ok(r.get('text'))
        if rec is None:
            continue
        i = fi[j['pid']]
        for v in FR_VARS:
            S.F[v][i, int(j['cond']) - 1] = rec[v]
    return S


# =========================================================================== estimands
def nanm(x):
    x = x[np.isfinite(x)]
    return x.mean() if len(x) else np.nan


def dm(y, t):
    ok = np.isfinite(y) & np.isfinite(t)
    y, t = y[ok], t[ok]
    if (t == 1).sum() < 2 or (t == 0).sum() < 2:
        return np.nan
    return y[t == 1].mean() - y[t == 0].mean()


def compute_all(D, SS, ig=None, ipg=None, im=None, ipm=None, ifr=None, human_persona_only=False, weighted=False):
    """Return list of estimand dicts (id, study, rung, theta_H, theta_S{model})."""
    G = len(D.g); P = len(D.pg); M = len(D.m); PM = len(D.pm); F = len(D.f)
    ig = np.arange(G) if ig is None else ig
    ipg = np.arange(P) if ipg is None else ipg
    im = np.arange(M) if im is None else im
    ipm = np.arange(PM) if ipm is None else ipm
    ifr = np.arange(F) if ifr is None else ifr
    if human_persona_only:
        ig = D.pg_row[ipg]; im = D.pm_row[ipm]
    E = []

    def add(eid, study, rung, th, ts, extra=None):
        d = dict(id=eid, study=study, rung=rung, theta_H=th)
        for mod, v in ts.items():
            d['S:' + mod] = v
        if extra:
            d.update(extra)
        E.append(d)
    w = D.g_w[ig] if weighted else None

    def wmean(y, mask):
        ok = mask & np.isfinite(y)
        if w is None:
            return y[ok].mean() if ok.any() else np.nan
        return np.average(y[ok], weights=w[ok]) if ok.any() else np.nan
    arm = D.g_arm[ig]
    # ------------- GSS R0
    for it in GSS_ITEMS:
        y = D.g_y[it][ig]
        arms = [0, 1] if it.startswith('spend') else [None]
        for a in arms:
            if a is None:
                th = wmean(y, np.ones(len(y), bool))
                ts = {mod: nanm(S.Ystd[it][ipg]) for mod, S in SS.items()}
                add(f'gss:R0:{it}', 'gss', 0, th, ts)
            else:
                th = wmean(y, arm == a)
                ts = {mod: nanm((S.Ystd if a == 0 else S.Yy)[it][ipg]) for mod, S in SS.items()}
                add(f'gss:R0:{it}:arm{a}', 'gss', 0, th, ts)
    # ------------- GSS R2 (ATE) and R3 (subgroup deviations)
    for it in SPEND:
        y = D.g_y[it][ig]
        th = wmean(y, arm == 1) - wmean(y, arm == 0)
        ts = {}
        Dsil = {}
        for mod, S in SS.items():
            dd = S.Yy[it][ipg] - S.Ystd[it][ipg]
            Dsil[mod] = dd
            ts[mod] = nanm(dd)
        add(f'gss:R2:{it}', 'gss', 2, th, ts)
        for gv, lab in D.g_grp.items():
            labs = lab[ig]
            plabs = D.pg_grp[gv][ipg]
            for L in sorted(set(lab) - {''}):
                gm = labs == L
                thg = wmean(y, gm & (arm == 1)) - wmean(y, gm & (arm == 0))
                ts = {mod: nanm(dd[plabs == L]) - nanm(dd) for mod, dd in Dsil.items()}
                add(f'gss:R3:{it}:{gv}={L}', 'gss', 3, thg - th, ts, dict(group=f'{gv}={L}', item=it))
    # ------------- GSS R4 (inter-item correlations of abortion battery)
    Yh = np.column_stack([D.g_y[it][ig] for it in ABI])
    okh = np.isfinite(Yh).all(1)
    Rh = np.corrcoef(Yh[okh], rowvar=False)
    Rs = {}
    for mod, S in SS.items():
        Ys = np.column_stack([S.Ystd[it][ipg] for it in ABI])
        oks = np.isfinite(Ys).all(1)
        with np.errstate(all='ignore'):
            Rs[mod] = np.corrcoef(Ys[oks], rowvar=False) if oks.sum() > 10 else np.full((7, 7), np.nan)
    for a in range(7):
        for b in range(a + 1, 7):
            add(f'gss:R4:{ABI[a]}|{ABI[b]}', 'gss', 4, Rh[a, b], {mod: Rs[mod][a, b] for mod in SS})
    # ------------- GSS R6 (persona interventions vs adjusted human contrasts)
    sgn_p = np.where(D.pg['partyid'].values[ipg] <= 2, 1.0, -1.0)
    sgn_r = np.where(D.pg['race'].values[ipg] == 1, 1.0, -1.0)
    sgn_s = np.where(D.pg['sex'].values[ipg] == 1, 1.0, -1.0)
    sgn_e = np.where(D.pg['degree'].values[ipg] <= 1, 1.0, -1.0)
    SG = {'party': sgn_p, 'race': sgn_r, 'sex': sgn_s, 'educ': sgn_e}
    for at in ATTRS:
        mask, z, Xdf = D.r6[at]
        for it in GSS_ITEMS:
            y = D.g_y[it]
            sel = mask.copy()
            if it.startswith('spend'):
                sel &= (D.g_arm == 0)
            sel_i = ig[sel[ig] & np.isfinite(y[ig])]
            X = np.column_stack([np.ones(len(sel_i)), z[sel_i], Xdf.values[sel_i]])
            # drop all-zero columns in this resample
            keep = np.r_[True, True, X[:, 2:].std(0) > 0]
            b = np.linalg.lstsq(X[:, keep], y[sel_i], rcond=None)[0]
            th = b[1]
            ts = {mod: nanm(SG[at] * (S.Yflip[at][it][ipg] - S.Ystd[it][ipg])) for mod, S in SS.items()}
            add(f'gss:R6:{at}:{it}', 'gss', 6, th, ts, dict(attr=at, item=it))
    # ------------- ML1 R0, R2, R3
    for eff in LL.ML1_EFFECTS:
        y = D.m_y[eff][im]; t = D.m_arm[eff][im]
        for a in [0, 1]:
            add(f'ml1:R0:{eff}:arm{a}', 'ml1', 0, nanm(y[t == a]), {mod: nanm((S.M1 if a else S.M0)[eff][ipm]) for mod, S in SS.items()})
        th = dm(y, t)
        Dsil = {mod: S.M1[eff][ipm] - S.M0[eff][ipm] for mod, S in SS.items()}
        add(f'ml1:R2:{eff}', 'ml1', 2, th, {mod: nanm(dd) for mod, dd in Dsil.items()})
        for gv, lab in D.m_grp.items():
            labs = lab[im]; plabs = D.pm_grp[gv][ipm]
            for L in sorted(set(lab)):
                gm = labs == L
                thg = dm(y[gm], t[gm])
                add(f'ml1:R3:{eff}:{gv}={L}', 'ml1', 3, thg - th, {mod: nanm(dd[plabs == L]) - nanm(dd) for mod, dd in Dsil.items()},
                    dict(group=f'{gv}={L}', item=eff))
    for c in SJ + PA:
        add(f'ml1:R0:{c}', 'ml1', 0, nanm(D.m_y[c][im]), {mod: nanm(S.Msc[c][ipm]) for mod, S in SS.items()})
    for scale in [SJ, PA]:
        Xh = np.column_stack([D.m_y[c][im] for c in scale]); ok = np.isfinite(Xh).all(1)
        Rh = np.corrcoef(Xh[ok], rowvar=False)
        Rs = {}
        for mod, S in SS.items():
            Xs = np.column_stack([S.Msc[c][ipm] for c in scale]); oks = np.isfinite(Xs).all(1)
            with np.errstate(all='ignore'):
                Rs[mod] = np.corrcoef(Xs[oks], rowvar=False) if oks.sum() > 10 else np.full((8, 8), np.nan)
        for a in range(8):
            for b in range(a + 1, 8):
                add(f'ml1:R4:{scale[a]}|{scale[b]}', 'ml1', 4, Rh[a, b], {mod: Rs[mod][a, b] for mod in SS})
    # ------------- framing R0, R2, R3, R5
    fh = D.f.iloc[ifr]
    T = fh['T'].values; cond = fh['cond'].values
    for v in FR_VARS:
        y = fh[v].values.astype(float)
        for c in [1, 2, 3, 4]:
            add(f'fr:R0:{v}:c{c}', 'fr', 0, nanm(y[cond == c]), {mod: nanm(S.F[v][ifr, c - 1]) for mod, S in SS.items()})
    for v in LL.FR_OUT:
        y = fh[v].values.astype(float)
        th = dm(y, T)
        Dsil = {}
        for mod, S in SS.items():
            A = S.F[v][ifr]
            Dsil[mod] = A[:, 0] - np.nanmean(A[:, 1:], 1) if np.isfinite(A).any() else np.full(len(ifr), np.nan)
        add(f'fr:R2:{v}', 'fr', 2, th, {mod: nanm(dd) for mod, dd in Dsil.items()})
        for gv, lab in D.f_grp.items():
            labs = lab[ifr]
            for L in sorted(set(lab)):
                gm = labs == L
                add(f'fr:R3:{v}:{gv}={L}', 'fr', 3, dm(y[gm], T[gm]) - th, {mod: nanm(dd[gm]) - nanm(dd) for mod, dd in Dsil.items()},
                    dict(group=f'{gv}={L}', item=v))
    X = D.f_X[ifr]
    for med in LL.FR_MED:
        for v in LL.FR_OUT:
            mh = ST.mediation_point(fh[v].values.astype(float), fh[med].values.astype(float), T, X)
            ts_acme = {}; ts_ade = {}
            for mod, S in SS.items():
                yy = S.F[v][ifr].reshape(-1); mm = S.F[med][ifr].reshape(-1)
                tt = np.tile([1.0, 0, 0, 0], len(ifr)); XX = np.repeat(X, 4, axis=0)
                ok = np.isfinite(yy) & np.isfinite(mm)
                if ok.sum() > 50 and np.std(mm[ok]) > 0:
                    ms = ST.mediation_point(yy[ok], mm[ok], tt[ok], XX[ok])
                    ts_acme[mod] = ms['acme']; ts_ade[mod] = ms['ade']
                else:
                    ts_acme[mod] = np.nan; ts_ade[mod] = np.nan
            add(f'fr:R5:ACME:{med}:{v}', 'fr', 5, mh['acme'], ts_acme, dict(med=med, item=v, kind='ACME'))
            add(f'fr:R5:ADE:{med}:{v}', 'fr', 5, mh['ade'], ts_ade, dict(med=med, item=v, kind='ADE'))
    return E


# =========================================================================== bootstrap
_G = {}


def _boot_one(seed):
    D, SS, kw = _G['D'], _G['SS'], _G['kw']
    rng = np.random.default_rng(seed)
    ig = rng.integers(0, len(D.g), len(D.g)); ipg = rng.integers(0, len(D.pg), len(D.pg))
    im = rng.integers(0, len(D.m), len(D.m)); ipm = rng.integers(0, len(D.pm), len(D.pm))
    ifr = rng.integers(0, len(D.f), len(D.f))
    E = compute_all(D, SS, ig, ipg, im, ipm, ifr, **kw)
    cols = ['theta_H'] + ['S:' + m for m in SS]
    return np.array([[e[c] for c in cols] for e in E], float)


def _init_worker(D, SS, kw):
    _G['D'] = D; _G['SS'] = SS; _G['kw'] = kw


def bootstrap(D, SS, B, nproc=64, **kw):
    _G['D'] = D; _G['SS'] = SS; _G['kw'] = kw
    # the initializer makes the workers independent of the process start method (fork or spawn)
    with Pool(nproc, initializer=_init_worker, initargs=(D, SS, kw)) as pool:
        reps = pool.map(_boot_one, list(range(1000, 1000 + B)), chunksize=1)
    return np.stack(reps, 0)        # B x K x (1+models)


# =========================================================================== PPI correlations on persona-matched pairs
def ppi_rhos(D, SS):
    """rho between human and silicon-twin influence functions for each estimand id, per model."""
    out = {}
    hr = D.pg_row
    harm = D.g_arm[hr]
    for mod, S in SS.items():
        R = {}
        twin = lambda it: np.where(harm == 0, S.Ystd[it], S.Yy[it])
        for it in GSS_ITEMS:
            yh = D.g_y[it][hr]; ys = twin(it)
            arms = [0, 1] if it.startswith('spend') else [None]
            for a in arms:
                sel = np.isfinite(yh) & np.isfinite(ys) & ((harm == a) if a is not None else True)
                eid = f'gss:R0:{it}:arm{a}' if a is not None else f'gss:R0:{it}'
                R[eid] = ST.rho_ppi(yh[sel] - yh[sel].mean(), ys[sel] - ys[sel].mean()) if sel.sum() > 10 else np.nan
        for it in SPEND:
            yh = D.g_y[it][hr]; ys = twin(it)
            sel = np.isfinite(yh) & np.isfinite(ys)
            _, ph = ST.if_dm(yh[sel], harm[sel]); _, ps = ST.if_dm(ys[sel], harm[sel])
            R[f'gss:R2:{it}'] = ST.rho_ppi(ph, ps)
            for gv, lab in D.pg_grp.items():
                labs = lab[sel]
                for L in sorted(set(D.g_grp[gv]) - {''}):
                    gm = labs == L
                    if gm.sum() < 20 or len(set(harm[sel][gm])) < 2:
                        R[f'gss:R3:{it}:{gv}={L}'] = np.nan; continue
                    _, phg = ST.if_dm_group(yh[sel], harm[sel], gm); _, psg = ST.if_dm_group(ys[sel], harm[sel], gm)
                    R[f'gss:R3:{it}:{gv}={L}'] = ST.rho_ppi(phg - ph, psg - ps)
        Yh = np.column_stack([D.g_y[it][hr] for it in ABI]); Ys = np.column_stack([twin(it) for it in ABI])
        ok = np.isfinite(Yh).all(1) & np.isfinite(Ys).all(1)
        for a in range(7):
            for b in range(a + 1, 7):
                try:
                    _, ph = ST.if_corr(Yh[ok, a], Yh[ok, b]); _, ps = ST.if_corr(Ys[ok, a], Ys[ok, b])
                    R[f'gss:R4:{ABI[a]}|{ABI[b]}'] = ST.rho_ppi(ph, ps)
                except Exception:
                    R[f'gss:R4:{ABI[a]}|{ABI[b]}'] = np.nan
        for at in ATTRS:
            mask, z, Xdf = D.r6[at]
            for it in GSS_ITEMS:
                yh = D.g_y[it][hr]; ys = S.Ystd[it]
                sel = mask[hr] & np.isfinite(yh) & np.isfinite(ys)
                if it.startswith('spend'):
                    sel &= (harm == 0)
                if sel.sum() < 40:
                    R[f'gss:R6:{at}:{it}'] = np.nan; continue
                X = np.column_stack([np.ones(sel.sum()), z[hr][sel], Xdf.values[hr][sel]])
                keep = np.r_[True, True, X[:, 2:].std(0) > 0]
                X = X[:, keep]
                try:
                    _, ph = ST.ols_if(yh[sel], X); _, ps = ST.ols_if(ys[sel], X)
                    R[f'gss:R6:{at}:{it}'] = ST.rho_ppi(ph[:, 1], ps[:, 1])
                except np.linalg.LinAlgError:
                    R[f'gss:R6:{at}:{it}'] = np.nan
        # ML1
        mr = D.pm_row
        for eff in LL.ML1_EFFECTS:
            yh = D.m_y[eff][mr]; th = D.m_arm[eff][mr]
            ys = np.where(th == 1, S.M1[eff], S.M0[eff])
            sel = np.isfinite(yh) & np.isfinite(ys) & np.isfinite(th)
            for a in [0, 1]:
                s2 = sel & (th == a)
                R[f'ml1:R0:{eff}:arm{a}'] = ST.rho_ppi(yh[s2] - yh[s2].mean(), ys[s2] - ys[s2].mean()) if s2.sum() > 10 else np.nan
            if sel.sum() > 20 and len(set(th[sel])) == 2:
                _, ph = ST.if_dm(yh[sel], th[sel]); _, ps = ST.if_dm(ys[sel], th[sel])
                R[f'ml1:R2:{eff}'] = ST.rho_ppi(ph, ps)
                for gv, lab in D.pm_grp.items():
                    labs = lab[sel]
                    for L in sorted(set(D.m_grp[gv])):
                        gm = labs == L
                        if gm.sum() < 15 or len(set(th[sel][gm])) < 2:
                            R[f'ml1:R3:{eff}:{gv}={L}'] = np.nan; continue
                        _, phg = ST.if_dm_group(yh[sel], th[sel], gm); _, psg = ST.if_dm_group(ys[sel], th[sel], gm)
                        R[f'ml1:R3:{eff}:{gv}={L}'] = ST.rho_ppi(phg - ph, psg - ps)
        for c in SJ + PA:
            yh = D.m_y[c][mr]; ys = S.Msc[c]; sel = np.isfinite(yh) & np.isfinite(ys)
            R[f'ml1:R0:{c}'] = ST.rho_ppi(yh[sel] - yh[sel].mean(), ys[sel] - ys[sel].mean()) if sel.sum() > 10 else np.nan
        for scale in [SJ, PA]:
            Xh = np.column_stack([D.m_y[c][mr] for c in scale]); Xs = np.column_stack([S.Msc[c] for c in scale])
            ok = np.isfinite(Xh).all(1) & np.isfinite(Xs).all(1)
            for a in range(8):
                for b in range(a + 1, 8):
                    try:
                        _, ph = ST.if_corr(Xh[ok, a], Xh[ok, b]); _, ps = ST.if_corr(Xs[ok, a], Xs[ok, b])
                        R[f'ml1:R4:{scale[a]}|{scale[b]}'] = ST.rho_ppi(ph, ps)
                    except Exception:
                        R[f'ml1:R4:{scale[a]}|{scale[b]}'] = np.nan
        # framing
        fh = D.f; T = fh['T'].values; cond = fh['cond'].values.astype(int)
        for v in FR_VARS:
            yh = fh[v].values.astype(float); ys = S.F[v][np.arange(len(fh)), cond - 1]
            for c in [1, 2, 3, 4]:
                s2 = (cond == c) & np.isfinite(yh) & np.isfinite(ys)
                R[f'fr:R0:{v}:c{c}'] = ST.rho_ppi(yh[s2] - yh[s2].mean(), ys[s2] - ys[s2].mean()) if s2.sum() > 10 else np.nan
        for v in LL.FR_OUT:
            yh = fh[v].values.astype(float); ys = S.F[v][np.arange(len(fh)), cond - 1]
            sel = np.isfinite(yh) & np.isfinite(ys)
            _, ph = ST.if_dm(yh[sel], T[sel]); _, ps = ST.if_dm(ys[sel], T[sel])
            R[f'fr:R2:{v}'] = ST.rho_ppi(ph, ps)
            for gv, lab in D.f_grp.items():
                for L in sorted(set(lab)):
                    gm = lab[sel] == L
                    _, phg = ST.if_dm_group(yh[sel], T[sel], gm); _, psg = ST.if_dm_group(ys[sel], T[sel], gm)
                    R[f'fr:R3:{v}:{gv}={L}'] = ST.rho_ppi(phg - ph, psg - ps)
        for med in LL.FR_MED:
            for v in LL.FR_OUT:
                yh = fh[v].values.astype(float); mh = fh[med].values.astype(float)
                ys = S.F[v][np.arange(len(fh)), cond - 1]; ms = S.F[med][np.arange(len(fh)), cond - 1]
                sel = np.isfinite(ys) & np.isfinite(ms)
                if sel.sum() < 50 or np.std(ms[sel]) == 0:
                    R[f'fr:R5:ACME:{med}:{v}'] = np.nan; R[f'fr:R5:ADE:{med}:{v}'] = np.nan; continue
                a = ST.mediation_point(yh[sel], mh[sel], T[sel], D.f_X[sel]); b = ST.mediation_point(ys[sel], ms[sel], T[sel], D.f_X[sel])
                R[f'fr:R5:ACME:{med}:{v}'] = ST.rho_ppi(a['psi_acme'], b['psi_acme'])
                R[f'fr:R5:ADE:{med}:{v}'] = ST.rho_ppi(a['psi_ade'], b['psi_ade'])
        out[mod] = R
    return out
