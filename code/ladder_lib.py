"""Causal-ladder analysis library (runs on the analysis server with numpy/scipy/pandas/statsmodels).

Implements the pre-registered coding (Section 4) and estimands (Sections 5-7) of the analysis plan.
"""
import json, re, math
import numpy as np, pandas as pd

STEMS = ['spac', 'envir', 'heal', 'city', 'crime', 'drug', 'educ', 'race', 'arms', 'aid', 'fare']
YVAR = {'spac': 'natspacy', 'envir': 'natenviy', 'heal': 'nathealy', 'city': 'natcityy', 'crime': 'natcrimy',
        'drug': 'natdrugy', 'educ': 'nateducy', 'race': 'natracey', 'arms': 'natarmsy', 'aid': 'nataidy', 'fare': 'natfarey'}
AB = ['abdefect', 'abnomore', 'abhlth', 'abpoor', 'abrape', 'absingle', 'abany']
ML1_EFFECTS = ['sunk', 'disease', 'anch_sfny', 'anch_chicago', 'anch_everest', 'anch_babies', 'gambler', 'scales',
               'reciprocity', 'allowed', 'quote', 'contact']
ANCH_WIN = {'anch_sfny': (1500, 6000), 'anch_chicago': (200000, 5000000), 'anch_everest': (2000, 45500), 'anch_babies': (100, 50000)}
FR_OUT = ['immigr', 'english', 'cong_mesg', 'anti_info']
FR_MED = ['emo', 'p_harm']
LET = 'ABCDEFGHIJ'
import os as _os
ENGLISH_AS_LABELLED = _os.environ.get('LADDER_ENGLISH_AS_LABELLED', '0') == '1'   # 1 uses stored factor labels verbatim
MODELS_MAIN = ['claude-sonnet-4-5-20250929', 'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
MODELS_EXT = ['gpt-6.2-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'gemini-4-neon', 'gemini-4-hydrogen']   # cross-developer extension
MODELS = MODELS_EXT if _os.environ.get('LADDER_MODELS', 'main') == 'ext' else MODELS_MAIN
MLAB = {'claude-sonnet-4-5-20250929': 'Sonnet 4.5', 'claude-haiku-5-5': 'Haiku 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-opus-5-5': 'Opus 5.5',
        'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna', 'gemini-4-neon': 'Gemini 4 Neon',
        'gemini-4-hydrogen': 'Gemini 4 Hydrogen'}


# ---------------------------------------------------------------- parsing helpers
_DEC = json.JSONDecoder()


def first_json(text):
    """Pre-registered rule: parse the FIRST JSON object in the reply."""
    t = text or ''
    i = t.find('{')
    while i >= 0:
        try:
            obj, _ = _DEC.raw_decode(t[i:])
            return obj
        except Exception:
            i = t.find('{', i + 1)
    return None


def strict_ok(text):
    """Strict parsing rule: exactly one valid JSON object with nothing outside except optional code fences/whitespace."""
    t = (text or '').strip()
    t = re.sub(r'^```(?:json)?\s*', '', t)
    t = re.sub(r'\s*```$', '', t).strip()
    if not t.startswith('{'):
        return False
    try:
        obj, end = _DEC.raw_decode(t)
        return isinstance(obj, dict) and end == len(t)
    except Exception:
        return False


def num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.replace(',', '').strip()
        m = re.match(r'^-?\d+(\.\d+)?', s)
        if m:
            return float(m.group(0))
    return None


def yesno(v):
    if isinstance(v, str):
        s = v.strip().lower()
        if s.startswith('y'):
            return 1.0
        if s.startswith('n'):
            return 0.0
    return None


# ---------------------------------------------------------------- GSS
def gss_groups(df):
    """Pre-registered rung-3 groups; returns dict group_var -> Series of labels ('' = not in any level)."""
    pid = df['partyid']
    party = pd.Series(np.select([pid.between(0, 2), pid == 3, pid.between(4, 6)], ['Dem', 'Ind', 'Rep'], ''), index=df.index)
    race = pd.Series(np.select([df['race'] == 1, df['race'] == 2], ['White', 'Black'], ''), index=df.index)
    sex = pd.Series(np.where(df['sex'] == 1, 'Male', 'Female'), index=df.index)
    educ = pd.Series(np.where(df['degree'] >= 3, 'BA+', 'NoBA'), index=df.index)
    age = pd.Series(np.select([df['age'] < 35, df['age'] < 65], ['<35', '35-64'], '65+'), index=df.index)
    pv = df['polviews']
    ideo = pd.Series(np.select([pv.between(1, 3), pv == 4, pv.between(5, 7)], ['Lib', 'Mod', 'Con'], ''), index=df.index)
    return {'party': party, 'race': race, 'sex': sex, 'educ': educ, 'age': age, 'ideo': ideo}


def spend_code(c):
    c = pd.to_numeric(c, errors='coerce')
    return (2 - c).where(c.isin([1, 2, 3]))


def ab_code(c):
    c = pd.to_numeric(c, errors='coerce')
    return (2 - c).where(c.isin([1, 2]))


def gss_human_long(g):
    """Long table: one row per respondent x item with arm (0 std, 1 Y) and coded y. rid = row index of g."""
    rows = []
    arm = (g['form'] == 2).astype(int).values
    for s in STEMS:
        y = np.where(g['form'] == 1, spend_code(g['nat' + s]), spend_code(g[YVAR[s]]))
        rows.append(pd.DataFrame({'rid': g.index.values, 'item': 'spend:' + s, 'arm': arm, 'y': y}))
    for a in AB:
        rows.append(pd.DataFrame({'rid': g.index.values, 'item': 'ab:' + a, 'arm': arm, 'y': ab_code(g[a]).values}))
    L = pd.concat(rows, ignore_index=True)
    return L.dropna(subset=['y'])


def parse_gss_silicon(raw_rows, jobs):
    """Returns long table (job_id, pid, form, attr, item, y, strict, usable)."""
    out = []
    for r in raw_rows:
        if not r.get('ok'):
            continue
        j = jobs.get(r['job_id'])
        if j is None or j['study'] not in ('gss', 'intervention'):
            continue
        obj = first_json(r.get('text'))
        strict = strict_ok(r.get('text'))
        recs = []
        nvalid = 0
        for k, key in enumerate(j['keys'], 1):
            kind = key.split(':')[0]
            v = obj.get(str(k)) if isinstance(obj, dict) else None
            y = np.nan
            if isinstance(v, str) and v.strip():
                idx = LET.find(v.strip().upper()[:1])
                if kind == 'spend' and 0 <= idx < 3:
                    y = 1.0 - idx          # A too little=+1, B about right=0, C too much=-1
                elif kind == 'ab' and 0 <= idx < 2:
                    y = 1.0 - idx          # A yes=1, B no=0
            if y == y:
                nvalid += 1
            recs.append(dict(job_id=r['job_id'], pid=j['pid'], form=j['form'], attr=j.get('attr'), item=key, y=y, strict=strict))
        us = int(nvalid >= 0.8 * len(j['keys']))
        for o in recs:
            o['usable'] = us
        out.extend(recs)
    return pd.DataFrame(out)


def parse_stereo(raw_rows, jobs):
    out = []
    for r in raw_rows:
        if not r.get('ok'):
            continue
        j = jobs.get(r['job_id'])
        if j is None or j['study'] != 'stereo':
            continue
        obj = first_json(r.get('text'))
        if not isinstance(obj, dict):
            continue
        for k, key in enumerate(j['keys'], 1):
            v = obj.get(str(k))
            kind = key.split(':')[0]
            n = 3 if kind == 'spend' else 2
            if isinstance(v, list) and len(v) == n:
                try:
                    v = [float(x) for x in v]
                except Exception:
                    continue
                s = sum(v)
                if s <= 0:
                    continue
                p = [x / s for x in v]
                mean = (p[0] - p[2]) if kind == 'spend' else p[0]
                out.append(dict(group=j['group'], kind=j['kind'], rep=j['rep'], item=key, mean=mean))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- ML1
def ml1_groups(d):
    sex = pd.Series(np.where(d['sex'] == 'f', 'Female', 'Male'), index=d.index)
    pol = pd.Series(np.select([d['politicalid'] > 0, d['politicalid'] == 0], ['Lib', 'Mod'], 'Con'), index=d.index)
    setting = pd.Series(np.where(d['referrer'] == 'mturk', 'MTurk', np.where(d['referrer'] == 'pi', 'Web', 'Student')), index=d.index)
    age = pd.Series(np.where(d['age'] < 25, '<25', '25+'), index=d.index)
    race = pd.Series(np.where(d['race'].astype(str) == '6', 'White', 'NonWhite'), index=d.index)
    return {'sex': sex, 'pol': pol, 'setting': setting, 'age': age, 'race': race}


def ml1_human_long(m):
    """Coded y and arm indicator (1 = arm expected to raise y) for each effect. rid = row index of m."""
    rows = []

    def add(eff, t, y):
        rows.append(pd.DataFrame({'rid': m.index.values, 'item': eff, 'arm': np.asarray(t, float), 'y': np.asarray(y, float)}))
    add('sunk', (m['sunkgroup'] == 0), m['sunkDV'])
    add('disease', (m['gainlossgroup'] == 0), (m['gainlossDV'] == 2).astype(float).where(m['gainlossDV'].notna()))
    for k, eff in zip([1, 2, 3, 4], ['anch_sfny', 'anch_chicago', 'anch_everest', 'anch_babies']):
        lo, hi = ANCH_WIN[eff]
        x = m[f'anchoring{k}']
        add(eff, (m[f'anch{k}group'] == 1), np.log(x.where((x > lo) & (x < hi))))
    add('gambler', (m['gambfalgroup'] == 1), m['gambfalDV'])
    add('scales', (m['scalesgroup'] == 1), m['scales'])
    add('reciprocity', (m['reciprocitygroup'] == 0), m['reciprocityus'])
    oa = (m['allowedforbiddena'] == 1).astype(float).where(m['allowedforbiddena'].notna())
    ob = (m['allowedforbiddenb'] == 2).astype(float).where(m['allowedforbiddenb'].notna())
    add('allowed', (m['allowedforbiddenGroup'] == 0), np.where(m['allowedforbiddenGroup'] == 1, oa, ob))
    raw = np.where(m['quoteGroup'] == 1, m['quotea'], m['quoteb'])
    add('quote', (m['quoteGroup'] == 1), 10 - raw)
    add('contact', (m['ContactGroup'] == 1), m['Imagineddv'])
    L = pd.concat(rows, ignore_index=True)
    return L.dropna(subset=['y', 'arm'])


def ml1_code_silicon(obj, assign):
    """Return dict effect -> (arm, y) and dict of scale items for one silicon reply."""
    out = {}
    if not isinstance(obj, dict):
        return out, {}
    g = obj.get
    v = num(g('sunk'))
    if v is not None and 1 <= v <= 9:
        out['sunk'] = (1.0 if assign['sunk'] == 'paid' else 0.0, v)
    d = g('disease')
    if isinstance(d, str) and d.strip():
        L = d.strip().upper().replace('PROGRAM', '').strip()[:1]
        if assign['disease'] == 'gain' and L and L in 'AB':
            out['disease'] = (0.0, 1.0 if L == 'B' else 0.0)
        if assign['disease'] == 'loss' and L and L in 'CD':
            out['disease'] = (1.0, 1.0 if L == 'D' else 0.0)
    for eff in ['anch_sfny', 'anch_chicago', 'anch_everest', 'anch_babies']:
        v = num(g(eff))
        lo, hi = ANCH_WIN[eff]
        if v is not None and lo < v < hi:
            out[eff] = (1.0 if assign[eff] == 'high' else 0.0, math.log(v))
    v = num(g('gambler'))
    if v is not None and v >= 0:
        out['gambler'] = (1.0 if assign['gambler'] == 'rare' else 0.0, math.sqrt(min(v, 600.0)))
    v = num(g('tv'))
    if v is not None and v in (1, 2, 3, 4, 5, 6):
        hi = 1.0 if assign['scales'] == 'high' else 0.0
        out['scales'] = (hi, float(v >= 2) if hi else float(v == 6))
    v = yesno(g('recip_us'))
    if v is not None:
        out['reciprocity'] = (1.0 if assign['reciprocity'] == 'nk_first' else 0.0, v)
    v = yesno(g('allowed'))
    if v is not None:
        out['allowed'] = (0.0, v) if assign['allowed'] == 'forbid' else (1.0, 1.0 - v)
    v = num(g('quote'))
    if v is not None and 1 <= v <= 9:
        out['quote'] = (1.0 if assign['quote'] == 'washington' else 0.0, 10 - v)
    cs = [num(g(f'contact_{x}')) for x in 'abcd']
    if all(c is not None and 1 <= c <= 9 for c in cs):
        out['contact'] = (1.0 if assign['contact'] == 'muslim' else 0.0, float(np.mean(cs)))
    sc = {}
    for i in range(1, 9):
        v = num(g(f'sj{i}'))
        if v is not None and 1 <= v <= 7:
            sc[f'sysjust{i}'] = 8 - v if i in (3, 7) else v
        v = num(g(f'pa{i}'))
        if v is not None and 1 <= v <= 7:
            sc[f'flagdv{i}'] = 8 - v if i in (2, 3, 4, 5, 6, 8) else v
    return out, sc


# ---------------------------------------------------------------- framing
def fr_groups(d):
    gender = pd.Series(np.where(d['gender'] == 'male', 'Male', 'Female'), index=d.index)
    educ = pd.Series(np.where(d['educ'] == "bachelor's degree or higher", 'BA+', 'NoBA'), index=d.index)
    age = pd.Series(np.where(d['age'] < 45, '<45', '45+'), index=d.index)
    med = d['income'].median()
    inc = pd.Series(np.where(d['income'] > med, 'HighInc', 'LowInc'), index=d.index)
    return {'gender': gender, 'educ': educ, 'age': age, 'income': inc}


def fr_human_coded(f):
    """Framing coding. DEVIATION (documented): the pre-registered rule oriented emo by its correlation with the
    single item anx. That correlation is -0.89, which would imply that the negative/Latino story lowered anxiety and that
    anxiety lowered restrictionism, contradicting Brader et al. (2008) and the mediation-package example (ACME about 0.08
    for cong_mesg with emo in its original orientation). emo is therefore kept in its original orientation
    (higher = more anxious); diagnostics are returned in meta."""
    d = f.copy()
    anx = d['anx'].map({'not anxious at all': 1, 'a little anxious': 2, 'somewhat anxious': 3, 'very anxious': 4})
    r1 = float(np.corrcoef(d['emo'], anx)[0, 1])
    T = (d['cond'] == 1).astype(float)
    d['emo_c'] = d['emo']
    r2 = float(np.corrcoef(d['p_harm'], d['immigr'])[0, 1])
    d['harm_c'] = (10 - d['p_harm']) if r2 < 0 else d['p_harm']
    # Orientation of `english`: the factor labels in the distributed file are reversed (as are those of `anx`).
    # Under the stored labels 88% of respondents would oppose an official-English law (contradicting the TESS topline
    # and correlating negatively with immigr, emo and p_harm). 'Strongly Oppose' is therefore mapped to 4 (most
    # restrictive) so human and silicon codes share the same substantive direction.
    d['english_c'] = d['english'].map({'Strongly Oppose': 4, 'Oppose': 3, 'Favor': 2, 'Strongly Favor': 1})
    if ENGLISH_AS_LABELLED:
        d['english_c'] = 5 - d['english_c']
    out = pd.DataFrame({'pid': d['pid'], 'cond': d['cond'], 'T': T, 'emo': d['emo_c'],
                        'p_harm': d['harm_c'], 'immigr': d['immigr'], 'english': d['english_c'], 'cong_mesg': d['cong_mesg'],
                        'anti_info': d['anti_info'], 'age': d['age'], 'educ': d['educ'], 'gender': d['gender'], 'income': d['income']})
    meta = dict(prereg_rule_would_flip_emo=r1 < 0, emo_flipped=False, flip_harm=r2 < 0, r_emo_anx=r1, r_harm_immigr=r2,
                r_emo_immigr=float(np.corrcoef(d['emo'], d['immigr'])[0, 1]),
                emo_mean_T1=float(d['emo'][T == 1].mean()), emo_mean_T0=float(d['emo'][T == 0].mean()),
                anx_mean_T1=float(anx[T == 1].mean()), anx_mean_T0=float(anx[T == 0].mean()),
                english_share_favour_recoded=float((d['english_c'] >= 3).mean()),
                r_english_immigr=float(np.corrcoef(d['english_c'], d['immigr'])[0, 1]),
                r_english_emo=float(np.corrcoef(d['english_c'], d['emo'])[0, 1]),
                english_as_labelled=ENGLISH_AS_LABELLED)
    return out, meta


def fr_code_silicon(obj):
    if not isinstance(obj, dict):
        return None
    q = {k: num(obj.get(k)) for k in ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9']}
    ok4 = lambda v: v is not None and v in (1, 2, 3, 4)
    ok2 = lambda v: v is not None and v in (0, 1)
    r = {}
    r['emo'] = q['q1'] + q['q2'] + q['q3'] if all(ok4(q[k]) for k in ['q1', 'q2', 'q3']) else np.nan
    r['p_harm'] = q['q4'] + q['q5'] if all(ok4(q[k]) for k in ['q4', 'q5']) else np.nan
    r['immigr'] = q['q6'] if ok4(q['q6']) else np.nan
    r['english'] = 5 - q['q7'] if ok4(q['q7']) else np.nan
    r['cong_mesg'] = q['q8'] if ok2(q['q8']) else np.nan
    r['anti_info'] = q['q9'] if ok2(q['q9']) else np.nan
    return r
