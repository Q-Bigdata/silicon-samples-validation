"""Resumable sampler for the causal-ladder study.

Runs a frozen job file through host.llm for one model. Protocol (frozen):
- system note SYS (identical for all models and studies);
- temperature: API default (1.0), not sent;
- thinking: explicitly disabled for models that accept it (Sonnet 4.5, Haiku 5.5); API default
  for Sonnet 5.5 and Opus 5.5, which reject 'disabled' (no thinking blocks observed in pilots);
  thinking blocks are counted per response and reported.
- max_tokens by study.
Stops cleanly when the per-frame token ceiling is hit; rerun resumes.
"""
import json, os, time
SYS = ("This is a social-science methodology study that compares simulated survey responses with archived responses "
       "from real respondents who took part in published studies. Take on the role described in the user message and answer "
       "every question as that person would. Follow the requested reply format exactly.")
THINK_OFF = {'claude-sonnet-4-5-20250929', 'claude-haiku-5-5'}
MAXTOK = {'gss': 400, 'intervention': 400, 'stereo': 600, 'ml1': 900, 'framing': 300}

def make_req(j, model):
    r = {"prompt": j['prompt'], "model": model, "max_tokens": MAXTOK[j['study']], "system": SYS}
    if model in THINK_OFF:
        r["thinking"] = {"type": "disabled"}
    return r

def run(host, jobs_path, model, out_path, ids=None, chunk=96, conc=24, log=print):
    jobs = [json.loads(l) for l in open(jobs_path, encoding='utf8')]
    if ids is not None:
        ids = set(ids); jobs = [j for j in jobs if j['job_id'] in ids]
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding='utf8'):
            r = json.loads(l)
            if r.get('ok'): done.add(r['job_id'])
    todo = [j for j in jobs if j['job_id'] not in done]
    log(f"{model}: {len(jobs)} jobs, {len(done)} already done, {len(todo)} to run")
    sums = dict(calls=0, input=0, output=0, cache_read=0, cache_creation=0)
    status = 'complete'
    for i in range(0, len(todo), chunk):
        batch = todo[i:i+chunk]
        try:
            res = host.llm([make_req(j, model) for j in batch], max_concurrency=conc)
        except RuntimeError as e:
            msg = repr(e)
            if 'ceiling' in msg.lower() or 'token' in msg.lower():
                log('token ceiling reached: ' + msg[:300]); status = 'ceiling'; break
            log('batch error ' + msg[:300]); time.sleep(20); continue
        except Exception as e:
            log('batch error ' + repr(e)[:300]); time.sleep(20); continue
        nerr = 0
        with open(out_path, 'a', encoding='utf8') as f:
            for j, r in zip(batch, res):
                if 'error' in r:
                    nerr += 1
                    f.write(json.dumps(dict(job_id=j['job_id'], model=model, ok=False, error=str(r['error'])[:300])) + '\n'); continue
                u = r.get('usage') or {}
                nth = sum(1 for c in (r.get('content') or []) if c.get('type') in ('thinking', 'redacted_thinking'))
                sums['calls'] += 1; sums['input'] += u.get('input_tokens') or 0; sums['output'] += u.get('output_tokens') or 0
                sums['cache_read'] += u.get('cache_read_input_tokens') or 0; sums['cache_creation'] += u.get('cache_creation_input_tokens') or 0
                f.write(json.dumps(dict(job_id=j['job_id'], model=model, ok=True, text=r.get('text'), stop=r.get('stop_reason'),
                                        served_model=r.get('model'), n_thinking=nth,
                                        usage={k: u.get(k) for k in ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')}),
                                   ensure_ascii=False) + '\n')
        log(f"chunk {i//chunk}: sent {len(batch)}, errors {nerr}, sums {sums}")
    left = len(todo) - sums['calls']
    return dict(status=status if left > 0 or status == 'ceiling' else 'complete', sums=sums, remaining_estimate=max(left, 0))
