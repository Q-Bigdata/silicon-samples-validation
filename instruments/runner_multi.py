"""Resumable sampler for the cross-developer extension (OpenAI and Google models).

Same frozen job files, system note and output caps as runner.py. Differences forced by the providers:
- reasoning set to each API's lowest setting (OpenAI reasoning.effort; Gemini thinkingConfig), recorded per reply;
- output caps are raised by a fixed reasoning allowance, because reasoning tokens count against the visible cap;
- temperature is left at the API default.
Keys are read from OPENAI_API_KEY / GEMINI_API_KEY. Usage: python3 runner_multi.py MODEL JOBS.jsonl OUT.jsonl [N_LIMIT] [CONC]
"""
import json, os, sys, time, random, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import SYS, MAXTOK

SETTINGS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extension_settings.json')))
REASON_ALLOW = 2048


def post(url, body, headers, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call_openai(model, prompt, cap):
    s = SETTINGS[model]
    body = {'model': model, 'instructions': SYS, 'input': prompt, 'max_output_tokens': cap + REASON_ALLOW, 'store': False}
    if s.get('reasoning'):
        body['reasoning'] = {'effort': s['reasoning']}
    d = post('https://api.openai.com/v1/responses', body, {'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']})
    text = ''.join(c.get('text', '') for o in d.get('output', []) if o.get('type') == 'message' for c in o.get('content', [])
                   if c.get('type') in ('output_text', 'text'))
    u = d.get('usage') or {}
    rt = (u.get('output_tokens_details') or {}).get('reasoning_tokens') or 0
    stop = d.get('status') if d.get('status') != 'incomplete' else 'incomplete:' + str((d.get('incomplete_details') or {}).get('reason'))
    refusal = any(c.get('type') == 'refusal' for o in d.get('output', []) if o.get('type') == 'message' for c in o.get('content', []))
    return dict(text=text, stop=('refusal' if refusal else stop), served_model=d.get('model'), n_thinking=int(rt > 0), reasoning_tokens=rt,
                usage=dict(input_tokens=u.get('input_tokens'), output_tokens=u.get('output_tokens'),
                           cache_read_input_tokens=(u.get('input_tokens_details') or {}).get('cached_tokens')))


def call_gemini(model, prompt, cap):
    s = SETTINGS[model]
    gen = {'maxOutputTokens': cap + REASON_ALLOW}
    if s.get('thinking'):
        gen['thinkingConfig'] = s['thinking']
    body = {'systemInstruction': {'parts': [{'text': SYS}]}, 'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'generationConfig': gen}
    d = post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', body, {'x-goog-api-key': os.environ['GEMINI_API_KEY']})
    cands = d.get('candidates') or []
    parts = (cands[0].get('content') or {}).get('parts', []) if cands else []
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    u = d.get('usageMetadata') or {}
    stop = cands[0].get('finishReason') if cands else 'blocked:' + str((d.get('promptFeedback') or {}).get('blockReason'))
    th = u.get('thoughtsTokenCount') or 0
    return dict(text=text, stop=stop, served_model=d.get('modelVersion'), n_thinking=int(th > 0), reasoning_tokens=th,
                usage=dict(input_tokens=u.get('promptTokenCount'), output_tokens=(u.get('candidatesTokenCount') or 0) + th,
                           cache_read_input_tokens=u.get('cachedContentTokenCount')))


def one(model, j):
    fn = call_openai if model.startswith('gpt') else call_gemini
    for attempt in range(8):
        try:
            r = fn(model, j['prompt'], MAXTOK[j['study']])
            return dict(job_id=j['job_id'], model=model, ok=True, **r)
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf8', 'replace')[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(min(90, 2 ** attempt + random.random() * 3)); continue
            return dict(job_id=j['job_id'], model=model, ok=False, error=f'HTTP {e.code}: {body}')
        except Exception as e:
            if attempt < 7:
                time.sleep(min(60, 2 ** attempt)); continue
            return dict(job_id=j['job_id'], model=model, ok=False, error=repr(e)[:300])


def main():
    model, jobs_path, out_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != 'all' else None
    conc = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    jobs = [json.loads(l) for l in open(jobs_path, encoding='utf8')]
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['job_id'] for l in open(out_path, encoding='utf8') if json.loads(l).get('ok')}
    todo = [j for j in jobs if j['job_id'] not in done][:limit]
    print(f'{model} {os.path.basename(jobs_path)}: {len(jobs)} jobs, {len(done)} done, {len(todo)} to run', flush=True)
    lock = threading.Lock(); n = [0, 0]
    with open(out_path, 'a', encoding='utf8') as f, ThreadPoolExecutor(conc) as ex:
        for r in ex.map(lambda j: one(model, j), todo):
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
                n[0] += 1; n[1] += (not r['ok'])
                if n[0] % 200 == 0:
                    print(f'  {n[0]}/{len(todo)} errors {n[1]}', flush=True)
    print(f'{model} {os.path.basename(jobs_path)}: finished {n[0]}, errors {n[1]}', flush=True)


if __name__ == '__main__':
    main()
