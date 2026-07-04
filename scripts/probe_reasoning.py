# -*- coding: utf-8 -*-
"""Probe how vLLM handles the reasoning field formats Hermes might send."""
import json, time, urllib.request, urllib.error

BASE = 'http://127.0.0.1:8002/v1'
MODEL = 'nvidia/Qwen3.6-35B-A3B-NVFP4'
q = {'role': 'user', 'content': '一列火車長 200 公尺，以每秒 20 公尺速度通過 600 公尺的橋，需要幾秒？只給答案。'}
tests = [
    ('openrouter reasoning obj', {'reasoning': {'enabled': True, 'effort': 'medium'}}),
    ('reasoning_effort=medium', {'reasoning_effort': 'medium'}),
    ('reasoning_effort=low', {'reasoning_effort': 'low'}),
    ('ctk enable_thinking=False', {'chat_template_kwargs': {'enable_thinking': False}}),
]
for label, extra in tests:
    payload = dict(model=MODEL, messages=[q], max_tokens=8192, **extra)
    t0 = time.time()
    try:
        req = urllib.request.Request(BASE + '/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        body = json.loads(urllib.request.urlopen(req, timeout=300).read())
        m = body['choices'][0]['message']; u = body.get('usage', {})
        print(f"{label:28s} {time.time()-t0:6.1f}s tokens={u.get('completion_tokens')} "
              f"answer={(m.get('content') or '')[:40]!r}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{label:28s} HTTP {e.code}: {e.read()[:200]}", flush=True)
