#!/usr/bin/env python3
"""Layer-1 probes: thinking-mode behavior + concurrency throughput."""
import json, time, urllib.request, threading, statistics

BASE = "http://127.0.0.1:8002/v1"
MODEL = json.loads(urllib.request.urlopen(BASE + "/models", timeout=10).read())["data"][0]["id"]

def post(payload, timeout=300):
    req = urllib.request.Request(BASE + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

# --- A: thinking mode probe ---
print("=== A. thinking probe ===", flush=True)
q = {"role": "user", "content": "一列火車長 200 公尺，以每秒 20 公尺速度通過一座 600 公尺的橋，需要幾秒？請只給最後答案。"}
for label, extra in [("default", {}),
                     ("thinking=True", {"chat_template_kwargs": {"enable_thinking": True}}),
                     ("thinking=False", {"chat_template_kwargs": {"enable_thinking": False}}),
                     ("reasoning_effort=high", {"reasoning_effort": "high"})]:
    try:
        body, dt = post(dict(model=MODEL, messages=[q], max_tokens=8192, **extra))
        m = body["choices"][0]["message"]
        u = body.get("usage", {})
        print(f"{label:22s} {dt:6.1f}s  completion_tokens={u.get('completion_tokens')}  "
              f"reasoning_chars={len(m.get('reasoning_content') or '')}  "
              f"answer={ (m.get('content') or '')[:60]!r}", flush=True)
    except Exception as e:
        print(f"{label:22s} ERROR: {str(e)[:100]}", flush=True)

# --- B: concurrency throughput ---
print("\n=== B. concurrency throughput (256 output tokens each) ===", flush=True)
PROMPT = [{"role": "user", "content": "Write a detailed essay about the history of computing."}]
def one(results, i):
    body, dt = post(dict(model=MODEL, messages=PROMPT, max_tokens=256, temperature=0.7, seed=i))
    u = body.get("usage", {})
    results.append((dt, u.get("completion_tokens", 0)))

for conc in [1, 2, 4, 8]:
    results = []
    threads = [threading.Thread(target=one, args=(results, i)) for i in range(conc)]
    t0 = time.time()
    [t.start() for t in threads]; [t.join() for t in threads]
    wall = time.time() - t0
    total_tok = sum(t for _, t in results)
    lats = [d for d, _ in results]
    print(f"conc={conc}:  wall={wall:5.1f}s  total_out_tokens={total_tok}  "
          f"agg_throughput={total_tok/wall:6.1f} tok/s  per-req latency median={statistics.median(lats):.1f}s max={max(lats):.1f}s", flush=True)
print("done", flush=True)
