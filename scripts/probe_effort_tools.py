# -*- coding: utf-8 -*-
"""Check reasoning_effort=medium impact on tool-call latency/behavior."""
import json, time, urllib.request

BASE = 'http://127.0.0.1:8002/v1'
MODEL = 'nvidia/Qwen3.6-35B-A3B-NVFP4'
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "execute_command", "description": "Execute a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]

cases = [
    ("tool_zh", [{"role": "user", "content": "台北現在天氣如何？"}]),
    ("tool_cmd", [{"role": "user", "content": "列出 /tmp 目錄下的檔案"}]),
    ("chat_simple", [{"role": "user", "content": "嗨，今天過得如何？"}]),
]
for eff_label, extra in [("baseline", {}), ("effort=medium", {"reasoning_effort": "medium"})]:
    for cid, msgs in cases:
        payload = dict(model=MODEL, messages=[{"role": "system", "content": "You are Hermes, a helpful AI agent."}] + msgs,
                       tools=TOOLS, max_tokens=4096, **extra)
        req = urllib.request.Request(BASE + '/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        t0 = time.time()
        body = json.loads(urllib.request.urlopen(req, timeout=300).read())
        m = body['choices'][0]['message']; u = body.get('usage', {})
        tc = m.get('tool_calls') or []
        print(f"{eff_label:14s} {cid:12s} {time.time()-t0:5.1f}s tokens={u.get('completion_tokens'):4d} "
              f"calls={[t['function']['name'] for t in tc]} content={(m.get('content') or '')[:40]!r}", flush=True)
