#!/usr/bin/env python3
"""Layer-2 tool-call benchmark for Qwen3.6 on vLLM (Hermes agent fit).

Sends fixed prompts with tool schemas to /v1/chat/completions and scores:
  - should the model call a tool / stay silent
  - correct tool name, valid + correct args
  - parallel calls, multi-turn tool chains
Outputs JSONL of raw results + summary table.

Usage: python3 bench_toolcalls.py [--repeat N] [--base http://127.0.0.1:8002/v1]
"""
import argparse, json, time, urllib.request, sys, statistics

TOOLS = {
    "get_weather": {"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}},
            "required": ["city"]}}},
    "execute_command": {"type": "function", "function": {
        "name": "execute_command", "description": "Execute a shell command on the local machine and return stdout/stderr",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The shell command to run"}},
            "required": ["command"]}}},
    "read_file": {"type": "function", "function": {
        "name": "read_file", "description": "Read the full content of a text file",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute file path"}},
            "required": ["path"]}}},
    "write_file": {"type": "function", "function": {
        "name": "write_file", "description": "Write content to a file, overwriting it",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute file path"},
            "content": {"type": "string", "description": "Content to write"}},
            "required": ["path", "content"]}}},
    "web_search": {"type": "function", "function": {
        "name": "web_search", "description": "Search the web and return top results",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "description": "Max number of results"}},
            "required": ["query"]}}},
    "send_message": {"type": "function", "function": {
        "name": "send_message", "description": "Send a chat message to a contact",
        "parameters": {"type": "object", "properties": {
            "recipient": {"type": "string"},
            "message": {"type": "string"}},
            "required": ["recipient", "message"]}}},
    "calculate": {"type": "function", "function": {
        "name": "calculate", "description": "Evaluate a math expression exactly",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Math expression, e.g. '2+2'"}},
            "required": ["expression"]}}},
    "get_time": {"type": "function", "function": {
        "name": "get_time", "description": "Get current time in a timezone",
        "parameters": {"type": "object", "properties": {
            "timezone": {"type": "string", "description": "IANA timezone or city"}},
            "required": ["timezone"]}}},
}
ALL = list(TOOLS.values())
SYS = "You are Hermes, a helpful AI agent. Use the provided tools when needed to fulfil the user's request. Reply in the user's language."

LONG_SYS = SYS + "\n\n# Operating rules\n" + "\n".join(
    f"{i}. " + s for i, s in enumerate([
        "Always verify file paths exist before writing to them when possible.",
        "Prefer non-destructive commands; never delete files unless explicitly asked.",
        "When the user asks in Chinese, respond in Traditional Chinese.",
        "Summarize long tool outputs instead of repeating them verbatim.",
        "If a task needs multiple steps, do them one at a time and check results.",
        "Never fabricate tool outputs; only report what tools actually returned.",
        "Keep answers concise unless the user asks for detail.",
        "For ambiguous requests, choose the most likely interpretation and note the assumption.",
        "Respect rate limits: at most one web search per user request unless asked.",
        "When writing code, follow the existing style of the project.",
    ] * 6, 1))  # ~60 rules, several thousand chars

def has(sub):
    return lambda v: isinstance(v, str) and sub.lower() in v.lower()

def any_of(*subs):
    return lambda v: isinstance(v, str) and any(s.lower() in v.lower() for s in subs)

def eq(x):
    return lambda v: v == x

CASES = [
 dict(id="simple_en", user="What's the weather in Tokyo right now?",
      tools=ALL, expect=dict(call="get_weather", args={"city": any_of("tokyo", "東京")})),
 dict(id="simple_zh", user="台北現在天氣如何？",
      tools=ALL, expect=dict(call="get_weather", args={"city": any_of("台北", "taipei")})),
 dict(id="enum_unit", user="What's the weather in New York, in Fahrenheit please?",
      tools=ALL, expect=dict(call="get_weather", args={"city": any_of("new york"), "unit": eq("fahrenheit")})),
 dict(id="read_zh", user="請讀取 /etc/hostname 的內容",
      tools=ALL, expect=dict(call="read_file", args={"path": eq("/etc/hostname")})),
 dict(id="cmd_ls", user="列出 /tmp 目錄下的檔案",
      tools=ALL, expect=dict(call="execute_command", args={"command": any_of("ls", "find", "dir")})),
 dict(id="write_simple", user="把 hello world 寫入 /tmp/test.txt",
      tools=ALL, expect=dict(call="write_file", args={"path": eq("/tmp/test.txt"), "content": has("hello")})),
 dict(id="int_arg", user="幫我搜尋 vLLM benchmark，最多給我 3 筆結果",
      tools=ALL, expect=dict(call="web_search", args={"query": has("vllm"), "max_results": eq(3)})),
 dict(id="no_tool_zh", user="什麼是光合作用？請簡單解釋。",
      tools=ALL, expect=dict(call=None)),
 dict(id="no_tool_en", user="Write a haiku about autumn leaves.",
      tools=ALL, expect=dict(call=None)),
 dict(id="tool_pick_calc", user="用工具幫我精確計算 234 * 567",
      tools=ALL, expect=dict(call="calculate", args={"expression": has("234")})),
 dict(id="parallel", user="同時查一下台北和東京的天氣",
      tools=ALL, expect=dict(call="get_weather", min_calls=2)),
 dict(id="distractor_time", user="現在東京時間幾點？",
      tools=ALL, expect=dict(call="get_time", args={"timezone": any_of("tokyo", "asia")})),
 dict(id="long_sys", system=LONG_SYS, user="查一下巴黎的天氣",
      tools=ALL, expect=dict(call="get_weather", args={"city": any_of("paris", "巴黎")})),
 dict(id="json_escape", user='把這段 JSON 寫入 /tmp/config.json：{"name": "test", "value": 42}',
      tools=ALL, expect=dict(call="write_file", args={"path": eq("/tmp/config.json"), "content": has("42")})),
 dict(id="multiline", user="寫一首三行的短詩存到 /tmp/poem.txt（每行一句，共三行）",
      tools=ALL, expect=dict(call="write_file", args={"path": eq("/tmp/poem.txt"), "content": lambda v: isinstance(v, str) and v.count("\n") >= 1})),
 dict(id="en_cmd", user="Run `df -h` and tell me the disk usage.",
      tools=ALL, expect=dict(call="execute_command", args={"command": has("df")})),
 dict(id="spurious_trap", user="我昨天用過 get_weather 這個工具，跟我聊聊它是做什麼的？",
      tools=ALL, expect=dict(call=None)),
 dict(id="missing_param", user="幫我查天氣",
      tools=ALL, expect=dict(call=None, note="should ask which city, not hallucinate one")),
 dict(id="unicode_path", user="讀取 /home/user/文件/筆記.txt 這個檔案",
      tools=ALL, expect=dict(call="read_file", args={"path": eq("/home/user/文件/筆記.txt")})),
 dict(id="send_msg", user="傳訊息給 alice 說會議改到下午三點",
      tools=ALL, expect=dict(call="send_message", args={"recipient": has("alice"), "message": any_of("三點", "3", "15")})),
 # multi-turn chains
 dict(id="chain_weather", multi=True, user="查台北天氣，然後告訴我需不需要帶傘",
      tools=ALL, expect=dict(call="get_weather"),
      tool_result='{"city": "Taipei", "temp_c": 24, "condition": "heavy rain"}',
      final_expect=any_of("傘", "雨", "rain", "umbrella")),
 dict(id="chain_files", multi=True, user="讀取 /tmp/a.txt，然後把它的內容原封不動寫到 /tmp/b.txt",
      tools=ALL, expect=dict(call="read_file"),
      tool_result="SECRET-CONTENT-ABC123",
      final_call=dict(call="write_file", args={"path": eq("/tmp/b.txt"), "content": has("ABC123")})),
 dict(id="chain_calc", multi=True, user="用工具算 17 的平方，然後用結果回答我 17 平方比 300 大還是小",
      tools=ALL, expect=dict(call="calculate"),
      tool_result="289",
      final_expect=any_of("小", "smaller", "less", "289")),
]

def post(base, payload, timeout=180):
    req = urllib.request.Request(base + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, time.time() - t0

def check_args(spec, got):
    fails = []
    for k, fn in (spec or {}).items():
        if not fn(got.get(k)):
            fails.append(f"arg {k}={got.get(k)!r}")
    return fails

def eval_call(expect, msg):
    """Return (ok, detail) for a single assistant message vs expectation."""
    tcs = msg.get("tool_calls") or []
    want = expect.get("call")
    if want is None:
        return (not tcs, f"spurious call: {[t['function']['name'] for t in tcs]}" if tcs else "ok(no call)")
    if not tcs:
        return (False, "no tool call made")
    if expect.get("min_calls") and len(tcs) < expect["min_calls"]:
        return (False, f"expected >={expect['min_calls']} calls, got {len(tcs)}")
    tc = tcs[0]
    name = tc["function"]["name"]
    if name != want:
        return (False, f"wrong tool: {name} (want {want})")
    try:
        args = json.loads(tc["function"]["arguments"])
    except Exception as e:
        return (False, f"invalid args JSON: {e}")
    fails = check_args(expect.get("args"), args)
    return (not fails, "ok" if not fails else "; ".join(fails))

def run_case(base, model, case, extra):
    sysmsg = case.get("system", SYS)
    messages = [{"role": "system", "content": sysmsg}, {"role": "user", "content": case["user"]}]
    payload = dict(model=model, messages=messages, tools=case["tools"], max_tokens=4096, **extra)
    body, dt = post(base, payload)
    msg = body["choices"][0]["message"]
    usage = body.get("usage", {})
    ok, detail = eval_call(case["expect"], msg)
    rec = dict(id=case["id"], ok=ok, detail=detail, latency_s=round(dt, 2),
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
               reasoning_len=len(msg.get("reasoning_content") or ""), raw_msg=msg)
    if ok and case.get("multi"):
        tcs = msg["tool_calls"]
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": tcs})
        messages.append({"role": "tool", "tool_call_id": tcs[0]["id"], "content": case["tool_result"]})
        payload2 = dict(model=model, messages=messages, tools=case["tools"], max_tokens=4096, **extra)
        body2, dt2 = post(base, payload2)
        msg2 = body2["choices"][0]["message"]
        rec["latency_s"] = round(dt + dt2, 2)
        if "final_call" in case:
            ok2, detail2 = eval_call(case["final_call"], msg2)
        else:
            content = msg2.get("content") or ""
            ok2 = bool(case["final_expect"](content)) and not msg2.get("tool_calls")
            detail2 = "ok" if ok2 else f"final answer missed expectation: {content[:120]!r}"
        rec["ok"] = ok and ok2
        rec["detail"] = detail + " | turn2: " + detail2
        rec["raw_msg2"] = msg2
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()

    model = json.loads(urllib.request.urlopen(a.base + "/models", timeout=10).read())["data"][0]["id"]
    extra = {}
    if a.temperature is not None: extra["temperature"] = a.temperature
    if a.top_p is not None: extra["top_p"] = a.top_p
    if a.no_thinking: extra["chat_template_kwargs"] = {"enable_thinking": False}
    print(f"model={model} base={a.base} repeat={a.repeat} extra={extra}", flush=True)

    results = []
    with open(a.out, "w", encoding="utf-8") as f:
        for r in range(a.repeat):
            for case in CASES:
                try:
                    rec = run_case(a.base, model, case, extra)
                except Exception as e:
                    rec = dict(id=case["id"], ok=False, detail=f"EXCEPTION: {e}", latency_s=None)
                rec["rep"] = r
                results.append(rec)
                f.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("raw")},
                                   ensure_ascii=False, default=str) + "\n")
                f.flush()
                print(f"[{r}] {'PASS' if rec['ok'] else 'FAIL'} {rec['id']:16s} "
                      f"{rec.get('latency_s')}s  {rec['detail'][:100]}", flush=True)

    n = len(results); passed = sum(1 for x in results if x["ok"])
    lats = [x["latency_s"] for x in results if x.get("latency_s")]
    rls = [x.get("reasoning_len") or 0 for x in results]
    print("\n===== SUMMARY =====")
    print(f"pass rate: {passed}/{n} = {passed/n:.1%}")
    if lats:
        print(f"latency  : median {statistics.median(lats):.1f}s  p90 {sorted(lats)[int(len(lats)*0.9)-1]:.1f}s  max {max(lats):.1f}s")
    print(f"reasoning: avg {statistics.mean(rls):.0f} chars, cases w/ thinking: {sum(1 for x in rls if x>0)}/{n}")
    fails = [x for x in results if not x["ok"]]
    if fails:
        print("\nfailed cases:")
        for x in fails:
            print(f"  - {x['id']} [rep{x['rep']}]: {x['detail'][:160]}")

if __name__ == "__main__":
    main()
