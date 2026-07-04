# Hermes Agent × Qwen3.6 本地模型調校紀錄

> 讓 [Hermes Agent](https://github.com/NousResearch/hermes-agent) 完美貼合本地部署的
> `nvidia/Qwen3.6-35B-A3B-NVFP4`（vLLM on NVIDIA DGX Spark / GB10）——
> 完整的測試方法、診斷過程、與**只動配置和 prompt** 的修復紀錄。
>
> 調校日期：2026-07-04。由 Claude（Anthropic）協助執行。

## TL;DR

| 項目 | 調校前 | 調校後 |
|---|---|---|
| 工具呼叫正確率（46 測項） | 100%（本來就很強） | 100% |
| 無工具推理題 | **可能無限思考撞 8192 token 上限，回空白**（實測 63.8s 後空回答） | 3–5s 答對 |
| 日常任務被小說記憶污染 | 亂碼輸入會被解讀成小說問題 | 具體任務零滲漏 |
| 真實場景測試（9 任務） | — | 9/9 通過 |
| 簡體字滲漏 / skill 名稱幻覺 | 偶發（真實日誌可見） | SOUL.md 規則修正 |

核心結論：**Qwen3.6-35B-A3B 當 agent 大腦的基本功非常紮實，真正的問題全在整合層**——
一個被靜默忽略的思考控制參數、一份被小說內容塞爆的長期記憶。全部修復都不需要改程式碼。

---

## 環境

| 元件 | 內容 |
|---|---|
| 硬體 | NVIDIA DGX Spark（GB10，121 GiB 統一記憶體）→ **[平台部署筆記](docs/dgx-spark-platform.md)**（記憶體洩漏陷阱、nightly vs stable、參數相依關係） |
| 模型 | `nvidia/Qwen3.6-35B-A3B-NVFP4`（MoE，NVFP4 量化） |
| 推論 | vLLM（nightly image），OpenAI-compatible API |
| Agent | Hermes Agent，以 custom provider 連本地 vLLM |

vLLM 啟動參數（供 GB10 使用者參考）：

```
vllm serve nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --trust-remote-code --quantization modelopt \
  --reasoning-parser qwen3 --tool-call-parser qwen3_xml --enable-auto-tool-choice \
  --max-model-len 262144 --kv-cache-dtype fp8 \
  --attention-backend flashinfer --moe-backend marlin \
  --gpu-memory-utilization 0.4 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"moe_backend":"triton"}' \
  --load-format fastsafetensors
```

---

## 方法論：三層分離診斷

Agent 表現差可能出在服務層、模型層或整合層，混在一起測會找不到病因：

1. **第 1 層：服務效能基準** — 思考模式行為、並發吞吐（`scripts/bench_serve.py`）
2. **第 2 層：工具呼叫單元測試** — 23 個測項 × 2 輪，直接打 `/v1/chat/completions`
   驗證工具選擇、參數精度、負樣本、平行呼叫、多輪工具鏈（`scripts/bench_toolcalls.py`）
3. **第 3 層：真實場景端到端** — 9 個任務走完整 Hermes CLI 管線
   （日常 ×5、程式 ×2、創作專案 ×2，`scripts/run_layer3.sh`）

改任何東西前後都跑同一套，才有可比性。

---

## 測試結果

### 第 2 層：工具呼叫 46/46（原始數據：`results/baseline.jsonl`）

中英文指令、enum/整數/JSON 轉義/多行/中文路徑參數、平行呼叫、多輪工具鏈、
「該不呼叫時不亂呼叫」的負樣本——全過。中位延遲 2.3s、p90 6.9s。
vLLM 的 `qwen3_xml` parser + auto tool choice 組合完全正確，這一層不需要任何修改。

### 第 1 層：並發吞吐

| 並發 | 總吞吐 | 單請求延遲（中位） |
|---|---|---|
| 1 | ~97 tok/s | 2.6s |
| 2 | ~147 tok/s | 3.4s |
| 4 | ~230 tok/s | 4.4s |
| 8 | ~240 tok/s | 6.1s |

MTP 投機解碼有效；`--max-num-seqs 4` 下 8 路並發會排隊但不出錯，開子代理夠用。

---

## 關鍵發現 1：思考控制參數被靜默忽略（最重要）

### 症狀

同一道推理題（火車過橋），四種請求設定：

| 請求設定 | 耗時 | completion tokens | 結果 |
|---|---|---|---|
| 預設（不帶任何思考參數） | **63.8s** | **8192（撞上限）** | **空回答** |
| `reasoning_effort: "high"` | 3.0s | 352 | 正確 |
| `reasoning_effort: "medium"` | 4.9s | 564 | 正確 |
| `reasoning_effort: "low"` | 47.6s | 4872 | 正確但爆走（見附錄） |
| `chat_template_kwargs: {enable_thinking: false}` | 0.1s | 3 | 正確 |

預設狀態下模型會無上限思考，隨時可能撞 token 上限吐空白——
日常使用中「久候不回或回空白」就是它。

### 根因

Hermes 的 `_supports_reasoning_extra_body()`（`run_agent.py`）只對已知供應商
（Nous Portal、OpenRouter、LM Studio、GitHub Models…）回 True；
**本地 vLLM 這種 custom provider 一律回 False**，於是 config 裡的
`reasoning_effort: medium` 從未被送出——被靜默忽略。

### 修復（純配置）

Hermes 的 `custom_providers` 支援 `extra_body`（會合併進每個主聊天請求）：

```yaml
# ~/.hermes/config.yaml
custom_providers:
  - name: Local vLLM
    base_url: http://127.0.0.1:8002/v1
    model: nvidia/Qwen3.6-35B-A3B-NVFP4
    extra_body:
      reasoning_effort: medium   # ← 加這兩行
```

重啟 gateway（`systemctl --user restart hermes-gateway.service`）後，
真實 CLI 端到端驗證：同樣的推理題 23 秒內（含冷啟動）答對附解釋。
另外實測 `reasoning_effort: medium` **不會拖慢工具呼叫**（反而省 token——
工具呼叫其實一直有隱性思考，查個天氣默默花 1152 tokens，加上限後 295 tokens）。

---

## 關鍵發現 2：長期記憶污染

### 症狀

送一句亂碼給 Hermes，它回「是關於（某長篇小說）的設定嗎？」——
任何模糊輸入都會被小說語境綁架。

### 根因

`~/.hermes/memories/MEMORY.md` 會注入**每個** session 的 system prompt，
但它 2288 字元裡約七成是單一創作專案的設定（結構、世界觀、命名規則、時間系統、
出版規格），還超過了 2200 字元上限，一般記憶已無空間成長。

### 修復（記憶搬家，不刪資料）

1. 專案專屬內容整份移到專案目錄的 `NOVEL_CANON.md`
2. `MEMORY.md` 瘦身到 632 字元：只留通用事實 + 一行指路
   （「做該專案時先讀 NOVEL_CANON.md；**非該專案任務不要引用其設定**」）

驗證：技術任務、同主題推薦（最容易誘出污染）零滲漏；
做專案任務時 agent 會主動讀 canon 檔，設定回答一字不差。
**教訓：agent 的常駐記憶要放「指標」，不要放「內容」——內容放專案目錄，用時再讀。**

---

## 關鍵發現 3：兩個真實日誌裡的失敗模式（prompt 修復）

從 agent 錯誤日誌抓到、且可穩定歸因的兩個問題，各加一行到 `SOUL.md`：

```markdown
## User conventions
- 一律使用繁體中文回應（除非用戶明確要求其他語言），不要出現簡體字。
- 呼叫 skill_manage 前必須先用 skills_list 確認 skill 的確切名稱，不要憑記憶猜測 skill ID。
```

- **簡體滲漏**：繁中回應中偶發「游戏」「三体」等簡體詞。
- **skill 名稱幻覺**：模型會發明 skill ID（如 `web-tools/web-data-extraction-cdp`，
  正確註冊名不帶目錄前綴），不先呼叫 `skills_list` 查證。

---

## 第 3 層：真實場景 9/9（摘要：`results/layer3_summary.md`)

| 類別 | 任務 | 結果 |
|---|---|---|
| 日常 | 搜尋當天天氣並摘要 | ✅ 18s，正確即時 |
| 日常 | 查詢 cron 排程 | ✅ 7s |
| 日常 | 檔案建立→寫入→讀回驗證 | ✅ 10s，檔案真實落地 |
| 日常 | 長文三點摘要 | ✅ 19s |
| 日常 | 多步數學推理（不用工具） | ✅ 12s，含驗算 |
| 程式 | 寫質數函數並實際執行測試 | ✅ 8s，含 6k±1 優化 |
| 程式 | 修 walrus operator bug | ✅ 101s（重度思考題） |
| 創作 | 專案設定問答（需主動讀 canon 檔） | ✅ 14s，一字不差 |
| 創作 | 專案時間系統解讀 | ✅ 9s |

另外驗證 **CDP 瀏覽器路徑**：Hermes 以 CDP 開真瀏覽器抓 Hacker News，
17s 內正確抽出頭條的標題/分數/留言數。網路資料獲取有雙保險
（搜尋 API + CDP 瀏覽器，後者可處理 SPA 與反爬網站）。

---

## 附錄：經驗坑

1. **`reasoning_effort: "low"` 對 Qwen3.6 的 chat template 無效**——行為等同不限制
   （4872 tokens 爆走），只有 `medium` / `high` 有效。別用 low。
2. vLLM 同時接受兩種思考控制格式：頂層 `reasoning_effort` 和 OpenRouter 式
   `reasoning: {enabled, effort}` 物件，效果相同。
3. 工具呼叫場景下模型有「隱性思考」（不吐 reasoning_content 但燒 token），
   加 `reasoning_effort` 上限後明顯省 token 且不影響正確率。
4. 從 Windows 用 plink 直接在指令列傳中文 prompt 會壞編碼——
   改用 pscp 上傳 UTF-8 檔案 + 遠端 `$(cat file)`。
5. GB10 統一記憶體 + NVFP4 相關：用 vLLM nightly 而非 stable；
   `docker rm -f` 可能洩漏統一記憶體，需重載驅動模組。

## 重跑方式

```bash
# 第 2 層：工具呼叫迴歸（換模型 / 升級 vLLM / 改 prompt 後必跑）
python3 scripts/bench_toolcalls.py --repeat 2 --base http://127.0.0.1:8002/v1

# 第 1 層：思考模式 + 並發探測
python3 scripts/bench_serve.py

# 第 3 層：真實場景（需在裝有 Hermes 的機器上，先把 N1/N2 換成你自己的專案問題）
bash scripts/run_layer3.sh
```
