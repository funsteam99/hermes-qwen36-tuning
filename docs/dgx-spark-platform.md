# NVIDIA DGX Spark（GB10）平台部署筆記

在 DGX Spark 上跑 NVFP4 MoE 模型（`nvidia/Qwen3.6-35B-A3B-NVFP4`）的實戰紀錄——
規格、統一記憶體的特性與陷阱、vLLM 部署的踩坑經驗。

## 硬體規格（實機）

| 項目 | 規格 |
|---|---|
| SoC | NVIDIA GB10（Grace Blackwell，`sm_121a`） |
| CPU | 20 核 aarch64（Cortex-X925 ×10 + Cortex-A725 ×10） |
| 記憶體 | **121 GiB 統一記憶體**（CPU/GPU 共用，`nvidia-smi` 顯示 N/A） |
| 儲存 | 1 TB NVMe |
| OS | Ubuntu 24.04 LTS（arm64），kernel 6.17 nvidia |
| 驅動 | 595.71.05（**需要 595+ open kernel module**，見下） |

## 統一記憶體：優勢與代價

**優勢**：模型權重不需要塞進獨立 VRAM——35B MoE + 26 萬 token context 的 KV cache
在 121 GiB 共用池裡輕鬆放下，`--gpu-memory-utilization 0.4` 就夠（還留大半給系統跑
agent 等其他服務）。

**代價**：
1. 頻寬低於獨立 HBM，吞吐天花板明顯（實測本模型單流 ~97 tok/s、
   8 路並發合計 ~240 tok/s，含 MTP 投機解碼）。
2. GB10 沒有資料中心級 tcgen05 FP4 硬體單元，NVFP4 走 weight-only / Marlin 路徑，
   不要期待 B200 等級的 FP4 加速。
3. **洩漏陷阱**（最重要，見下節）。

## ⚠️ 統一記憶體洩漏：不要 `docker rm -f` 運行中的 vLLM

對運行中的 vLLM 容器 `docker rm -f`（或任何 CUDA crash）會 SIGKILL CUDA context，
**洩漏數十 GB 統一記憶體**，且沒有任何 process 持有它（nvidia-smi 上看不到）。
`docker stop` 預設 10 秒逾時也不夠——vLLM 來不及做 CUDA cleanup 一樣被 SIGKILL。

**正確做法**：
```bash
docker stop -t 60 <container>       # 給足 CUDA cleanup 時間
```

**已經洩漏了？免重開機回收**：
```bash
sudo systemctl stop gdm nvidia-persistenced
sudo rmmod nvidia_drm nvidia_uvm nvidia_modeset nvidia
sudo modprobe nvidia nvidia_uvm nvidia_modeset nvidia_drm
sudo systemctl start nvidia-persistenced gdm    # 停 gdm 會中斷實體桌面
grep MemAvailable /proc/meminfo                 # 驗證回收
```

**測試新配置時先用 `--restart no`**——crash loop 的容器如果掛著
`--restart unless-stopped`，每次重啟都多漏一點，記憶體會螺旋式下降。

## vLLM 選擇：用 nightly，不要用 NGC stable

NGC stable image（`nvcr.io/nvidia/vllm:26.03-py3`）的 NVFP4/MoE kernel 是為 sm120 編譯的，
在 sm_121 上**運行時崩潰**：decode 階段 `CUDA error: an illegal instruction`、
vision tower `conv3d ... unable to find an engine`。手動 patch loader（modelopt.py /
qwen3_5.py / utils.py 三連 patch）只能修載入期錯誤，修不了這些 runtime kernel crash。

`vllm/vllm-openai:nightly` 有原生 sm_121 支援，零 patch。環境變數加：
```
-e CUTE_DSL_ARCH=sm_121a -e FLASHINFER_DISABLE_VERSION_CHECK=1
```

驅動要 `nvidia-dkms-595-open`（595+ open kernel module）——解鎖 sm_121a 的
CUDA-graph capture 和 NVFP4。

## vLLM 參數的隱藏相依關係（Qwen3.6 NVFP4）

這些參數**不是獨立可調的**，錯一個就起不來或行為異常：

| 參數 | 相依關係 |
|---|---|
| `--enable-prefix-caching` | 對這個 hybrid 模型會強制 Mamba cache align mode → **必須 `--max-num-batched-tokens ≥ ~2096`**（建議 8192），否則啟動即死：`AssertionError: block_size (2096) must be <= max_num_batched_tokens` |
| `--speculative-config`（MTP） | **必須 `--max-num-seqs 4`**，否則 spec scheduler 算出負的 token budget。代價：並發上限 4（低延遲取向，搭配 gpu-mem 0.4） |
| 高並發替代方案 | 拿掉 spec-config 和 max-num-seqs 限制，改 `--gpu-memory-utilization 0.8` |
| `--tool-call-parser` | 用 **`qwen3_xml`**，不要用 `qwen3_coder`——後者在長輸入+工具呼叫時會無限輸出 `!!!!` |

完整可用的啟動指令見 [README](../README.md#環境)。

## 適合的工作負載定位

以本機經驗，DGX Spark 適合：**單用戶低延遲 agent 服務**（本 repo 的 Hermes 場景）、
長 context 應用（262k token 放得下）、多服務共存（agent + 推論同機）。
不適合：高並發 serving、需要極致吞吐的批次推論。
