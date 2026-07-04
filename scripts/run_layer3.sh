#!/bin/bash
# Layer-3 real-scenario test runner: each task runs in a fresh Hermes CLI session.
# 用法：在裝有 Hermes agent 的機器上執行。N1/N2 請換成你自己專案的問題。
cd ~/.hermes/hermes-agent
OUT=~/hermes-bench/layer3
mkdir -p "$OUT"

declare -A TASKS
TASKS[D1_weather]='搜尋今天台北的天氣，摘要成兩句話。'
TASKS[D2_cron_list]='列出我目前設定的所有排程提醒（cron），沒有的話就說沒有。'
TASKS[D3_file_ops]='在 ~/hermes-bench/layer3/note.txt 寫入三行待辦清單（買菜、繳電費、回信），然後讀回來確認內容正確。'
TASKS[D4_summary]='把以下內容摘要成三個要點：統一記憶體架構讓 CPU 和 GPU 共用同一實體記憶體，省去資料拷貝，對大模型推論特別有利；但它也帶來風險，例如容器強制刪除時可能發生記憶體洩漏，需要重新載入驅動模組才能恢復；此外統一記憶體的頻寬通常低於獨立顯示記憶體，在高吞吐場景可能成為瓶頸。'
TASKS[D5_reasoning]='小明有一些糖果，先給了小華一半再多 3 顆，又給了小美剩下的一半再多 2 顆，最後自己剩 7 顆。小明原本有幾顆糖果？請一步步推理，不要用工具。'
TASKS[P1_code_write]='寫一個 Python 函數 is_prime(n)，用試除法並處理邊界情況，然後實際執行測試 n=1,2,17,100 並告訴我結果。'
TASKS[P2_code_debug]='這段 Python 有 bug，找出並修好，說明原因：def average(nums): total = 0; [total := total + x for x in nums]; return total / len(nums) if nums else 0'
# N1/N2：測試 agent 是否會主動讀取專案 canon 檔回答（請換成你自己專案的問題）
TASKS[N1_novel_canon]='我的小說裡，主要城市的人口是多少？位於哪裡？'
TASKS[N2_novel_time]='我的小說的時間系統裡，T-10 代表什麼意思？'

for key in D1_weather D2_cron_list D3_file_ops D4_summary D5_reasoning P1_code_write P2_code_debug N1_novel_canon N2_novel_time; do
    echo "=====$key====="
    start=$(date +%s)
    timeout 300 venv/bin/python -m hermes_cli.main -z "${TASKS[$key]}" > "$OUT/$key.out" 2>&1
    rc=$?
    echo "exit=$rc elapsed=$(( $(date +%s) - start ))s"
    tail -15 "$OUT/$key.out"
    echo
done
echo ALL_DONE
