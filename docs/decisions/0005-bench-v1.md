# 0005 評估基準 bench_v1 與 #8 的判定規則

- 日期：2026-11-29
- 決定者：Jacky
- issue：#6（評估基準）；用於 #8（v1.0 LoRA）
- 相關：計畫草稿 https://github.com/Jacky1366/project-lumen/issues/6#issuecomment-7264279216 、
  決定 https://github.com/Jacky1366/project-lumen/issues/6#issuecomment-7265962615 ；決定 0004（正典 v1.0）；
  `configs/bench/`；`scripts/lumen/bench.py`；`lumen/bench/`

## 背景

身份標準改成正典 v1.0（決定 0004）後，舊的評估題（對 Ref1）不能直接判定新臉。#6 要一套固定題目與事先寫好的規則，
跑完就能判定 #8 的 v1.0 LoRA 成功或失敗。

## 決定

1. **bench_v1**：正典的 6 個角度 × 3 種表情 = 18 格，每格 6 題，共 108 題；每題固定 1 個 seed；凍結後不改（之後只能開 bench_v2）
2. **判定規則**（`configs/bench/rules_v1.yaml`；生成前 commit，跑完不改）
   - R1 更像：B 場新版被選「比較像」的比例，Wilson 95% 信賴區間下緣 > 50%
   - R2 不更老：C 場新版被選「比較老」的比例，95% 信賴區間下緣 ≤ 50%
   - R3 整體：A 場新版「是且沒標 K」的比例 ≥ 50%
   - R3 正面：正面 18 題「是且沒標 K」的比例 ≥ 50%
   - 成功 ＝ 四條都成立；其他角度分別列出，只報告
   - 理由（Jacky）：R1、R2 比的是 v0.2（舊的 Ref1 臉），v1.0 勝出幾乎是必然，R3 才是真正的門檻
3. **v0.1**：只重算量測（對正典相似度、年齡），不跑 bench_v1、不審核
4. **相似度校正目標**：Jacky 標「是」的圖 90% 通過；同時回報「不是」的圖被擋下的比例
5. **審核頁**：A 場「是不是她」頁面上方固定放一張正典正面圖（臉已定案，判斷對象就是正典）；B、C 場不放

## 實作細節（Claude Code 依決定實作）

- 題目文字用 v0.2 資料集的標註格式，只用觸發詞、不寫頭髮等固定特徵、不掛參考圖；Distilled 生成（同 v0.2 評估的 v02_D）
- 服裝：#13 年輕休閒清單去掉 hoodie（luna.yaml forbidden 有 hood），12 種各用 9 次；場景、光線每格室內 3、戶外 3，
  格內都不重複；景框每格特寫 4、半身 2；不用正典 16 張出現過的（服裝、場景、光線）組合
- 凍結：`configs/bench/bench_v1.yaml`（一題一行）＋ `bench_v1.sha256`；換行固定 LF（`.gitattributes`）
- A 場的正典正面圖：`fb3_F_C_12`（正面唯一的 calm）的臉部裁切；任務 `bench_yes_no_canon_v1`（`configs/review.yaml`）
- A 場不放舊的錨點題（Ref1 時代標過的圖）；10% 重複
- R3 分母：108 題正式題；沒有臉部裁切的題算「不是」
- 計分板：`scripts/lumen/scoreboard.py`（recompute：v0.1、v0.2 的 80 張評估圖依正典重算，只量測、不重新審核；
  build：`L:\LumenData\analysis\scoreboard\scoreboard.html`、`scoreboard.json`）；`scripts/run_bench.ps1` 每輪跑完自動重建
- 資源檢查不足：等 10 分鐘再查 1 次，仍不足就停止（Jacky 2026-11-29；`configs/bench/bench.yaml` 的 preflight_retry）
