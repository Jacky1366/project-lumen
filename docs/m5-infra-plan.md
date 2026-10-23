# M5 量測基礎設施計畫（只提計畫，未實作；2026-10-23）

目的：之後一晚依序跑多個小規模訓練試點（每個約 1000 步），每個試點自動產生可比較的量測。
評估一律用 Distilled（Jacky 2026-10-23，`docs/m5-plan.md` 10.2）；Base 只用於最後的候選版本。

## 0. 目前的實測數字（估時依據）

| 項目 | 實測 | 來源 |
|---|---|---|
| 訓練 | 2000 步 5,381 秒 → 約 2.7 秒／步；VRAM 峰值 10,789 MiB、RAM 峰值 27,009 MiB | `eval\stage5.json`（v0） |
| 評估生成（Distilled＋LoRA，不掛參考圖） | 100 張 483 秒（含 ComfyUI 啟動、複製 checkpoint）→ 約 4.8 秒／張；載入後 4.6 秒／張 | `eval\v0eval\generate_summary.json`、D1 |
| 評分（CPU：InsightFace＋CLIP＋與訓練圖比對） | 100 張約 4.5 分鐘 → 約 2.2 秒／張（含載入模型、訓練圖向量） | v0_eval |
| checkpoint 大小 | rank 16：76.7 MiB／個 | v0 |

## 1. 每個 checkpoint 自動評估與相似度曲線

- **時機**：訓練結束後一次評估全部 checkpoint（不在訓練中途評估：12 GB VRAM 不能同時載入訓練與生成，規則 5）。
- **改動**
  - `scripts/lumen/eval_lora.py`
    - 評估組的 `checkpoints` 可寫 `all`（讀 `stage5.json` 的全部 checkpoint，依步數排序）
    - 新增 `--lora-dir`／`--pilot <名稱>`：指向試點的 LoRA 資料夾，輸出到 `pilots\<名稱>\eval\`
    - 不掛 LoRA 的對照每個評估組只生成一次（第一次跑時存檔，之後的試點沿用並比對設定一致）
    - 新增輸出 `curve.json`（每個 checkpoint：整體與各角度的 Ref1 相似度平均、中位數、標準差、品質關卡通過率、
      角度正確率、年齡平均、ref2_lean 比例、死背率、Black Hole 最大占比）與 `curve.html`
      （內嵌 SVG 折線圖：橫軸步數、每個角度一條線＋整體；不需要另外安裝套件）
  - `configs/pipeline.yaml`：`evaluation.sets.pilot`（見第 2 節）、`evaluation.curve`（要畫的指標清單）
- **每個試點的評估時間**（4 個 checkpoint：250／500／750／1000 × 40 張 = 160 張）：
  生成約 13 分鐘＋ComfyUI 啟動約 2 分鐘＋評分約 6 分鐘 ≈ **21 分鐘**

## 2. 評估集加大到 40 張

| 方案 | 每個 checkpoint 張數 | 生成＋評分時間（每個 checkpoint） | 優點 | 缺點 |
|---|---|---|---|---|
| A：20 題 × 2 seed | 40 | 約 3.1＋1.5 分鐘 | 題目多樣（場景、服裝、表情）；正面可加到 8 題 16 張 | 每題只有 2 個 seed，看不出單題的 seed 雜訊 |
| B：10 題 × 4 seed | 40 | 同上 | 沿用現有 `v0_eval` 10 題，可直接和 v0 結果對照；每題 4 個 seed 可估 seed 雜訊 | 題目少，正面只有 4 題 16 張；容易被單題特性左右 |
| （參考）20 題 × 3 seed | 60 | 約 4.6＋2.2 分鐘 | 兩者兼顧 | 每試點評估約 30 分鐘 |

**建議 A**：`v0_eval` 的 10 題原封不動（同 seed 20261101／20261102，與 v0 結果可直接對照）＋ 10 道新題，
新題偏重正面（正面 4、3/4 左右各 1、側臉左右各 1、低頭 1、回眸 1、另 1 題正面全身），合計正面 8 題 16 張。
新題放在 `configs/pipeline/test_prompts.yaml` 的新 key `v1_eval`（既有 key 唯讀，新組 = 新 key），
建立時同樣自動檢查 forbidden 服裝與 seen／unseen。題目清單另提給 Jacky 確認。

## 3. 新增指標

| 指標 | 定義 | 標示 | 備註 |
|---|---|---|---|
| Black Hole Ranking | 每張生成圖以 ArcFace 找最相似的訓練圖（已有 `nearest_train`），統計各訓練圖被選中的比例 | 任一訓練圖 > 40% → 「模式崩潰」 | 資料集 23 張、角度不均（3/4 左 9 張、正面只有 4 張），正面生成圖天生會集中在 4 張正面訓練圖（每張平均 25%）；建議同時列「各角度內」的排名，標示仍依整體 40% |
| 相似度標準差 | 每個 checkpoint 的 Ref1 相似度標準差（整體＋各角度） | 整體 < 0.03 → 「單一模式」 | 各角度張數少（2～16），角度內的標準差只記錄 |
| 屬性占比過高 | 讀 `dataset\*.txt` 標註，統計服裝、場景、光線、表情、妝容、取景、角度各值的占比 | 服裝任一值 > 門檻 → 警告（門檻待定，建議 20%） | 只警告、不阻止訓練；v0 現況：服裝最高 13%（3/23）、自然妝 91%、半身 70%、3/4 左 39% |

- **改動**：`eval_lora.py` 的 `agg()` 加入標準差與 Black Hole；新增 `scripts/lumen/dataset_check.py`
  （訓練前執行，輸出 `eval\dataset_check.json`；階段 5 開訓前自動呼叫並把警告寫進試點報告）
- **設定**：`configs/pipeline.yaml` 新增
  ```yaml
  evaluation:
    diagnostics:
      black_hole_max_share: 0.40
      sim_std_min: 0.03
      attribute_share_max: {outfit: 0.20}   # 其他屬性只列占比（門檻待 Jacky 決定）
  ```

## 4. 試點排程（每個只比基準多改一項，全部和同一個基準比較）

- **設定檔**：新增 `configs/pilots/<日期>.yaml`
  ```yaml
  base: v0                 # training.v0 的設定
  overrides_all: {steps: 1000, save_every: 250, max_step_saves_to_keep: 4}   # 所有試點（含基準）共同的改動
  eval_set: pilot          # 第 2 節的評估組
  pilots:
    - {name: baseline}                         # 不改任何項
    - {name: lr2e-4, change: {lr: 0.0002}}
    - {name: rank32, change: {rank: 32, alpha: 32}}   # rank 與 alpha 視為同一項（需 Jacky 決定是否允許）
  ```
  程式檢查：每個試點的 `change` 與基準相比只能有 1 項不同（rank／alpha 這類成對參數另列允許清單），否則拒絕開跑。
- **新程式**：`scripts/lumen/pilot_queue.py`（依序：開跑前檢查 → 訓練（獨立程序）→ 評估 → 寫報告）與
  `scripts/run_pilots.ps1`（以 Start-Process 執行整個佇列，log 寫到 `runs\<run>\pilots\logs\`）
  - `s5_train.py` 加 `--pilot <名稱>`：套用 overrides，輸出到 `runs\<run>\pilots\<名稱>\lora\`，資料集共用該 run 的 `dataset\`
  - 開跑前檢查沿用今晚的作法：訓練門檻（VRAM ≥ 10,500、RAM ≥ 20,480）、生成門檻（9,500／18,432），
    不足就等 5 分鐘再查，最多重試 3 次
  - 已完成的試點跳過（可中斷續跑）；輸出不覆蓋
- **比較報告**：`runs\<run>\pilots\report.html`／`report.json`：每個試點的曲線疊在基準上，
  表格列出各 checkpoint 與基準同步數的差（整體、正面、各角度相似度、品質關卡通過率、年齡、Black Hole、標準差）。
  只列數字，不做選擇（判定規則另由 Jacky 事先定）。
- **每個試點的時間**：訓練 1000 步約 45 分鐘（＋載入、快取約 5 分鐘）＋評估約 21 分鐘 ≈ **70 分鐘**；
  一晚 8 小時約 **6 個**（含基準）。

## 5. 預估實作時間

| 工作 | 時間 |
|---|---|
| `eval_lora.py`：`checkpoints: all`、`--pilot`、曲線、Black Hole、標準差、`curve.html` | 2～3 小時 |
| `dataset_check.py`＋階段 5 開訓前呼叫 | 1 小時 |
| `v1_eval` 10 道新題（提案 → Jacky 確認 → 寫入） | 0.5 小時（不含等待確認） |
| `s5_train.py --pilot`、`pilot_queue.py`、`run_pilots.ps1`、比較報告 | 3～4 小時 |
| 冒煙：2 個極小試點（各 40 步、每 20 步存檔、每個 checkpoint 4 張）跑完整佇列 | 約 30 分鐘 |
| `docs/operating.md` 更新 | 0.5 小時 |
| **合計** | **約 8～9 小時**（可分兩段：先做第 1～3 節，再做第 4 節） |

## 6. 需要 Jacky 決定的事項

1. 評估集方案：A（20 × 2，建議）或 B（10 × 4）；新 10 題的角度配比。
2. 屬性占比警告的門檻（服裝建議 20%；場景、光線、表情是否也要警告）。
3. Black Hole 的 40% 是否改為「各角度內」計算（v0 正面只有 4 張訓練圖，整體 40% 不易觸發、各角度內則很容易觸發）。
4. 基準怎麼來：
   - (a) 直接用 v0 的 250～1000 步 checkpoint 重新評估（不用重訓）。已查：v0 設定沒有寫 `lr_scheduler`，
     AI Toolkit 預設為 `constant`（`toolkit/config_modules.py` 第 392 行），所以前 1000 步的設定與 1000 步的訓練相同；
     差別只在隨機性（設定檔沒有固定訓練 seed）；
   - (b) 每晚第一個試點重訓基準（多 70 分鐘），同時可量出「同設定重訓」的雜訊大小（建議第一晚做）。
5. 成對參數（rank／alpha）是否算「一項」。
6. 佇列中某個試點失敗時：整個佇列停止（與目前的停止規則一致），或記錄後跳到下一個。
