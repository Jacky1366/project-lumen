# v01_basestr：Base × calm 的 LoRA 強度小試點（計畫；Jacky 2026-11-03，未執行，等 Jacky 確認）

> 狀態：**confirmed**（Jacky 2026-11-03）：判定規則同第 4 節，另加 tie-break（1.3 與 1.5 都有效時選「是」較高者；差距 ≤ 2 張選強度較低者）；S1.0 重新生成；D-orig 20 張（2×2 的圖，不重新生成）放進同一盲測頁當錨點（共 80 張，另記錄與 2×2 那一場的比較）；作為 Lumen Judge 第二次考試（只計 60 張 Base 圖；順序：生成 → v2 重訓 → 通過才凍結 → 封存預測 → 建盲測頁）。設定：`configs\v01_basestr\experiment.yaml`。

## 1. 背景（數字照記錄，不做結論）

2×2（`docs/judge-exam/decision.json`，2026-11-03）：

| 條件 | 是 | 不是 | 不確定 | old | 紋路 | too young |
|---|---|---|---|---|---|---|
| D-orig（2×2 對照） | 50% | 20% | 30% | 85% | 90% | 5% |
| B-calm | 25% | 65% | 10% | 15% | 5% | 10% |

B-calm 的 old 比 D-orig 低 70 個百分點，但「不是」高 45 個百分點；Jacky 的問題：提高 LoRA 強度能否在 Base × calm 下把「是」拉回，同時保持 old 低。

## 2. 條件（只改一個變數：LoRA 強度；規則 8）

| 條件 | LoRA | 模型 | 表情 | 強度 |
|---|---|---|---|---|
| S1.0（對照） | v0.1 ck1750 | Base（`*klein_base`：50 步、cfg 3.5、euler／simple、空白負向） | calm | 1.0 |
| S1.3 | 同上 | 同上 | calm | 1.3 |
| S1.5 | 同上 | 同上 | calm | 1.5 |

- 題目：`age2x2` 的 10 個 calm 題（E01 E03 E05 E07 E10 N02 N04 N05 N06 N07 的 calm 版），seed 20261101、20261102 → 每條件 20 張，共 60 張。
- 不生成不掛 LoRA 的對照。其他設定與 2×2 的 `age2x2_b` 完全相同。

### 2.1 S1.0：沿用 2×2 的 B-calm 圖，還是重新生成？

| | 沿用 2×2 的 B-calm 20 張 | 重新生成 20 張 |
|---|---|---|
| 生成時間 | 0 | 約 20 分鐘 |
| 與 S1.3／S1.5 同一次生成環境 | 否（11-03 12:20 那一次） | 是 |
| 重現性檢查 | 無 | 有：與 2×2 的 B-calm 逐張比對像素 SHA-256（只記錄） |
| 盲測 | 兩種都必須與 S1.3、S1.5 放在**同一個盲測頁重新標記**（2×2 的標記不沿用；12.2：單次判斷是相對的） | 同左 |

**建議重新生成**：多花約 20 分鐘，三個條件在同一次程序中生成；若像素與 2×2 相同，等於沿用並多了一項重現性紀錄；
若不同，就記錄差異（不影響判定）。若 Jacky 選沿用，盲測頁直接讀 `eval\age2x2_b` 的 B-calm 20 張。

## 3. 盲測

- 60 張臉部緊密裁切全部打亂、隱藏條件，只放 Ref1；是／不是／不確定、too young 勾選、備註提示「old、紋路、same」（同 2×2）。
- **不預先勾選**（C 流程暫停）；Lumen Judge 只記錄分數，不影響哪些圖進盲測頁（全部 60 張都進）。
- port 8777（2×2 已停止）；`shuffle_seed` 20261103。
- 待 Jacky 決定（第 6 節）：是否放入 D-orig 20 張當同場錨點。

## 4. 判定規則（提案；Jacky 確認後寫進 `configs\v01_basestr\experiment.yaml`，生成前 commit，跑完不改）

對 S1.3、S1.5 各自判定：

- **有效** ＝ 「是」比例 ≥ 45%（20 張中至少 9 張）**且** old 比例 ≤ 30%（20 張中至多 6 張）。
  - 45% 依 Jacky 提的「D-orig 水準」（2×2 的 D-orig 為 50%，45% = 少 1 張的容許）；30% 為 Jacky 的例子。
  - old = 備註含 old（`common.note_flags`，同 2×2）。
- 兩個強度都有效時，另外列出兩者的數字（不另訂選擇規則；由 Jacky 決定）。
- 另外列出（不影響判定）：
  - 與同場 S1.0 的差（「是」、「不是」、old 的百分點）；
  - 紋路、too young 比例；
  - 估計年齡（平均、最小、最大；< 24 標示，規則 11），Ref1 相似度，角度方向正確率，品質關卡通過率；
  - 依角度組與題目原表情（soft smile／laughing）分列；
  - S1.0 與 2×2 B-calm 的像素比對（若重新生成）；
  - Lumen Judge 的 P(是)（只記錄）。
- 注意（只列出）：每條件 20 張，1 張 = 5 個百分點；同一批圖兩次盲測一致性約 71%（M1b）；2×2 的 D-orig 50% 是另一場盲測的數字。

## 5. 程式、設定與執行

| 項目 | 內容 |
|---|---|
| `configs\pipeline.yaml` | 評估組 `basestr_smoke`（S1.5 × E01calm × seed 20261101、S1.3 × N05calm × seed 20261101，各 1 張；smoke_gate 同 `age2x2_b_smoke`；若評估組只能有一個強度，則拆成兩個 1 張的冒煙組）、`basestr_s10`、`basestr_s13`、`basestr_s15`（`prompt_ids` = 10 個 calm 題；`lora_strength` 覆蓋；`generation: *klein_base`、`unet_check: *klein_base_check`；`include_base: false`） |
| `configs\v01_basestr\experiment.yaml` | 條件、對照 S1.0、盲測設定、第 4 節判定規則、`status` |
| `scripts\lumen\v01_age2x2.py` | 擴充成可讀不同 experiment（`--experiment`），條件可用「評估組」或「評估組＋後綴」；或另寫 `v01_basestr.py`（較少改既有程式，約 100 行，重用 2×2 的函式）。**建議另寫**，不改已跑完的 2×2 程式 |
| 執行 | `run_v01_train_eval.ps1 -EvalOnly -Smoke basestr_smoke -Full basestr_s15` → `-Smoke ... -Full basestr_s13` → `basestr_s10`（各自獨立程序、開跑前 VRAM／RAM 檢查、`watch_job --once`）→ 盲測頁 → 停下等 Jacky 盲測 |

## 6. 需要 Jacky 決定

1. 判定規則：「是」≥ 45% 且 old ≤ 30%（第 4 節）是否照此定案？
2. S1.0：重新生成（建議）或沿用 2×2 的 B-calm？
3. 盲測頁是否加入 D-orig 20 張當同場錨點（80 張；判定不變，只多列「同場 D-orig」的數字）？
4. 若要把 v01_basestr 作為 Lumen Judge 第二次考試（評審沒看過的條件：LoRA 強度 1.3／1.5），重訓的評審必須在建盲測頁前凍結並封存預測（見 `docs/judge-plan.md` 15.3）。

## 7. 預估時間與資源

| 步驟 | 張數 | 估計 | 依據 |
|---|---|---|---|
| 冒煙 | 2 | 約 4 分鐘 | `age2x2_b_smoke` |
| 正式（3 條件） | 60 | 約 60 分鐘（沿用 S1.0 則約 40 分鐘） | `age2x2_b` 40 張約 38 分鐘（含載入） |
| CPU 評分 | 62 | 約 5 分鐘 | |

- 開跑前檢查：VRAM ≥ 10,500 MiB、RAM ≥ 20,480 MiB（`training.preflight`，不足就停，不降低門檻、不關程式）。
  2×2 的 Base 峰值：VRAM 11,633 MiB、RAM 25,864 MiB。強度改變不影響模型大小（預期峰值相同，只記錄）。
- 輸出：`runs\20261026_v01full001\eval\basestr_*\`（新資料夾，不動 age2x2）。
