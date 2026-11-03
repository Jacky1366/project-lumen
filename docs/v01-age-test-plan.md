# v0.1 「老」的小測試：模型 × 表情 2×2（計畫；Jacky 2026-11-02，修訂版，未執行）

> 狀態：**confirmed**（Jacky 2026-11-02；作為 Lumen Judge 的 D 期末考執行，見 docs/judge-plan.md 第 14 節）。flag_yes_drop 定為 0.20。
> 修訂（Jacky 2026-11-02）：盲測顯示 soft smile 的 old 比例最高（69%）、calm 最低（21%），
> 「改用較淡的笑容」的方向與數據不符 → 表情變數改為 calm；題目改為原表情 soft smile／laughing 的 10 題；LoRA 改用 ck1750。

## 1. 背景（Jacky 2026-11-02 的感受，記錄用，不做結論）

- v0.1 比 v0 好，但大部分還是不像 Luna，最主要的問題是「老」。
- v0.1 資料集只有 7% 被標 old，但 LoRA 生成的圖大多顯老 → 推測老化發生在生成階段。

## 2. 條件（v0.1 ck1750、強度 1.0、不掛參考圖、同 seed；不生成不掛 LoRA 的對照）

| 條件 | 模型 | 表情 |
|---|---|---|
| D-orig（對照） | Distilled（目前評估設定） | 題目原本的表情 |
| D-calm | Distilled | calm |
| B-orig | Base（D2 的設定：50 步、cfg 3.5、euler／simple、空白負向） | 題目原本的表情 |
| B-calm | Base | calm |

- calm 沿用現有 calm 題目的寫法（標註片語「calm expression」），不另寫新句子；其他字與原題完全相同。
- orig 的文字與 pilot 評估集原題完全相同（已逐題比對）；D-orig 與 pilot_eval 的 ck1750 同題同 seed，仍重新生成，
  並與 pilot_eval 的對應圖比對（只記錄）。

## 3. 題目（test_prompts.yaml 的 `age2x2`；10 題 × orig／calm × 2 seed 20261101、20261102）

| 題 | 角度 | 原表情 | seen |
|---|---|---|---|
| E01 | 正面 | soft smile | seen |
| E03 | 3/4 右 | soft smile | seen |
| E05 | 低頭 | soft smile | seen |
| E07 | 正面 | laughing | unseen |
| E10 | 回眸 | soft smile | unseen |
| N02 | 正面 | soft smile | seen |
| N04 | 正面 | soft smile | unseen |
| N05 | 3/4 左 | laughing | seen |
| N06 | 3/4 左 | soft smile | unseen |
| N07 | 3/4 右 | soft smile | seen |

每條件 20 張，共 80 張。seen／unseen 檢查（error 模式）通過。

## 4. 盲測

80 張臉部裁切全部打亂、隱藏條件，只放 Ref1；是／不是／不確定、too young 勾選、備註提示「old、紋路、same」；
old = 備註含 old。port 8777。

## 5. 判定規則（寫進設定檔，跑完不改）

對照 = D-orig；D-calm、B-orig、B-calm 各自判定：

- **有效** ＝ old 比例 ≤ 對照 − 20 個百分點（20 張中至少少 4 張），**且**「不是」比例 ≤ 對照。
- 特別標出（不影響判定）：old 下降但「是」也明顯下降的條件（草案：「是」比例 ≤ 對照 − 10 個百分點，且 old 比例 < 對照）。
- 另外列出（不影響判定）：「是」比例的變化、紋路、too young、估計年齡（< 24 標示，規則 11）、Ref1 相似度、角度正確率、
  品質關卡通過率；依角度組與原表情分列。
- 注意（只列出）：每條件 20 張，1 張 = 5 個百分點；同一批圖兩次盲測一致性約 71%（M1b）。

## 6. 程式與設定

- `test_prompts.yaml`：新增 `age2x2`（v0_eval、v1_eval 唯讀不動）。
- `pipeline.yaml`：評估組 `age2x2_d_smoke`、`age2x2_d`、`age2x2_b_smoke`、`age2x2_b`（checkpoints [1750]、include_base false；
  Base 沿用 `*klein_base`、`*klein_base_check`）。`eval_lora.py` 不需修改（calm 是既有的表情值）。
- 新腳本 `scripts\lumen\v01_age2x2.py`（確認後才寫）：build（兩組 80 張合成一頁）、serve、merge、decide。
- 執行：`run_v01_train_eval.ps1 -EvalOnly -Smoke age2x2_d_smoke -Full age2x2_d`，完成後再
  `-Smoke age2x2_b_smoke -Full age2x2_b`（各自獨立程序、開跑前 VRAM／RAM 檢查、`watch_job --once` 監看）。

## 7. 預估時間與資源

| 步驟 | 張數 | 估計 | 依據 |
|---|---|---|---|
| Distilled 冒煙＋正式 | 2＋40 | 約 6 分鐘（含載入） | pilot_eval 360 張 1715 秒（每張約 4.8 秒） |
| Base 冒煙＋正式 | 2＋40 | 約 45 分鐘（含載入） | v0_diag_d2 40 張 2325 秒（每張約 58 秒）；冒煙 2 張 185 秒 |
| CPU 評分 | 84 | 約 5 分鐘 | |
| 合計 | | **約 1 小時** | |

- VRAM 峰值：Distilled 11,714 MiB（pilot_eval）、Base 11,750 MiB（v0_diag_d2）；開跑前檢查不足就停（不降低門檻、不關程式）。
- RAM 峰值：Base 27,513～27,566 MiB（smoke_gate 上限 30,720）、Distilled 24,245 MiB。
- 輸出：`runs\20261026_v01full001\eval\age2x2_d\`、`age2x2_b\`（新資料夾；不動 pilot_eval）。
