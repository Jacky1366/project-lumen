# v0.1 「老」的小測試：模型 × 表情 2×2（計畫；Jacky 2026-11-02 提出，未執行）

> 狀態：**只規劃**。判定規則待 Jacky 確認，確認後寫進 `configs\v01_age2x2\experiment.yaml` 並 commit 才執行。

## 1. 目的與背景（Jacky 2026-11-02 的感受，記錄用，不做結論）

- v0.1 比 v0 好，但大部分還是不像 Luna，最主要的問題是「老」。
- v0.1 資料集只有 7% 被標 old，但 LoRA 生成的圖大多顯老 → 推測老化發生在生成階段。
- 不重新訓練，用 v0.1 ck2000 測兩個生成端的變數。

## 2. 條件（2×2，LoRA 都是 v0.1 ck2000、強度 1.0、不掛參考圖、同 seed）

| 條件 | 模型 | 表情 |
|---|---|---|
| D-orig（對照） | Distilled（目前評估設定） | 題目原本的表情 |
| D-soft | Distilled | 統一改為 "a soft closed-mouth smile" |
| B-orig | Base（D2 的設定：50 步、cfg 3.5、euler／simple、空白負向） | 題目原本的表情 |
| B-soft | Base | 統一改為 "a soft closed-mouth smile" |

- 不生成「不掛 LoRA」的對照（這次只比 ck2000 的生成設定）。
- 表情：pilot 評估集的 20 題**每題都已寫表情**（soft smile 8、calm 7、thoughtful 3、laughing 2），沒有未寫表情的題目；
  「soft」條件把每題的表情片語整段換成 `a soft closed-mouth smile`，其他字不變。
- D-orig 與 pilot_eval 的 ck2000 同題、同 seed、同設定；這次仍重新生成（同一次執行、同一套評分），
  並與 pilot_eval 的對應圖比對（記錄是否相同，只記錄）。

## 3. 題目（pilot 評估集，正面與 3/4 為主，10 題 × 2 seed 20261101、20261102）

| 題 | 角度 | 原表情 |
|---|---|---|
| E01 | 正面 | soft smile |
| E06 | 正面 | calm |
| E07 | 正面 | laughing |
| N01 | 正面 | thoughtful |
| N03 | 正面 | calm |
| N04 | 正面 | soft smile |
| E03 | 3/4 右 | soft smile |
| N08 | 3/4 右 | calm |
| E08 | 3/4 左 | calm |
| N05 | 3/4 左 | laughing |

- 正面 6 題（不選 E02：seen 標籤不符，見 v01-plan 8.5）、3/4 4 題（左右各 2）；
  原表情 soft smile 3、calm 4、laughing 2、thoughtful 1（soft 條件對 soft smile 題目改動最小）。
- 每個條件 20 張，共 80 張。題目可再換，Jacky 確認時決定。

## 4. 盲測

- 80 張臉部裁切全部打亂、隱藏條件，只放 Ref1；是／不是／不確定、too young 勾選、備註提示「old、紋路、same」。
- old = 備註含 old（common.note_flags）；紋路 = 備註提到 line／wrinkle／crease／fold／紋／皺。
- port 8777（與 8766、8767、8768、8775、8776 分開）。

## 5. 判定規則（草案，待 Jacky 確認；確認後寫進設定檔，跑完不改）

對照 = D-orig。D-soft、B-orig、B-soft 各自判定：

- **有效** ＝ old 比例 ≤ 對照 − 20 個百分點（20 張中至少少 4 張），**且**「不是」比例 ≤ 對照。
- 只記錄、不判定：紋路比例、「是」比例、too young、估計年齡（平均、最小、最大；< 24 標示，規則 11）、
  Ref1 相似度、品質關卡通過率、角度正確率（D2 曾見 Base 正面角度正確率下降）、正面與 3/4 分列、各原表情分列。
- 結果：
  - 只有一個單因子條件（D-soft 或 B-orig）有效 → 記錄該因子；
  - 兩個單因子都有效 → 另列 B-soft 是否也有效、old 比例是否低於兩者；
  - 都無效 → none_effective。
- 注意（只列出）：每條件 20 張，1 張 = 5 個百分點；同一批圖兩次盲測一致性約 71%（M1b）。

## 6. 需要的程式修改（確認後才做）

- `test_prompts.yaml` 新增 key `age2x2`（不改 v0_eval、v1_eval，兩者唯讀）：10 題 × 2 表情 = 20 筆，
  欄位沿用原題，soft 版加 `expression_text: a soft closed-mouth smile` 與 `base_prompt`（同 makeup_test 的做法）。
- `eval_lora.py`：`expression_text`（同 `makeup_text`：把唯一的「, <表情片語>,」換掉；找不到唯一就停止）。
- `pipeline.yaml` 評估組：`age2x2_d`（Distilled）、`age2x2_b`（Base，沿用 `*klein_base`、`*klein_base_check`）、
  各自的冒煙組（2 張；smoke_gate 同 D2：每張 ≤ 90 秒、第一張不計、RAM 峰值 ≤ 30 GB）；checkpoints [2000]、include_base false。
- 新腳本 `scripts\lumen\v01_age2x2.py`：兩個評估組的結果合成一個盲測頁（build／serve／merge／decide），
  規則讀 `configs\v01_age2x2\experiment.yaml`。

## 7. 預估時間與資源

| 步驟 | 張數 | 估計 | 依據 |
|---|---|---|---|
| Distilled 冒煙＋正式 | 2＋40 | 約 6 分鐘（含載入） | pilot_eval 360 張 1715 秒（每張約 4.8 秒） |
| Base 冒煙＋正式 | 2＋40 | 約 45 分鐘（含載入） | v0_diag_d2 40 張 2325 秒（每張約 58 秒）；冒煙 2 張 185 秒 |
| CPU 評分 | 84 | 約 5 分鐘 | |
| 合計 | | **約 1 小時**（另加程式修改與 dry run） | |

- VRAM：Distilled 峰值 11,714 MiB（pilot_eval）、Base 峰值 11,750 MiB（v0_diag_d2）→ 開跑前可用 VRAM 需接近整張 GPU；
  沿用評估的開跑前檢查（不足就停，不降低門檻、不關程式）。
- RAM：Base 峰值 27,513～27,566 MiB（v0_diag_d2），smoke_gate 上限 30,720 MiB；Distilled 峰值 24,245 MiB。
- 輸出全部在 `L:\LumenData\characters\luna\runs\20261026_v01full001\eval\` 下（新資料夾），不動 pilot_eval。
