# M5 第一部分：v0 評估計畫（提案，尚未實作）

> 2026-10-22。對象：`20261021_v0full001` 的 v0 LoRA（23 張、2000 步、8 個 checkpoint）。
> 本文件只提計畫；生成、評分、判定規則的數字都等 Jacky 決定後才實作。

## 1. 評估要回答的問題

1. 8 個 checkpoint 哪個最好：學會臉，但不死背，而且仍聽從指令。
2. v0 不掛參考圖時，各角度像不像 Luna，特別是正面。
3. v0 是否夠好，可以開始自舉。

## 2. 流程

| 段 | 內容 | 張數 |
|---|---|---|
| 0. 冒煙 | 1 題 × 1 seed × 3 條件（不掛 LoRA、ckpt 500、ckpt 2000）；另外對 4 個 checkpoint 檔做 SHA-256 比對（不生成） | 3 |
| 1. 自動評分 | 10 題 × 2 seed × 5 條件（ckpt 500、1000、1500、2000，加上不掛 LoRA） | 100 |
| 2. 人工盲測 | 自動評分最好的 2 個 checkpoint ＋ 不掛 LoRA，共 3 條件 × 20 張；臉部裁切、洗牌、隱藏條件，以 serve 開啟 | 60（沿用第 1 段的圖，不另外生成） |
| 3. 判定 | 規則 a 選出 checkpoint → 規則 b 判斷能否開始自舉；不成立就暫停討論 | — |

- 冒煙通過條件：
  - 3 張都產生，而且彼此不同（不掛 LoRA 與掛 LoRA 的圖不同；ckpt 500 與 2000 的圖也不同）
  - ComfyUI log 沒有「lora key not loaded」
  - 圖形中沒有任何參考圖節點（只有文字生圖）
  - 複製到 ComfyUI loras 的檔案與 `lora\` 原檔 SHA-256 相同
  - C 槽沒有新圖片
- 生成：沿用階段 6 的文字生圖（`t2i_graph`）。
  - 不經 upsampler、不掛參考圖
  - LoRA 強度固定 1.0
  - 生成參數同 `luna.yaml` 的 generation（832×1216、16 步、euler）
  - 依條件分批生成：同一個 LoRA 連續生成 20 張後再換下一個，減少切換
- 8 個 checkpoint 只評 4 個（500／1000／1500／2000）。
  - 理由：相鄰 checkpoint 差異小。每個條件只有 20 張、盲測一致性 64%，評 8 個也分不出 250 步的差別。
  - 若最好的落在兩端（500 或 2000），之後再補評相鄰的 250／750 或 1750，由 Jacky 決定。

## 3. 固定測試 prompt（`configs\pipeline\test_prompts.yaml` 新增 `v0_eval`，唯讀）

### 3.1 格式

- 文字一律由 `captions.py` 依標註模板產生，與訓練標註完全同格式：
  `a photo of lnaxv, a woman {角度}, {構圖}, wearing {服裝}, {表情}, {妝容} makeup, {場景}, {光線}`
- 只寫觸發詞，不寫髮型、眼睛等固定特徵，也不掛參考圖。
- 妝容一律 natural。光線只用標註表裡的 4 種，光線不是要測的變數。
- 「看過」與「沒看過」的定義：
  - 看過：場景與服裝都出現在 v0 資料集 23 張的標註裡，但組合不同，避免與某張訓練圖的標註一字不差。
  - 沒看過：場景與服裝都不在標註裡，也不在場景清單（6 個）裡。
- 唯讀規則：這組 prompt 定案後不再修改。之後若需要不同題目，新增 `v1_eval` 等新的 key，舊的保留，
  讓各版本 LoRA 都能用同一套比較。

### 3.2 題目（10 題：看過 5、沒看過 5；正面 4 題）

| ID | 角度（期望實測） | 看過？ | 構圖 | 服裝 | 表情 | 場景 | 光線 |
|---|---|---|---|---|---|---|---|
| E01 | 正面 | 看過 | close-up | a cream knit sweater | soft smile | in a cafe | window light |
| E02 | 正面 | 看過 | half body | a denim jacket over a striped tee | calm | in a bookstore | warm indoor |
| E03 | 3/4 朝右 | 看過 | half body | a plaid button-up shirt | soft smile | in a park | overcast |
| E04 | 側臉朝左 | 看過 | half body | a camel cardigan | calm | in a living room at home | window light |
| E05 | 低頭（3/4 朝左） | 看過 | half body | a black blazer with a silk blouse | soft smile | on a city street | golden hour |
| E06 | 正面 | 沒看過 | close-up | a navy turtleneck sweater | calm | in an art gallery | window light |
| E07 | 正面 | 沒看過 | half body | a red floral sundress | laughing | on a beach | golden hour |
| E08 | 3/4 朝左 | 沒看過 | close-up | a grey hoodie | calm | in a train station | overcast |
| E09 | 側臉朝右 | 沒看過 | half body | a beige trench coat | thoughtful | on a rooftop terrace | golden hour |
| E10 | 回眸（3/4 朝左） | 沒看過 | half body | a green satin blouse | soft smile | in a flower market | overcast |

- 角度分配的理由：
  - 正面 4 題（8 張／條件）：這是問題 2 的重點，也是規則 b 的主要依據。
  - 其他 6 個角度各 1 題（2 張／條件）。
- 看過／沒看過的分配：
  - 正面兩種各 2 題。
  - 3/4 朝右、側臉朝左、低頭放在看過那組：v0 資料集有這些角度，但張數少（4、2、4 張）。
  - 3/4 朝左放在沒看過那組：它是資料最多的角度（9 張），沒看過的場景也應該做得到。
  - 側臉朝右與回眸在 v0 資料集中是 **0 張**：
    - 這兩題測的是泛化能力，只記錄、不列入規則 b（見第 6 節）。
    - 結果用來決定自舉先補哪些角度。
- 2 個 seed：`evaluation.seeds: [20261101, 20261102]`，所有條件共用。

## 4. 總張數與預估時間

| 項目 | 張數 | 預估時間 |
|---|---|---|
| 冒煙 | 3 | 約 5 分（ComfyUI 啟動與模型載入約 2 分） |
| 第 1 段生成 | 100 | 約 15 分：載入約 1～2 分；每張約 5～7 秒（smoke002 實測不掛參考圖 4.7 秒，換 LoRA 那張約 7 秒） |
| 第 1 段評分（CPU） | 100 | 約 5～10 分 |
| 第 2 段盲測頁 | 60 | 建立 1 分；人工標記另計 |

- VRAM／RAM 沿用 `pipeline.yaml` 的 preflight（生成用門檻）。開跑前檢查，跑完確認 C 槽沒有新圖片。

## 5. 自動評分項目（每張）

| 項目 | 計算 | 用途 |
|---|---|---|
| 對 Ref1 相似度 | ArcFace，依實測角度類別分組（正面 0.60、3/4 0.65、側臉 0.50），與錨點相似度並列 | 排序、規則 a 輔助 |
| 角度與方向正確 | 與品質關卡相同的判斷（`s3_gate.angle_ok`、`class_by_yaw`、方向校正） | 規則 b |
| 估計年齡 | InsightFace；整體與各角度的最小、最大、平均；平均 ≥ 29 標示「年齡偏大」（規則 14d） | 記錄 |
| ref2_lean d | sim(Ref2) − sim(Ref1)；> −0.10 記為偏 Ref2 | 排序（通過率的一項） |
| 死背 | 與任一訓練圖（dataset\ 23 張）ArcFace ≥ 0.95 | 排除條件 |
| 與訓練圖姿勢照抄 | 與某張訓練圖 ArcFace ≥ 0.85，且 \|Δyaw\| < 5°、\|Δpitch\| < 5°（同 copy_flag 的定義，對象換成訓練圖） | 記錄 |
| 構圖照抄 | 整張圖 CLIP 向量與任一訓練圖 cosine ≥ 0.95（同品質關卡的 duplicate_clip_sim） | 記錄 |
| 場景符合 | CLIP 分類。候選：訓練的 6 個場景加上測試用的 5 個場景（`test_prompts.yaml` 另列 CLIP 文字）；第一名是指定場景才算符合 | 排序（通過率的一項） |
| 服裝符合（新，暫定） | CLIP 分類。候選：10 題的服裝加上訓練標註的服裝；指定服裝排前 3 名才算符合 | 只記錄（尚未校正） |
| 品質關卡通過 | 以上逐張檢查全部通過（臉、角度方向、相似度門檻、ref2_lean、年齡 ≥ 24、不是死背、場景符合）＝自舉時會被收下的圖 | 自動排序的主要指標 |

- 報告 `eval\v0eval\report.html` 包含：
  - 縮圖格：10 題 × 2 seed，每列 5 個條件並排
  - 各條件與各角度的表
  - 看過／沒看過的對比
  - 死背與照抄的縮圖（並列最像的訓練圖）
  - 年齡分布
- 另有 JSON 摘要 `eval\v0eval\summary.json`。

## 6. 判定規則（提議數字，Jacky 決定後寫進 `pipeline.yaml`，跑完不改）

### 6.1 自動排序（選出進盲測的 2 個 checkpoint）

1. 排除：死背率 > 10%（20 張中 ≥ 3 張）的 checkpoint。
2. 主要：品質關卡通過率（20 張中幾張會被自舉收下）。這直接對應自舉的產出。
3. 平手的定義：通過率差 ≤ 10 個百分點（2 張以內）。平手時比對 Ref1 相似度的平均（全部偵測到臉的圖）；
   平均差 < 0.02 仍算平手，選步數較少的（較不易死背）。
4. 取前 2 名。不掛 LoRA 的對照一定進盲測。

### 6.2 規則 a：選 checkpoint（盲測後）

1. 排除死背率 > 10% 的 checkpoint（同 6.1）。
2. 主要：盲測「是」比例，不確定算「非是」。不確定不計入分母的算法同時列出，但不用來判定。
3. 差距 < 15 個百分點（20 張中 3 張）視為平手。
   - 平手時比對 Ref1 相似度的平均，差 ≥ 0.02 才算勝出；仍平手選步數較少的。
   - 理由：盲測一致性 64%，2 張的差距不可信。
4. 檢查 LoRA 有沒有學會臉：選出的 checkpoint「是」比例要比不掛 LoRA 至少高 25 個百分點，否則判定「v0 沒有學會臉」，
   暫停討論。

### 6.3 規則 b：能否開始自舉（對規則 a 選出的 checkpoint，全部成立才開始）

| 條件 | 提議數字 | 張數 |
|---|---|---|
| 正面盲測「是」（不確定算非是） | ≥ 50% | 8 張中 ≥ 4 |
| 正面角度正確率 | ≥ 75% | 8 張中 ≥ 6 |
| 有訓練資料的角度（正面、3/4 朝左、3/4 朝右、側臉朝左、低頭）合計角度正確率 | ≥ 70% | 16 張中 ≥ 12 |
| 死背率 | ≤ 10% | 20 張中 ≤ 2 |

- 側臉朝右、回眸（v0 資料 0 張）：只記錄。
- 年齡：只標示（規則 14d），不列入判定。
- 不成立就暫停，回來討論。報告列出哪一項不成立、差多少。
- 數字的理由：
  - v0 資料集的正面盲測「是」只有 12.5%（16 張中 2 張）。自舉的目的就是補正面，所以要求 v0 不掛參考圖時，
    正面明顯好於參考圖編輯，至少一半。
  - 自舉圖還要經過品質關卡與每輪盲測（規則 14c），v0 本身不必完美。但正面「是」低於一半時，
    每輪自舉收到的正面圖太少，不划算。
  - 角度正確率 75%／70%：v0 正式生成時，角度不符是淘汰的最大原因（130 張中 29 張）。
    v0 不掛參考圖後應該較少被拉回 Ref1 的姿勢，低於 70% 代表 LoRA 學到的是固定姿勢。

## 7. 預計的檔案改動

| 檔案 | 改動 |
|---|---|
| `configs\pipeline\test_prompts.yaml` | 新增 `v0_eval`（10 題，唯讀註記）與 `v0_smoke`（1 題）；新增測試場景的 CLIP 文字 |
| `configs\pipeline.yaml` | `evaluation`：測試的 checkpoint 步數、seeds、LoRA 強度、死背／照抄／服裝門檻、排序與判定規則（status: fixed、決定日期） |
| `scripts\lumen\s6_eval.py` | 多條件生成（依條件分批、每個 checkpoint 複製並比對 SHA-256、各條件的 LoRA 載入警告、條件之間的圖不可完全相同）；評分補上第 5 節的項目（角度判斷改用 s3_gate 的同一套）；排序；報告；新增 `blind-build`、`blind-merge`、`decide` 模式 |
| `scripts\m1_blind_page.py` | `serve` 加資料夾參數（目前固定 `eval\blind\`，那裡已經是 v0 資料集的盲測，不能覆蓋）；評估盲測放在 `eval\v0eval\blind\` |
| `scripts\run_stage6.ps1` | 支援 `-Scale v0_smoke／v0_eval`；其餘流程不變（啟動 ComfyUI → 生成 → 關閉 → 評分） |
| `docs\m5-plan.md` | 本文件；Jacky 決定後補上決定紀錄 |

- 輸出位置：`runs\20261021_v0full001\eval\v0eval\`（冒煙 `eval\v0eval_smoke\`）。
- 圖片只存在 L:；`lora\` 的原檔不移動，只複製到 ComfyUI 的 `loras\lumen\`。

## 8. 需要 Jacky 決定的事項

1. 評 4 個 checkpoint（500／1000／1500／2000）。最好的落在兩端時，是否補評相鄰的 checkpoint？
2. 題目：10 題、正面 4 題、看過／沒看過的分配，以及第 3.2 節的場景與服裝。
3. 側臉朝右、回眸只記錄、不列入規則 b。
4. 自動排序的主要指標用「品質關卡通過率」。
5. 規則 a 的數字：死背率 > 10% 排除、盲測平手 15 個百分點、相似度平手 0.02、比不掛 LoRA 至少高 25 個百分點。
6. 規則 b 的數字：正面「是」≥ 50%、正面角度正確 ≥ 75%、有訓練角度合計 ≥ 70%、死背 ≤ 10%。
7. 服裝符合（CLIP）這次只記錄，不列入任何判定。

## 9. Jacky 的決定（2026-10-22）

- 7 項都同意，規則寫進 `pipeline.yaml` 的 `evaluation.decision`（status: fixed、decided: 2026-10-22），跑完不改。
- 測試 prompt 修改（原提案違反 `outfit_rules.forbidden`；兩者都不在訓練標註中，維持沒看過）：
  - E06：navy turtleneck → **a mustard yellow knit top**（高領會遮住下巴；正面正是要看下巴線條）
  - E08：grey hoodie → **an olive bomber jacket**（兜帽可能被畫成戴上、遮住頭髮）
- 建立測試 prompt 時自動檢查：服裝用到 forbidden（字首比對，例如 hood 也擋 hoodie）就停止；
  seen／unseen 與 dataset\ 的標註不符也停止。
- 最佳 checkpoint 落在 500 或 2000 時，補測鄰近的那個：先回報，等 Jacky 同意再跑。
- 實作：多 checkpoint 評估放在新的 `scripts\lumen\eval_lora.py`（階段 6 的 `s6_eval.py` 不變，避免影響 M2 骨架的
  run_report、s7_iterate），執行器 `scripts\run_eval_lora.ps1`。

## 10. 不重訓的診斷（Jacky 2026-10-23）

規則 a、b 都不成立（gain over base 0.20 < 0.25；正面盲測「是」0/8），暫停、不自舉、不補測 ck1750。
只生成、自動評分，不盲測；都用 ck2000、v0_eval 10 題 × 2 seed，每組只改一個變數，與第一段比較：

- D1a／D1b：Distilled、LoRA 強度 1.3／1.6（評估組 `v0_diag_d1a`、`v0_diag_d1b`）
- D2a／D2b：Klein Base（bf16，不量化）生成、ck2000 強度 1.0／不掛 LoRA（評估組 `v0_diag_d2`，冒煙 `v0_diag_d2_smoke`）
  - 設定：50 步、cfg 3.5、euler／simple、negative 為空 prompt 的編碼（來源：ComfyUI 官方模板
    `image_flux3_klein_t2i.json`、Base 套件 `config.json`、AI Toolkit `flux3/src/pipeline.py`）
  - 模型路徑：`configs\comfy\extra_model_paths.yaml` 的 `lumen_aitk`，只開放 `models\aitk\diffusion_models\`，不複製；
    生成前比對 SHA-256 並由標頭確認非蒸餾版。`luna.yaml` 的正式生成設定不變
  - 冒煙通過條件：6 項檢查（圖片不同、LoRA 無警告、無參考圖節點、Base 非蒸餾、SHA-256、C 槽無新圖）＋
    每張 ≤ 90 秒、RAM 峰值 ≤ 30 GB 才接著跑 40 張
  - **「每張 ≤ 90 秒」的解讀（Jacky 2026-10-23 澄清）**：指模型載入後的每張生成時間；
    第一張包含的一次性載入（文字編碼器＋10.5 GB Base 從 USB 讀取，約 65 秒）不計入。
    冒煙實測：第一張 123.7 秒（含載入）、第二張 58.2 秒、RAM 峰值 27,566 MiB → 依此解讀視為通過
    （`smoke_gate.exclude_first_image: true`；當次的 `smoke_check.json` 另加註記）

### 10.1 結果（每組 20 張、只有自動評分、未盲測）

| | 第一段 Distilled ck2000（強度 1.0） | D1a 強度 1.3 | D1b 強度 1.6 | D2a Base ck2000 | D2b Base 不掛 LoRA | 第一段 Distilled 不掛 LoRA |
|---|---|---|---|---|---|---|
| 品質關卡通過 | 10% | 5% | 0% | 25% | 0% | 0% |
| Ref1 相似度（整體） | 0.534 | 0.532 | 0.458 | 0.569 | 0.089 | 0.093 |
| Ref1 相似度（正面 8 張） | 0.535 | 0.528 | 0.447 | 0.561 | 0.069 | 0.094 |
| 正面角度正確 | 88% | 88% | 100% | 63% | 75% | 88% |
| 側臉（左、右）角度正確 | 0% | 0% | 0% | 100% | 100%／100% | 100%／50% |
| 平均年齡（最小～最大） | 30.4（26–37） | 29.8（26–35） | 29.9（24–41） | 27.4（23–33） | 31.7（23–45） | 33.9（26–46） |
| 模糊 | 1 | 4 | 14 | 1 | 2 | 1 |

- D1：強度提高不提升相似度；1.6 全面下降、模糊與過度風格化（挑染條紋誇張、皮膚塑膠感）
- D2b：Base 不掛 LoRA 的預設臉也不是 Luna（相似度約 0.09），年齡略低於 Distilled 不掛 LoRA，分布較廣
- D2a 有 1 張估計年齡 23（E04_s1，低於下限 24）；正面有 3 題 yaw 19–23°（被判為 3/4）
- 速度：Base 每張約 56 秒（載入後），Distilled 約 4.6 秒（約 12 倍）

### 10.2 Jacky 的判讀與決定（2026-10-23）

- 判讀：Base 生成全面略好（相似度 +0.035、年齡 −3、品質關卡 10% → 25%、側臉角度 0% → 100%），
  但正面平均 0.561 仍低於 0.60，正面角度正確率反而下降（88% → 63%）。
  蒸餾版是部分原因、不是主因；正面問題在資料（v0 資料集只有 4 張正面，且全部 |yaw| ≥ 11°）。
  **D2 結案，不補測。**（D1 的強度調整也不再追。）
- 決定 1：**v0 的規則 a、b 判定不變**。D2 是診斷，不用來重新判定。
- 決定 2：之後的小規模訓練試點，**評估一律用 Distilled**（Base 每張約 56 秒，是 Distilled 的 12 倍）；
  **Base 只用於最後的候選版本**。

## 11. m5_front：正面鏡頭的參考圖組合（2026-10-23）

設定與判定規則：`configs\m5_front\experiment.yaml`（開跑前 commit `5192048`）；結果在
`L:\LumenData\experiments\m5_front\20261023_run001\eval\`（`scores.json`、`blind_summary.json`、`decision.json`）。
8 道正面題 × 2 seed，每個條件 16 張；三個條件共用 Ref1＋Ref2 的擴寫文字。

### 11.1 結果

| | CUR（Ref1＋Ref2） | R1（只有 Ref1） | RC（Ref1＋canonical） |
|---|---|---|---|
| 盲測 是／不是／不確定 | 7／5／4 | 14／2／0 | 0／11／5 |
| 「是」比例（不確定算非「是」，分母 16） | 43.8% | 87.5% | 0% |
| 「是」比例（不確定不計入分母） | 58.3% | 87.5% | 0% |
| old 備註 | 0（0%） | 1（6%） | 11（69%） |
| same 備註 | 0 | 0 | 0 |
| ref2 備註 | 3 | 0 | 0 |
| 對 Ref1 相似度 | 0.736 | 0.815 | 0.614 |
| 對 canonical 相似度 | 0.680 | 0.608 | 0.884 |
| \|yaw\| < 10° | 25% | 6% | 75% |
| 平均年齡（最小～最大） | 33.1（29–37） | 32.4（29–38） | 31.6（29–36） |

判定（規則不調整）：R1 盲測增幅 +43.8 個百分點成立，但 \|yaw\| < 10° 6% < 50% 不成立；
RC \|yaw\| 成立，盲測增幅 −43.8 個百分點不成立 → **兩者都不成立，維持 CUR**。

### 11.2 記錄（不影響判定）

- R1 的 \|yaw\| < 10° 只有 6%，正面被 Ref1 的 3/4 姿勢拉住
- RC 有 12/16 符合對 canonical 的照抄標準；若用於正式流程，現有照抄上限會淘汰大部分
- 三個條件平均年齡都 31～33，高於 v0 資料集的 29.2
- Jacky 觀察：canonical 本身看起來也太老（估計年齡 30）
- 規則是採用的必要條件；即使 RC 通過，Jacky 仍可因照抄 canonical 與年齡不採用
- 本實驗的年齡條件（不高於 CUR）太寬鬆；之後的實驗改用絕對標準（例如平均 ≤ 27）
- P0（`docs/m5-p0-upsampler.md`）：評估與訓練文字一致；資料集生成用約 195 字擴寫文字（含 young 與五官描述），訓練用約 30 字模板