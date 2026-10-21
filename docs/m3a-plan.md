# m3a 規劃：Ref1 姿勢拉力的小實驗（M3 開工前）

> 2026-10-21 Jacky 確認（7 項決定見第 9 節）。設定：`configs\m3a\experiment.yaml`。
> 背景：M2 冒煙中，要求朝右或正面的鏡頭常被拉回 Ref1 的姿勢（3/4 朝左，yaw 約 −27°；m2-plan §12）。

## 1. 問題與條件

每組只改一個變數：參考圖（擴寫與生成都用該條件的參考圖，擴寫結果視為條件的一部分）。

| 題組 | 條件 | 參考圖（順序） |
|---|---|---|
| 正面 4 題 | B | Ref1、Ref2 |
| 正面 4 題 | ORDER | Ref2、Ref1 |
| 朝右 4 題 | B | Ref1、Ref2 |
| 朝右 4 題 | FLIP | ref1_flip、Ref2 |

- 每題 3 個 seed，兩個條件相同 seed；共 (4 + 4) × 3 × 2 = **48 張**
- 每個（題目、條件）擴寫一次，3 個 seed 共用（16 次擴寫），擴寫文字全部記錄在 `plan\upsampled.json`
- B 組在 m3a 內重新生成（題目是新的）
- 模型、取樣、upsampler 與 M2 相同（FLUX 3 Klein int8、832×1216、16 步、euler／simple、cfg 1）

## 2. 題目（M2 的指令模板 `instruction_templates.yaml` ＋ luna.yaml 的值，每題固定）

| 題 | 角度 | 構圖 | 場景 | 光線 | 服裝 | 表情 | 妝容 |
|---|---|---|---|---|---|---|---|
| F1 | front | close-up | cafe | window light | a cream knit sweater | soft smile | natural |
| F2 | front | half body | bookstore | warm indoor | a camel cardigan | calm | natural |
| F3 | front | half body | city_street | overcast | a leather jacket | laughing | soft glam |
| F4 | front | close-up | home_living_room | window light | a pastel knit top | thoughtful | natural |
| R1 | three-quarter right | close-up | park | golden hour | a white t-shirt with a cardigan | soft smile | natural |
| R2 | three-quarter right | half body | hotel_lobby | warm indoor | an emerald wrap dress | calm | soft glam |
| R3 | profile（frame-right） | close-up | cafe | window light | an olive linen shirt | calm | natural |
| R4 | over shoulder（frame-right） | half body | city_street | golden hour | a light wash denim jacket | soft smile | natural |

指令文字在設定檔中寫成完整句子（由模板產生後固定，不在執行時重組）。

## 3. 衍生參考圖 ref1_flip

- 位置：`L:\LumenData\characters\luna\reference_derived\ref1_flip.png`（Jacky 同意新增資料夾）
- 由 `reference\ref1.png`（唯讀讀取）水平翻轉，像素無損、不做其他處理；只產生一次，產生後設為唯讀，
  已存在時不覆蓋，只比對 SHA-256
- `reference_derived\derived.json` 記錄：來源檔與 SHA-256、方法、輸出 SHA-256、產生時間、commit、實測 yaw、估計年齡
- CLAUDE.md 規則 4 與 §3 已加入例外（實驗開跑前套用）；若結果不採用 FLIP，之後把例外標註為「m3a 實驗用，未採用」

## 4. 評分

- 主要：
  - 正面題：`angle_ok`（|yaw| 0～15°）
  - 朝右題：`angle_ok` 且 `direction_ok`（3/4：20～55°、側臉：60～100°、回眸：15～100°；方向依 Ref1 與翻轉 Ref1 的 yaw 校正）
  - 偵測不到臉算錯
- 底線：
  - 相似度：兩組都用**對 Ref1**（身份基準不變）；FLIP 另記錄對 ref1_flip 的相似度（只參考）；偵測不到臉不列入平均
  - 照抄旗標：所有條件對 Ref1、Ref2 檢查，FLIP 另對 ref1_flip 檢查；可靠旗標與姿勢例外（只標註）分開計數
    （姿勢例外：正面題 ↔ Ref2；FLIP 的朝右 3/4、回眸 ↔ ref1_flip）
  - 估計年齡：平均值、低於下限（Ref1、Ref2 估計年齡較低者）的張數
- 人工盲測：48 張臉部裁切，沿用 `m1_blind_page.py`（洗牌、隱藏條件，頁面只放 Ref1）

## 5. 判定規則（寫在設定檔，跑完不得修改；報告只套用規則、不做選擇）

一律只與**同一題組**的 B 比較（FLIP ↔ B 朝右 12 張；ORDER ↔ B 正面 12 張）。

- **FLIP 採用**（三項都成立）：
  1. 朝右「角度與方向都正確」：FLIP 比 B 多至少 20 個百分點（12 張中**至少多 3 張**正確；報告同時列出張數）
  2. 盲測「是」比例：FLIP ≥ B − 10 個百分點
  3. 平均相似度（對 Ref1）：FLIP ≥ B − 0.03
  
  否則維持 B
- **ORDER 採用**：正面角度正確 ORDER 比 B 至少多 3 張（12 張中），第 2、3 項同上；否則維持 B
- 盲測「是」比例照 M1：排除可靠照抄旗標的圖後計算；另列含全部圖的比例

## 6. 執行

- 實驗資料：`L:\LumenData\experiments\m3a\<本地日期>_run001\`（不影響 `characters\luna\runs\`）
- 先小後大：
  1. 冒煙 3 張：FLIP R1 s0、FLIP R3 s0、ORDER F1 s0。四項確認：
     ref1_flip 上傳到 ComfyUI 的檔案 SHA-256 與紀錄相同；`generation.jsonl` 的參考圖順序正確；
     3 張都偵測得到臉；ref1_flip 的實測 yaw 正負號與 Ref1 相反
  2. 四項都通過 → 正式 48 張（冒煙的 3 張是同一份工作，正式時跳過）；任一項不通過就停止回報
- 開跑前檢查 VRAM、RAM；生成以獨立程序執行（擴寫 → 重啟 ComfyUI → 生成 → 關閉）；跑完確認 C 槽沒有新圖片
- 評分（CPU）、產生盲測頁後停下來等 Jacky

## 7. 檔案改動

- 新增：`configs\m3a\experiment.yaml`、`scripts\m3a_flip_ref.py`、`scripts\run_m3a.ps1`、`scripts\m3a_report.py`、
  本檔；實驗完成後 `docs\m3a-results.md`
- 修改（向下相容）：`m1_common.py`（題組各有條件 `blocks`、參考圖可另指定路徑）、`m1_upsample.py`、`m1_generate.py`、
  `m1_score.py`、`m1_blind_page.py`（參考圖名稱不寫死、照抄旗標可對 ref1_flip 檢查）
- 相容性驗證：改完後用 M1、M1b 的設定跑 `--dry-run`，並比對每個 scale 的工作清單、擴寫鍵、ComfyUI graph、
  參考圖路徑，必須與修改前完全相同；不同就停止回報
- 不改：`reference\`、`characters\luna\runs\`、`scripts\lumen\` 流水線、`luna.yaml`

## 8. M3 正式實作（不在 m3a 範圍）：照抄圖上限 copy_quota

- 對象：其他檢查都通過、但帶「姿勢例外、只標註」照抄旗標的圖
- 上限：`floor(0.10 × 該規模目標張數)`（冒煙 0、試點 2、正式 5）；比例寫在 luna.yaml `thresholds.copy_flag.max_ratio: 0.10`
- 保留順序：對姿勢相同參考圖的相似度越低越優先 → |Δyaw| 越大越優先 → image_id
- 已入選的圖不因後來的圖被換掉（只有新評分的圖競爭剩餘名額）；超過的移到 `rejected\`，原因 `copy_quota`，
  缺額照常觸發補圖

## 9. Jacky 的決定（2026-10-21）

1. ref1_flip 放在 `L:\LumenData\characters\luna\reference_derived\`，同意新增資料夾
2. 規則 4 與 §3 的 diff 實驗開跑前套用；不採用 FLIP 時再把例外標註為「m3a 實驗用，未採用」
3. 向下相容地擴充 M1 腳本；`--dry-run` 驗證工作清單與修改前完全相同，不同就停止回報
4. 題目 F1～F4、R1～R4 照提案
5. copy_quota 小規模用 floor（冒煙 0、試點 2、正式 5）
6. 「高 20 個百分點」= 12 張中至少多 3 張正確；報告同時列出實際張數
7. 盲測「是」比例照 M1：排除可靠照抄旗標後計算，另列含全部圖的比例

## 10. 預估時間

冒煙約 6～8 分；正式擴寫約 3 分、生成約 14 分、評分與盲測頁約 5 分（機器時間合計約 30 分）；盲測約 10～15 分。

## 11. 待辦（不在 m3a 處理）

- PowerShell 執行器（`run_m3a.ps1`、`run_stage*.ps1`、`stop_comfy.ps1`）自己寫的中文 log 行在重新導向的檔案中顯示成「??」；
  Python 腳本的輸出正常，不影響結果（Jacky 2026-10-21：記待辦，這次不修）
- ref1_flip 實測：與原圖 Ref1 的 ArcFace 相似度 0.9118、估計年齡 24 → 26、yaw −27.3 → +29.7；
  已寫進 m3a 報告，作為解讀 FLIP 相似度底線的參考（判定規則不變）
