# M2 規劃：打通骨架（階段 0～7 冒煙）

> 2026-10-21 Jacky 確認。設定：`characters\luna\luna.yaml`、`configs\pipeline.yaml`。
> 驗收（CLAUDE.md §7）：冒煙規模從生成到報告完整跑完一次，manifest 與資料夾正確；各階段輸出 JSON 摘要。

## 1. 範圍與規模

- 冒煙規模依規則 1：生成 **3 張**（A、B、C 各 1）
- 執行順序與檢查點：
  1. 先實作並冒煙跑階段 0～4，停下來給 Jacky 看（候選圖、manifest、標註、各階段摘要、測試 prompt 草稿），
     同時列出訓練需要下載的檔案（名稱、大小、存放路徑），確認後才下載
  2. 再做階段 5～7
- 任何階段出錯就停下來回報，不跳過
- 開跑前檢查 VRAM 與 RAM；生成與訓練以獨立程序執行；跑完確認 C 槽沒有新圖片

## 2. 各階段

新程式放在 `scripts\lumen\`；M1 的腳本與設定檔不修改（保留重現 M1 的能力）。

| 階段 | 腳本 | 輸入 | 輸出 | JSON 摘要（`eval\stageN.json`） | 冒煙 |
|---|---|---|---|---|---|
| 0 參考臉 | `s0_reference.py` | `reference\` 三張圖 | `eval\anchor.npy`（錨點特徵向量） | 三張的 SHA-256、唯讀、yaw／pitch、估計年齡；年齡下限（≠ 24 時停下來）；Ref1–Ref2 相似度 | 不生成（canonical 已確認） |
| 1 拍攝計畫 | `s1_plan.py` | luna.yaml | `plan\shot_list.json`、`.csv` | 每組張數、各層各值次數、服裝次數、抽樣種子 | 3 項（A、B、C 各 1） |
| 2 生成 | `s2_generate.py` | 拍攝清單 | `candidates\<組>\`、`plan\upsampled.json`、`plan\generation.jsonl` | 張數、秒數、VRAM／RAM 峰值、C 槽新圖片、**依服裝的生成失敗數** | 3 張 |
| 3 品質關卡 | `s3_gate.py` | 候選圖 | `manifest.csv`；淘汰圖移到 `rejected\` | 各檢查通過數、淘汰原因分布、配額是否滿、**依服裝的淘汰數** | 3 張；補圖迴圈最多 1 輪 |
| 4 標註 | `s4_caption.py` | 入選圖、拍攝清單 | `dataset\<id>.png` ＋同名 `.txt` | 標註數、觸發詞位置檢查、固定特徵未寫入檢查 | 入選的 1～3 張 |
| 5 訓練 | `s5_train.py` | `dataset\` | `lora\`（AI Toolkit 設定、LoRA、log） | 步數、秒數、loss、VRAM／RAM 峰值 | 約 20 步 |
| 6 評估 | `s6_eval.py` | LoRA、固定測試 prompt | `eval\lora_test\`、`report.html` | 依角度相似度、角度正確、死背率、不掛 LoRA 的對照 | 2 個 prompt × 1 seed |
| 7 迭代 | `s7_iterate.py` | stage6 摘要 | `eval\iterate.json` | 最弱的組別或角度、建議補幾張、是否停止 | 只做判斷，不跑第二輪 |

共用：
- `common.py`：讀取並驗證設定、建立 run 資料夾、快照與 `git_commit.txt`、manifest 讀寫
- `scoring.py`：由 `m1_score.py` 的臉部、角度、CLIP 計算整理而來
- `run_pipeline.py`：依序執行各階段
- 長時間工作（生成、訓練）由 `scripts\run_stage.ps1` 以 `Start-Process` 獨立執行
- 每階段同時輸出 JSON 摘要與人看的報告（CLAUDE.md §9）

## 3. 拍攝計畫抽樣

1. 依配額算各組張數（最大餘數法）；正式規模 50 張：**A 30、B 10、C 8、D 2**（Jacky 決定）
2. 各組可用的值：

   | 組 | 角度 | 構圖 | 表情 | 妝容 |
   |---|---|---|---|---|
   | A 錨點臉 | front、three-quarter left/right | close-up、half body | calm、soft smile | natural |
   | B 角度擴展 | profile、looking down、over shoulder、three-quarter | close-up、half body | 全部 | natural |
   | C 生活場景 | front、three-quarter | half body、full body | 全部 | 全部 |
   | D 表情氣質 | front、three-quarter | close-up | laughing、thoughtful、soft smile | 全部 |

   - profile、over shoulder 分 frame-left／frame-right，兩方向數量平均（抽樣時處理；標註寫入實際方向）
   - C 組 full body 保留；face_size 只記錄，M4 再決定是否調整構圖
3. 每層以「打亂後輪流取用」平均分配；場景先抽，服裝從該場景清單選用得最少的一件
4. 隨機數由 `shot_plan.seed` 決定；每張的生成 seed 由抽樣種子＋項目編號推出（可重現）
5. 禁止服裝只靠拍攝清單排除，指令裡**不寫否定描述**（Jacky 決定）

## 4. 指令與標註

- 生成指令（交給 upsampler 擴寫，Ref1＋Ref2 版）：
  `{framing} photo of the woman in the image, {角度描述}, wearing {outfit}, {expression}, {makeup} makeup, in a {scene}, {lighting}. Her hair: long wavy brown hair, middle part, blonde highlights.`
  - 角度描述沿用 M1 題目的寫法，放 `configs\pipeline\instruction_templates.yaml`
  - 固定特徵只寫進生成指令
- 標註（M2 以純 Python 模板產生，不依賴 AI）：
  `a photo of lnaxv, a woman {angle}, {framing}, wearing {outfit}, {expression}, {makeup} makeup, in a {scene}, {lighting}`
  - 寫入所有變動層，不寫固定特徵
  - 角度用實測類別（低頭、回眸題）與實際方向
  - 自動檢查：觸發詞前有空格、不在句首；不含固定特徵的字
  - M5 再改為真正的自然語言描述

## 5. 品質關卡（M2）

- 淘汰：相似度（對 Ref1，依門檻類別）、角度、年齡（≥ 下限）、臉的數量、可靠的照抄旗標
- **只記錄、不淘汰**：模糊度、臉部大小、重複（M4 再訂門檻）
- 錨點相似度寫進 manifest 的 `anchor_similarity`，只作記錄
- 冒煙時通過 **0 張就停下來回報**，不放寬標準

## 6. 訓練（AI Toolkit，原生 Windows）

- 少量步數跑通即可；暫定 rank 8、約 20 步、解析度 768、batch 1、量化載入；
  文字向量與 latent 先快取再卸載文字編碼器；只存一次 LoRA
- 訓練前的 VRAM／RAM 門檻等冒煙實測後再訂
- 原生 Windows 跑不起來就停下來回報，**不自行改用 WSL2**
- 規則 13：AI Toolkit 遇到 Base repo 會優先用 `MODELS_PATH` 底下現有的 ComfyUI 版檔案（我們生成用的 Distilled int8 在
  `L:\LumenData\models\diffusion_models\`）→ 訓練時 `MODELS_PATH` 指到專用資料夾、`name_or_path` 直接指向 Base 檔；
  開訓前從 log 確認實際載入的檔案，不是 Base 就停下來回報
- 下載前先列出檔案名稱、大小、存放路徑，Jacky 確認後才下載
- tokenizer：AI Toolkit 用 `Qwen/Qwen3-VL-4B-Instruct` 的 tokenizer 與對話模板；下載後與 ComfyUI 的
  `Flux3Tokenizer` 比對同一字串的 token ID（觸發詞、範例句、標註模板，含對話模板與補齊方式），有任何不同就停下來回報

## 7. 評估與迭代

- 固定測試 prompt：冒煙 2 個，正式版 M7 再定。原則：
  - 格式照標註模板（`a photo of lnaxv, a woman ...`），不寫固定特徵
  - 至少 1 個用訓練場景清單以外的場景
  - 不掛參考圖；同時產生不掛 LoRA 的對照
  - 內容先給 Jacky 看
- LoRA 在 ComfyUI 載入不了就停下來回報
- 階段 7 冒煙只做判斷，不跑第二輪

## 8. VRAM／RAM 切換順序

1. 階段 0、1：CPU
2. 階段 2：開跑前檢查 → 啟動 ComfyUI → 擴寫全部 → 關閉 → 再啟動 → 連續生成 → 關閉（同 M1b）
3. 階段 3、4：CPU（InsightFace、CLIP）
4. 階段 5：確認 ComfyUI 已關閉 → 檢查 VRAM／RAM → 獨立程序啟動 AI Toolkit
5. 階段 6：啟動 ComfyUI 掛 LoRA 生成 → 關閉 → CPU 評分
6. 階段 7：CPU

## 9. 中斷續跑

- 每階段完成時在 `state.json` 記錄完成與輸入雜湊；重跑時跳過輸入未變的階段（`--force` 重跑）
  （2026-10-21 實作：`run_pipeline.py`；各階段的輸入檔見 `docs/operating.md` 第 3 節）
- 階段內：已存在的圖片跳過；擴寫、生成、評分逐筆追加寫入；manifest 每張寫一次；淘汰圖移到 `rejected\`（不刪除）
- 訓練：每 N 步存 checkpoint，中斷後從最後一個 checkpoint 繼續

## 10. 檔案改動

- 新增：`scripts\lumen\`（`common.py`、`scoring.py`、`s0_reference.py`～`s7_iterate.py`、`run_pipeline.py`）、
  `scripts\run_stage.ps1`、`configs\pipeline\instruction_templates.yaml`、`configs\pipeline\test_prompts.yaml`、
  `configs\pipeline\aitk_train_template.yaml`、`docs\m2-results.md`、`docs\operating.md`（初版）
- 修改：`luna.yaml`（各組可用的值、各規模張數；服裝清單已於 2026-10-21 更新）、
  `pipeline.yaml`（訓練、品質關卡、訓練前檢查）、`comfy_api.py`（可能加掛 LoRA 的 graph）
- 不改：M1 的腳本與設定檔、`reference\`

## 11. 待辦（冒煙 smoke001 的觀察，2026-10-21 Jacky 決定）

- 飾品：smoke001 三張都戴耳環；M2 不處理。M5 標註時，圖中有飾品就寫進標註
- 估計年齡：smoke001 三張 31～34 歲，明顯高於參考臉下限 24；M2 不改規則，
  `stage3.json` 的 `age_record` 記錄平均估計年齡與下限的差距（只記錄），M3 試點時觀察
- 角度方向（要求朝畫面右卻照 Ref1 朝左）、側臉產出偏低（profile 只轉到 3/4）：留到 M3
- 冒煙補圖：smoke001 入選 0 張；改了服裝文字（加冠詞）後同一個 run 不能混用設定，
  補圖 1 輪以新 run（新抽樣種子，`s0_reference.py --seed`）執行

## 12. M3 待辦（2026-10-21 Jacky 決定，M2 不處理）

- 兩次冒煙 3/4 類實測 yaw 集中在 −23.6～−26.8（Ref1 為 −27.3）：要求朝右與正面都被拉回 Ref1 姿勢
- 回眸題的 Ref1 姿勢例外會讓接近照抄的圖入選（smoke002 B002：相似度 0.873、Δyaw 0.5°），M3 需評估
- 估計年齡：兩次冒煙 6 張約 30～35 歲、平均約 32，參考臉 24
- 場景與光線：luna.yaml 加入 lighting_by_scene，拍攝計畫依場景抽光線（只影響之後的 run；smoke002 不重跑）

## 13. AI Toolkit 修改：補齊 token 的位置編號（2026-10-21 Jacky 決定）

- 原因：訓練環境的 transformers 5.5.3 對純文字輸入把補齊 token 的位置編號排成 0..L-1；
  ComfyUI（`Flux3Qwen3VL`）與參考實作固定用的 transformers 4.57 把補齊 token 放在位置 1。
  token ID、對話模板、補齊方式（右側、80 的倍數、151643）兩邊一致，但補齊 token 的輸出向量不同，
  DiT 會讀到這些補齊 token，訓練與生成的文字條件因此不一致
- 修改：`extensions_built_in\diffusion_models\flux3\src\text_encoder.py` 的 `encode_flux3_prompt` 傳入
  `position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)`（與 ComfyUI 相同）；
  訓練與取樣的文字編碼都經過這個函式
- 修改前的 AI Toolkit commit：`04733873cf1da8060fce01316ec45daedbd4a918`
- patch 檔：`patches\ai-toolkit-flux3-pad-position.patch`
  （套用：`git -C C:\Lumen\ai-toolkit apply C:\Lumen\app\patches\ai-toolkit-flux3-pad-position.patch`）
- **更新 AI Toolkit 後必須重新套用 patch，並重新執行 `scripts\lumen\check_text_cond.py` 驗證**；
  階段 5 開訓前會自動執行比對，不通過就不訓練
- 驗證（smoke002；ComfyUI int8 對 AI Toolkit bf16，逐 token cosine 平均）：

  | 句子 | position_ids 修改前／後 | 真正文字 token 修改前／後 | 補齊 token 修改前／後 |
  |---|---|---|---|
  | B002（52＋28 補齊） | 不同／相同 | 0.9998／0.9998 | 0.6875／0.9998 |
  | P1（43＋37 補齊） | 不同／相同 | 0.9998／0.9998 | 0.7804／0.9991 |
  | P2（46＋34 補齊） | 不同／相同 | 0.9999／0.9999 | 0.7066／0.9995 |
