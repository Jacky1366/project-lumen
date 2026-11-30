# CLAUDE.md — Project Lumen

> 本檔是 Claude Code 的工作規格書。每次開始工作前先讀完本檔。
> 設計決定只能由 Jacky 更新本檔；Claude Code **不得**自行更換工具、模型或改變設計。

## 1. 專案目標

在本機建立接近全自動的流水線：以 Luna 的參考圖為起點，自動產生資料集、訓練 Identity LoRA，
讓同一張臉在不同角度、表情、場景下穩定出現。

現階段只處理「建立 Luna 的身份」，不處理社群發布、行銷或任何商業用途。

### 成功標準
- 正面、3/4 側臉、側臉都能辨認出是 Luna
- 改變表情、姿勢、背景時，臉部身份不明顯漂移
- 不被自拍構圖或單一攝影風格綁住
- 結果越來越接近正典 v1.0（身份標準），而不是另一張「好看的臉」
- 流程可重複執行、有完整紀錄、可比較不同版本
- 日常執行只需人工在少數檢查點介入

## 2. 已定案的技術選擇（不得自行更換）

| 項目 | 選擇 |
|---|---|
| 主模型 | FLUX 3 Image Klein（Base 訓練用、Distilled 生成用），M1 確認（2026-10-20，見 `docs/m1-results.md` 第 8 節） |
| 生成參考圖 | Ref1＋Ref2（M1 的 B 組設定：`ReferenceMultiLatent`，擴寫用 Ref1＋Ref2 版）；M1b 比較後確認不加 canonical（2026-10-21，見 `docs/m1b-results.md`）。**朝右的鏡頭**（拍攝清單 facing = frame-right）改用 ref1_flip＋Ref2（順序 ref1_flip、Ref2；擴寫與生成都用），m3a 判定規則三項成立，2026-10-21 確認（見 `docs/m3a-results.md`）。身份相似度仍一律對 Ref1。**例外（只限 #13 階段 B，Jacky 2026-11-28）**：以 G3_03（`reference_derived\canon_src_fd2_G_A_G3_03.png`）為唯一參考圖生成正典候選。**v1.0 資料集（#8，Jacky 2026-11-29）**：以正典 v1.0 為參考圖（同角度優先；翻轉的正典標明 `flip_of`），gpt-image 生成；不掛 Ref1、不用 LoRA |
| 相似度門檻 | **舊標準（對 Ref1，只作紀錄）**：正面 0.60、3/4 0.65、側面 0.50（ArcFace 對 Ref1）。**對正典的門檻在 #6 用正典 v1.0 重新校正**，校正前只記錄、不判定；M2 起設定在 `luna.yaml` 的 `thresholds.identity`（M1 實驗用 `configs\m1\experiment.yaml`） |
| 主模型 repo | `black-forest-labs/flux-3-image-klein`（Distilled，生成）、`black-forest-labs/flux-3-image-klein-base`（訓練）、`black-forest-labs/flux-3-image-klein-comfy`（ComfyUI 用） |
| Prompt upsampler | FLUX 3 Klein 官方要求搭配（9B；`black-forest-labs/flux-3-image-klein-comfy` 內有 int8 版本），與圖片模型依序載入 |
| M1 比較對象（已移除） | FLUX.2 klein 4B：M1 比較後移除，不再使用，不下載 Base 版（M1 用過的生成版檔案仍在 `L:\LumenData\models`） |
| 生成引擎 | ComfyUI（原生 Windows），由 Python 腳本透過 API 呼叫（評估、LoRA 生成）。**例外**：gpt-image（`gpt-image-2.5-sunburst-2026-09-08`，OpenAI API，固定版本），只限 #13 階段 B 的正典候選、#8 的 v1.0 資料集（Jacky 2026-11-29；前置測試見 `docs/v10-pretest-results.md`） |
| 訓練工具 | AI Toolkit（Klein Base）；原生 Windows 失敗則改 WSL2（M0 決定） |
| 篩選工具 | InsightFace（ArcFace）、CLIP、頭部姿態估計、年齡估計 |
| 標註格式 | 自然語言描述 |
| 身份基準 | **正典 v1.0**（2026-11-29 凍結，16 張：正面 7、3/4 左 1、3/4 右 1（翻轉）、側臉左 2、側臉右 2（翻轉）、低頭 3；清單 `docs/canon/v1.0.csv`、`docs/canon/v1.0.sha.txt`；lumen.db `canon` 表；見 `docs/decisions/0004-canon-v1-freeze.md`）。Ref1、Ref2 降為靈感來源，唯讀保留 |

遇到下列情況**停下來回報**，不要自行決定：
- 某工具裝不起來、需要換替代方案
- 分數結果需要設計判斷（例如兩模型分數接近、某角度組幾乎全被淘汰）
- 需要改變資料夾結構、設定檔格式或階段定義

## 3. 環境

- Windows 11 Home、i7-13700F、32GB RAM、內建 SSD 1TB（MSI M371）
- RTX 4070 Ti **12GB VRAM**
- 訓練若需記憶體卸載（offload），系統 RAM 上限 32GB
- 開機待機時其他程式約佔用 **2GB VRAM**；每次開跑前必須檢查可用 VRAM，不足時停下來提醒 Jacky 關閉程式
- 防毒：Norton 360，已排除 `C:\Lumen` 與 `L:\LumenData`
- Norton Web Shield 會攔截 HTTPS（以自己的根憑證重新簽署）；Python 工具需使用
  `L:\LumenData\cache\certs\ca-bundle.pem`（certifi + Norton 根憑證），由 `.env` 的
  `SSL_CERT_FILE`、`REQUESTS_CA_BUNDLE` 指定。重裝 Norton 後根憑證會變，需重新產生此檔
- 程式與環境：`C:\Lumen`（內建硬碟）
- 模型與資料：`L:\LumenData`（USB，NTFS，代號固定為 L:）
- 路徑一律短、不含空格與中文（適用於流水線的程式與資料路徑；`launchers\` 裡給人點擊的捷徑檔名不受此限）
- 指令以 PowerShell 為準

### 資料夾結構
```
C:\Lumen\
├─ app\            本 repo（流水線腳本、CLAUDE.md），Git 管理
│  ├─ characters\luna\luna.yaml   角色設定檔正本（每次 run 複製快照到 runs\<run>\）
│  └─ configs\pipeline.yaml          執行環境與評分工具參數（不分角色）
├─ envs\           comfy / train / qc 三個獨立 Python 環境（不進 Git）
├─ ComfyUI\        （不進 Git）
├─ ai-toolkit\     AI Toolkit（不進 Git）
└─ tmp\            pip 等工具的暫存目錄（僅在指令中設定 TMP/TEMP，不改系統設定）

L:\LumenData\
├─ models\         生成、評分、標註模型（ComfyUI 經 extra_model_paths.yaml 指向此處）
├─ cache\          HF_HOME、pip 等下載快取；certs\ca-bundle.pem
├─ comfy\          ComfyUI 的 output\、input\、temp\（由 start_comfy.ps1 指定）
├─ logs\           安裝與執行 log
├─ experiments\    驗證實驗（如 m1\<YYYYMMDD>_run001\：plan、candidates、eval、logs）
└─ characters\luna\
   ├─ reference\   ref1.png、ref2.png、canonical.png（唯讀）
   ├─ reference_derived\   由參考圖以程式衍生的檔案（ref1_flip.png；唯讀，derived.json 記錄來源）
   └─ runs\<YYYYMMDD>_runNNN\
      ├─ plan\  candidates\  rejected\  dataset\  lora\  eval\
      ├─ luna.yaml、pipeline.yaml   本次 run 使用的設定檔快照（含實際使用的抽樣種子）
      ├─ git_commit.txt             開跑時的 Git commit hash
      └─ manifest.csv
```

### 快取與機密
- `HF_HOME`、`PIP_CACHE_DIR` 等指向 `L:\LumenData\cache\`
- Hugging Face 權杖放在 `.env`（不進 Git），程式從環境變數讀取，不得寫死或印出

### 事前準備（已完成）
- USB 已格式化為 NTFS，代號 L:
- `HF_HOME`、`PIP_CACHE_DIR` 已導向 USB
- `ref1.png`、`ref2.png` 已放入 `reference\` 並設為唯讀
- HF 權杖已放入 `.env`

### M0 實測紀錄
- 生成：int8 upsampler 峰值 **10.2GB**（整張 GPU），開跑前 VRAM 檢查必須保留；
  官方 workflow 預設的 w4a8 upsampler 為備案。int8 圖片模型生成峰值 6.6GB
- 單張生成 133 秒中，取樣只占 3.6 秒，其餘為從 USB 載入模型。
  流水線必須批次處理：upsampler 一次擴寫所有 prompt 後卸載，再載入圖片模型連續生成
- InsightFace 以 CPU 執行（onnxruntime-gpu 缺 CUDA 13 runtime），不占 VRAM
- AI Toolkit 在原生 Windows 可安裝並匯入；無 triton（torch.compile 與部分 torchao kernel 不可用）
- 啟動 ComfyUI 一律用 `scripts\start_comfy.ps1`
- 長時間生成與訓練一律以獨立程序執行（`Start-Process`，log 寫到該 run 的 `logs\`），不用 Claude Code 的背景工作；
  FLUX.2 生成時系統 RAM 約 28～29GB，會觸發 Claude Code 的記憶體保護而被結束
- AI Toolkit 有本地修改：`patches\ai-toolkit-flux3-pad-position.patch`（補齊 token 的位置編號固定為 1，與 ComfyUI 相同；
  修改前 commit `04733873`）。更新 AI Toolkit 後必須重新套用，並執行 `scripts\lumen\check_text_cond.py` 驗證；
  階段 5 開訓前自動比對，不通過不訓練（見 `docs/m2-plan.md` 第 13 節）
- 訓練專用 `MODELS_PATH` = `L:\LumenData\models\aitk`；權重路徑直接指定、HF 離線，開訓 log 必須確認載入 Base
- 訓練前檢查（**暫定**，2026-10-21 依 smoke002 實測訂定，M4 再調整）：可用 VRAM ≥ 10500 MiB、可用 RAM ≥ 20480 MiB，
  不足就不訓練（`pipeline.yaml` 的 `training.preflight`）。smoke002 實測：每步 73.5 秒、VRAM 峰值 11976 MiB、
  RAM 峰值 32587 MiB（兩者都接近上限）；量化、分層卸載、雲端等調整在 M4 比較（`docs/m3-plan.md` C 節）

## 4. 硬性規則

1. **先小後大**：每個階段依序跑三個規模，不得跳過前兩步
   | 規模 | 數量 | 通過條件 |
   |---|---|---|
   | 冒煙測試 | 1～3 張 | 無錯誤、檔案位置與格式正確 |
   | 試點批次 | 10～20 張 | Jacky 看過並同意 |
   | 正式批次 | 數百張 | 自動執行 |
2. **一次只做一個里程碑**，Jacky 驗收後才進下一個；每個里程碑完成時 commit 並打 tag（`m0`、`m1`…）
3. **不刪除任何生成結果**：淘汰圖移到 `rejected\` 並在 manifest 記錄原因
4. **參考圖唯讀**：程式不得寫入 `reference\`；任何編輯一律從原圖出發，不拿編輯過的圖再編輯。
   **身份標準是正典**（canon 表目前的版本；v1.0 見第 2 節「身份基準」）：正典圖可作為參考圖，圖檔唯讀；
   翻轉的正典圖必須標明來源原圖（`docs/canon/<版本>.csv` 的 `flip_of`）。正典新版本只能由 Jacky 逐張核准後凍結。
   Ref1、Ref2 降為靈感來源，唯讀保留，不再作為身份標準。
   其他可作為參考圖的（只有以下三種，均為歷史流程）：
   - 經 Jacky 確認的 canonical 標準臉可作為參考圖
   - Ref1 的水平翻轉 `ref1_flip.png`：由 `ref1.png` 以程式無損水平翻轉（不做其他編輯），**只用於朝右的鏡頭**；
     存放在 `reference_derived\`（唯讀，`derived.json` 記錄來源與 SHA-256），不寫入 `reference\`
     （2026-10-21 m3a 實驗加入；判定規則三項成立，2026-10-21 Jacky 確認正式採用，見 `docs/m3a-results.md`）
   - **只限 #13 階段 B**（Jacky 2026-11-28）：G3_03（gpt-image 以 Ref1 編輯生成的 `fd2_G_A_G3_03`）的唯讀位元組複製
     `canon_src_fd2_G_A_G3_03.png`，存放在 `reference_derived\`（`derived.json` 記錄來源與 SHA-256）；
     階段 B 每一張都只以它為參考，**階段 B 的產出絕不當參考圖**（避免誤差累積）
   其他任何生成圖（包括 LoRA 生成的圖）或編輯過的圖都不得作為參考圖（見規則 14）
5. **12GB VRAM**：一次只載入一個大模型；生成、篩選、訓練依序執行，切換前釋放顯存。
   Prompt upsampler 與圖片模型也必須依序載入，不可同時佔用 VRAM。
   開跑前先檢查可用 VRAM，不足時停下來提醒 Jacky 關閉其他程式。
   模型載入是主要耗時，生成必須批次處理（upsampler 先擴寫全部 prompt → 卸載 → 圖片模型連續生成）
6. **可中斷續跑**：每階段結果即時存檔，重跑時跳過已完成項目
7. **參數寫在設定檔**（`luna.yaml` 或階段設定），不寫死在程式中
8. **一次只改一個變數**，以分數比較結果
9. **每張圖可追溯**：寫入 manifest，欄位見第 6 節
10. **資料來源**：資料集只使用正典圖、以正典為參考生成的圖片，或由這些圖片訓練的 Luna LoRA 生成、
    並通過品質關卡與人工審核的圖片；不混入任何真實人物照片。
    v1.0 資料集＝正典 v1.0 ＋ gpt-image 以正典為參考生成、並經 Jacky 審核（是、沒 K、沒正典理由）的圖（#8，Jacky 2026-11-29）
    正典與資料集可以來自外部生成器（例如 gpt-image），每張都必須標明生成器（規則 13）
11. **成年人呈現**：估計年齡不得低於 **24**（固定絕對下限，不和參考臉連動；Jacky 2026-11-29），未通過者淘汰。
    原意是防止看起來未成年；參考臉改成正典（平均估計 31.0）後，不得用正典的年齡當下限
12. **儲存位置**：所有圖片與生成結果只能存在 `L:\LumenData`，不得寫入 C 槽
13. **生成器標示**（Jacky 2026-11-28 修改，原為「模型一致」）：正典與資料集可以來自外部生成器（例如 gpt-image），
    但每張都必須標明生成器。風險：LoRA 學到外部生成器的畫風——以服裝、光線、場景的多樣性降低，並在 #8 評估確認
14. **自舉（LoRA 生成圖進資料集）**：
    a. 未入正典的生成圖（包括 LoRA 生成的）永遠不得作為參考圖；只有經 Jacky 核准並凍結的正典圖可以（規則 4）
    b. 身份相似度對正典量測：篩選用「同角度最近的正典圖」，另記「對全部正典的平均」；每筆量測記錄對照的正典版本
       （lumen.db `measurements.reference` = `canon:v1.0`）。不得以未入正典的生成圖或其特徵向量作為比較基準，避免越生越偏。
       過去對 Ref1 的量測保留為「舊標準」，不和正典數字混用。對正典的門檻在 #6 校正，校正前只記錄、是否通過以 Jacky 的人工審核為準
       （#13 階段 B 的紀錄見 `docs/decisions/0002-stage-b-similarity-record-only.md`；不回頭改已經跑完的結果）
    c. 每一輪自舉圖入選前都要人工盲測，不能只靠分數
    d. 每一輪記錄估計年齡分布（整體與各角度的最小、最大、平均），以成對比較（新版 vs 正典）為主、估計年齡為輔；
       平均比正典 v1.0 的估計年齡平均（31.0）高 5 歲以上時，報告中標示「年齡偏大」（只標示，不淘汰；淘汰仍依規則 11）。
       **#6 校正前這條只記錄、不判定**（Jacky 2026-11-29）：正典是 gpt-image 生成、LoRA 輸出是 FLUX，FLUX 會顯老 3～5 歲（教訓 17），
       估計器跨生成器不準；年齡判斷以成對比較為主

## 5. 流水線階段（0～7）

| 階段 | 名稱 | 說明 |
|---|---|---|
| 0 | 參考臉準備 | 由 Ref1＋Ref2 生成正面、淡妝、均勻光線的標準臉（canonical）→ **人工檢查點 1** |
| 1 | 拍攝計畫 | 角度 × 場景 × 光線 × 構圖 × 表情，依 A/B/C/D 配額產生拍攝清單 |
| 2 | 資料集生成 | 依拍攝清單產生候選圖。v0：以參考圖編輯（朝右用 ref1_flip＋Ref2，其他用 Ref1＋Ref2），每次從原圖出發；自舉：以前一版 LoRA 只靠觸發詞、不掛參考圖（可替換工具）；v1.0：gpt-image 以正典為參考（第 2 節） |
| 3 | 品質關卡 | 相似度（對 Ref1）、角度、場景、年齡、畫質、重複檢查；配額未滿的組回到階段 2 補圖；自舉圖另須人工盲測（規則 14c） |
| 4 | 標註 | 入選圖的自然語言描述＋觸發詞 |
| 5 | 訓練 | AI Toolkit 訓練 Identity LoRA（Klein Base；可替換工具） |
| 6 | 評估與報告 | 固定測試 prompt、不掛參考圖；排行榜、縮圖總覽、死背率 → **人工檢查點 2** |
| 7 | 自動迭代 | 找出最弱的組別或角度，以目前的 LoRA 自舉補資料（回到階段 2），與前一版資料集合併再訓練下一版；達標則產出 LoRA |

- 每次執行開始前先讀取並驗證 `luna.yaml`，並把 `luna.yaml`、`configs\pipeline.yaml` 的快照複製到該 run 的資料夾，
  同時在 `git_commit.txt` 記錄當時的 Git commit hash（工作目錄有未 commit 的修改時一併註明）
- 兩個自動迴圈：3 → 2（補足配額）、7 → 2（針對弱點補資料）

身份錨點：正典 v1.0（同角度最近的正典圖；另記對全部正典的平均）。舊錨點（Ref1、Ref2 的臉部特徵向量平均值）只作歷史紀錄。
canonical 用於階段 0 的人工檢查點 1，以及品質關卡正面同角度的輔助比對（只作參考）；M3／M5 校正門檻時再評估是否加入錨點。
相似度門檻依角度分組（正面嚴格、側臉放寬），暫定值見第 2 節，M3 初步校正、M5 再校正。

## 6. manifest.csv 欄位

`image_id, shot_item, outfit, group, model, reference, seed, similarity, anchor_similarity, head_yaw, head_pitch,
est_age, blur, face_size, scene_score, status, reject_reason, created_at`

- `similarity`：ArcFace 對同角度最近的正典圖（規則 14b，記錄正典版本）；`anchor_similarity`：對全部正典的平均。正典 v1.0 之前的 manifest 欄位維持原定義（對 Ref1）

`status` 只有 `selected` / `rejected` / `pending`。

## 7. 里程碑

| 里程碑 | 內容 | 驗收 |
|---|---|---|
| **M0** | 環境建置：三個 venv、ComfyUI、快取導向、模型下載、原生／WSL2 訓練可行性測試 | 各環境可匯入核心套件；ComfyUI 以 API 生成 1 張圖並存到 USB；回報 VRAM 與速度 |
| **M1** | 驗證實驗：A～D 4 條件 × 20 道指令 × 2 seed = 160 張（進盲測）＋ E 組 40 張（只自動評分）；自動評分＋人工盲測頁，詳見 `docs/m1-plan.md` | 產出縮圖對照、評分表、依角度相似度分析、門檻建議；依決策規則決定主模型與單／多參考 |
| **M2** | 打通骨架：最小規模接通階段 0～7 | 冒煙規模從生成到報告完整跑完一次，manifest 與資料夾正確；各階段輸出 JSON 摘要 |
| M3 | v0 資料集：v0 拍攝計畫（角度限於參考圖編輯做得到的）、批次生成（朝右 FLIP、其他 B）、品質關卡（v0 需要的檢查、copy_quota、正式規模補圖迴圈、服裝符合指令）、標註完整版；冒煙 → 試點 20 → 正式 40 | 試點 Jacky 看過並同意（含盲測）；正式自動完成，各角度配額達成或缺額已回報；標註抽查；年齡分布記錄 |
| M4 | 訓練加速與 v0 訓練：本機加速測試 → 依事先定好的門檻決定本機或雲端 → 訓練 v0 LoRA | 判定依規則套用；v0 訓練穩定跑完、log 確認載入 Base、文字條件比對通過 |
| M5 | v0 評估與自舉生成：評估報告核心（固定測試 prompt、各角度相似度、盲測、死背率、年齡分布）；v0 只靠觸發詞生成各角度 → 品質關卡＋盲測；照抄／死背偵測改進；門檻再校正 | v0 評估報告 Jacky 看過；自舉圖試點 Jacky 同意 |
| M6 | v1 訓練：v0 資料集＋自舉入選圖合併訓練；訓練參數比較 2～3 組（以 v0 為對照） | v1 對 v0 的比較報告；訓練穩定 |
| M7 | 評估報告完整版與優化迴圈：排行榜、縮圖總覽、跨版本比較；優化迴圈（advise 模式）；docs/operating.md 完整版 | 報告清楚、分數可信 |
| M8 | 自動迭代、總調度、備份：一鍵執行 v(n) → 自舉 → v(n+1)（迭代暫定最多 3 輪） | 產出 LunaV1 |

M3～M8 開工前由 Jacky 補充細節。里程碑於 2026-10-21 依 m3a 結果重排（v0＋自舉），原 M3～M7 的內容去向見 `docs/m3-plan.md` A.6。

**目前進度：M2 完成，下一步 M3（開工前需討論：Ref1 姿勢拉力與照抄例外、方向被拉回 Ref1、估計年齡偏大）**（完成後由 Jacky 更新此行）

## 8. 回報格式

每次結束工作時回報：
- 做了什麼、改了哪些檔案
- 執行結果（數字：張數、耗時、VRAM 峰值、錯誤）
- 需要 Jacky 決定的事項（若有）
- 建議的下一步（不得自行開始下一個里程碑）

## 9. Claude Code 代理

### 角色
- 建置者（M0～M8）：依里程碑實作，遵守本規格書
- 助理（隨時）：回答 Jacky 對執行結果的問題、比較版本、診斷失敗、檢視圖片
- 操作員（M7 起）：執行優化迴圈

### 獨立性
- 核心流水線為純 Python，不得依賴 AI 才能運作
- luna.yaml 的 ai.mode：off / advise / auto
- AI 呼叫失敗（額度、網路、逾時）時自動降級為 off 並繼續，不得中斷流水線
- 從 M2 起，所有階段與評估同時輸出人看的報告與 JSON 摘要
- 維護 docs/operating.md：說明如何執行、讀報告、各參數意義，供代理與 Jacky 使用

### 優化迴圈（操作員）
1. 讀 JSON 摘要，檢視抽樣縮圖（每組上限寫在設定檔）
2. 寫診斷，提出一個調整與預期效果
3. advise：等 Jacky 批准；auto：直接執行
4. 從受影響的最早階段重跑，結果存成新版本，不覆蓋前一輪
5. 比較分數：變好保留，變差還原
6. 寫入 changelog（改了什麼、理由、預期、實際結果）

停止條件（任一）：達到目標分數、預算用完（ai.max_rounds / ai.max_hours）、連續 2 輪無進步。
停止後產生總結報告，指出需要設計層級決定的問題。

### 護欄
- 唯讀：門檻、測試 prompt、身份錨點、評估程式、參考圖
- 只能調整 luna.yaml 中標記為 ai_tunable 的參數，不得超出上下限
- 每輪只改一個變數
- 無人值守（headless）時只允許：修改 luna.yaml、執行流水線指令、讀取檔案。
  不得修改程式碼、安裝套件或變更評估標準
- 設計變更（換工具、改門檻、改架構）只能寫成提案，由 Jacky 決定是否更新本規格書
- 視覺判斷僅供參考；「是不是 Luna」以分數與人工檢查點為準
- 人工檢查點在任何模式都保留：標準臉確認、最終 LoRA 選擇
- M8 前預設 advise；切換 auto 由 Jacky 決定

## 10. 待決定事項

- 觸發詞：M2 前決定
- 主模型、單／多參考：M1 已決定（FLUX 3 Klein、Ref1＋Ref2，見第 2 節）
- 相似度門檻：M1 定出暫定值（第 2 節），M3（v0 盲測）、M5（自舉各角度）用更多樣本重新校正；
  同一批圖兩次人工盲測一致性約 71%（M1b，10/14），校正不能只靠少量盲測
- 年齡下限：尚未決定（M1 實測 Ref1 估計 24 歲；B 組年齡通過率 97.5%）
- 已知弱點（M1）：真正正面（|yaw| < 15°）很少；側臉產出偏低。M1b 測試標準臉作為額外參考圖：未改善
  （「是」比例相同、對 Ref1 相似度較低、每張慢約六成），維持 Ref1＋Ref2。
  m3a：朝右改用 ref1_flip 後方向正確 12/12，但 3/4 與回眸被拉到 ref1_flip 本身的姿勢（10 張正確中 8 張為姿勢照抄）；
  正面改參考圖順序（ORDER）角度改善但身份變差，不採用。正面與其他角度改由自舉解決（M5）
- 訓練在原生 Windows 或 WSL2：M0 決定先用原生 Windows（匯入測試通過），M4 實際訓練時再確認
- InsightFace 改用 GPU：目前用 CPU；大量篩選時若成為瓶頸再改 GPU
- 本機訓練或租雲端：M4（加速測試後依事先定好的門檻決定）
- 估計年齡偏大：生成圖平均 30～33（參考臉 Ref1 24）；每一輪記錄並標示（規則 14d）
- OpenAI 條款：**已確認（2026-11-29，關閉）**。Output 歸客戶；訓練單一角色 LoRA 不屬於「開發競爭模型」，風險低（Jacky 判斷；摘錄見 `docs/license-notes.md`）。條款改版時重新確認
- 正典 v1.0 已知限制：3/4 只有 1 張獨特的臉（3/4 右是它的翻轉）；側臉右 2 張是側臉左的翻轉，Jacky 備註「下巴太突出」但核准。v1.1 或 #8 資料集補強 3/4
- 授權：品質關卡使用 ArcFace 與 Kommunity License 的相容性、跨模型訓練限制，M1 前決定（原文摘錄見 `docs/license-notes.md`）
- 參考圖服裝可能被帶入生成圖（例如 M1 試點 A_18 帶入 Ref1 的短版上衣），M3 品質關卡需加入服裝符合指令的檢查
- 複製偵測改進（M5）：用對齊後臉部裁切圖的畫面相似度（光線、表情、細節）判斷是否複製，
  並結合頭身比例檢查，取代目前只看相似度與 Δyaw 的方式
