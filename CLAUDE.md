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
- 結果越來越接近 Reference 1，而不是另一張「好看的臉」
- 流程可重複執行、有完整紀錄、可比較不同版本
- 日常執行只需人工在少數檢查點介入

## 2. 已定案的技術選擇（不得自行更換）

| 項目 | 選擇 |
|---|---|
| 主模型 | FLUX 3 Image Klein（Base 訓練用、Distilled 生成用），由 M1 確認 |
| 主模型 repo | `black-forest-labs/flux-3-image-klein`（Distilled，生成）、`black-forest-labs/flux-3-image-klein-base`（訓練）、`black-forest-labs/flux-3-image-klein-comfy`（ComfyUI 用） |
| Prompt upsampler | FLUX 3 Klein 官方要求搭配（9B；`black-forest-labs/flux-3-image-klein-comfy` 內有 int8 版本），與圖片模型依序載入 |
| 備用模型 | FLUX.2 klein 4B：`black-forest-labs/FLUX.2-klein-4B`（生成）、`black-forest-labs/FLUX.2-klein-base-4B`（訓練），Apache 2.0 |
| 生成引擎 | ComfyUI（原生 Windows），由 Python 腳本透過 API 呼叫 |
| 訓練工具 | AI Toolkit（Klein Base）；原生 Windows 失敗則改 WSL2（M0 決定） |
| 篩選工具 | InsightFace（ArcFace）、CLIP、頭部姿態估計、年齡估計 |
| 標註格式 | 自然語言描述 |
| 身份基準 | Reference 1 為主，Reference 2 輔助 |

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
- 程式與環境：`C:\Lumen`（內建硬碟）
- 模型與資料：`L:\LumenData`（USB，NTFS，代號固定為 L:）
- 路徑一律短、不含空格與中文
- 指令以 PowerShell 為準

### 資料夾結構
```
C:\Lumen\
├─ app\            本 repo（流水線腳本、CLAUDE.md），Git 管理
├─ envs\           comfy / train / qc 三個獨立 Python 環境（不進 Git）
└─ ComfyUI\        （不進 Git）

L:\LumenData\
├─ models\         生成、評分、標註模型
├─ cache\          HF_HOME、pip 等下載快取
└─ characters\luna\
   ├─ reference\   ref1.png、ref2.png、canonical.png（唯讀）
   ├─ luna.yaml    角色設定檔
   └─ runs\<YYYYMMDD>_runNNN\
      ├─ plan\  candidates\  rejected\  dataset\  lora\  eval\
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

## 4. 硬性規則

1. **先小後大**：每個階段依序跑三個規模，不得跳過前兩步
   | 規模 | 數量 | 通過條件 |
   |---|---|---|
   | 冒煙測試 | 1～3 張 | 無錯誤、檔案位置與格式正確 |
   | 試點批次 | 10～20 張 | Jacky 看過並同意 |
   | 正式批次 | 數百張 | 自動執行 |
2. **一次只做一個里程碑**，Jacky 驗收後才進下一個；每個里程碑完成時 commit 並打 tag（`m0`、`m1`…）
3. **不刪除任何生成結果**：淘汰圖移到 `rejected\` 並在 manifest 記錄原因
4. **參考圖唯讀**：程式不得寫入 `reference\`；任何編輯一律從原圖出發，不拿編輯過的圖再編輯
5. **12GB VRAM**：一次只載入一個大模型；生成、篩選、訓練依序執行，切換前釋放顯存。
   Prompt upsampler 與圖片模型也必須依序載入，不可同時佔用 VRAM。
   開跑前先檢查可用 VRAM，不足時停下來提醒 Jacky 關閉其他程式
6. **可中斷續跑**：每階段結果即時存檔，重跑時跳過已完成項目
7. **參數寫在設定檔**（`luna.yaml` 或階段設定），不寫死在程式中
8. **一次只改一個變數**，以分數比較結果
9. **每張圖可追溯**：寫入 manifest，欄位見第 6 節
10. **資料來源**：資料集只使用由 Luna 參考圖生成的圖片，不混入任何真實人物照片
11. **成年人呈現**：年齡檢查不得低於參考臉的估計年齡，未通過者淘汰
12. **儲存位置**：所有圖片與生成結果只能存在 `L:\LumenData`，不得寫入 C 槽

## 5. 流水線階段（0～7）

| 階段 | 名稱 | 說明 |
|---|---|---|
| 0 | 角色設定 | 讀取 `luna.yaml`，驗證設定 |
| 1 | 參考準備 | 由 Ref1 生成正面、淡妝、均勻光線的標準臉 → **人工檢查點 1** |
| 2 | 生成 | 依拍攝清單以參考圖編輯產生候選圖（可替換工具） |
| 3 | 品質關卡 | 身份、角度、場景、年齡、畫質、重複檢查；不足的組回到階段 2 補圖 |
| 4 | 資料集組裝 | 依配額選圖、自然語言標註 |
| 5 | 訓練 | AI Toolkit 訓練 Identity LoRA（可替換工具） |
| 6 | 評估 | 固定測試 prompt、不掛參考圖；未達標則針對最弱組補資料再訓練 |
| 7 | 報告 | 排行榜與縮圖總覽 → **人工檢查點 2** |

身份錨點：Ref1、Ref2、canonical 的臉部特徵向量平均值。
相似度門檻依角度分組（正面嚴格、側臉放寬），數值於 M1 後填入。

## 6. manifest.csv 欄位

`image_id, shot_item, group, model, reference, seed, similarity, head_yaw, head_pitch,
est_age, blur, face_size, scene_score, status, reject_reason, created_at`

`status` 只有 `selected` / `rejected` / `pending`。

## 7. 里程碑

| 里程碑 | 內容 | 驗收 |
|---|---|---|
| **M0** | 環境建置：三個 venv、ComfyUI、快取導向、模型下載、原生／WSL2 訓練可行性測試 | 各環境可匯入核心套件；ComfyUI 以 API 生成 1 張圖並存到 USB；回報 VRAM 與速度 |
| **M1** | 驗證實驗：4 條件 × 20 道指令 = 80 張；自動評分＋人工盲測頁 | 產出縮圖對照、評分表、依角度相似度分析、門檻建議 |
| **M2** | 最小規模接通階段 0～7 | 冒煙規模完整跑完一次，manifest 與資料夾正確 |
| M3～M7 | 逐段擴大規模與提升品質 | 開工前由 Jacky 更新本節細節 |
| M8 | 自動迭代迴圈（暫定最多 3 輪） | 開工前由 Jacky 更新本節細節 |

**目前進度：M0 進行中**（完成後由 Jacky 更新此行）

## 8. 回報格式

每次結束工作時回報：
- 做了什麼、改了哪些檔案
- 執行結果（數字：張數、耗時、VRAM 峰值、錯誤）
- 需要 Jacky 決定的事項（若有）
- 建議的下一步（不得自行開始下一個里程碑）

## 9. 待決定事項

- 觸發詞：M2 前決定
- 主模型、單／多參考、相似度門檻、年齡下限：M1
- 訓練在原生 Windows 或 WSL2：M0
- 本機訓練或租雲端：M5～M6
- 授權：品質關卡使用 ArcFace 與 Kommunity License 的相容性、跨模型訓練限制，M1 前決定（原文摘錄見 `docs/license-notes.md`）
