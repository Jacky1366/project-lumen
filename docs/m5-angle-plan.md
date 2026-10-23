# m5_angle：多角度工具實驗計畫（只提計畫；未下載、未安裝；2026-10-23）

背景：m5_front（`docs/m5-plan.md` 第 11 節）顯示以 FLUX 3 Klein 參考圖編輯無法同時做到「真正正面」與「Ref1 那張臉」
（R1 被 Ref1 的 3/4 姿勢拉住，\|yaw\| < 10° 只有 6%；RC 正面 75% 但照抄 canonical、盲測「是」0%）。
本實驗測試 **Qwen-Image-Edit-2511 ＋ Multiple-Angles LoRA**，只用 Ref1 原圖，改變相機角度：正面 16 張＋側臉 8 張。

## 0. 開始前必須由 Jacky 決定的規格問題（本計畫不能自行決定）

| # | 問題 | 依據 |
|---|---|---|
| 1 | **規則 13（模型一致）**：「生成資料集的模型與訓練 LoRA 的模型必須相同（同一模型家族）」。Qwen 生成的圖若要進資料集，與 FLUX 3 Klein 訓練不同家族，違反規則 13 | CLAUDE.md 第 4 節 |
| 2 | **第 2 節技術選擇**：生成引擎與主模型已定案（FLUX 3 Klein）；加入 Qwen-Image-Edit 屬於換工具，需 Jacky 更新規格書 | CLAUDE.md 第 2 節 |
| 3 | 本實驗只回答「這個工具能不能做出正面又是 Ref1 的臉」，**結果不進資料集**，直到 1、2 決定 | — |

## 1. 下載清單（全部放在 `L:\LumenData\models\`；合計約 31.3 GB，L: 目前可用 162.4 GB）

| 檔案 | 大小 | 來源（Hugging Face） | 存放路徑 | 授權 |
|---|---|---|---|---|
| `qwen_image_edit_2511_int8_convrot.safetensors`（建議） | 20.5 GB | `Comfy-Org/Qwen-Image-Edit_ComfyUI`／split_files/diffusion_models | `models\diffusion_models\` | Apache-2.0（Qwen/Qwen-Image-Edit-2511） |
| `qwen_2.5_vl_7b_fp8_scaled.safetensors`（文字編碼器） | 9.38 GB | `Comfy-Org/Qwen-Image_ComfyUI`／split_files/text_encoders | `models\text_encoders\` | Apache-2.0 |
| `qwen_image_vae.safetensors` | 254 MB | `Comfy-Org/Qwen-Image_ComfyUI`／split_files/vae | `models\vae\` | Apache-2.0 |
| `qwen-image-edit-2511-multiple-angles-lora.safetensors` | 295 MB | `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` | `models\loras\qwen\` | **Apache-2.0**（模型卡 YAML；repo 內沒有另外的 LICENSE 檔） |
| `Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors`（選用，加速） | 850 MB | `lightx2v/Qwen-Image-Edit-2511-Lightning` | `models\loras\qwen\` | Apache-2.0 |

- 基礎模型：Qwen-Image-Edit-2511，20B 參數，模型卡授權 Apache-2.0（"Qwen-Image is licensed under Apache 2.0."）。
- 多角度 LoRA：fal（Lovis Odin）以 3000+ 張 Gaussian Splatting 渲染訓練；96 個相機姿勢＝8 方位 × 4 仰角 × 3 距離；
  prompt 格式 `<sks> [方位] [仰角] [距離]`，例如 `<sks> front view eye-level shot close-up`；建議強度 0.8～1.0（起始 0.9）。
  步數、CFG：模型卡未寫。
- 放在 `models\` 底下，ComfyUI 經現有 `extra_model_paths.yaml`（`L:/LumenData/models/`）即可讀到，不需改設定、不複製到 C:。
- 下載方式：沿用 `.env` 的 HF 權杖與 `ca-bundle.pem`（不關 SSL 驗證），`HF_HOME` 在 L:；下載前後比對 SHA-256 並記錄。

## 2. 12 GB VRAM 的量化版本

| 版本 | 檔案大小 | 需要另外安裝 | 12 GB 的狀況 | 評估 |
|---|---|---|---|---|
| bf16 | 40.9 GB | 否 | 放不下；RAM 32 GB 也放不下 | 不可行 |
| fp8mixed／fp8_e4m3fn_scaled | 20.5 GB | 否 | 大部分權重放 RAM，逐層搬到 GPU | 可行但慢、RAM 吃緊 |
| **int8_convrot** | 20.5 GB | **否**（本機 ComfyUI 0.42.0 已支援 convrot int8：目前 FLUX 3 Klein 生成就是 int8 convrot，且掛 LoRA 正常） | 同上，部分卸載 | **建議**：與現有量化格式相同、不需安裝任何東西 |
| GGUF Q4_K_M（unsloth） | 13.2 GB | **要**（ComfyUI-GGUF 自訂節點） | 仍略超過 12 GB，少量卸載 | 備案；需安裝自訂節點 |
| GGUF Q3_K_M | 9.92 GB | 要（同上） | 可全部放進 VRAM（文字編碼器另外依序載入） | 品質下降風險最高 |

建議 **int8_convrot**；若實測太慢或 RAM 超過上限，再提 GGUF（需 Jacky 同意安裝自訂節點）。

## 3. 安裝方式與對現有 FLUX 3 工作流程的影響

- **不需要安裝程式**：本機 ComfyUI 0.42.0 已有 `TextEncodeQwenImageEditPlus`（`comfy_extras\nodes_qwen.py`）與 convrot int8 支援；
  沒有自訂節點。只需把模型檔放進上表路徑。
- 不更新 ComfyUI（避免影響 FLUX 3 已驗證的結果與文字條件比對）。若實際載入 2511 時缺節點或報錯 → 停下來回報，不自行更新。
- 對 FLUX 3 工作流程：不改 `luna.yaml`、`pipeline.yaml` 的正式設定；只新增 `configs\m5_angle\experiment.yaml` 與實驗腳本，
  輸出在 `L:\LumenData\experiments\m5_angle\<run>\`。ComfyUI 同一時間只載入一個模型（規則 5），跑完 `/free`。

## 4. 預估時間、VRAM、RAM（未實測，冒煙時量）

| 項目 | 預估 | 依據／說明 |
|---|---|---|
| 首次載入 | 文字編碼器 9.4 GB＋模型 20.5 GB 從 USB 讀取，約 2～4 分鐘 | M0：USB 載入是主要耗時 |
| 每張（官方 40 步、true_cfg 4） | **約 3～6 分鐘** | 20B、權重一半以上在 RAM，每步都要搬；CFG 雙倍計算 |
| 每張（Lightning 8 步） | **約 40～90 秒** | 模型卡稱約 10 倍加速；與多角度 LoRA 併用的相容性模型卡未寫，需冒煙確認 |
| VRAM 峰值 | 接近 12 GB（ComfyUI 自動卸載） | 與 FLUX 3 生成時相同，需開跑前可用 ≥ 9,500 MiB |
| RAM 峰值 | **約 26～30 GB**（上限 32 GB） | 20.5 GB 權重常駐 RAM＋文字編碼器（依序載入後釋放）；超過 30 GB 就停止 |
| 24 張合計 | 40 步：約 1.5～2.5 小時；Lightning：約 20～40 分鐘 | 不含評分（CPU 約 1 分鐘） |

## 5. 實驗設計（草案）

- 輸入：**只有 Ref1 原圖**（`reference\ref1.png`，唯讀；不用 Ref2、canonical、ref1_flip）。
- 條件：單一條件（Qwen-Image-Edit-2511 int8＋多角度 LoRA 0.9）；設定比較（40 步 vs Lightning 8 步）只在冒煙做，
  正式只跑一種（冒煙後由 Jacky 選）。
- 正面 16 張：`<sks> front view eye-level shot close-up`、`… medium shot` × 8 seed；
  側臉 8 張：`<sks> left side view eye-level shot medium shot` 4 seed、`<sks> right side view …` 4 seed。
- 冒煙 3 張（正面 close-up、正面 medium、左側）→ 通過條件：無錯誤、檔案在 L:、C 槽無新圖、偵測到臉、RAM 峰值 ≤ 30 GB、
  記錄每張秒數 → 正式 24 張。
- 評分：同 m5_front（`FaceScorer`：對 Ref1 相似度、yaw、年齡、canonical 相似度只記錄）；另記錄對 Ref1 的照抄旗標、
  服裝與背景是否沿用 Ref1（多角度 LoRA 只改相機，預期服裝、背景與 Ref1 相同——作為資料集時會是問題，只記錄）。
- 盲測：臉部裁切、對 Ref1、與 m5_front 的 R1 各 8 張混合洗牌（作為對照）；報告兩種「是」比例。

## 6. 判定規則草案（Jacky 確認後寫進設定檔並 commit，開跑後不改）

正式 24 張中：

| 項目 | 條件 |
|---|---|
| 正面角度 | 正面 16 張中 \|yaw\| < 10° 的比例 **≥ 75%** |
| 身份（盲測） | 「是」比例（不確定算非「是」）**≥ 50%**（另列不確定不計入的比例） |
| 年齡 | 平均估計年齡 **≤ 27**，且**沒有低於 24** 的圖 |
| 相似度 | 對 Ref1 相似度平均 **≥ 0.60** |
| 側臉 | 側臉 8 張的角度正確率與相似度只記錄，不列入判定 |

- 全部成立 → 工具「可行」；仍需 Jacky 決定第 0 節的規則 13 與技術選擇問題後，才能用於資料集。
- 任一不成立 → 不採用，回報差距。
- 規則是採用的必要條件，不是充分條件（同 m5_front：照抄、年齡、服裝沿用等仍可由 Jacky 否決）。

## 7. 需要 Jacky 決定

1. 第 0 節：規則 13 與第 2 節技術選擇（是否允許另一模型家族的生成圖進資料集；若不允許，本實驗的用途）。
2. 下載約 31.3 GB（int8_convrot、文字編碼器、VAE、多角度 LoRA、Lightning 8 步 LoRA）。
3. 量化版本：int8_convrot（建議，不需安裝）或 GGUF（需安裝 ComfyUI-GGUF）。
4. 40 步或 Lightning 8 步（冒煙比較後決定）。
5. 判定規則草案的數字；側臉是否也列入判定。

資料來源：
[fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA)、
[Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)、
[Comfy-Org/Qwen-Image-Edit_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/tree/main/split_files/diffusion_models)、
[Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files)、
[lightx2v/Qwen-Image-Edit-2511-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)、
[unsloth/Qwen-Image-Edit-2511-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF)、
[ComfyUI 文件：Qwen-Image-Edit-2511](https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511)（2026-10-23 讀取）
