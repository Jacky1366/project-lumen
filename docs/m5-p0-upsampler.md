# M5 P0：訓練標註與推論文字是否一致（upsampler 檢查）

2026-10-23，只讀檔、不用 GPU、不生成。run：`20261021_v0full001`。
token 數用本機 ComfyUI 的 `Flux3Tokenizer`（Qwen2Tokenizer，與 AI Toolkit 的文字條件已由 `check_text_cond.py` 比對一致）計算，
不含對話模板；兩邊都另外包上同一個模板 `<|im_start|>user\n{文字}<|im_end|>\n<|im_start|>assistant\n`。

## 1. 各環節是否經過 upsampler

| 環節 | 經過 upsampler？ | 依據 |
|---|---|---|
| v0 資料集**生成**（階段 2，參考圖編輯） | **是**（每個拍攝項目擴寫一次） | `plan\upsampled.json`（130 筆，`instruction` → `upsampled`） |
| v0 **訓練**（AI Toolkit） | **否**：直接讀 `dataset\*.txt` | `lora\...\config.yaml`：`caption_ext: txt`、`cache_text_embeddings: true`；AI Toolkit flux3 程式沒有 upsampler |
| v0 評估第一段（Distilled）、D1、D2（Base） | **否** | `generation.jsonl` 的 `graph_nodes` 只有 `CLIPTextEncode`（沒有 `TextGenerate`）；送進文字編碼器的就是 `prompt` 欄位 |

## 2. 訓練標註（AI Toolkit 實際讀到的原文）

| 圖 | 角度（yaw） | 字數／token | 原文 |
|---|---|---|---|
| A003 | 正面（−14.9°） | 27／37 | a photo of lnaxv, a woman facing the camera, close-up, wearing an oversized graphic tee with denim shorts, calm expression, natural makeup, in a bookstore, window light |
| A049 | 3/4 左（−24.7°） | 33／45 | a photo of lnaxv, a woman in three-quarter view facing left, half-body shot, wearing an oversized sweatshirt with bike shorts, soft smile, natural makeup, in a living room at home, warm indoor light |
| B074 | 低頭（−23.6°） | 28／40 | a photo of lnaxv, a woman looking down, in three-quarter view facing left, half-body shot, wearing a cream knit sweater, laughing, natural makeup, in a cafe, window light |

資料集 23 張標註：平均 29.6 字（26～35）、41.9 token。

同一批圖**生成時**用的擴寫文字（不是訓練標註，只作對照）：平均 194.5 字（130 筆）；A003／A049／B074 分別 186／194／190 字、
230／236／224 token，**都沒有 lnaxv**，都有「young」，都有臉、眼、眉、鼻、唇、膚色（fair）、髮型（wavy brown hair, blonde highlights）描述。

## 3. 評估：原始 prompt 與送進文字編碼器的文字

評估不經 upsampler，兩者相同；同一題在各條件、各 seed、第一段與 D2 都完全相同（每題只有 1 種文字）。

| 題 | 角度 | 原始 prompt ＝ 送進文字編碼器的文字 | 字數／token | lnaxv | 年齡字眼 | 外觀描述 |
|---|---|---|---|---|---|---|
| E01 | 正面 | a photo of lnaxv, a woman facing the camera, close-up, wearing a cream knit sweater, soft smile, natural makeup, in a cafe, window light | 24／34 | 完整，3 token（` ln`、`ax`、`v`），第 4 個 token（index 3） | 無 | 無 |
| E03 | 3/4 右 | a photo of lnaxv, a woman in three-quarter view facing right, half-body shot, wearing a plaid button-up shirt, soft smile, natural makeup, in a park, overcast light | 27／41 | 同上 | 無 | 無 |
| E04 | 側臉左 | a photo of lnaxv, a woman in side profile facing left, half-body shot, wearing a camel cardigan, calm expression, natural makeup, in a living room at home, window light | 29／40 | 同上 | 無 | 無 |

- 與訓練標註的差距：評估 10 題平均 28.3 字，訓練標註平均 29.6 字（差 −1.3 字）；句型、觸發詞位置完全相同。
- 「外觀描述」以關鍵字比對（臉、眼、眉、鼻、唇、頰、下巴、膚色、髮型、髮色、族裔）；「年齡字眼」比對 young、twenties、
  thirties、mature、數字年齡等。訓練標註與評估 prompt 都是 0 個。

## 4. 同一題不同 seed，upsampler 的輸出是否不同

| 環節 | 結果 |
|---|---|
| 評估（第一段、D1、D2） | 不經 upsampler；兩個 seed 的文字完全相同 |
| v0 資料集生成 | 每個拍攝項目只擴寫一次（`upsampled.json` 一項一筆），130 個項目都只有 1 個 seed，**沒有可比較的資料**；upsampler 設定 `top_k: 1`（每步只取機率最高的 token），推論上不受 seed 影響 |

## 5. 官方外部 VLM 的 system prompt

`black-forest-labs/flux-3-image-klein` 的 `src/flux3/pup_prompts_external_vlm.json`：本機 **沒有**
（`C:\Lumen`、`L:\LumenData` 全部搜尋 `pup_prompts*`，0 筆）。依指示未下載。
本機有的是 upsampler 擴寫用的 system prompt（`configs/pipeline/upsampler_edit_system_prompt.txt`，從 M1 複製），
以及 ComfyUI 官方模板裡的文字生圖 system prompt（`comfyui_workflow_templates_json` 的 `image_flux3_klein_t2i.json`）。

## 6. 觀察（只列事實）

- 訓練與評估的文字一致（同模板、同長度、都有 lnaxv、都沒有年齡與外觀描述）。
- 資料集圖片是用約 195 字、含「young」與完整臉部／髮型描述的擴寫文字生成的，但訓練標註是約 30 字的模板句，
  不含這些描述。
- 官方 Klein 的生成流程預設經過 upsampler；本專案的 LoRA 評估與訓練都不經過。
