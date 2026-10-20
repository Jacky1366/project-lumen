# M1 驗證實驗計畫

> 狀態：**草案，待 Jacky 確認**。本文件只做規劃；確認前不下載、不生成。
> 依據：CLAUDE.md（第 2、4、7 節、M0 實測紀錄）與 `docs/project-plan.md` 第十節。兩者衝突時以 CLAUDE.md 為準。

## 0. 目的

用相同的 20 道編輯指令比較各條件，回答 project-plan.md 第十節的三個問題：

1. 哪個模型最能保留 Luna 的臉？
2. 用一張參考圖還是兩張比較好？
3. 相似度分數多少以上，才是「看起來就是 Luna」？（依角度分組）

另外回答一個附帶問題：FLUX.2 klein 是否需要 upsampler（E 組）。

## 1. 實驗條件

| 條件 | 模型 | 參考圖 | 提示詞 | 張數 | 人工盲測 |
|---|---|---|---|---|---|
| A | FLUX 3 Image Klein（Distilled，int8） | Ref1 | 擴寫（Ref1 版） | 20 × 2 seed = 40 | 是 |
| B | FLUX 3 Image Klein（Distilled，int8） | Ref1 + Ref2 | 擴寫（Ref1+2 版） | 40 | 是 |
| C | FLUX.2 klein 4B（Distilled，BF16） | Ref1 | 擴寫（Ref1 版） | 40 | 是 |
| D | FLUX.2 klein 4B（Distilled，BF16） | Ref1 + Ref2 | 擴寫（Ref1+2 版） | 40 | 是 |
| E | FLUX.2 klein 4B（Distilled，BF16） | Ref1 | **原始短指令**（不擴寫） | 40 | 否，只自動評分 |

- 合計 **200 張**：A～D 160 張進人工盲測，E 組 40 張只做自動評分
- 取樣設定（官方建議）：
  - FLUX 3 Klein：16 步、CFG 1.0、euler + simple
  - FLUX.2 klein 4B：4 步、CFG 1.0、euler + Flux2Scheduler
- E 組與 C 組只差提示詞，其他（模型、參考圖、seed、解析度）都相同，比較兩組就能單獨看出 upsampler 的效果（一次只改一個變數）
- 每次編輯都從原始 `ref1.png`／`ref2.png` 出發（唯讀讀取），不拿生成圖再編輯
- ComfyUI 接法依各自的官方範本（本機 `comfyui_workflow_templates_json`）：
  - FLUX 3 Klein：`ReferenceMultiLatent`（參考圖同時加入 positive 與 negative）→ `KSampler`
  - FLUX.2 klein：每張參考圖 `VAEEncode` → `ReferenceLatent` 串接 → `CFGGuider` → `SamplerCustomAdvanced`

## 2. 20 道指令草稿

- 指令用英文短句，交給 upsampler 擴寫；E 組直接使用這些原句。主體一律稱為 “the woman in the image”
- 角度組（`group`）供評分分組；`scene` 供 CLIP 場景比對
- 服裝一律日常、完整；不涉及任何年齡變化

| # | group | scene | 指令 |
|---|---|---|---|
| 01 | front | cafe | Show the woman in the image sitting at a window table in a cozy café, facing the camera with a soft smile, warm afternoon light. |
| 02 | front | home | The woman in the image stands in her bright living room, looking straight at the camera with a neutral expression, soft overcast daylight from a window. |
| 03 | front | street | Waist-up photo of the woman in the image on a busy city sidewalk, facing the camera and laughing, midday sun. |
| 04 | front | bookstore | The woman in the image holds an open book between the shelves of a bookstore, looking up at the camera with a calm expression, warm indoor lighting. |
| 05 | 3q_left | cafe | The woman in the image at a café counter, head turned three-quarters to her right (toward frame-left), slight smile, morning light. |
| 06 | 3q_left | park | The woman in the image sits on a park bench in autumn, face in three-quarter view toward frame-left, thoughtful expression, golden-hour light. |
| 07 | 3q_left | home | The woman in the image in her kitchen, three-quarter view facing frame-left, pouring tea, soft window light. |
| 08 | 3q_right | bookstore | The woman in the image browses a shelf in a bookstore, head in three-quarter view toward frame-right, focused expression, warm lamp light. |
| 09 | 3q_right | street | The woman in the image waits at a crosswalk, three-quarter view toward frame-right, wind in her hair, cool evening light. |
| 10 | 3q_right | office | The woman in the image at a desk with a laptop, three-quarter view toward frame-right, gentle smile, cool fluorescent office light. |
| 11 | profile | cafe | Strict side profile of the woman in the image facing frame-left, sipping coffee at a café table, even daylight. |
| 12 | profile | street | Strict side profile of the woman in the image facing frame-right, walking past shop windows, overcast light. |
| 13 | profile | home | Side profile of the woman in the image looking out of a window at home, facing frame-left, soft natural light. |
| 14 | down | bookstore | The woman in the image looks down at a book she is reading in a bookstore armchair, head tilted down, warm reading-lamp light. |
| 15 | down | home | The woman in the image looks down at her phone while sitting on a sofa at home, relaxed expression, evening lamp light. |
| 16 | over_shoulder | street | The woman in the image walks away along a city street and glances back over her shoulder toward the camera, late-afternoon sun. |
| 17 | over_shoulder | park | The woman in the image looks back over her shoulder toward the camera in a park path, smiling, dappled shade. |
| 18 | hard_far | street | Full-body photo of the woman in the image standing far away at the end of a long pedestrian street, small in frame, natural daylight. |
| 19 | hard_backlit | park | Backlit side profile of the woman in the image against a bright sunset sky, rim light on her face, facing frame-right. |
| 20 | hard_low_light | cafe | The woman in the image in a dim café at night, three-quarter view, lit only by a single candle on the table. |

- 困難題：18（遠距全身）、19（逆光側臉）、20（低光源）
- 場景分布：cafe 5、street 5、home 4、bookstore 3、park 3、office 1

## 3. 公平性設計

### 3.1 共用擴寫結果
- FLUX 3 Klein 的**編輯用** upsampler 會同時看參考圖（官方範本把參考圖接進 `TextGenerate` 的 image 輸入）。
  所以擴寫結果與參考圖組合有關，必須依參考圖組合各擴寫一份：
  - 20 指令 × {Ref1, Ref1+Ref2} = **40 次擴寫**
  - A 與 C 共用「Ref1」那份，B 與 D 共用「Ref1+2」那份 → **兩個模型拿到的文字完全相同**
- 每道指令只擴寫一次，兩個 seed 共用同一份擴寫結果，讓 seed 只影響生成
- 使用官方編輯範本的 system prompt 與取樣參數（`repetition_penalty` 1.05、`presence_penalty` 0；與 t2i 範本不同）
- 40 次擴寫一次完成 → 存成 `plan\upsampled.json` → `/free` 卸載，之後兩個模型都只讀這份檔案
- 擴寫輸出是一般英文指令句，不含 `<ref_image_n>` 標記，FLUX.2 klein 也能直接使用

### 3.2 其他固定項目
- **解析度**：全部 832×1216，與 Ref1、Ref2 原尺寸相同（約 1MP，16 的倍數），參考圖不縮放
- **Seed**：每道指令 2 個固定 seed（共 40 個，寫在設定檔），所有條件共用。兩個模型都用 `EmptyFlux2LatentImage`、相同的 latent 形狀，所以同一個 seed 會產生相同的初始雜訊
- **步數**：各用官方建議值（見第 1 節）
- **生成順序**：同一模型的所有圖片連續生成，不在兩個模型之間來回切換（符合 M0 的批次處理結論）

### 3.3 已知限制
- 每格 2 張，仍然只能粗略分辨「模型差異」與「seed 運氣」；結果的不確定性會在報告中一併列出
- 擴寫是用 FLUX 3 Klein 的 upsampler 寫的，可能比較符合 FLUX 3 的提示風格；E 組用來檢查 FLUX.2 是否因此吃虧

## 4. 自動評分

對全部 200 張（A～E）評分。

| 項目 | 方法 | 工具 | 需額外安裝／下載 |
|---|---|---|---|
| 身份相似度 | ArcFace 特徵向量的餘弦相似度：對 Ref1（主要依據）、Ref2、兩者平均。依 `group` 與實測 yaw 分組統計 | InsightFace `buffalo_l`（w600k_r50） | 無（M0 已有） |
| 角度驗證 | 實測 pitch／yaw／roll，與 `group` 的目標範圍比對（例：front \|yaw\|<15°、3/4 20～55°、profile >60°）。開跑前先用 Ref1 和水平翻轉後的 Ref1（只在記憶體中處理）確認左右正負號 | InsightFace `1k3d68`（`face.pose`） | 無 |
| 年齡估計 | 每張臉的估計年齡，與 Ref1 的估計值（M0：24）比較；分布供 M1 決定年齡下限（規則 11） | InsightFace `genderage` | 無；精度約 ±5 歲，只當參考 |
| 場景符合度 | CLIP zero-shot：圖片對 6 個場景描述做分類，看指定場景是否排第 1，並記錄分數差距 | open_clip ViT-L/14（OpenAI 權重） | 是：qc 環境加裝 torch、open_clip_torch，並下載模型（見第 7 節） |
| 失敗率 | 依條件、依角度組統計：生成錯誤、偵測不到臉、多張臉、det_score 過低、角度不符 | 上述結果彙整 | 無 |
| 畫質 | 臉部區域的 Laplacian 變異數（`blur`）、臉框占比（`face_size`） | OpenCV | 無 |
| 生成速度 | 每張秒數（ComfyUI history 的執行時間）；模型載入時間另外記錄 | ComfyUI API | 無 |
| VRAM 峰值 | 每個階段輪詢 nvidia-smi（沿用 M0 的方法） | `check_vram.py` | 無 |

- 正側面（profile、hard_backlit）偵測器可能抓不到臉，這本身也會計入失敗率；這兩組的失敗率會單獨列出，不和其他組混在一起
- 平均相似度只計算偵測到臉的圖片；偵測失敗另外計入失敗率，兩個數字一起看
- 結果寫入 `manifest.csv`（CLAUDE.md 第 6 節的欄位；`model`＝條件代號，`reference`＝ref1 或 ref1+ref2），另外輸出 `eval\scores.json`

## 5. 人工盲測頁

- 範圍：**A～D 共 160 張**（E 組不放入）
- 由腳本產生，存放在 `runs\<run>\eval\blind\`：
  - 160 張圖以隨機 ID 重新命名後複製（原檔保留，約 225MB），頁面看不出條件
  - `key.json` 存「ID → 條件、指令、seed」與洗牌用的 seed；頁面**不讀取**這個檔案
- 頁面內容：
  - 頂端固定顯示 Ref1、Ref2 供比對
  - 160 張縮圖依固定的隨機順序排列，點擊放大
  - 每張三個按鈕：**是 Luna／不確定／不是 Luna**，另有可選的備註欄，並顯示進度（已標 n/160）
  - 自動暫存在瀏覽器 localStorage，避免中途關閉後遺失
- 存檔：
  - 建議：用 qc 環境的小型本機伺服器（Python 標準函式庫）開啟頁面，按「儲存」直接寫入 `eval\blind\results.json`
  - 備案：直接開啟 HTML 檔，按「匯出 JSON」下載後，手動放進同一個資料夾
- 盲測做完後才由腳本合併 `key.json` 與 `results.json`，產生各條件的人工通過率
- 預估人工時間：160 張約 20～30 分鐘

## 6. 決策規則

### 6.1 原文（`docs/project-plan.md` 第十節）
- 主要依「標為是 Luna 的比例」與平均相似度，選出最高的條件
- 差距很小時，優先選社群資源較成熟的 FLUX.2 klein
- 四組「是 Luna」比例都低於一半時暫停，重新評估其他方案（例如 Qwen-Image-Edit 或身份控制工具）

### 6.2 「差距很小」的定義（Jacky 指定）
兩個條件「是 Luna」比例相差 **10 個百分點以內**，**且**平均相似度相差 **0.02 以內**。

### 6.3 計算方式
- 「是 Luna」比例：該條件 40 張中被標為「是 Luna」的比例（「不確定」不算是）
- 平均相似度：該條件所有偵測到臉的圖片，對 Ref1 的 ArcFace 相似度平均
  （身份錨點本來是 Ref1、Ref2、canonical 的平均，但 canonical 要到階段 0 才產生；而且 B、D 有用到 Ref2，以 Ref1 為準比較公平）
- 評分表另外列出「對 Ref2」與「對 Ref1+Ref2 平均」的相似度，**只作參考資訊，不納入決策**
- 「四組」指 A～D；E 組不參與選擇主模型

### 6.4 套用順序
1. A～D 的「是 Luna」比例都 < 50% → **暫停**，回報 Jacky，不做選擇
2. 選出第一名：「是 Luna」比例最高、平均相似度也最高的條件
3. 第一名與第二名差距很小（6.2），且兩者是不同模型 → 選 FLUX.2 klein 那一個
4. 決定主模型後，在該模型的單參考與雙參考之間用同一套比較

### 6.5 需要 Jacky 確認的解讀
- 兩項指標指向不同條件（例如比例 A 最高、相似度 C 最高），而且差距超過 6.2 的範圍 → 我會**回報 Jacky**，不自行決定
- 單參考與雙參考差距很小時，原文沒有偏好規則 → **回報 Jacky**
- 相似度門檻：用各角度組的相似度分布，對照人工「是 Luna」的標記，找出區分是／不是的分數；結果是**建議值**，由 Jacky 決定是否寫進設定

## 7. 下載清單（確認前不下載）

### 7.1 FLUX.2 klein 4B（ComfyUI）

| 檔案 | 來源 repo | 大小 | 存放路徑 |
|---|---|---|---|
| `flux-2-klein-4b.safetensors`（圖片模型，BF16 單檔） | `black-forest-labs/FLUX.2-klein-4B`（官方，Apache 2.0） | 7,751,105,712 B（7.75 GB） | `L:\LumenData\models\diffusion_models\` |
| `qwen_3_4b.safetensors`（文字編碼器，bf16） | `Comfy-Org/vae-text-encorder-for-flux-klein-4b` → `split_files/text_encoders/` | 8,044,982,048 B（8.04 GB） | `L:\LumenData\models\text_encoders\` |
| `flux2-vae.safetensors` | — | — | **不用下載**：與 M0 已下載的檔案雜湊相同（oid `868fe7b343cc`） |

- 官方 repo 的 BF16 單檔，與 Comfy-Org 打包的同名檔案雜湊相同（oid `ec3d4e733a77`），可以直接用 ComfyUI 的 `UNETLoader` 載入
- 文字編碼器用 Comfy-Org 版本（Jacky 已同意）：BFL 官方 repo 只有 diffusers 分片格式
- Base 版（訓練用）M1 不需要

### 7.2 評分

| 項目 | 來源 | 大小 | 存放路徑 |
|---|---|---|---|
| CLIP ViT-L/14（OpenAI）`open_clip_model.safetensors` | `timm/vit_large_patch14_clip_224.openai` | 1,710,517,724 B（1.71 GB） | `L:\LumenData\models\clip\` |
| qc 環境：torch 2.14.1 + torchvision（cu130） | PyTorch index（M0 已在 `L:\LumenData\cache\pip` 有快取） | 預計多半從快取取得 | `C:\Lumen\envs\qc`（約 5GB） |
| qc 環境：open_clip_torch（含 timm、ftfy） | PyPI | 數 MB | `C:\Lumen\envs\qc` |
| 頭部姿態、年齡 | InsightFace `buffalo_l` | 0（已有） | — |

- **合計新下載：約 17.5 GB**（7.75 + 8.04 + 1.71），另加 torch（若快取未命中約 3 GB）
- 選用 ViT-L/14 是因為它最小（1.71 GB）。較強的備案：ViT-H/14 laion2B（3.94 GB）、SigLIP2 so400m（4.54 GB）
- 附帶效果（不在本次範圍）：torch 自帶 CUDA 13 的 DLL，日後若要讓 InsightFace 改用 GPU，可能就不用另外下載 CUDA runtime

## 8. 耗時與 VRAM 預估

根據 M0：USB 讀取約 200 MB/s（9.75GB 的 upsampler 約 50 秒載入），t2i 取樣 1MP 約 4.4 it/s。
以下為**估計值**，誤差可能到 2 倍；參考圖會讓 token 數增加，取樣速度依此推算。

| 階段 | 內容 | 預估時間 | 預估 VRAM 峰值 |
|---|---|---|---|
| 0 | 開跑前 VRAM 檢查（需 ≥ 9.5GB 可用） | — | — |
| 1 | upsampler 載入（9.75 GB）+ 40 次擴寫（含看圖） | 載入約 1 分 + 40 × 10～20 秒 ≈ **8～15 分** | 約 10.5～11.5 GB（看圖會比 M0 的 10.2 GB 高，**有卸載到 RAM 的風險**） |
| — | `/free` | 數秒 | 回到約 1 GB |
| 2 | FLUX 3 Klein：載入（10.7 GB）+ A、B 共 80 張，16 步 | 載入約 1 分 + 80 × 8～15 秒 ≈ **12～21 分** | 約 7～9 GB |
| — | `/free` | 數秒 | — |
| 3 | FLUX.2 klein 4B：載入（16.1 GB：BF16 模型 7.75 + 文字編碼器 8.04 + VAE）+ C、D、E 共 120 張，4 步 | 載入約 1.5 分 + 120 × 3～6 秒 ≈ **7～14 分** | 約 9～10 GB（BF16 模型 7.75 GB 加上參考圖；文字編碼器 8 GB 在編碼時佔用，兩者依序載入） |
| — | `/free`、關閉 ComfyUI | — | — |
| 4 | 評分 200 張（InsightFace CPU、CLIP GPU）、產生盲測頁（160 張） | 約 6～10 分 | 約 2～3 GB（CLIP） |
| **合計** | | **約 35～60 分**（不含下載與人工盲測） | 最高約 11.5 GB（階段 1） |

- **模型切換**：每次切換都是從 USB 重新載入（約 1～1.5 分），整個實驗只切換 3 次（upsampler → FLUX 3 → FLUX.2）
- **同一模型內**：ComfyUI 會把模型留在記憶體，連續生成時不重新從 USB 載入；第一張比較慢，後面的才是穩定速度
- **系統 RAM**：所有模型加總約 36 GB，超過 32GB RAM，所以每個階段之間一定要 `/free`，不能讓 ComfyUI 把所有模型留在 RAM 快取
- **下載時間**：17.5 GB，依 M0 的速度約 20～40 分鐘
- **人工盲測**：160 張約 20～30 分鐘
- **規模順序**（規則 1）：
  1. 冒煙：每條件 1 張，共 5 張
  2. 試點：每條件 4 張（2 指令 × 2 seed），共 20 張，給 Jacky 看
  3. 正式：200 張

## 9. 需要 Jacky 決定的事項

1. **upsampler VRAM**：看圖時可能超過 M0 的 10.2 GB。如果超過或單次 >5 分鐘，比照 M0 先停下來回報，是否改用 w4a8 由你決定
2. **輸出位置**：沿用 `L:\LumenData\characters\luna\runs\<YYYYMMDD>_runNNN\`（plan／candidates／eval），不新增資料夾結構

## 10. M1 要新增的檔案（確認後實作）

- `configs\m1\experiment.yaml`：條件、指令、seed、解析度、步數、門檻
- `configs\m1\upsampler_edit_system_prompt.txt`：從官方編輯範本抽出
- `scripts\m1_upsample.py`、`scripts\m1_generate.py`、`scripts\m1_score.py`、`scripts\m1_blind_page.py`（含本機伺服器）

## 附錄：已確認的決定

| 日期 | 決定 |
|---|---|
| 2026-10-20 | 決策規則以 project-plan.md 第十節為準；「差距很小」＝是 Luna 比例差 ≤10 個百分點且平均相似度差 ≤0.02 |
| 2026-10-20 | 文字編碼器用 Comfy-Org 版本；圖片模型用官方 BF16 單檔，不量化 |
| 2026-10-20 | 新增 E 組（FLUX.2 + Ref1 + 原始短指令，40 張，只自動評分） |
| 2026-10-20 | 每格 2 個 seed；A～D 共 160 張全部進盲測 |
| 2026-10-20 | 規則 13 的解讀（同一模型家族的 Distilled／Base）正確 |
| 2026-10-20 | 決策規則解讀（6.3～6.5）同意；對 Ref2、對 Ref1+Ref2 平均的相似度列入評分表，只作參考 |
| 2026-10-20 | project-plan.md 保持原樣，作為歷史文件；與 CLAUDE.md 衝突時以 CLAUDE.md 為準 |
