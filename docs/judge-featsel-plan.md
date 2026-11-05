# 評審特徵篩選實驗（計畫）

> 狀態：**已確認**（Jacky 2026-11-04，決定見第 8 節）。判定規則：`configs/judge/featsel.yaml`（執行前 commit aa9e8ff，跑完不改）。
> 不做新的盲測，只用現有的全部盲測標記（含 2×2 與 v01_basestr）。

## 0. 前提與目前狀態

- 資料：評審 v2 的資料表（`L:\LumenData\judge\v2\labels.csv`，17 場、1,106 個標記、952 張圖、312 組）＋ v01_basestr 的 80 張
  → 新資料夾 `L:\LumenData\judge\v3\`。v1 與 v2 的資料表、特徵、模型都不覆蓋。
- **v01_basestr 的盲測標記目前還不存在**：`eval\basestr\blind\` 只有 `index.html`、`img\` 和 `ref1.png`，沒有 `results.json`，
  而 8777 伺服器還在執行。所以必須等 Jacky 做完 basestr 盲測，並照已確認的順序跑完 merge → decide → exam（第二次考試），
  才能開始這個實驗。
- basestr 的 D-orig 20 張和 2×2 的 D-orig、pilot_eval 的 ck1750 像素相同，以像素 SHA-256 歸為同一組。
- 場次：一個來源就是一場盲測（`source_date` 每個來源只有一個日期）。

| 場次 | 是／不是 | 其中「是」 | 可用於 old 的標記 | 其中 old |
|---|---|---|---|---|
| m1_pilot001、m1_pilot002、m1_run001、m1b_run004、m3a_run001（10-20） | 8、6、71、26、40 | 6、6、52、16、21 | 0（沒有記 old 的習慣） | — |
| v0_pilot001（10-21） | 45 | 26 | 57 | 17 |
| m3b_run001（10-21） | 102 | 66 | 123 | 11 |
| v0_full001（10-22） | 98 | 47 | 130 | 11 |
| v0_eval（10-22） | 55 | 6 | 60 | 43 |
| m5_front_run001（10-23） | 39 | 21 | 48 | 12 |
| m5_angle_run001（10-24） | 12 | 6 | 16 | 2 |
| v01_front_run001（10-25） | 36 | 4 | 48 | 14 |
| v01_frontfix_run001（10-26） | 11 | 3 | 20 | 4 |
| v01_full001（10-30） | 49 | 26 | 61 | 4 |
| v01_skinfix_run002（10-31） | 25 | 15 | 30 | 11 |
| v01_pilot_eval（11-02） | 137 | 28 | 160 | 52 |
| v01_age2x2（11-03） | 63 | 28 | 80 | 48 |
| v01_basestr（11-03，待標） | 待標 | | 80 | |

- 單一類別的場次（例如 m1_pilot002 的 6 個標記全是「是」）無法單獨算 AUC，但仍計入合併的 AUC。

## 1. 兩種考試（同一套模型方法：補值 → 標準化 → L2 logistic；C 用訓練折內的分組內層交叉驗證選；種子 20261102、C 網格同 stage3）

| | E1：依原圖分組 5 折（現行） | E2：留一場次（新） |
|---|---|---|
| 測試集 | StratifiedGroupKFold 5 折，組 = 原圖 | 每次拿一整場當測試集，輪流做 17 次（P(old) 為 12～13 次） |
| 訓練集 | 其餘 4 折 | 其他所有場次，**另外排除與測試場次同組的列**（同像素的圖跨場次出現，例如 D-orig、m3b／v0 試點） |
| 指標 | 測試折預測合併後算 | 每場的預測合併後算（**合併 AUC**），另列每一場自己的 AUC 與一致率 |

- 現有的 `judge_train.py` 已有「留一來源」（`loso()`），但目前只逐場列出，沒有合併指標，也沒有及格標準。E2 會沿用它的切法。
- **之後所有評審版本都必須同時通過 E1 和 E2**（Jacky 2026-11-04）。E2 的及格標準草案是把第 9 節的四項原封不動套到 E2 的合併預測上：
  一致率 ≥ 0.64、AUC ≥ 0.75、AUC ≥ 笨模型（同樣用 E2 切法）＋ 0.05、每個 n ≥ 20 的類型和表情組一致率 ≥ 0.55。
  這是決定事項 1。
- 基準線：hand 特徵組（`features.csv` 的 33 個數值欄位，其中已經包含法令紋和嘴角摺痕的 crease_* 欄位、皮膚紋理、笑容），
  在 v3 資料上重跑 E1 和 E2。這會是這次比較的基準，不沿用 v1／v2 的數字。

### 1.1 P(old) 的兩種 AUC

- **跨場次 AUC**：E2 的合併 AUC。不同場次的分數放在同一條尺度上比較。
- **同一場次內 AUC**：在每一場（old 正負例都至少 3 個）裡，只拿該場自己的圖算 AUC，再以該場標記數加權平均；另列每場的數字。
  E1 和 E2 的預測都算這一項，結果只記錄。
- 目的：old 可能是相對判斷（12.2 節），同一場內可以排序，換到別場不一定能用。兩種 AUC 分開看。
- P(是) 也一併列出同一場次內 AUC，只記錄。

## 2. 候選新特徵（每次只在 hand 上加一項，不把多項疊在一起）

比較組：`hand`（基準）、`hand+wrinkle`、`hand+dreamsim`、`hand+vlm`。每組用同一個切分、同一個種子，P(是) 和 P(old) 分開擬合。

### a. 皺紋分割（FFHQ-Wrinkle）

已查到的資料（GitHub `labhai/ffhq-wrinkle-dataset` 的 README、`License.txt`、`requirements.txt`；2026-11-04 讀取，未下載）：

- **授權**
  - 資料集：CC BY-NC-SA 4.0，繼承自 FFHQ，只限非商業使用，衍生作品須以相同授權分享。
  - 程式碼：沒有寫授權（repo 沒有 LICENSE）。
  - 預訓練權重：沒有寫授權。
  - 本專案目前不做商業用途（CLAUDE.md 第 1 節），但授權如何解讀由 Jacky 決定（決定事項 2）。
- **預訓練模型**
  - 有，2025-05-02 釋出 U-Net 和 SwinUNETR 兩種（`stage2_unet.pth`、`stage2_swinunetr.pth`），放在 **Google Drive**，大小未標示。
  - 框架：PyTorch ＋ MONAI；建議以 1024×1024 推論。
- **輸入要求（主要風險）**
  - 模型吃 4 個通道：RGB ＋ 一張「紋理圖」（texture map），而且臉以外的區域要先遮掉（README 用 face-parsing.PyTorch 產生的臉部分割）。
  - repo 只附 FFHQ 的紋理圖，**沒有說明如何對新圖產生紋理圖**。
  - 如果讀完 `inference.py` 和論文（arXiv 2408.10060）後，還是無法對我們的圖產生相同的紋理圖，就停下回報，不自行用替代方法。
- **輸出**：只有「皺紋／背景」兩類，**沒有分區**。魚尾紋、法令紋、額頭三區要用 InsightFace 106 點 landmark 自己劃
  （法令紋可沿用 `skin_retouch.region_mask`；額頭和魚尾紋區要新寫，並在第 20 張人工檢查時一併畫出區域框）。
- **特徵（4 個）**：三區各自的皺紋面積比例（皺紋像素 ÷ 區域像素），加上三區合計。
  側臉看不到的那一側只用可見側；完全看不到的記為缺值，補訓練折中位數。
- **步驟與檢查點**
  1. 讀 `inference.py` 和論文，確認紋理圖與臉部遮罩的做法。不需下載權重。→ **檢查點 a1**：回報可行性和需要下載的東西。
  2. Jacky 同意下載後，冒煙 1 張。
  3. **20 張人工檢查**
     - 選圖：Distilled 和 Base 各 10 張；old 和非 old 各半；正面、3/4、側臉都有；soft smile、laughing、calm 都有。
     - 頁面：127.0.0.1:8779，原圖裁切與「皺紋遮罩＋三區框」並排，Jacky 每張標「合理／不合理／看不出」。
     - **停止規則（事先定，決定事項 3）**：草案是「合理」少於 16/20 就停下回報，不算全部的圖。
  4. 通過後才算全部約 1,190 張 → 加入 E1 和 E2 比較。
- **資源**

  | 項目 | 數值 |
  |---|---|
  | 下載 | 權重大小未標示（U-Net 估計數十 MB、SwinUNETR 估計數百 MB）；另需臉部分割模型（face-parsing.PyTorch BiSeNet，估計約 50 MB，授權未查）。只下載 U-Net 一種（建議） |
  | VRAM | 未標示；冒煙時實測（估計 U-Net 在 1024² 約 2～4 GB）；預檢門檻在冒煙後寫進設定，再請 Jacky 確認 |
  | RAM | 估計 < 4 GB |
  | 環境 | `requirements.txt` 固定了 torch 2.1.2、monai 1.3.2、numpy 1.23.5。現有環境是 torch 2.13（train）和 2.14（qc），都沒有 monai。選項：在 train 環境裝 monai（不照它固定的版本），或新建一個環境（決定事項 4） |

### b. DreamSim

已查到的資料（GitHub `ssundaram21/dreamsim`、PyPI 0.2.1；release 大小取自 GitHub API 的 metadata，未下載）：

- **授權**
  - 程式碼：MIT。
  - 權重：沒有寫授權。
  - 骨幹（DINO、OpenAI CLIP、OpenCLIP）：頁面上沒寫，這次沒有查證。
- **訓練資料**：NIGHTS（擴散模型生成的圖片三元組）。沒有任何針對人臉的說明或限制。
- **變體與下載大小**

  | 變體 | 大小（zip） |
  |---|---|
  | ensemble（預設，DINO＋CLIP＋OpenCLIP ViT-B/16） | 1,261 MB |
  | dino_vitb16 | 733 MB |
  | open_clip_vitb32 | 328 MB |
  | dinov2_vitb14 | 324 MB |
  | clip_vitb32 | 210 MB |

  建議用 ensemble（README 中最準）；也可選單一骨幹，速度約快 3 倍（決定事項 5）。
- **快取位置**：權重在第一次使用時自動下載。我記得預設下載到 `./models`（相對於目前目錄），這點還沒確認。
  實作時會明確指定 `L:\LumenData\models\dreamsim\`，並在冒煙後確認 C 槽沒有新檔。
- **特徵（2 個）**：對 Ref1 的 DreamSim 距離，分兩種：
  - 臉部緊密裁切（同盲測頁，expand 0.30），對 Ref1 的同樣裁切；
  - 整張圖對 Ref1 整張圖。
  輸入 224×224。
- **資源**

  | 項目 | 數值 |
  |---|---|
  | VRAM | 未標示；估計 ensemble 約 1.5～2 GB（3 個 ViT-B，fp32），也可以用 CPU 跑；冒煙時實測 |
  | RAM | 估計約 3 GB |
  | 執行時間 | 約 1,190 張 × 2 種裁切，估計數分鐘 |
  | 環境 | train 環境已有 torch、open_clip、peft、timm、transformers；需要安裝 `dreamsim`（套件 25 kB，`--no-deps` 不改動既有套件）。這屬於安裝套件，要 Jacky 同意 |

### c. VLM（A 項）

- **模型**：本機已有的 `qwen3vl_4b_bf16`（8.88 GB），**不需下載**；已有 `judge_vlm.py` 和設定（judge.yaml 的 `vlm`）。
- **條件**：可用 VRAM ≥ 10,500 MiB、RAM ≥ 12,288 MiB 才測（`preflight.vlm`，不降低門檻）。不足就停下回報，不關閉程式。
- **步驟**：冒煙 1 張（描述 Ref1）→ 回報 → 全部約 1,190 張（估計約 1.3 小時）。
- **特徵（4 個）**：同一人的機率、看起來 > 25 歲的機率、可見紋路的機率、看起來幾歲（數字）。

## 3. 回報內容（每項特徵、每個評審、兩種考試）

| 評審 | E1（5 折） | E2（留一場次） |
|---|---|---|
| P(是) | 一致率、AUC、與 hand 的差 | 合併的一致率、AUC、與 hand 的差（**判定用**）；各場 AUC；同一場次內 AUC（只記錄） |
| P(old) | AUC、old 召回率；同一場次內 AUC | **跨場次 AUC**（合併，**判定用**）、同一場次內 AUC、各場 AUC、old 召回率 |

另外只記錄：
- AUC 差的 bootstrap 95% 區間（以組為單位重抽 1,000 次）；
- 新特徵的係數；
- 依角度、表情、圖片類型（Distilled／Base）分列；
- 第 9 節四項標準在 E1 和 E2 各自是否符合。

## 4. 判定標準（事先定，寫進 `configs/judge/featsel.yaml` 並在跑之前 commit，跑完不改）

- 每項新特徵、每個評審分開判定：在 **E2** 中，`hand+X` 的合併 AUC − `hand` 的合併 AUC ≥ **0.030**（取到小數 3 位），才採用 X。
  - P(是)：用合併 AUC。
  - P(old)：用跨場次 AUC（合併）。
  - 同一場次內 AUC 和 E1 只記錄，不影響判定。
- 「採用」只表示這項特徵可以放進下一版評審的特徵組，**不等於凍結新評審**。凍結仍須同時通過 E1 和 E2 的及格標準（決定事項 1）。
- 如果有兩項以上都採用，要不要一起放進下一版，另寫計畫由 Jacky 決定。這次不做組合比較，符合「一次只加一項」。

## 5. 資源與檔案總表

| 項目 | VRAM | RAM | 下載 | 新增／修改的檔案 |
|---|---|---|---|---|
| 共用（E2、v3 資料、比較） | 0（只用 CPU） | < 4 GB | 無 | 新：`scripts/lumen/judge_featsel.py`（E1／E2、逐項比較、兩種 old AUC，約 250 行）、`configs/judge/featsel.yaml`（判定規則）、`docs/judge-featsel-results.md`。改：`judge.yaml` 加 `stage3_v3`（data_subdir v3、add_sources v01_basestr）、`judge_dataset.py` 加 `v01_basestr` 來源（約 15 行）、`run_judge.ps1` 加 `-Mode featsel` |
| a. 皺紋 | 實測（估計 2～4 GB） | 估計 < 4 GB | U-Net 權重（大小未知，Google Drive）＋臉部分割模型（約 50 MB）＋ monai 套件 | 新：`scripts/lumen/judge_wrinkle.py`（紋理圖、推論、三區統計）、`scripts/lumen/wrinkle_check.py`（20 張檢查頁，8779）；第三方程式放 `C:\Lumen\ffhq-wrinkle\`（不進 Git，比照 ai-toolkit；屬於資料夾結構變更，決定事項 6）；權重放 `L:\LumenData\models\wrinkle\`；遮罩放 `L:\LumenData\judge\v3\wrinkle\` |
| b. DreamSim | 估計 1.5～2 GB（或 CPU） | 估計約 3 GB | ensemble 1,261 MB（或單一骨幹 210～733 MB）＋ `dreamsim` 套件 25 kB | 新：`scripts/lumen/judge_dreamsim.py`；權重放 `L:\LumenData\models\dreamsim\` |
| c. VLM | ≥ 10,500 MiB 可用 | ≥ 12,288 MiB 可用 | 無（本機已有） | 沿用 `judge_vlm.py`；`judge_featsel.py` 讀 VLM 欄位 |

所有輸出放在 `L:\LumenData\judge\v3\`；特徵只算，不產生新的生成圖。皺紋遮罩和檢查頁的圖都在 L:，不寫 C 槽。

## 6. 順序與檢查點

0. （前置）Jacky 完成 v01_basestr 盲測 → merge、decide、第二次考試（已確認的流程）。
1. 共用程式 ＋ v3 資料表 ＋ 判定規則 commit → 跑 hand 和 dumb 的 E1、E2 基準 → **檢查點 1**：回報基準數字。
2. a. 皺紋：檢查點 a1（可行性、下載）→ 下載（Jacky 同意後）→ 冒煙 → 20 張人工檢查 → **檢查點 a2** → 全部 → 比較 → 回報。
3. b. DreamSim：下載和安裝（Jacky 同意後）→ 冒煙（實測 VRAM，確認 C 槽）→ 全部 → 比較 → 回報。
4. c. VLM：預檢通過才跑；不足就停下回報。
5. 每一部分都 commit 並 push；每次開跑前檢查 VRAM／RAM；長任務以獨立程序執行，用 `watch_job.py --once` 監看。

## 7. 需要 Jacky 決定

1. E2 的及格標準：直接把第 9 節四項套到 E2 的合併預測上（建議），或另外訂。P(old) 的及格標準（AUC ≥ 0.75、召回率 ≥ 0.6）是否也要在 E2 套用。
2. FFHQ-Wrinkle 的授權：資料集是 CC BY-NC-SA 4.0，程式碼和權重都沒寫授權。本專案非商業、不散布，是否可以使用。
3. 皺紋 20 張人工檢查的停止規則（草案：「合理」< 16/20 就停）。
4. 皺紋模型的環境：在 train 環境安裝 monai（不照它固定的 torch 2.1.2），或新建一個環境。
5. DreamSim 的變體：ensemble（1,261 MB，建議）或單一骨幹。
6. 第三方皺紋程式碼的位置 `C:\Lumen\ffhq-wrinkle\`（新資料夾）。
7. 順序：照 a → b → c，或先做 b（阻礙最少）。

## 8. Jacky 的決定（2026-11-04）

1. E2 及格標準：第 9 節四項用於 E2 的合併預測；P(old) 的標準（AUC ≥ 0.75、召回率 ≥ 0.6）也套用在 E2。
2. 授權：FFHQ-Wrinkle 與 DreamSim 只在本機做個人非商業研究；權重不進 Git、不散布。
3. 皺紋 20 張檢查：「合理」少於 16/20 就停下回報。
4. 皺紋模型建新的 venv `C:\Lumen\envs\wrinkle`，不動 comfy、train、qc。先查 monai 能否用較新的 torch；
   若必須用 torch 2.1.2，確認需要的 Python 版本後回報，不自行安裝其他 Python 版本。
5. DreamSim 用 ensemble；CPU 太慢（每張 > 5 秒）就停下回報。
6. 程式放 `C:\Lumenfhq-wrinkle\`（不進 Git）；所有模型權重與快取一律放 `L:\LumenData\models\` 底下，下載前確認路徑，C 槽不得出現新的模型檔。
7. 順序：b（DreamSim）→ a（皺紋）→ c（VLM）。

## 9. 基準結果（2026-11-04；`docs/judge-featsel/baseline/`；不做結論）

v3 資料：P(是) 887 列（正例 379，18 場，271 組）；P(old) 913 列（正例 252，13 場，284 組）。新算特徵 40 張（S1.3、S1.5；其餘沿用 v1／v2）。

| 評審 | 比較組 | E1 AUC | E1 場內 AUC | E2 AUC（跨場次） | E2 場內 AUC | E1 及格 | E2 及格 |
|---|---|---|---|---|---|---|---|
| P(是) | dumb | 0.695 | 0.643 | 0.588 | 0.628 | — | — |
| P(是) | hand | 0.766 | 0.753 | 0.711 | 0.716 | 全部符合 | 不符合：AUC 0.711 |
| P(old) | dumb | 0.729 | 0.624 | 0.543 | 0.633 | — | — |
| P(old) | hand | 0.712 | 0.702 | 0.588 | 0.627 | 不符合 4 項 | 不符合 4 項 |

## 10. 安裝前調查（2026-11-04；只讀，未下載、未安裝；不做結論）

### 10.1 評審特徵程式在哪個環境

- `judge_dataset.py features`（InsightFace CPU、CLIP ViT-L/14 GPU、hand 特徵）與 `judge.py predict`：**qc**（`run_judge.ps1` 的 `$qc`）。
- `judge_train.py`、`judge_featsel.py`（scikit-learn）與 `judge_vlm.py`：train。
- qc 安裝前的 `pip freeze`：`docs/judge-featsel/env/qc_before_dreamsim.txt`（49 個套件，Python 3.12.10）。

### 10.2 DreamSim 在 qc 缺少的套件（依規則停下，未安裝）

`dreamsim` 0.2.1 的 `model.py` 一載入就 `import peft`，而 peft 載入時會 import transformers。

| 需要 | qc 目前 | 缺少／衝突 |
|---|---|---|
| peft | 無 | 缺（train 用 0.18.1；需要 transformers、accelerate、psutil） |
| transformers | 無 | 缺。train 的 5.5.3 要求 huggingface-hub < 2.0，但 qc 是 2.2.0，裝 5.5.3 會**降級 qc 的 huggingface_hub**；最新 5.22.1 要求 hub ≥ 1.31、< 3.0，與 qc 相容，但另需 tokenizers ≥ 0.23.1、typer |
| accelerate | 無 | 缺（1.15.0：numpy、packaging、psutil、pyyaml、torch、huggingface_hub、safetensors） |
| psutil、tokenizers、typer（＋ typer 的相依） | 無 | 缺 |
| open_clip_torch、timm、torch、torchvision、scipy、numpy、Pillow、PyYAML、packaging、safetensors | 有 | — |

另外兩點：
- ensemble 裡的 DINO 分支會執行 `torch.hub.load('facebookresearch/dino:main', ...)`，從 GitHub 下載並**執行 DINO 的程式碼**，位置是 `torch.hub.set_dir(cache_dir)`。
  我還沒確認 dino 的 hubconf 是否會另外下載 ImageNet 預訓練權重（約 330 MB）；若會下載，也會放在 `cache_dir\checkpoints\`。
  以上都會在 `L:\LumenData\models\dreamsim\`，前提是 `cache_dir` 明確指定（預設 `./models` 是相對於目前目錄）。
- DreamSim checkpoint 下載用 `torch.hub.download_url_to_file` 下到 `cache_dir\pretrained.zip`，再解壓縮。

### 10.3 皺紋模型（FFHQ-Wrinkle）：`inference.py`、`unet/`、論文 arXiv 2408.10060v4

- **monai**：推論程式**沒有 import monai**。U-Net 只用 torch；SwinUNETR 是 repo 內的 MONAI 改寫複本（`unet/swin_unetr.py`），只 import torch、numpy、typing_extensions。
  `requirements.txt` 的 monai 1.3.2 和 torch 2.1.2 是他們的訓練環境；推論看起來不需要 torch 2.1.2，但必須實測。
  可能的問題：torch ≥ 2.6 的 `torch.load` 預設 `weights_only=True`。如果 checkpoint 裡有非張量物件，就要改用 `weights_only=False`，等於執行 pickle。
- **推論相依**：torch、numpy、Pillow、tqdm、typing_extensions。不需要 scipy 和 monai。`face_masking.py` 用到 scipy，但我們不會用它。
- **Python 版本**：README 寫「Python 3.9+」（用 conda 建 3.9）。本機的 `Python312`（3.12.10）就是 comfy、qc、train 三個 venv 的基底，
  `C:\Lumen\envs\wrinkle` 可以直接用它建立，**不需要安裝其他 Python 版本**。torch 用 cu130 的新版即可（不用 2.1.2，前提是實測通過）。
- **程式授權**：`unet/unet_model.py` 的註解寫明改寫自 milesial/Pytorch-UNet，**GPLv3**。只在本機使用。
- **紋理圖可以自己產生**：論文式 (1) 為 `T(x,y) = (1 − I(x,y) / (1 + I_G(σ)(x,y))) × 255`，高斯 σ = 5、核大小 21×21（引用 [14]）。
  然後用 BiSeNet 臉部分割（face-parsing.PyTorch）遮掉臉以外的區域。`face_masking.py` 只保留類別 1（皮膚）和 10（鼻子），在 512² 上做，再放大 2 倍到 1024²。
  - 還不確定的地方：I 是灰階還是逐通道、數值範圍是 0～255 還是 0～1、T 有沒有截斷（論文沒寫）。這些會改變紋理圖的亮度分布。
    驗證方法（需 Jacky 同意下載）：拿 1 張 FFHQ 原圖和 repo 釋出的同一張 weak mask，比對我們算出來的紋理圖。
  - 推論輸入：「臉以外遮成 0」的 RGB 和遮罩後的紋理圖，各縮放到 1024²，數值換成 [−1, 1]，合成 4 通道。輸出是 argmax 的二值遮罩。
  - FFHQ 是對齊後的人臉（1024²，臉置中）；我們的圖是整張。需要先用 InsightFace landmark 做 FFHQ 式對齊裁切，這部分要新寫。
- **需要的下載**（未下載）：
  - stage2 U-Net 權重（Google Drive，大小未標示）；
  - BiSeNet 臉部分割權重 `79999_iter.pth`（face-parsing.PyTorch，README 指向 Google Drive；約 50 MB，授權未查）；
  - 若做上面的比對：1 張 FFHQ 原圖和對應的 weak mask。

## 11. 年齡成對比較結果與 Jacky 的決定（2026-11-04；`docs/judge-featsel/pairwise_age/`）

- 結果（585d63e）：「成對比較可用」標準判定**可用**（重複一致率 0.80，n = 10；112 原對差不多比例 0.0446）。
- Jacky 的決定（詳見 `docs/judge-featsel/pairwise_age/decisions.md`）：
  1. 之後版本之間的年齡比較改用成對比較（同一頁混合兩邊的圖），old 備註照樣記錄作為輔助；具體設計之後再定。
  2. 記錄（線索，不是結論）：同一組 28 張內，成對年齡分數與 wrinkle_mouthcorner_frac（ρ 0.758）、估計年齡（0.603）、
     old 標記（0.582）相關；與 Base 負相關（−0.686）；與 calm 無關（−0.106）。n = 28、18 項多重比較；嘴角外側皺紋與 Base 互相糾纏。
  3. 評審特徵篩選維持暫停，VLM 延後。
