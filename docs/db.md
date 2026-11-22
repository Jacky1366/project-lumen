# 素材庫 lumen.db（issue #3）

> 設計：`docs/architecture.md` 第 4 節。設定：`configs/db.yaml`。程式：`lumen/db/`、`scripts/lumen/db_import.py`。

## 位置與檔案（Jacky 2026-11-22）

| 位置 | 內容 |
| --- | --- |
| `L:\LumenData\db\lumen.db` | 素材庫（SQLite） |
| `L:\LumenData\db\reports\` | 對帳報告 `reconcile_<時間>.md`／`.json` |
| `L:\LumenData\db\snapshots\` | 每日快照（#1 的 `backup.py daily`，#1 合併後接上） |
| `L:\LumenData\db\logs\` | 匯入 log |
| `L:\LumenData\db\superseded\` | 被取代的舊建置（不刪除） |

## 建立與更新

```powershell
# qc 環境；只讀 L: 的原始檔，只寫 L:\LumenData\db\
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\db_import.py all        # 雜湊 → 匯入 → 對帳
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\db_import.py reconcile  # 只重跑對帳
```

- 雜湊（像素 SHA-256）有快取，第一次約 3 分鐘（7,211 張），之後只算新的或改過的檔
- 匯入只新增：重跑只會補上新的列，不會改舊的列
- 對帳有任何不一致就以 exit 1 結束並列出差異；**不調整資料去湊數字**

## 規則

- **圖片 ID = 像素 SHA-256**（尺寸＋RGB 位元組；同 `pool_analysis.sha256_pixels`）。PNG 中繼資料不同但像素相同 → 同一張圖
- **images 只放原圖**；複本（資料集、ComfyUI 輸出）、盲測裁切、衍生檔（遮罩、縮圖、對照頁）都在 `image_files`，指向原圖
- **盲測標記經 blind_key 對回原圖**：標記標在臉部裁切上；`labels.image_sha` 是原圖的像素 SHA。對不回的為 NULL，對帳報告逐場列出
- **只新增不覆寫**：資料表裝了 trigger，UPDATE／DELETE 會被擋（`lumen.db is append-only`）。改標記 → 加一筆 `revision`＋1 的新列，`supersedes` 指向舊列；用 `v_labels_current` 取目前有效的標記。量測換工具版本 → 加新列（`v_measurements_latest`）
- **old 依當時的規則**（`labels.old_rule`）：2026-10-31 前的場次 = 備註完全等於 old／a bit old；之後 = 備註含 old。過去的結果不用今天的規則重算（Jacky 2026-11-22）
- **不猜**：來歷查不到就留 NULL（例如後處理圖的生成器）；同一個 image_id 對到兩張不同的圖會列為 ambiguous

## 匯入了什麼（2026-11-22 首次建置）

| 表 | 列數 | 來源 |
| --- | --- | --- |
| images | 3,187 | L: 上 7,211 個原圖／複本，像素去重 |
| image_files | 13,472 | L: 上全部圖檔（原圖 3,742、複本 3,469、裁切 1,635、衍生 4,626） |
| sessions | 30 | 27 場盲測＋3 場成對比較 |
| labels | 1,412 | 22 場有標記檔的盲測（另 5 場只建了頁面、沒有存下標記檔） |
| pairs | 299 | judge pairwise_age、m6_base run001、v0.2 評估 |
| measurements | 10,610 | 品質關卡 gate_scores.json、評估 summary.json（當時記錄的數值，未重新量測） |
| datasets | 109 | v0 23、v0.1 45、v0.2 41（含標註文字） |
| models | 44 | 各 run 的 LoRA（含 v0 訓練設定試點）；被選中的 3 個標 keep |
| edits | 102 | v01_frontfix、v01_skinfix、web_edit_test |
| runs | 51 | 升級前的 run 與實驗資料夾（status = legacy） |
| decisions | 12 | 各實驗的 decision.json（`docs/decisions/` 在階段 7） |

**沒有存下標記檔的 5 場**：v01_pilot001、m5_pony_run001、m5_pony_run002_bulk、m5_pony_run002_explore、v01_skinfix_run001。只匯入場次與圖片（`sessions.status = no_labels_saved`）。

**不匯入的 6 場測試／冒煙**：m1 smoke001、blind_fast_test ×2、test_paths/v01_blindfilter、v01_front/test_paths、m5_angle/test_paths。它們的 93 個裁切檔在 image_files 裡沒有指向原圖（對帳報告列出）。

**還沒匯入**：各實驗自己的 scores.json（格式不一，之後需要時再加）、analysis/_features 的眼睛長寬比。

## 常用查詢

`python -m lumen.db list` 列出全部；`python -m lumen.db query <名稱> [--param k=v]`。SQL 在 `lumen/db/queries.py`，每個都有測試。

| 名稱 | 問題 |
| --- | --- |
| `base_yes` | Base 生成的「是」有幾張（2026-11-22：71 筆標記、62 張圖） |
| `yes_by_generator` | 各生成器的「是」與 old 比例 |
| `session_summary` | 每一場的張數、是／不確定／不是、old、對不回原圖的數量 |
| `yes_by_lora_checkpoint` | 各 LoRA／checkpoint 的「是」與 old 比例 |
| `image_history` | 某張圖在哪些場被標過（`--param sha=…`） |
| `image_files` | 某張圖的所有檔案位置（`--param sha=…`） |
| `yes_pool` | 所有標過「是」的不重複圖（正典候選的起點，階段 5） |
| `dataset_images` | 某個資料集版本的圖與標註（`--param version=v0.2`） |
| `dataset_sizes` | 各資料集版本的張數 |
| `unmapped_labels` | 對不回原圖的標記：場次與數量 |
| `models_kept` | 被保留的 LoRA 與其資料集、commit |
| `pairwise_summary` | 每一場成對比較的左／右／平手 |

直接用 SQL 也可以（例如 DB Browser for SQLite 唯讀開啟）；常用的 view：`v_labels`（標記＋圖片來歷）、`v_labels_current`、`v_pairs_current`、`v_measurements_latest`。

## 生成器怎麼判斷

依 generation.jsonl 的 `unet`／`model` 欄位完全相等（`configs/db.yaml` generator_rules）：`model.safetensors` = Klein Base（pipeline.yaml klein_base，SHA 5c921759…）；`flux3-image-klein-int8-convrot.safetensors`／`flux3` = Klein Distilled；`flux2` = FLUX.2 klein 4B；`flux3base`、`flux3base_posref` = Base。沒有 generation 紀錄的才用評審資料表 v3 的 type 或資料夾規則。兩者都有的圖會交叉核對（2026-11-22：0 張不一致）。後處理圖（W 變形、skinfix）的生成器留空，來源見 edits 表。
