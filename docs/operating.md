# 操作說明（初版，M2）

給 Jacky 與 Claude Code 代理使用：怎麼啟動流水線、開跑前要關哪些程式、怎麼看報告、出錯怎麼辦。
設計與規則以 `CLAUDE.md` 為準；本檔只說明操作。

## 1. 一個指令跑完階段 0～7

```powershell
powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_pipeline.ps1 -Run 20261021_smoke003 -Seed 20261023
```

- 會另開**獨立程序**（隱藏視窗）執行，指令本身立刻返回，並印出 log 路徑：
  `L:\LumenData\characters\luna\runs\<run>\logs\pipeline_<時間>.out.log`
- 看進度：`Get-Content <log 路徑> -Wait -Encoding UTF8`
- 參數：
  | 參數 | 意義 |
  |---|---|
  | `-Run` | run 資料夾名稱。新 run 必須以**本地日期**開頭（`YYYYMMDD_…`） |
  | `-Seed` | 新 run 的抽樣種子（寫進快照）。不給就用 `luna.yaml` 的預設值；已有快照時以快照為準 |
  | `-Scale` | 規模，預設 `smoke`（試點、正式在 M3 起加入） |
  | `-DryRun` | 只列出每個階段會「跳過」或「執行」與理由，不執行 |
  | `-Force` | 全部階段重跑（階段內已完成的圖片仍跳過，不刪除任何結果） |
  | `-From N` | 從階段 N 起重跑 |
- 也可以單獨執行某一階段（各腳本開頭的「用法」），長時間階段用 `scripts\run_stage2.ps1`、`run_stage5.ps1`、`run_stage6.ps1`

### 各階段做什麼、用哪個環境

| 階段 | 腳本 | 環境 | 需要 ComfyUI | 大約時間（冒煙 3 張） |
|---|---|---|---|---|
| 0 參考臉準備 | `s0_reference.py` | qc（CPU） | 否 | < 1 分 |
| 1 拍攝計畫 | `s1_plan.py` | qc | 否 | 秒 |
| 2 資料集生成 | `run_stage2.ps1`（擴寫 → 重啟 ComfyUI → 生成） | comfy | 自動啟動／關閉 | 約 4～5 分 |
| 3 品質關卡 | `s3_gate.py` | qc（CPU） | 否 | 約 1 分 |
| 4 標註 | `s4_caption.py` | qc | 否 | 秒 |
| 5 訓練 | `run_stage5.ps1`（文字條件比對 → AI Toolkit） | comfy／train／qc | 必須關閉 | 約 30 分（20 步） |
| 6 評估 | `run_stage6.ps1`（掛／不掛 LoRA 生成 → 評分） | comfy／qc | 自動啟動／關閉 | 約 3 分 |
| 7 迭代判斷 | `s7_iterate.py` | qc | 否 | 秒 |

最後自動產生總報告 `eval\run_report.html`。

## 2. 開跑前

1. **ComfyUI 必須關閉**：`powershell -File C:\Lumen\app\scripts\stop_comfy.ps1`（流水線會自己啟動／關閉）
2. **關閉佔 VRAM／RAM 的程式**：瀏覽器分頁多的 Chrome／Edge、IDE、遊戲、影片播放等。檢查：
   `C:\Lumen\envs\qc\Scripts\python.exe -X utf8 C:\Lumen\app\scripts\check_vram.py`
3. 門檻（不足就停止，不會自動降低）：
   | 檢查 | 可用 VRAM | 可用 RAM | 設定位置 |
   |---|---|---|---|
   | 一般（生成、文字編碼器） | ≥ 9500 MiB | ≥ 18432 MiB | `pipeline.yaml` 的 `preflight` |
   | 訓練前（**暫定**） | ≥ 10500 MiB | ≥ 20480 MiB | `pipeline.yaml` 的 `training.preflight` |
   訓練時 VRAM、RAM 都會接近用滿（smoke002：11976／32587 MiB），訓練期間不要開其他程式
4. USB（`L:`）要接上；所有圖片與結果只寫在 `L:\LumenData`

## 3. 續跑（中斷後再執行同一個指令）

- 每個階段完成時，`state.json` 記錄完成時間與**輸入雜湊**（該階段讀的檔案的 SHA-256）
- 再執行時：已完成且輸入沒變 → 跳過；輸入有變（例如上游階段重跑、標註檔被改）→ 重跑，下游跟著重新判斷
- 各階段的輸入檔：本 run 的設定快照（`luna.yaml`、`pipeline.yaml`）＋
  | 階段 | 另外的輸入 |
  |---|---|
  | 0 | 三張參考圖 |
  | 1 | `instruction_templates.yaml`、`stage0.json` |
  | 2 | `plan\shot_list.json`、`stage0.json` |
  | 3 | `plan\generation.jsonl`、`stage0.json` |
  | 4 | `instruction_templates.yaml`、`shot_list.json`、`gate_scores.json` |
  | 5 | AI Toolkit patch 檔、`stage4.json`、`dataset\` 全部檔案 |
  | 6 | 模板、`test_prompts.yaml`、`stage5.json`、`dataset\*.png` |
  | 7 | `stage3.json`、`stage6.json` |
- **程式碼不列入雜湊**：改了程式要重跑，用 `-From N` 或 `-Force`
- 同一個 run 不可更換設定：有階段要執行時，目前 repo 的 `luna.yaml`／`pipeline.yaml` 必須與該 run 的快照相同，
  不同就停止 → 開新的 run
- 同一個 run 不支援重新訓練（AI Toolkit 會沿用同名資料夾；評估圖已存在會跳過）；要換訓練設定請開新的 run
- 雜湊功能加入前完成的 run（smoke002）：第一次執行時補記目前的雜湊並跳過（`state.json` 有 `hash_note`）

## 4. 看報告

| 檔案 | 內容 |
|---|---|
| `eval\run_report.html` | **總報告**：每個階段的摘要、參考圖、拍攝清單、候選圖縮圖與淘汰原因、標註、訓練數字與文字條件比對、評估圖、階段 7 判斷 |
| `eval\report.html` | 階段 6 評估報告（掛／不掛 LoRA 並排、排行榜、死背率） |
| `eval\stage0.json`～`stage7.json` | 各階段 JSON 摘要（代理讀這些） |
| `manifest.csv` | 每張圖一列（CLAUDE.md §6 的欄位），`status`：selected／rejected／pending |
| `state.json` | 各階段完成時間與輸入雜湊 |
| `logs\` | `pipeline_*.out.log`（總流程）、`stageN.out.log／.err.log`（各階段）、`comfy_*.log`（ComfyUI） |

主要數字的意義：

- **Ref1 相似度**：ArcFace 對 Ref1（篩選用），門檻依角度：正面 0.60、3/4 0.65、側面 0.50（暫定，M4 校正）
- **錨點相似度**：對 Ref1、Ref2 平均向量，只記錄
- **yaw**：頭部左右角度；實測類別 front < 17.5° ≤ three_quarter < 57.5° ≤ profile
- **死背率**：掛 LoRA 的評估圖與訓練圖相似度 > 0.85 的比例
- **文字條件比對**：生成（ComfyUI）與訓練（AI Toolkit）的文字向量；position_ids 必須完全相同，
  補齊 token 的平均 cos 不得比文字 token 低超過 0.02
- 階段 7 的 `decision`：`continue`（建議補資料再訓練；M2 不執行）／`stop_target_met`／`stop_max_iterations`

### 盲測（`blind.py serve` → `merge` → `eval\blind_summary.json`）

- 標記：是／不確定／不是（只看臉部裁切，與 Ref1 比）；備註自由填寫；有些頁面有 too young 勾選（沒有時記為 0，`too_young_on_page: false`）
- 備註統計（`scripts\lumen\common.py` 的 `note_flags`，大小寫不分）：
  - **old**：備註中**包含**「old」即算（例如「old」、「a bit old」、「old 紋路」）。Jacky 2026-10-31 起適用於之後所有盲測。
    注意：是字串包含，「bold」、「golden」這類字也會被算進去
  - **紋路**：包含 line、wrinkle、crease、fold、紋、皺
  - **same**：完全等於 same（或 sane）
- 已完成的判定照當時規則（old 須完全等於 old／a bit old）保留，不重新計算：v0 整理（`blind_cleanup.py`，20261021_v0full001）、
  v01_front、v01_frontfix、v01_skinfix run001／run002。實驗腳本的 decide（`v01_frontfix.py`、`v01_skinfix.py`）
  只有在設定檔 `decision.old_match: contains` 時才用新規則；新實驗的設定檔要寫上這一行
- `merge` 各組（全部、各狀態、各角度、各淘汰原因）列出：是／不是／不確定、old、紋路、same、too young 的張數與比例、平均估計年齡；
  `selected_no` = 入選但判「不是」的圖
- 盲測後的資料集整理：`blind_cleanup.py`（預設只列出，`--apply` 才移動；入選圖判「不是」或 old → 移到 `rejected\`，不刪除）

## 5. 出錯怎麼辦

1. 看 `logs\pipeline_*.out.log` 最後幾行：會寫出哪個階段、結束代碼，以及該階段 log 的最後幾行
2. 再看該階段的 `logs\stageN.err.log`／`.out.log`（階段 2、6 另看 `comfy_*.err.log`）
3. 常見情況：

| 訊息 | 原因／處理 |
|---|---|
| `[不足] VRAM／系統 RAM 不足` | 關閉其他程式後重新執行同一個指令（已完成的部分會跳過） |
| `ComfyUI 仍在執行` | 執行 `stop_comfy.ps1` 後重跑 |
| `與本 run 的快照不同` | repo 的設定改過了；開新的 run（不要改快照） |
| `品質關卡仍入選 0 張` | 補圖 1 輪後仍 0 張，停止回報 Jacky（不放寬標準） |
| `文字條件比對未通過` | AI Toolkit 可能被更新而 patch 不見了：重新套用 `patches\ai-toolkit-flux3-pad-position.patch`（`docs/m2-plan.md` 第 13 節）|
| `載入的 DiT 不是 Base`／`禁止的權重檔` | 訓練設定指到生成用模型；停止回報 |
| `C 槽出現新圖片` | 停止回報（規則 12） |
| 生成或訓練原生 Windows 跑不起來 | 停止回報，不要自行改用 WSL2 |

4. 修好後重新執行同一個指令即可續跑；不刪除任何結果（淘汰圖在 `rejected\`）

## 6. 給代理（Claude Code）的注意事項

- 長時間工作一律用 `run_pipeline.ps1`（或各 `run_stageN.ps1`）以獨立程序執行，不用 Claude Code 的背景工作
- 任何階段出錯就停止回報；不調整門檻、不放寬標準、不跳過檢查
- 不修改 `docs/progress.md`、`reference\`、run 的設定快照

### 無人看管執行的工作原則（Jacky 2026-10-24）

- 無人看管執行前，任何新寫或修改過的程式路徑都必須先實際跑過一次（包括檢查、重試、失敗處理這類平常不會走到的路徑）；
  只做靜態檢查或語法檢查不算
- 監看程式一律以程序是否結束為準，不能只等某一行 log：執行器在程序結束時寫入狀態檔
  （成功或失敗、退出碼、最後 20 行 log），監看程式讀狀態檔；程序已結束卻沒有狀態檔也要回報。
  試點佇列：`run_pilots.ps1` 寫 `queue_<時間>.launch.json`／`.exit.json`，
  以 `scripts\lumen\watch_job.py --launch <launch.json>` 監看

## 7. 測試與 git 規範（issue #2）

- 測試：`C:\Lumen\envs\qc\Scripts\python.exe -m pytest`（設定在 `pytest.ini`；不需要 GPU、L:）。push 與 PR 時 GitHub Actions 自動跑（`.github/workflows/tests.yml`）
  - `tests/test_rules.py`：關卡、年齡下限 24、note_flags、閉眼與低頭例外、預算上限、判定規則
  - `tests/test_regression.py`：用過去的真實結果重算（v0／v0.1 關卡 193＋130 張、v0／v0.1 評估規則 a／b、age2x2、m6_base run002、v0.2），必須和當初記錄的完全一致
  - 回歸資料在 `tests/fixtures/`（`make_fixtures.py` 從 L: 擷取，不含圖片）
- 判定與關卡的計算在 `lumen/` 套件；改了判定邏輯，回歸測試會失敗——那代表過去的判定會變，必須先由 Jacky 決定
- pre-commit：新 clone 後執行一次 `git config core.hooksPath .githooks`；擋下金鑰、圖片、模型、大於 1 MB 的檔案（`configs/precommit.yaml`）。不要用 `--no-verify`
- 新功能開分支 `phase-N-<名稱>`，commit 訊息帶 issue 編號，PR 寫 `Closes #N`
- 刪掉的舊程式可從 tag `pre-cleanup` 找回；`scripts/lumen/find_unused.py` 列出沒被現行流程呼叫的程式

## 8. 素材庫 lumen.db（issue #3）

- 位置 `L:\LumenData\db\lumen.db`；說明、常用查詢見 `docs/db.md`
- 更新：`C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\db_import.py all`（雜湊 → 匯入 → 對帳；只新增）
- 查詢：`C:\Lumen\envs\qc\Scripts\python.exe -m lumen.db query base_yes`（`list` 列出全部）
- 對帳不一致會 exit 1：看 `db\reports\reconcile_<時間>.md`，回報 Jacky；不要改資料去湊數字

## 9. 審核 App（issue #4）

- 開服務：`C:\Lumen\envs\qc\Scripts\python.exe -X utf8 -m lumen.review serve` → http://127.0.0.1:8780/；說明見 `docs/review.md`
- 結果直接寫進 lumen.db；看最上面的存檔橫幅（綠＝已存）。紅色時不要關頁，伺服器恢復後會自動補存
- old 等只看勾選的理由，附註不解析
