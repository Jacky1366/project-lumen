# 刪除候選清單（issue #2 步驟 5）

> 2026-11-22。**已執行**：Jacky 2026-11-22 核准 A 表，兩處調整（見最後「執行紀錄」）；A 表 47 個已以 `git rm` 刪除，都可從 tag `pre-cleanup` 找回。
> L:\LumenData 上的實驗資料、`configs/` 下的實驗設定（含事先 commit 的判定規則）、Python 環境都**不在本清單範圍**，一律不動。

## 方法

`scripts/lumen/find_unused.py`（只讀，靜態分析）：

- 引用關係：Python 的 import（含函式內的 import），以及程式中「不是 docstring」的字串常數裡出現的檔名（例如 subprocess 呼叫 `xxx.ps1`）；PowerShell、bat、YAML 去掉註解後出現的檔名。docstring、註解、docs/ 的提及都不算引用
- 現行流程的入口：`run_pipeline.ps1`、`run_stage2/5/6.ps1`、`start/stop_comfy.ps1`、`load_env.ps1`、`check_vram.py`、`blind.py`、`blind_cleanup.py`、`watch_job.py`、`check_text_cond.py`、`pool_analysis.py`（素材庫匯入的基礎）、`web_edit_api.py`（外部工具介接層的基礎）、`v02.py`／`run_v02.ps1`（最近一輪），以及 #1、#2 新增的工具
- 從入口走得到的 = 現行流程在用：**118 個程式中 50 個**；其餘 **68 個**逐一判斷如下

## 摘要

| 建議 | 檔案數 |
| --- | --- |
| **A. 刪（已刪除）** | **47** |
| B. 留（有明確理由） | 15 |
| C. 留（待定：之後的階段可能沿用，到時再決定） | 6 |
| 合計 | 68 |

## A. 刪除（47，已執行）

結論已寫進 docs、結果在 L: 上、現行流程沒有呼叫。A 表內的檔案只互相引用，唯一例外是 C 表的 `run_judge.ps1` 曾呼叫 `judge_dreamsim.py`、`judge_featsel.py`：這兩個模式已改成印出「已移除，見 pre-cleanup tag」後以 exit 0 結束（Jacky 2026-11-22）。

| 檔案 | 最後 commit | 對應實驗（L: 資料不動） | 備註 |
| --- | --- | --- | --- |
| `scripts/m1b_pick_page.py` | 2026-10-20 | M1b（experiments\m1b） | |
| `scripts/m1b_report.py` | 2026-10-20 | M1b | |
| `scripts/m3a_report.py` | 2026-10-21 | m3a（experiments\m3a） | `m3a_flip_ref.py` 要留（B 表） |
| `scripts/run_m3a.ps1` | 2026-10-21 | m3a | |
| `scripts/m3b_ref2_lean.py` | 2026-10-21 | m3b（experiments\m3b） | 品質關卡的 ref2_lean 檢查在 `s3_gate.py` 另有實作 |
| `scripts/m3b_report.py` | 2026-10-21 | m3b | |
| `scripts/run_m3b.ps1` | 2026-10-21 | m3b | |
| `scripts/m4_speedtest.py` | 2026-10-21 | M4 加速測試（experiments\m4_speed） | 雲端效能比較需要時可從 `pre-cleanup` 找回 |
| `scripts/run_m4_speed.ps1` | 2026-10-21 | M4 | |
| `scripts/lumen/age_bias.py` | 2026-10-23 | 年齡估計偏差分析（experiments\m5_age_bias） | |
| `scripts/lumen/makeup_report.py` | 2026-10-23 | 妝容測試 | |
| `scripts/run_makeup_test.ps1` | 2026-10-23 | 妝容測試 | |
| `scripts/lumen/m5_front.py` | 2026-10-23 | m5_front（experiments\m5_front） | 只被 `v01_front.py` 匯入（同列刪除） |
| `scripts/run_m5_front.ps1` | 2026-10-23 | m5_front | |
| `scripts/run_m5_pony_bulk.ps1` | 2026-10-23 | m5_pony（experiments\m5_pony） | `m5_pony.py` 本身在現行流程中（見最後一節） |
| `scripts/run_m5_pony_smoke.ps1` | 2026-10-23 | m5_pony | |
| `scripts/start_forge.ps1` | 2026-10-23 | m5_pony（Forge） | Forge 已不使用（docs/legacy-forge.md） |
| `scripts/stop_forge.ps1` | 2026-10-23 | m5_pony（Forge） | |
| `scripts/lumen/verify_pony_weights.py` | 2026-11-07 | Pony 權重驗證 | |
| `scripts/run_m5_angle.ps1` | 2026-10-24 | m5_angle（experiments\m5_angle） | `m5_angle.py` 本身在現行流程中 |
| `scripts/lumen/v01_front.py` | 2026-10-26 | v01_front（experiments\v01_front） | |
| `scripts/run_v01_front.ps1` | 2026-10-25 | v01_front | |
| `scripts/run_v01_frontfix.ps1` | 2026-10-26 | v01_frontfix（experiments\v01_frontfix） | `v01_frontfix.py` 本身在現行流程中 |
| `scripts/lumen/cluster_calib.py` | 2026-10-26 | 叢集選圖校正（experiments\cluster_calib） | 未接進品質關卡 |
| `scripts/lumen/mask_smoke.py` | 2026-10-26 | 遮罩訓練冒煙（experiments\mask_smoke） | |
| `scripts/run_mask_smoke.ps1` | 2026-10-26 | mask_smoke | |
| `scripts/lumen/v01_skinfix.py` | 2026-10-31 | v01_skinfix（experiments\v01_skinfix） | 後製修皮已停止（progress.md） |
| `scripts/run_v01_skinfix.ps1` | 2026-10-30 | v01_skinfix | |
| `scripts/lumen/dataset_merge.py` | 2026-10-31 | v0.1 資料集合併 | v1.0 起資料集由素材庫 datasets 表產生（architecture.md 第 4 節） |
| `scripts/run_v01_train_eval.ps1` | 2026-10-31 | v0.1 訓練＋評估串接 | v0.2 起改用 `run_v02.ps1` |
| `scripts/run_eval_chain.ps1` | 2026-10-31 | v0.1 評估串接 | 只被 `run_v01_train_eval.ps1` 呼叫 |
| `scripts/lumen/v01_basestr.py` | 2026-11-03 | v01_basestr | 判定不在步驟 7 的回歸對象內 |
| `scripts/lumen/judge_dreamsim.py` | 2026-11-04 | 評審特徵篩選（DreamSim 不採用） | |
| `scripts/lumen/judge_dreamsim_lora_check.py` | 2026-11-04 | 同上 | |
| `scripts/setup_dreamsim_env.ps1` | 2026-11-04 | 同上 | `envs\dreamsim` 本身不動 |
| `scripts/lumen/judge_featsel.py` | 2026-11-04 | 評審特徵篩選（暫停，結論已寫） | |
| `scripts/lumen/judge_wrinkle_page.py` | 2026-11-04 | 皺紋檢視頁 | |
| `scripts/lumen/m6_base_step4_numbers.py` | 2026-11-05 | m6_base 第 4 步數字 | |
| `scripts/run_m6_base.ps1` | 2026-11-05 | m6_base（experiments\m6_base） | `m6_base.py` 本身在現行流程中 |
| `scripts/run_m6_base_full.ps1` | 2026-11-08 | m6_base | |
| `scripts/run_m6_base_run002.ps1` | 2026-11-08 | m6_base | |
| `scripts/lumen/web_edit_blind_sheet.py` | 2026-11-22 | web_edit_test | Jacky 2026-11-22：先 commit 再列入候選 |
| `scripts/lumen/web_edit_prompt_test.py` | 2026-11-22 | web_edit_test | 同上 |
| `scripts/lumen/web_edit_round3_list.py` | 2026-11-22 | web_edit_test | 同上 |
| `scripts/lumen/web_edit_sheet.py` | 2026-11-22 | web_edit_test | 同上 |
| `scripts/lumen/retouch_spike.py` | 2026-11-22 | retouch_spike（experiments\retouch_spike） | 同上 |
| `scripts/run_retouch_spike.ps1` | 2026-11-22 | retouch_spike | 同上 |

docs/ 中有十多個文件提到 A 表的檔案；保留原文（文件記錄的是當時的做法，程式可從 `pre-cleanup` 找回）。

## B. 保留：有明確理由（15）

| 檔案 | 理由 |
| --- | --- |
| `scripts/m3a_flip_ref.py` | `ref1_flip.png` 的產生程式（規則 4 例外；`derived.json` 記錄來源），要能重現 |
| `scripts/lumen/v01_age2x2.py` | 步驟 7 回歸測試要重算 v01_age2x2 判定；判定邏輯搬進 `lumen/` 並通過測試後再列入刪除 |
| `scripts/lumen/judge.py` | 被 `v01_age2x2.py` 匯入 |
| `scripts/lumen/judge_dataset.py` | 被 `judge.py` 匯入 |
| `scripts/lumen/judge_train.py` | 被 `judge.py` 匯入 |
| `scripts/setup_wrinkle_env.ps1` | 嘴角皺紋量測（architecture.md 第 4 節 measurements）用的 wrinkle 環境重建腳本 |
| `scripts/download_train_models.py` | 訓練模型下載（含 SHA 檢查）；雲端開機下載（第 9 節）可沿用 |
| `scripts/run_download_train.ps1` | 同上 |
| `scripts/m0_smoke_comfy.py` | 環境冒煙測試；階段 7 建 Docker 映像時驗證用 |
| `scripts/qc_smoke.py` | 同上（qc 環境） |
| `scripts/train_import_check.py` | 同上（train 環境） |
| `scripts/run_pilots.ps1` | `docs/operating.md` 記載的操作入口（`pilot_queue.py` 在現行流程中） |
| `scripts/lumen/web_edit_measure.py` | 外部修圖的自動驗證（`web_edit_api.py` 的判定寫在這裡）；精修（第 11 節、階段 9）沿用 |
| `scripts/lumen/web_edit_mouth_region.py` | Jacky 2026-11-22 由 A 改列 B：階段 9 精修的自動驗證會用到嘴角區量測 |
| `scripts/lumen/web_edit_noop_baseline.py` | Jacky 2026-11-22 由 A 改列 B：階段 9 精修的自動驗證會用到縮放基準 |

## C. 留（待定，6）：之後的階段可能沿用，到時再決定

| 檔案 | 可能用途 | 何時決定 |
| --- | --- | --- |
| `scripts/lumen/judge_vlm.py` | Claude 視覺評審（architecture.md 第 6 節） | 階段 6 |
| `scripts/lumen/judge_report.py` | 評審考試報告 | 階段 6 |
| `scripts/run_judge.ps1` | 評審考試入口 | 階段 6 |
| `scripts/run_eval_lora.ps1` | `eval_lora.py`（多 checkpoint 評估）的入口；bench_v1（第 8 節）可能沿用 | 階段 6 |
| `scripts/lumen/download_models.py` | 通用下載器（staging、大小與 SHA-256 檢查）；雲端開機下載 | 階段 7 |
| `scripts/run_download.ps1` | 同上 | 階段 7 |

## 不在候選、但其實是實驗程式（供步驟 6 參考）

下列實驗程式只因為現行程式匯入其中幾個函式而「在用」。把那些函式搬進 `lumen/` 之後，它們就能列入下一輪刪除候選（不在本次範圍）：

| 實驗程式 | 被誰匯入、用了什麼 |
| --- | --- |
| `m6_base.py` | `v02.py`：`check_unet`、`pw_k`、`pw_sequence` |
| `judge_wrinkle.py`、`judge_wrinkle_lmk.py`、`skin_retouch.py` | `v02.py`：`c_drive_new_files`；`judge_wrinkle_lmk` 用 `skin_retouch` 的區域定義 |
| `judge_pairwise.py` | `v02.py`：`PAGE_HTML`、`bt_fit`（成對比較；審核 App 之前仍需要） |
| `v01_frontfix.py`、`m5_angle.py`、`m5_pony.py`、`v0_review.py` | `eval_lora.py` → `v01_frontfix`（盲測頁）→ `m5_angle` → `m5_pony.score_image` |
| `m1_common.py`、`m1_generate.py`、`m1_upsample.py`、`m1_score.py`、`m1_blind_page.py` | `v02.py`、`blind.py`、`run_v02.ps1` |

## 執行紀錄

- 2026-11-22 Jacky 核准 A 表，調整兩處：
  1. `web_edit_mouth_region.py`、`web_edit_noop_baseline.py` 改列 B（保留）
  2. `run_judge.ps1` 的 dreamsim／featsel 模式改成印出「已移除，見 pre-cleanup tag」後結束，不留下會出錯的入口
- 其餘 47 個以一個 commit `git rm`（訊息帶 #2 與核准日期）
- 刪除後重跑 `find_unused.py`：結果見 issue #2 的留言；全部測試通過
