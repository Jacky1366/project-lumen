# v0.1 冒煙與試點結果（2026-10-26；只到品質關卡，未訓練）

設定：`luna.yaml` scales `smoke`（既有）、`v01_pilot`（20 張）；正面題維持 Ref1＋Ref2（v01_front 判定，`docs/v01-front-results.md`）。
執行：`scripts/run_pipeline.ps1 -Until 3`（階段 0～3；2026-10-26 起寫 launch／exit 檔，以程序結束為準監看）。

## 冒煙（run `20261026_v01smoke001`，seed 20261026）

- 無錯誤；階段 0～3 跑完，補圖 1 輪（smoke 上限 1）；C 槽（含 C:\Stable Diffusion）無新圖
- 生成 5 張（3＋補圖 2），入選 1（3/4 朝右）；淘汰原因：angle_mismatch 2（側臉 yaw −57.7、−45.1）、low_similarity 2、ref2_lean 2（同 2 張正面）
- 估計年齡平均 30.6（28～33）

## 試點 20 張（run `20261026_v01pilot001`，seed 20261027）

試點的三個待定點用最保守的值（理由寫在 `luna.yaml` 與 `pipeline.yaml` 的註解）：
groups = 候選數（只生成 20 張）、copy_quota 名額 0（dataset_target 8）、補圖 0 輪。

- 擴寫 20 項 209.9 秒；生成 20 張 385.7 秒（失敗 0），VRAM 峰值 11,913 MiB、RAM 峰值 25,665 MiB
- C 槽（含 C:\Stable Diffusion）無新圖
- 品質關卡：**入選 6／20（30%）**

| 角度 | 候選 | 入選 | 平均估計年齡 | 對 Ref1 平均 | 淘汰原因（一張可有多個） |
|---|---|---|---|---|---|
| 正面 | 8 | 1 | 31.1 | 0.684 | ref2_lean 6、low_similarity 1、angle_mismatch 2 |
| 3/4 朝左 | 5 | 1 | 28.8 | 0.822 | copy_quota 3（姿勢照抄 Ref1，相似度 0.90～0.92）、low_similarity 1 |
| 3/4 朝右 | 2 | 0 | 30.0 | 0.865 | copy_quota 2（姿勢照抄 ref1_flip） |
| 低頭 | 3 | 2 | 28.3 | 0.670 | low_similarity 1 |
| 側臉朝左 | 2 | 2 | 29.5 | 0.570 | — |
| 合計 | 20 | 6 | 29.9（26～36） | | ref2_lean 6、copy_quota 5、low_similarity 3、angle_mismatch 2 |

- 盲測頁：`eval\blind\`（20 張全部，含淘汰圖；只和 Ref1 比）；伺服器 `blind.py serve --run 20261026_v01pilot001` → http://127.0.0.1:8766/index.html
- 報告：`eval\gate_report.html`、`eval\run_report.html`

## 正式 500 張：三個待定點的選項（Jacky 決定；未執行）

| 項目 | 選項 | 內容 |
|---|---|---|
| groups 的意義 | A. 候選數（目前 `scales.v01`） | 固定生成 500 張；通過的全部入選；配額永遠「未滿」 |
| | B. 入選目標＋`oversample: true` | 目標 = 預估通過數（正面 A 32、3/4 朝左 63、3/4 朝右 14、低頭 37、側臉 14、C 正面 9、C 3/4 朝左 21、D 正面 6，合計 196）× `oversample_by_angle` → 候選 469 張；缺額可補圖 |
| 補圖輪數 | 0 | 只生成一次（A 的自然選擇） |
| | 1～3 | 缺額的角度補抽（B 才有意義；v0 full 為 3）；每輪約 30～60 分 |
| copy_quota 名額 | 0 | 姿勢照抄圖一律不入選（試點：3/4 的 7 張中 5 張因此淘汰） |
| | floor(0.10 × dataset_target) | 目前 `scales.v01` 的 dataset_target 196 → 19 張（v0 同比例） |
| | 其他比例 | `luna.yaml` 的 `copy_quota.max_ratio` |
