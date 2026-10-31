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

## 正式 v0.1（run `20261026_v01full001`，seed 20261030；2026-10-26，只到品質關卡＋盲測頁，未訓練）

設定（Jacky 2026-10-26 核准，commit `5196db7`）：非正面入選目標 70（3/4 朝左 A 19＋C 6、3/4 朝右 15、低頭 15、側臉 15）＋oversample；
正面 record_only 10 張（A 7、C 2、D 1；目標 0、不補圖）；copy_quota 10%、只給 3/4 朝右（名額 7）；補圖最多 2 輪；不套用皮膚修飾。

- 階段 1 先單獨執行確認：136 項（非正面 126＋正面 record_only 10，正面全部標記 record_only）
- 生成：第 0 輪 136 張 3306.6 秒、第 1 輪 36 張 982.2 秒、第 2 輪 21 張 649.9 秒（失敗 0；約 15.2 秒／張）；
  品質關卡 295.1＋106.9＋83.4 秒
- C 槽（含 C:\Stable Diffusion）無新圖

**入選 61／目標 70**（候選 193；淘汰 129、pending 3）：

| 組／角度 | 候選 | 入選／目標 | 入選平均估計年齡 | 對 Ref1 平均（全部候選） | 淘汰原因（一張可有多個） |
|---|---|---|---|---|---|
| A 3/4 朝左 | 45 | 19／19 | 29.8 | 0.838 | copy_quota 24、angle_mismatch 1、ref2_lean 1、low_similarity 1 |
| A 3/4 朝右 | 28 | 9／15 | 30.0 | 0.819 | copy_quota 15、low_similarity 2、duplicate 2 |
| B 低頭 | 26 | 15／15 | 29.3 | 0.684 | low_similarity 7、angle_mismatch 3、ref2_lean 1 |
| B 側臉 | 73 | 12／15 | 27.8 | 0.592 | angle_mismatch 52、low_similarity 13、ref2_lean 5、scene_mismatch 2、age_below_min 2 |
| C 3/4 朝左 | 11 | 6／6 | 28.5 | 0.768 | copy_quota 3、low_similarity 2、ref2_lean 1 |
| 正面 record_only（A 7、C 2、D 1） | 10 | 0／0（pending 2） | — | 0.71～0.75 | ref2_lean 5、angle_mismatch 4 |
| 合計 | 193 | **61／70** | 29.2（24～38） | | angle_mismatch 60、copy_quota 42、low_similarity 25、ref2_lean 13、scene_mismatch 2、duplicate 2、age_below_min 2 |

- 補圖：第 1 輪缺額 3/4 朝左 4、3/4 朝右 7、側臉 8 → 36 張；第 2 輪 21 張；2 輪後仍缺 3/4 朝右 6、側臉 3（已達上限）
- copy_quota：名額 7 全部用完（3/4 朝右）
- 盲測頁：入選的非正面 61 張（`eval\blind\`）；伺服器 `blind.py serve --run 20261026_v01full001` → http://127.0.0.1:8766/index.html

### 盲測合併（2026-10-31，`blind.py merge --run 20261026_v01full001` → `eval\blind_summary.json`）

入選的非正面 61 張全部標記。old = 備註含 old（2026-10-31 起的規則，`common.note_flags`）；這次的頁面沒有 too young 勾選（記為 0）。

| 角度 | 張數 | 是 | 不是 | 不確定 | old | 紋路 | same | too young | 平均估計年齡 |
|---|---|---|---|---|---|---|---|---|---|
| 3/4 朝左（A 19、C 6） | 25 | 11（44%） | 6（24%） | 8（32%） | 3（12%） | 3（12%） | 0 | — | 29.5 |
| 3/4 朝右 | 9 | 7（78%） | 0 | 2（22%） | 0 | 0 | 0 | — | 30.0 |
| 低頭 | 15 | 6（40%） | 8（53%） | 1（7%） | 1（7%） | 0 | 0 | — | 29.3 |
| 側臉 | 12 | 2（17%） | 9（75%） | 1（8%） | 0 | 0 | 0 | — | 27.8 |
| 合計 | 61 | 26（43%） | 23（38%） | 12（20%） | 4（7%） | 3（5%） | 0 | — | 29.2 |

入選但判「不是」：23 張（A006、A031、A140、B052、B054、B059、B062、B063、B071、B072、B074、B089、B090、B093、B095、B101、B109、B157、B158、B191、C116、C124、C126）。
資料集整理尚未執行（計畫待 Jacky 確認）。
