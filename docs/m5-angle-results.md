# m5_angle 結果（Qwen-Image-Edit-2511 ＋ Multiple-Angles LoRA 可行性實驗）

計畫：`docs/m5-angle-plan.md`；設定與判定規則：`configs/m5_angle/experiment.yaml`（開跑前 commit，跑完不改）。
run：`L:\LumenData\experiments\m5_angle\20261024_run001`（評分 `eval\scores.json`、報告 `eval\report.html`、
並排圖 `eval\compare\`、盲測 `eval\blind\`、判定 `eval\decision.json`）。

## 判定

2026-10-25 `m5_angle.py decide`（16 張全部標記後；第一次執行時 `front_cu_s5` 未標記而停止）：**不通過**（`all_ok: false`）。

| 規則 | 值 | 門檻 | 結果 |
|---|---|---|---|
| \|yaw\| < 10° 比例 | 100% | ≥ 75% | 通過 |
| 盲測「是」（是／16） | 6/16 = 37.5% | ≥ 50% | **不通過** |
| 平均估計年齡 | 27.0 | ≤ 27 | 通過 |
| 最低估計年齡 | 25 | ≥ 24 | 通過 |
| 對 Ref1 相似度平均 | 0.7701 | ≥ 0.60 | 通過 |

盲測：是 6、不是 6、不確定 4（是／(是＋不是) = 50%，並列，不用於判定）；
備註含 old 2 張（front_cu_s7、front_cu_s8），含 same 0 張。

| 圖 | 盲測 | 備註 | 對 Ref1 | 估計年齡 | yaw |
|---|---|---|---|---|---|
| front_cu_s1 | 是 |  | 0.7856 | 28 | -0.7 |
| front_cu_s2 | 不確定 |  | 0.7574 | 28 | 3.4 |
| front_cu_s3 | 不是 |  | 0.7787 | 28 | -3.2 |
| front_cu_s4 | 不是 |  | 0.7077 | 26 | -1.1 |
| front_cu_s5 | 是 |  | 0.8269 | 28 | -4.3 |
| front_cu_s6 | 是 |  | 0.8080 | 26 | -2.5 |
| front_cu_s7 | 不是 | a bit old | 0.7783 | 28 | 0.5 |
| front_cu_s8 | 不是 | a bit old | 0.7662 | 27 | -3.2 |
| front_ms_s1 | 不是 |  | 0.7646 | 28 | 0.6 |
| front_ms_s2 | 不確定 | a bit not clear | 0.7127 | 26 | 1.8 |
| front_ms_s3 | 是 |  | 0.7686 | 26 | -2.0 |
| front_ms_s4 | 不確定 |  | 0.8102 | 28 | -1.2 |
| front_ms_s5 | 不是 |  | 0.7910 | 27 | -2.2 |
| front_ms_s6 | 是 |  | 0.7848 | 25 | -3.7 |
| front_ms_s7 | 不確定 |  | 0.7450 | 28 | -1.3 |
| front_ms_s8 | 是 |  | 0.7366 | 25 | 0.0 |

判定不通過，因此未做臉型指標（Jacky 2026-10-25：只在判定通過時計算）。

## Jacky 的觀察（2026-10-25）

- 正面臉偏圓、臉頰偏鼓
- Luna 應該更瘦、下巴線條更俐落
