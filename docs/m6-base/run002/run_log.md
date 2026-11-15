# m6_base run002：B'（參考圖只放 positive）— 紀錄（只記錄，不做結論）

- 設定：configs/m6_base/run002.yaml（5f620fd，生成前 commit；判定規則 2026-11-08 訂定，未修改）
- 程式：scripts/lumen/m6_base.py（1902e70；判定參數 909257d）
- run：L:\LumenData\experiments\m6_base\20261108_run002
- 重現性檢查：Drepro、Brepro（A038）與 run001 像素完全相同（logs\repro_check.json）
- B' 正式 24 張；D、B 沿用 run001 的 24＋24 張

## 盲測（72 張，port 8782；2026-11-14 標完 72／72）
- 原始結果：blind_results.json；合併：blind_summary.json（`m6_base.py blind-merge`）
- old／紋路／same ＝ 備註含該字

| 條件 | 是 | 不是 | 不確定 | old | 紋路 | too young | same |
|---|---|---|---|---|---|---|---|
| D | 9（37.5%） | 11 | 4 | 2 | 2 | 0 | 2 |
| B | 8（33.3%） | 14 | 2 | 0 | 0 | 0 | 1 |
| B' | 10（41.7%） | 12 | 2 | 0 | 0 | 0 | 6 |

- 只記錄：對 Ref1 平均 D 0.730、B 0.649、B' 0.846；估計年齡平均 D 29.4、B 25.8、B' 28.2；
  關卡通過 D 11/24、B 11/24、B' 2/24
- D、B 兩次盲測（run001 → run002）一致率：D 標記 0.625、是／非是 0.708；B 標記 0.708、是／非是 0.875
- 8782 伺服器已停止（results.json 保留）

## 判定（decision.json，2026-11-14）
- (1) B' 的「是」≥ B 的「是」＋3：10 vs 8＋3 → **不成立**
- (2) 成對比較：**未評估**
- 判定：**B' 無效（依 (1)；(2) 未評估）**

### Jacky 2026-11-14 決定（新決定，不是改規則）
- 判定規則是 (1) AND (2)；(1) 已不成立，(2) 不影響結果，因此**不做第 3 步成對比較（8783）**
- 程式：`decide` 新增參數 `--skip-pairwise-note`（909257d），只在 (1) 不成立時允許，判定邏輯（valid = (1) and (2)）不變；
  decision.json 的 `2_note`：「(2) 未評估：(1) 已不成立，依 Jacky 2026-11-14 決定略過」、`2_skipped: true`
- 執行：`m6_base.py decide --config configs\m6_base\run002.yaml --skip-pairwise-note "(2) 未評估：(1) 已不成立，依 Jacky 2026-11-14 決定略過"`

## 檔案 SHA-256（L: 原檔；本資料夾為複本）
- eval\blind\results.json：5f5f2bde311b9326bdf266121c67b62b956ceb2f7e941d47dbeaa259d8292c7b
- eval\blind_summary.json：e265a5d30f73816a55ad44390d909052db8d3571f0a1b0539e727220c112342d
- eval\decision.json：156e3697e28012e141070df7ae9d34814f256d9aa5eaf803ccc404e6ebdea560
