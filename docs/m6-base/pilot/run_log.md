# m6_base 試點：生成紀錄（2026-11-05；只記錄，不做結論）

- 設定：configs/m6_base/pilot.yaml（bc6cb3e，生成前 commit）；程式 b83098d、f7d2b91
- run：L:\LumenData\experiments\m6_base\20261105_run001
- 冒煙（3 張：D_A038、B_A038、B_B078）：通過（無錯誤、格式正確、RAM 峰值 29,116 MiB ≤ 30,720、C 槽無新圖）
  - 生成前 VRAM／RAM 檢查：前 3 次 RAM 不足（17,346～17,478 MiB < 18,432），第 4 次通過（未降低門檻、未關閉程式）
- 正式 48 張：17:05～18:28；Base 單張約 200 秒（中位 201.4）、Distilled 約 16 秒；dry-run 48 張全部正確；Base unet SHA-256 相符、非蒸餾版
- 品質關卡（v0.1 設定，每條件 24 張）：D 通過 11、B 通過 11（詳細見 report.md、summary.json）
- 皺紋分割（只記錄）：48 張，U-Net 39 秒，VRAM 峰值 +2,683 MiB；缺值 0
- 盲測頁：48 張（含品質關卡淘汰的圖），port 8779
- C 槽檢查（16:36 起）：無新圖片、無新模型檔
