"""審核 App（階段 4，issue #4；docs/architecture.md 第 6 節）。

- store：建場次（錨點、重複題、拆段）、存檔（只新增 revision）、場次報告
- server：本機網頁服務（127.0.0.1）
- core.js／page.html：前端（沿用加速頁的存檔橫幅、建頁 ID、暫存補存）
- replay：用過去的場次重放，驗證數字一致
設定：configs/review.yaml。指令：`python -m lumen.review`。
"""
