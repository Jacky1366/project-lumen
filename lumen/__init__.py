"""Lumen 核心套件（issue #2 步驟 6；docs/architecture.md 第 10 節）。

這個階段只搬「自動測試涵蓋到的部分」（Jacky 2026-11-22）；其餘程式仍在 scripts/，用到時再搬。
搬進來的函式與原本逐字相同，原檔改成從這裡匯入，行為不變（以 tests/ 的回歸測試確認）。

子模組：
- measure   量測（之後搬入：ArcFace、年齡、姿態、眼睛長寬比）
- gate      逐張關卡：checks（角度、相似度、年齡下限、照抄）、eyes（閉眼與低頭例外）
- review    審核：notes（備註旗標 note_flags）、blind（盲測合併與比例）、decisions（每輪判定規則）
- db        素材庫（階段 3）
- external  外部工具介接：budget（預算上限）
- cloud     雲端任務（階段 7）

scripts/ 底下的程式用 `sys.path.insert(0, <repo>)` 後 `from lumen.xxx import ...`。
注意：scripts/lumen/ 是沒有 __init__.py 的資料夾；本套件有 __init__.py，所以 `import lumen` 一定取到本套件。
"""
