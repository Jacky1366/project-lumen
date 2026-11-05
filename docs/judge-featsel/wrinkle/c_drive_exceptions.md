# C 槽檢查例外（皺紋分割）

Jacky 2026-11-04 決定 1：下列 7 張是兩個 code repo clone 自帶的 README／demo 圖（不是生成圖，也不是模型檔），保留不動。

| 路徑 | bytes | repo（commit） |
|---|---|---|
| `C:\Lumen\ffhq-wrinkle\overview.png` | 732,600 | labhai/ffhq-wrinkle-dataset（aa3c66c819c91034c72b5272caece92de545257f） |
| `C:\Lumen\ffhq-wrinkle\face-parsing\6.jpg` | 134,031 | zllrunning/face-parsing.PyTorch（d2e684cf1588b46145635e8fe7bcc29544e5537e） |
| `C:\Lumen\ffhq-wrinkle\face-parsing\hair.png` | 4,075 | 同上 |
| `C:\Lumen\ffhq-wrinkle\face-parsing\makeup\116_1.png` | 532,494 | 同上 |
| `C:\Lumen\ffhq-wrinkle\face-parsing\makeup\116_3.png` | 531,600 | 同上 |
| `C:\Lumen\ffhq-wrinkle\face-parsing\makeup\116_lip_ori.png` | 532,221 | 同上 |
| `C:\Lumen\ffhq-wrinkle\face-parsing\makeup\116_ori.png` | 471,886 | 同上 |

之後的 C 槽檢查（`scripts/lumen/judge_wrinkle.py` 的 `c_drive_new_files`）排除 `C:\Lumen\ffhq-wrinkle\` 與
`C:\Lumen\ffhq-wrinkle\face-parsing\` 內 `git ls-files` 列出的 repo 原有檔案（設定：`configs/judge/judge.yaml` 的
`wrinkle.c_check_exclude_git`）。這兩個 clone 內任何不在 `git ls-files` 的新圖或模型檔仍會被列出。
