# 審核 App（issue #4）

> 設計：`docs/architecture.md` 第 6 節。設定：`configs/review.yaml`。程式：`lumen/review/app/`。

## 使用

```powershell
# qc 環境；只聽 127.0.0.1
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 -m lumen.review serve                  # 正式 lumen.db，http://127.0.0.1:8780/
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 -m lumen.review report <場次>          # 場次報告 → db\reports\session_<場次>.md
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 -m lumen.review build-trial            # 試用場次（寫在 db\trial\ 的複本）
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 -m lumen.review replay-v02             # 驗收：v0.2 第 2 場重放（db\replay\ 的複本）
```

首頁列出待審場次；點進去就是審核頁。結果直接寫進資料庫（不再有 results.json，也不需要 merge）。

## 操作（沿用加速頁）

| 按鍵 | 是不是她／正典核准 | 成對比較 |
| --- | --- | --- |
| 1／2／3 | 是／不是／不確定（標完自動下一張） | 左／差不多／右 |
| 字母鍵 | 勾選理由（a 眼睛 … k old、l 紋路、z too young、x same、c 糊） | — |
| Backspace、← → | 回上一張、移動 | 同左 |

- **old、紋路、too young、same 只看勾選**；附註欄是純文字，不會被解析成任何標記
- 在附註欄打字時，快捷鍵不會觸發

## 防呆

- **存檔橫幅**：綠＝已存到伺服器（時間、已標／總數）；紅＝沒存到，變更暫存在瀏覽器，可按「重試儲存」。每 10 秒確認一次伺服器，恢復後自動補存；還有未存變更時關頁會先警告
- **建頁 ID**：每場題目清單的雜湊。瀏覽器暫存以「場次＋建頁 ID」區分；伺服器拒收建頁 ID 不同的存檔（409，頁面顯示「已過期，請重新整理」）
- **暫存補存**：開頁時合併伺服器與瀏覽器暫存，同一題取修改時間較新的；只收這一頁的題目，其他建頁的暫存只計數。補存筆數記在 `session_events`
- **只新增**：改答案會新增一筆 revision（`supersedes` 指向舊的）；每次存檔也先寫 `db\sessions\<場次>\journal.jsonl`
- **計時**：每題從出現到作答；勾理由不會重設；單題超過 120 秒視為閒置，不算進耗時

## 建場次

- **錨點題**：每段 4 題（2 是、2 不是），挑 Jacky 以前標過兩次以上且一致的圖（不夠時用標過一次的），正式題的圖不當錨點；**不計入統計**，報告單獨列「錨點一致率」
- **重複題**：每段 10% 的正式題在後面（相隔至少 10 題）再出一次；只用第一次答案，報告列「重複一致率」
- **拆段**：用歷史每題秒數第 75 百分位估時，每段 ≤ 15 分鐘且 ≤ 120 題（含錨點與重複題）
- 題目以亂數 ID 呈現；臉部裁切沿用素材庫裡已有的裁切

## 驗收紀錄

- 2026-11-22 重放 v0.2 第 2 場（`db\replay\replay_20261122_162350.md`）：逐題標記與旗標、總數（80／是 19／不確定 10／不是 51／old 21）、v0.2 判定三組、成對比較（84／76／差不多 3）全部一致；改過答案的 1 題產生 revision；舊建頁 ID 409、格式錯誤 400
- 2026-11-22 瀏覽器實測（`db\trial\ui_check.db`）：按鍵、勾選、存檔橫幅、伺服器停掉時變紅並暫存、恢復後自動補存、重開頁補存 1 筆並略過其他建頁 2 筆、附註欄打字不觸發快捷鍵
