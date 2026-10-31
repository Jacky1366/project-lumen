# Project Lumen — 進度紀錄（progress.md）

> 更新：2026-10-20（M1b 第二步規劃完成，等待回覆 Claude Code）
> 用途：在新對話開頭貼上這份文件，接續之前的討論。
> 權威順序：**CLAUDE.md（repo 內）＞ 本文件 ＞ docs/project-plan.md（原始計畫，歷史文件）**

---

## 0. 角色分工

| 角色 | 負責 |
|---|---|
| Jacky | 決定方向、確認標準臉、盲測、驗收里程碑；所有設計變更由 Jacky 決定 |
| Claude（對話） | 設計與協調：把需求轉成規格與 prompt、判讀 Claude Code 的回報、提出建議 |
| Claude Code | 工程實作：安裝、寫腳本、執行、除錯、依 CLAUDE.md 第 8 節格式回報 |

協作模式：Claude Code 回報 → 貼給 Claude → Claude 判讀並寫好回覆 prompt → Jacky 貼回 Claude Code。

---

## 1. 專案概要

- **目標**：本機、接近全自動的流水線，以參考圖產生資料集並訓練 Luna 的 **Identity LoRA**，讓同一張臉穩定出現在不同角度、表情、場景。
- **現階段範圍**：只做臉部身份（LunaV1）。身體、服裝、環境之後再擴充（見第 11 節）。
- **身份基準**：**Ref1 是唯一真實來源**；Ref2 輔助；canonical（標準臉）為經人工確認的衍生參考。
- **成功標準**：正面／3/4／側臉都認得出 Luna；換表情姿勢背景不漂移；接近 Ref1 而不是「另一張好看的臉」；可重複、可比較；人工只介入少數檢查點。
- **原則**：先小後大（冒煙 → 試點 → 正式）、一次只做一個里程碑、一次只改一個變數、不刪除生成結果。

---

## 2. 環境與路徑

**硬體**：MSI Aegis R、Windows 11 Home、i7-13700F、32GB RAM、RTX 4070 Ti 12GB、1TB SSD。驅動 617.42（CUDA 13.4），不要用 Driver Easy 更新顯卡驅動。

**GitHub**：https://github.com/Jacky1366/project-lumen（Private，origin 用 HTTPS）

| 位置 | 內容 |
|---|---|
| `C:\Lumen\app` | repo：腳本、configs、docs、CLAUDE.md、launchers |
| `C:\Lumen\CLAUDE.md` | 一行 `@app/CLAUDE.md`（從 C:\Lumen 啟動 Claude Code 也會載入規格書） |
| `C:\Lumen\envs\{comfy,train,qc}` | 三個 Python 3.12 venv（各自有 torch） |
| `C:\Lumen\ComfyUI`、`C:\Lumen\ai-toolkit` | 工具本體 |
| `C:\Lumen\tmp` | pip 暫存（Norton 已排除） |
| `L:\LumenData\models` | 所有模型 |
| `L:\LumenData\cache` | HF、pip 快取；`certs\ca-bundle.pem` |
| `L:\LumenData\comfy\{input,output,temp}` | ComfyUI 輸出入（不寫 C 槽） |
| `L:\LumenData\characters\luna\reference` | `ref1.png`、`ref2.png`、`canonical.png`（三張唯讀） |
| `L:\LumenData\experiments\m1\`、`m1b\` | 實驗 run 資料夾 |
| `L:\LumenData\logs` | 安裝 log |

**特殊設定**
- Norton 360 會攔截 HTTPS → Python 工具使用 CA bundle（由 `scripts\load_env.ps1` 從 `.env` 載入，不設成全系統）。重裝 Norton 要重新產生 bundle。
- `.env`：`HF_TOKEN`、`HF_HOME`、`PIP_CACHE_DIR`、`SSL_CERT_FILE`、`REQUESTS_CA_BUNDLE`（不進 Git）。
- 電源：永不睡眠、USB 選擇性暫停已停用。Windows Update 使用時段 11:00–03:00；**跑整晚前要手動「暫停更新」**。
- C 槽剩約 36GB；USB 剩約 185GB。

**已下載模型**
- FLUX 3 Klein（comfy repo）：`flux3-image-klein-int8-convrot`、`qwen3vl_4b_int8_convrot`（文字編碼器）、`qwen3.5_9b_flux3_prompt_upsampler_int8_convrot`、`flux2-vae`
- FLUX.2 klein 4B（BF16）＋ `qwen_3_4b`：已不使用，保留在 USB
- InsightFace buffalo_l、CLIP ViT-L/14（OpenAI）

---

## 3. 已定案的決策

| 項目 | 決定 | 依據 |
|---|---|---|
| 主模型 | **FLUX 3 Image Klein**（Distilled 生成、Base 訓練） | M1：所有身份指標明顯優於 FLUX.2 4B |
| 生成參考圖 | **Ref1＋Ref2**（M1b 測試是否加 canonical） | M1 B 組最佳 |
| 標準臉 | **run001 的 CAN_c01_s7**（對 Ref1 0.631、對 Ref2 0.603） | 五官最像 Ref1，兩張參考圖都相容 |
| Prompt upsampler | 使用 int8 版；與圖片模型依序載入 | 官方要求；峰值約 11.5GB |
| 引擎 | ComfyUI（API），Python 腳本調度 | — |
| 訓練工具 | AI Toolkit，原生 Windows（M6 再確認，無 triton） | M0 匯入測試通過 |
| 品質評分 | InsightFace（ArcFace）用 CPU、CLIP 場景 | M1 AUC 0.85 |
| 相似度門檻（暫定） | 正面 0.60、3/4 0.65、側面 0.50 | M1 盲測；M4 重新校正 |
| 模型一致 | 生成資料集與訓練 LoRA 必須同一模型家族 | 規則 13；也避開授權 4.b |
| 規則 4 例外 | 只有經 Jacky 確認的 canonical 可作參考圖 | 其他生成圖一律不行 |
| 長時間工作 | 一律以獨立程序（Start-Process）執行，Claude Code 只讀 log | 背景工作曾被記憶體保護結束 |
| 服裝 | 指令明寫、符合場景、要有變化；不得遮臉或頭髮（帽、兜帽、墨鏡、口罩、高領、圍巾） | 防止 LoRA 學到服裝 |
| 眼線 | 指令不要求移除眼線 | 移除後反而更老、更不像 |
| 年齡與臉型的主要標準（2026-10-26） | Jacky 盲測為主：年齡看 old 比例、臉型看「是」比例；估計年齡與 landmark 臉型只記錄、作輔助；年齡下限 24 不變 | v01_front：參考圖 25～28 歲經 FLUX 生成後約 30 歲；下巴描述對臉型無影響；細節 `docs/v01-front-results.md` |
| 規則 14(d) 修改（2026-10-26） | 接受草案（old 比例為主、估計年齡為輔、門檻先對照基準）；CLAUDE.md 等 v0.1 開始前一起改 | `docs/v01-front-results.md` |
| 下一版正面方案（2026-10-26） | m5_angle 參考圖＋解決 FLUX 老化；判定規則依 v01_front CUR 的 old 比例基準來定 | Jacky：m5_angle 正面有抓到 Luna，問題是 FLUX 生成後顯老 |
| v0.1 計畫（2026-10-26） | 必要：正面參考圖依 v01_front 判定、rank 32／alpha 32（其他 v0）、約 500 張候選＋現有品質關卡、先小後大；可選：分群選圖、遮罩訓練（BiRefNet 先不下載） | `docs/v01-plan.md` |
| 正面與其他角度的分工（2026-10-26，新決定，不是改規則） | FLUX：3/4、低頭、側臉，以及場景、服裝、光線的多樣性（v0.1 的 500 張）；Qwen：只負責正面，直接修正 m5_angle 的 Qwen 正面圖後放進資料集（重新採用方式 A；問題改為「修正後的圖是否夠好」）。Qwen 修正後的圖只進資料集、不得當參考圖（規則 14a）；相似度一律對 Ref1（規則 14b）。v0.1 試點盲測（8766）與探索性盲測（8771）不做 | v01_front：FLUX 生成後正面顯老；m5_angle 的 Qwen 正面約 27 歲 |
| 皮膚修飾 skin_retouch（2026-10-26，新決定） | 流水線新增「皮膚修飾」步驟：Jacky 盲測之後、標註與訓練之前，只處理要進資料集的圖；landmark 區域（法令紋、嘴角下方紋路、笑紋；五官與輪廓不改）、頻率分離只柔化低頻陰影、不用生成模型；原圖保留；對 Ref1 相似度下降 > 0.02 退回原圖；luna.yaml skin_retouch 預設 enabled: false | v01_frontfix：Qwen 年輕化 old 20% → 0% 但相似度 0.80 → 0.60；假設顯老主因是皮膚紋路；`docs/skin-retouch-plan.md` |

---

## 4. 里程碑進度

| 里程碑 | 狀態 | 內容 |
|---|---|---|
| 事前準備 | ✅ | USB NTFS／L:、快取導向、參考圖唯讀、電源、Norton 排除、HF 權杖 |
| repo 初始化 | ✅ | .gitignore、.gitattributes（LF）、README、launchers |
| **M0 環境建置** | ✅ tag `m0`（e7f9de6） | 三環境、ComfyUI、模型、冒煙測試 |
| **M1 驗證實驗** | ✅ tag `m1` | 主模型與參考圖決定 |
| **M1b 標準臉與三參考圖** | 🔄 進行中 | 第一步完成（canonical = s7，ace804d）；第二步待執行 |
| M2 打通骨架 | ⏳ | 最小規模跑完 0～7 階段；各階段輸出 JSON 摘要 |
| M3 拍攝計畫與批次生成 | ⏳ | 試點 20 張再正式批次 |
| M4 品質關卡完整版 | ⏳ | 六項檢查＋配額補足；門檻重新校正 |
| M5 標註完整版 | ⏳ | 自然語言＋觸發詞 |
| M6 訓練參數調校 | ⏳ | 2～3 組設定，本機或雲端 |
| M7 評估報告完整版 | ⏳ | 排行榜、縮圖、死背率；實作 AI 代理優化迴圈（advise） |
| M8 自動迭代、總調度、備份 | ⏳ | 一鍵執行，產出 LunaV1 |

**流水線 0～7 階段**：0 參考臉準備 ⭐｜1 拍攝計畫｜2 資料集生成｜3 品質關卡｜4 標註｜5 訓練｜6 評估與報告 ⭐｜7 自動迭代（⭐ = 人工檢查點；迴圈 3→2 補配額、7→2 補弱點）

---

## 5. M0 重點紀錄

- 冒煙測試：1 張馬克杯圖，133 秒中取樣只占 3.6 秒，其餘是從 USB 載入 → **流水線必須批次處理**（先擴寫全部 → 卸載 → 連續生成）。
- VRAM：待機已被其他程式占約 2GB；int8 upsampler 峰值 10.2～11.8GB。
- AI Toolkit 原生 Windows 匯入 17 項全過，但沒有 triton（torch.compile、部分 torchao kernel 不能用）。
- 解決的問題：Norton HTTPS 攔截（CA bundle）、斷線導致下載失敗（重跑）、Claude Code 誤判下載卡住。

---

## 6. M1 結果摘要（200 張，run `20261020_run001`）

**條件**：A FLUX3+Ref1、B FLUX3+Ref1+2、C FLUX.2+Ref1、D FLUX.2+Ref1+2、E FLUX.2+Ref1+短指令；20 題 × 2 seed。

| 條件 | 「是」比例（剔除可靠複製後） | 正面／3/4／側面相似度 | 複製率 | 方向正確 |
|---|---|---|---|---|
| A | 41.9% | 0.720／0.731／0.409 | 22.5% | 95% |
| **B** | **48.6%** | 0.699／**0.774**／**0.469** | 12.5% | 90% |
| C | 25.0% | 0.575／0.550／0.363 | 0% | 70% |
| D | 27.5% | 0.526／0.548／0.299 | 0% | 75% |

- 決策規則第 1 條（全部 < 50% 暫停）成立 → 依規則暫停並重新評估，沒有事後改規則。
- 重新評估：篩選後 B 每 100 張約得 46～50 張「是」→ 建資料集可行。
- 人工 vs ArcFace：AUC 整體 0.85（正面 0.82、3/4 0.79、側面 0.92）→ ArcFace 可作品質關卡。
- 弱點：真正正面（|yaw|<15°）很少；側臉產出低（A 0/8、B 3/8）；題目 12 構圖太遠（臉占 1～3%）。
- E vs C：FLUX.2 不擴寫看不出差別（已不重要）。
- 結果檔：`docs/m1-results.md`、`docs/m1-plan.md`。

---

## 7. M1b 進度

**第一步（完成）**：三批標準臉候選（c01 8 張、c02 16 張、c03 5 張）→ 選定 **c01_s7**。
- c02（拿掉眼線、強調平滑皮膚、漫射光）反而看起來更老、相似度下降。
- c03（回到 c01 只加 mid-twenties 與眼線）較好，但仍選 s7（對兩張參考圖都平衡）。
- 紀錄：`docs/m1b-results.md`。

**第二步（規劃完成，等待回覆）**：比較 B（Ref1、Ref2）與 F（Ref1、Ref2、canonical），題目 01～04（正面）、11、12（改近距離）、13、19（側臉）× 2 seed = 32 張，全部進臉部裁切盲測；判定：F 在正面與側面的「是」比例與相似度都高於 B 才採用，差距很小則維持 B。

**下一步要貼給 Claude Code 的回覆**：

```
三點回覆：
1. B 組在 M1b 的 run 裡重新生成，並比對擴寫文字與 SHA-256 是否和 M1 相同。
2. 正面題 01～04 標記為和 Ref2、canonical 姿勢相同，同意。
3. 冒煙測試通過以下三項就直接接著跑正式，不用停下來：
   - 沒有錯誤
   - --dry-run 確認三張參考圖都有接上
   - F_01_s0 偵測得到臉
   任何一項不通過就停下來回報。

規劃同意，可以開始執行。開跑前檢查 VRAM 和 RAM，長時間工作以獨立程序執行。
完成評分、產生盲測頁後停下來等我。
```

之後：Jacky 做 32 張盲測 → merge 與 m1b_report → 決定是否採用三參考圖 → 進入 M2。

---

## 8. 關鍵發現與教訓

1. **相似度高不一定好**：模型會「照抄」參考圖的姿勢（Δyaw≈0），分數被灌高；複製圖還常出現頭身比例不協調（像頭被貼上去）。→ 複製旗標（相似度 >0.85 且 Δyaw <5°）；題目姿勢與參考圖相同時旗標不可靠，只標註不剔除。
2. **人眼會被服裝與美感騙**：試點 1 盲測 Jacky 偏向「穿得好看」的圖 → 盲測改為**只顯示臉部裁切**，問「跟 Ref1 是不是同一個人？」。改了之後與 ArcFace 一致性大幅提升。
3. **參考圖的服裝會被帶入**（例：Ref1 的短版上衣）→ M4 需加服裝符合指令的檢查。
4. **FLUX.2 傾向沿用 Ref1 的朝向**，指令要求朝右常轉錯。方向錯可用水平翻轉補救；角度判定拆成 angle_ok（幅度，決策用）與 direction_ok（方向，次要）。
5. **比較要公平**：依角度類別分開比較；同一份擴寫文字餵給兩個模型；同 seed、同解析度。
6. **3/4 的 Ref1 讓正面判斷變難**（正面看起來較圓）→ 標準臉的價值。
7. **不要根據單張或少量結果調門檻**；事前定好的決策規則不要事後改。
8. **證件照式描述會讓人看起來更老**；Luna 的上揚眼線與淺笑是外觀的一部分。
9. **RAM 是瓶頸**：smart memory 開啟後 FLUX.2 生成 RAM 約 29GB／32GB。開跑前關掉英雄聯盟、Riot（Vanguard 可能要重開機才釋放）、Word、多餘的 Chrome 分頁、Wallpaper Engine、Discord、Steam。**不要關 Antigravity IDE**（Claude Code 跑在裡面）。
10. **每次切換模型階段都重啟 ComfyUI**（/free 後仍殘留約 3GB）。
11. **正面皮膚後製修圖停止（2026-10-31，v01_skinfix run001／run002，見 `docs/skin-retouch-plan.md`）**：低頻平滑、區域強度、自動提亮依固定規則都沒有有效處理
    （改用「備註含 old」計算也一樣）；同一張原圖在各處理間的紋路備註幾乎不變，提亮沒有讓 Jacky 眼中的摺痕消失；
    是否為 Luna 主要由原圖決定，處理的影響遠小於原圖差異（線索，樣本小：加 W4 的兩組「是」各 4／6，不加的各 2／6）。
    → 後製修圖不再調參數、不接進正式流程；推測摺痕來自笑時臉頰鼓起，下一版改從源頭處理（較淡的笑容，`docs/v01-plan.md` 第 3 節）。
12. **盲測備註的 old（2026-10-31 起）**：備註中包含「old」即算 old（例如「old 紋路」）；之前已完成的判定照原規則（完全等於 old／a bit old）保留，不重新計算。

---

## 9. 待決定／待辦（依里程碑）

| 時機 | 項目 |
|---|---|
| M1b | 是否採用三參考圖（Ref1、Ref2、canonical）；canonical 是否加入身份錨點 |
| M2 前 | **觸發詞**（候選：`lnaxv`、`lum3na`、`ohwxluna`；用 tokenizer 確認切分）；建立 `luna.yaml` 並把暫定門檻搬過去 |
| M2 | 各階段同時輸出人看的報告與 JSON 摘要；upsampler 批次執行 |
| M4 | 門檻重新校正；年齡下限；複製偵測改進（對齊臉部裁切的畫面相似度＋頭身比例）；服裝符合指令檢查；同角度基準比對（正面比 canonical）；評估 AdaFace（若一致性不足） |
| M4 以後 | InsightFace 若成瓶頸再改 GPU（缺 CUDA 13 的 cuBLAS／cudart） |
| M6 | 原生 Windows 訓練是否可行（無 triton）；不行改 WSL2；本機或租雲端 |
| 授權 | FLUX Kommunity License 4.a.(iv) biometric processing 未定義，ArcFace 用於虛構角色生成圖是否適用有解讀空間；Jacky 決定暫不寄信詢問 BFL。摘錄在 `docs/license-notes.md` |
| 備份 | M2 後設定雲端備份：參考圖（已備份）、最終資料集、LoRA |
| v0.1 開始前 | CLAUDE.md 規則 14(d) 依已接受的草案修改；v01_front 判定（盲測後 decide）決定正面題參考圖 |
| 教訓（2026-10-26） | 定門檻前先看基準數字（v01_front 年齡門檻 ≤ 27，基準 CUR 為 32.7） |

---

## 10. 與 Claude Code 協作的習慣

- Claude Code 從 `C:\Lumen` 或 `C:\Lumen\app` 啟動都會載入規格書；斷線可用 `claude --continue`。
- 建議關閉 auto mode（`Shift+Tab` 切換）處理安裝與下載；寫腳本、跑測試可以開。
- 每次 prompt 都要求：先列清單或 diff 等確認、開跑前檢查 VRAM／RAM、不做結論、停在檢查點。
- 下載前一定先列檔案、大小、路徑；一律存 USB；跑完檢查 C 槽無新圖片。
- 盲測技巧：只看五官與臉型；問「換掉頭髮妝容還是同一個人嗎？」；像複製就備註「same」；拿不定選「不確定」。

**常用指令**
```powershell
# 盲測頁（port 8765）
C:\Lumen\envs\qc\Scripts\python.exe -X utf8 C:\Lumen\app\scripts\m1_blind_page.py serve --config configs\m1b\experiment.yaml --run <run名稱>
# 檢查參考圖唯讀
attrib L:\LumenData\characters\luna\reference\*.png
# 顯示卡溫度與顯存
nvidia-smi
```
桌面捷徑：`Lumen - Start ComfyUI`（開網頁介面 http://127.0.0.1:8188）、`Lumen - Stop ComfyUI`、`Lumen - Check VRAM`。

---

## 11. 之後的擴充計畫

### 11.1 Claude Code 代理層（M7 起實作，M2 起預留介面）

寫在 CLAUDE.md 第 9 節「Claude Code 代理」。
- **三個角色**：建置者（M0～M8）、助理（隨時回答與診斷）、操作員（M7 起執行優化迴圈）。
- **獨立性**：核心流水線為純 Python，不依賴 AI；`luna.yaml` 的 `ai.mode` = off／advise／auto；AI 呼叫失敗自動降級為 off 並繼續。
- **優化迴圈**：讀 JSON 摘要＋抽樣縮圖 → 診斷 → 提一個調整 → advise 等批准／auto 直接執行 → 從受影響的最早階段重跑（新版本不覆蓋）→ 變好保留、變差還原 → 寫 changelog。停止條件：達標、預算用完、連續 2 輪無進步。
- **護欄**：門檻、測試 prompt、身份錨點、評估程式、參考圖唯讀；只能調 `ai_tunable` 參數且有上下限；每輪只改一個變數；headless 只能改 luna.yaml 和執行流水線；設計變更只能寫提案；人工檢查點永遠保留；M8 前預設 advise。
- 維護 `docs/operating.md` 供代理與 Jacky 使用。

### 11.2 部門與協調中心（LunaV1 之後）

構想：沿用同一套流水線骨架（拍攝計畫 → 生成 → 品質關卡 → 標註 → 訓練 → 評估），分成專門的「部門」，最後由協調中心整合。

| 部門 | 負責 | 備註 |
|---|---|---|
| 臉部（現在） | 身份：臉型、五官、年齡感 | LunaV1 |
| 身體 | 體型、比例；半身與全身構圖比例提高 | 需要新的評分工具（臉有 ArcFace，體型沒有成熟工具） |
| 環境 | 場景、光線多樣性 | 服裝與場景始終由 prompt 控制 |
| 角度 | 正側面、俯仰、遠距 | 延續 M1 發現的弱點 |

原則：
- **協調中心最後產出一個完整的身份 LoRA**（V2：臉＋體型），不要疊加多個 LoRA（原計畫診斷表：疊加 LoRA 難以判斷問題來源）。
- 服裝在任何版本都是可變的，由 prompt 控制，不讓 LoRA 學進去。
- 參考圖擴充：之後若多參考有幫助，只用經 ArcFace 篩選、確認與 Ref1 同一張臉的圖；流水線產出的高分圖與 canonical 是更好的來源，但仍需人工確認。

### 11.3 日常操作的最終樣貌（M8）

- 一鍵執行：`python run.py --character luna`（或 `Lumen - Run Pipeline.bat`），整晚無人值守。
- Jacky 只做：一開始確認標準臉、最後看報告選 LoRA、批准 AI 的調整建議。
- 產出：LunaV1 LoRA（觸發詞＋場景 prompt 即可生成 Luna），連同資料集與報告備份到雲端。
- 新角色：新增角色資料夾與設定檔即可，流水線不用改。

