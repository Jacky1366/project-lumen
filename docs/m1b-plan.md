# M1b 規劃：標準臉（canonical）與三參考圖測試

> 狀態：**Jacky 已確認（2026-10-20）**，第一步進行中。
> 背景：M1 決定主模型 FLUX 3 Klein＋Ref1＋Ref2（`docs/m1-results.md` 第 8 節）；已知弱點是真正正面少、側臉產出低。

## 0. 目的與輸出位置
- 第一步：產生標準臉候選，由 Jacky 挑一張（等同流水線階段 0 與**人工檢查點 1**）
- 第二步：測試「標準臉＋Ref1＋Ref2」三參考圖，是否改善正面與側臉；與 M1 的 B 組比較（一次只改一個變數：參考圖組合）
- 輸出：`L:\LumenData\experiments\m1b\<YYYYMMDD>_run001\`（plan、candidates、eval、logs，結構同 M1）
- 設定檔：`configs\m1b\experiment.yaml`（新增）
- 長時間執行一律用獨立程序（CLAUDE.md §3）

## 1. 共用設定（與 M1 B 組相同）
- FLUX 3 Image Klein Distilled int8，16 步、CFG 1.0、euler + simple，832×1216
- 編輯用 upsampler（int8），擴寫時看參考圖；每道指令擴寫一次，兩個 seed 共用
- 批次順序：upsampler 擴寫全部 → `/free` → 圖片模型連續生成；開跑前檢查 VRAM ≥ 9500 MiB、RAM ≥ 18432 MiB
- 只載入 FLUX 3，RAM 峰值預期約 25GB（M1 實測）

## 2. 第一步：標準臉候選（8 張）

### 2.1 指令
> Front-facing head-and-shoulders portrait of the woman in the image, looking straight into the camera, neutral relaxed expression with closed lips, light natural makeup, wearing a plain white crew-neck T-shirt, her hair kept in the same style as in the image but swept back behind her shoulders so that her face shape and jawline are fully visible, no jewelry and no earrings, plain light-gray studio background, soft even diffused lighting with no harsh shadows.

- 髮型保持 Luna 的髮型，撥到肩膀後方，臉型與下顎線完全露出；不配戴任何飾品（包括耳環）

- 參考圖：Ref1＋Ref2（B 組設定），擴寫用 Ref1＋Ref2 版
- 頭肩構圖讓臉變大（M1 側臉圖臉框只占 1～7%）；服裝依 m1-plan 指令設計規則明寫、不遮臉
- 8 張 = 1 道指令 × 8 個 seed（新 seed，寫在設定檔）

### 2.2 規模（規則 1）
| 規模 | 張數 | 通過條件 |
|---|---|---|
| 冒煙 | 1 | 無錯誤、檔案位置正確 |
| 候選 | 8 | Jacky 挑一張 |

### 2.3 自動評分（供參考，挑選以 Jacky 為準）
- 對 Ref1、Ref2 的 ArcFace 相似度、yaw／pitch（目標 |yaw| < 15°、|pitch| < 10°）、估計年齡、臉部清晰度
- 複製旗標：對 Ref2 也要檢查（Ref2 yaw −8.7°，接近正面，正面圖容易接近照抄 Ref2）

### 2.4 挑選頁
- 顯示 8 張的整張圖與臉部裁切，頂端顯示 Ref1 臉部裁切；分數預設隱藏、可展開（避免被分數影響）
- 點選一張後存到 `eval\canonical_pick.json`，可加備註
- **標準臉檔案的放置**：規則 4 規定程式不得寫入 `reference\`。
  腳本只把選中的圖複製到 run 資料夾的 `canonical\canonical.png`，
  由 Jacky 手動複製到 `characters\luna\reference\canonical.png` 並設為唯讀（我會提供指令）

## 3. 第二步：三參考圖比較

### 3.1 條件
| 條件 | 參考圖 | 擴寫 | 張數 |
|---|---|---|---|
| B（M1） | Ref1＋Ref2 | Ref1＋Ref2 版 | 沿用 M1 的 14 張；題目 12 改寫後重新生成 2 張 |
| F（新） | Ref1＋Ref2＋canonical（順序同 B，只在最後加 canonical） | Ref1＋Ref2＋canonical 版（upsampler 看三張圖） | 8 題 × 2 seed = 16 |

- seed 與 M1 相同；兩組只差參考圖組合（擴寫隨參考圖不同而不同，與 M1 A／B 的設計一致）
- 新生成 18 張、新擴寫 9 次（F 8 次＋B 的新 12 題 1 次）

### 3.2 題目（正面 4 題、側臉 4 題，即 M1 的正面組與側面類別）
| # | 組 | 說明 |
|---|---|---|
| 01～04 | front | 同 M1 |
| 11、13 | profile | 同 M1 |
| 12 | profile | **改寫**（見下） |
| 19 | hard_backlit | 同 M1 |

題目 12 改寫（近距離，避免臉過小；M1 臉框只占 0.9～2.8%）：
> Close-up strict side profile of the woman in the image, head and shoulders filling the frame, wearing an olive utility jacket over a gray T-shirt, facing frame-right, standing in front of shop windows on a city street, overcast light.

### 3.3 規模
| 規模 | 張數 | 通過條件 |
|---|---|---|
| 冒煙 | F_01_s0 1 張 | 三張參考圖接線正確、無錯誤 |
| 正式 | 其餘 17 張 | 自動執行，之後盲測 |

### 3.4 評分（沿用 m1_score.py）
- 決策用相似度仍以 Ref1 為準，依類別（正面、側面）只計 angle_ok；另列對 canonical 的相似度作參考
- **複製旗標要加 canonical**：F 的正面題姿勢與 canonical 相同，旗標分不出照指令或照抄 →
  比照 `same_pose_as_ref`，正面題對 canonical 的旗標只標註、不剔除
- 套用暫定門檻（正面 0.60、側面 0.50），算出通過率、精確率、每 100 張得「是」（同 m1-results 7.1）
- 方向正確率、年齡通過率

### 3.5 盲測
- 沿用臉部裁切設計（Ref1 置頂、只看五官與臉型、自動存檔）
- 範圍：F 16 張＋B 16 張（含 M1 沿用的 14 張）= 32 張，混在一起重新標記，
  讓兩組在同一次、同一標準下判斷（M1 的舊標記另列作參考）

## 4. 需要的程式修改
- `m1_*.py` 加 `--config` 參數（預設仍是 `configs\m1\experiment.yaml`），讓 M1b 共用同一套腳本
- 支援 3 張參考圖（`ReferenceMultiLatent` 本來就可串接多張；upsampler 的 image 輸入要接三張）
- 參考圖可指定 run 內的 canonical 路徑（不從 `reference\` 以外的地方讀原圖）
- 複製旗標加對 Ref2、canonical 的檢查
- 新增標準臉挑選頁（第 2.4 節）；盲測頁支援「沿用其他 run 的圖」
- M1 的 B 組圖片只讀取、不搬動

## 5. 耗時預估
- 第一步：擴寫 1 次＋生成 8 張，含模型載入約 5～8 分鐘
- 第二步：擴寫 9 次＋生成 18 張（三參考圖每張可能比 M1 的 15 秒略長），約 10～15 分鐘
- 盲測 32 張約 5～10 分鐘

## 6. 已確認的決定（Jacky，2026-10-20）
1. canonical 是規則 4 的唯一例外（須經 Jacky 確認），已寫入 CLAUDE.md 規則 4；其他生成圖不得作為參考圖
2. 參考圖順序：Ref1、Ref2、canonical（和 M1 B 組相比只在最後加 canonical，不改順序）
3. 標準臉指令同意，加上：保持 Luna 的髮型但撥到肩膀後方、臉型與下顎線完全露出；不配戴任何飾品（包括耳環）
4. 第二步判定：F 在正面與側面的「是」比例與決策用相似度都高於 B 才採用；差距很小（10 個百分點、0.02 以內）時維持 B
5. 盲測時 M1 B 組的圖重新標記
6. canonical 暫不加入身份錨點；M1b 判斷以 Ref1 為準，盲測頁只顯示 Ref1
