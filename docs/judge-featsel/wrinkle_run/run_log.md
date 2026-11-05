# 皺紋特徵 992 張計算紀錄（2026-11-04；不做結論）

定義：configs/judge/featsel.yaml candidates.wrinkle（commit 5f2f7b3，計算前鎖定）；程式 34d1dd5。

| 步驟 | 環境 | 張數 | 時間 | 峰值 |
|---|---|---|---|---|
| landmark（InsightFace CPU） | qc | 971 新算＋21 先前 = 992 | 21:37:56～21:56:46（約 18 分 50 秒） | 工作集 788 MiB；不用 GPU |
| 遮罩（BiSeNet＋U-Net，GPU） | wrinkle | 971 新算＋21 先前 = 992 | 780.7 秒（載入 1.5 秒） | VRAM 整張 4,047 MiB（本程序 +2,706；torch reserved 2,478）、RSS 1,450 MiB |
| 特徵欄位 | qc | 992 | 54.1 秒 | 工作集 108 MiB |
| featsel（dumb、hand、hand+wrinkle） | train | P(是) 887 列、P(old) 913 列 | 52.9 秒 | CPU |

開跑前：landmark VRAM 9,817／RAM 15,822 MiB；遮罩 VRAM 10,658／RAM 20,636 MiB（wrinkle 門檻 3,000／8,192）；特徵 VRAM 10,680／RAM 20,430；featsel RAM 20,386。

缺值：5 欄都是 0 張（沒有任何區域兩側都看不到）。只用一側的張數：periocular 6、nasolabial 252、mouthcorner 558（額頭不分左右，992 張都可見）。
額頭比例 96.5% 為 0（只記錄）。

係數排名（全部 35 個特徵、全資料擬合，同 judge_train.top_features；coef_rank.py）：
- P(是)（C 0.1）：periocular 4（+0.369）、total 8（−0.286）、mouthcorner 13（−0.226）、nasolabial 22（+0.115）、forehead 32（+0.038）
- P(old)（C 10）：total 11（−0.613）、periocular 12（+0.548）、nasolabial 13（+0.455）、mouthcorner 26（+0.184）、forehead 34（+0.067）

判定（aa9e8ff 規則）：E2 合併 AUC 差 P(是) 0.000、P(old) −0.006 → 兩者都不採用。
C 槽：21:15 之後沒有新圖或模型檔（排除 git ls-files 的 repo 檔案）。
