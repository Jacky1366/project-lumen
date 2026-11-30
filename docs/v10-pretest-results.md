# #8 前置測試結果：本機 Qwen-Image-Edit-2511 做 v1.0 訓練圖

- 日期：2026-11-29
- 設定與事先定好的判定：`configs/v10/pretest.yaml`（生成前 commit c9d2b58）；腳本 `scripts/lumen/v10_pretest.py`
- run：`L:\LumenData\experiments\v10_pretest\20261129_qe01`（`scores.json`、`decision.json`）
- 審核場：`v10_pretest_qe01_20261129_2002`（6 題、重複 0；上方正典正面 fb3_F_C_12、盲化、臉部裁切）

## 判定

規則：「是且沒有 K」≥ 4/6 → 60 張訓練圖改用本機工具；< 4 → gpt-image（方案 C）。

**「是且沒有 K」4/6 → 通過：60 張訓練圖用本機 Qwen-Image-Edit-2511**（`decision.json`：answered 6、n_yes_no_k 4、result local_qwen）

## 每張

| 圖 | 指定角度 | 參考正典 | 實測角度 | 估計年齡 | 對參考正典 | 審核 | K | 理由 | 備註 |
|---|---|---|---|---|---|---|---|---|---|
| qe_TL_S_01 | 3/4 左 | fb3_TL_C_02 | 3/4 左 | 26 | 0.862 | 是 | 無 | — | feel abit fake, but closer |
| qe_TR_M_01 | 3/4 右 | fb3_TL_C_02_hflip | 3/4 右 | 34 | 0.923 | 是 | 無 | 眼神溫柔 | — |
| qe_PL_C_01 | 側臉左 | fb3_PL_C_01 | 3/4 左（yaw −51.0） | 31 | 0.580 | 不是 | 有 | old | — |
| qe_PR_S_01 | 側臉右 | fb3_PL_S_01_hflip | 側臉右 | 32 | 0.693 | 不是 | 無 | — | — |
| qe_D_M_01 | 低頭 | fb3_D_C_11 | 正面（pitch −14.8） | 27 | 0.781 | 是 | 無 | — | the texture feels abit weird |
| qe_D_C_02 | 低頭 | fb3_D_S_11 | 低頭 | 25 | 0.713 | 是 | 無 | — | — |

- 生成：6/6 成功；載入後每張約 90 秒；VRAM 峰值 11518 MiB、RAM 峰值 30589 MiB；C 槽新圖片：無
- 相似度、年齡只記錄（規則 14b、14d）
- 低頭 2 張手上有道具（D_M_01 書、D_C_02 咖啡杯）

## 判定之後的新決定（Jacky 2026-11-29）

以下是判定之後的新決定，**不是修改判定規則**；上面的判定結果照記錄。

**訓練圖改用 gpt-image（方案 C）**，不用本機 Qwen。理由（Jacky）：
1. 4/6 剛好達到最低門檻，沒有餘裕
2. 兩張側臉都是「不是」，而側臉是 v1.0 最需要補的角度（計畫 16 張）
3. 備註了質感問題（「a bit fake」「texture weird」），訓練圖的質感會被 LoRA 學進去
4. gpt-image 差價只有約 US$3.30，不值得冒險

事先定好的規則是必要條件、不是充分條件（教訓 11）：通過門檻仍可因其他理由不採用。
