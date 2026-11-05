# 年齡成對比較（v01_age2x2「是」28 張；自動產生，不做結論）

設定：configs/judge/pairwise_age.yaml；123 對（112 原對＋11 重複）；分析 2026-11-04T23:45:27

## 可用標準（事先定，只回答之後的年齡評估能不能改用成對比較）

- 重複一致率（排除差不多）：0.8（n = 10，需 n ≥ 6 且 ≥ 0.75）
- 差不多比例（112 原對）：0.0446（5 對，需 ≤ 0.30）
- 判定：**可用**

## 其他數字

- 重複一致率（含差不多，n = 11）：0.7273
- 差不多比例（全部 123）：0.0407（5 對）
- 選「左」比例（112 原對、排除差不多，n = 107）：0.5327
- 時間：每對中位數 1.91 秒、總共 6.0 分鐘、改過答案 0 對
- BT 主分數 vs 含重複：Spearman 0.9885；vs 差不多算各半：0.9967

## Bradley-Terry 排序（分數高 = 看起來比較老；112 原對、排除差不多；MAP prior sd 1；bootstrap 1000）

| 排名 | 分數 | 95% | 排名 95% | 老勝／差不多／場數 | 圖 | 條件 | 原表情 | 角度 | 估計年齡 | 2×2 old |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.7136 | 0.874～2.152 | 1～6 | 7／1／8 | N04orig_s2_ck1750 | D-orig | soft smile | front | 34 | 1 |
| 2 | 1.0822 | 0.294～1.601 | 1～12 | 6／1／8 | E01calm_s1_ck1750 | D-calm | calm | front | 33 | 1 |
| 3 | 1.0708 | 0.421～1.566 | 1～12 | 7／0／8 | N02calm_s1_ck1750 | D-calm | calm | front | 34 | 1 |
| 4 | 1.0585 | 0.321～1.641 | 1～12 | 7／0／8 | E01orig_s2_ck1750 | D-orig | soft smile | front | 35 | 1 |
| 5 | 1.057 | 0.273～1.591 | 1～12 | 6／1／8 | E01calm_s2_ck1750 | D-calm | calm | front | 32 | 1 |
| 6 | 0.9543 | 0.235～1.518 | 1～13 | 7／0／8 | N06orig_s1_ck1750 | D-orig | soft smile | three_quarter | 32 | 1 |
| 7 | 0.7427 | -0.2～1.493 | 2～18 | 6／0／8 | E01orig_s1_ck1750 | D-orig | soft smile | front | 31 | 1 |
| 8 | 0.6559 | -0.113～1.246 | 3～17 | 4／3／8 | N02calm_s2_ck1750 | D-calm | calm | front | 31 | 1 |
| 9 | 0.6212 | -0.054～1.207 | 3～16 | 6／0／8 | N04calm_s1_ck1750 | D-calm | calm | front | 28 | 1 |
| 10 | 0.6191 | -0.107～1.261 | 2～16 | 6／0／8 | N04orig_s1_ck1750 | D-orig | soft smile | front | 32 | 1 |
| 11 | 0.5646 | -0.182～1.28 | 3～17 | 6／0／8 | N04calm_s2_ck1750 | D-calm | calm | front | 32 | 1 |
| 12 | 0.4379 | -0.404～1.135 | 3～19 | 5／0／8 | N06orig_s2_ck1750 | D-orig | soft smile | three_quarter | 35 | 1 |
| 13 | 0.2099 | -0.471～0.926 | 5～19 | 5／0／8 | N07orig_s2_ck1750 | D-orig | soft smile | three_quarter | 33 | 1 |
| 14 | 0.0614 | -0.699～0.826 | 6～21 | 5／0／8 | N04orig_s1_ck1750 | B-orig | soft smile | front | 34 | 1 |
| 15 | -0.0922 | -0.711～0.587 | 9～21 | 4／0／8 | E03orig_s2_ck1750 | D-orig | soft smile | three_quarter | 33 | 0 |
| 16 | -0.1318 | -0.752～0.545 | 9～22 | 4／0／8 | E03calm_s2_ck1750 | D-calm | calm | three_quarter | 31 | 1 |
| 17 | -0.1496 | -0.816～0.562 | 9～22 | 3／0／8 | N02orig_s1_ck1750 | B-orig | soft smile | front | 30 | 1 |
| 18 | -0.3629 | -1.084～0.356 | 11～24 | 3／0／8 | E03orig_s1_ck1750 | D-orig | soft smile | three_quarter | 36 | 1 |
| 19 | -0.3959 | -1.229～0.562 | 10～25 | 2／1／8 | N07calm_s2_ck1750 | D-calm | calm | three_quarter | 31 | 1 |
| 20 | -0.5847 | -1.191～0.068 | 14～25 | 2／0／8 | N04calm_s1_ck1750 | B-calm | calm | front | 27 | 1 |
| 21 | -0.5934 | -1.174～0.089 | 14～25 | 2／1／8 | N07calm_s1_ck1750 | D-calm | calm | three_quarter | 31 | 1 |
| 22 | -0.8052 | -1.413～-0.084 | 15～27 | 2／0／8 | N02calm_s1_ck1750 | B-calm | calm | front | 27 | 1 |
| 23 | -0.9714 | -1.492～-0.214 | 17～27 | 1／0／8 | N07orig_s1_ck1750 | D-orig | soft smile | three_quarter | 31 | 0 |
| 24 | -1.1765 | -1.679～-0.45 | 18～28 | 1／0／8 | E10orig_s1_ck1750 | B-orig | soft smile | over_shoulder | 28 | 0 |
| 25 | -1.2582 | -1.672～-0.602 | 20～28 | 0／1／8 | E07calm_s1_ck1750 | B-calm | calm | front | 29 | 0 |
| 26 | -1.3015 | -1.718～-0.566 | 20～28 | 0／1／8 | E05calm_s1_ck1750 | B-calm | calm | down | 25 | 0 |
| 27 | -1.3646 | -1.762～-0.746 | 21～28 | 0／0／8 | N07orig_s2_ck1750 | B-orig | soft smile | three_quarter | 32 | 1 |
| 28 | -1.661 | -2.047～-0.933 | 23～28 | 0／0／8 | E01calm_s1_ck1750 | B-calm | calm | front | 26 | 0 |

## Spearman（BT 主分數 vs 各項；只記錄：n = 28、18 項多重比較，不做判定）

| 項目 | n | ρ | p |
|---|---|---|---|
| est_age | 28 | 0.6029 | 0.0007 |
| old_2x2 | 28 | 0.5819 | 0.0012 |
| base | 28 | -0.6864 | 0.0001 |
| calm | 28 | -0.1061 | 0.591 |
| wrinkle_forehead_frac | 28 | None | None |
| wrinkle_periocular_frac | 28 | 0.1653 | 0.4006 |
| wrinkle_nasolabial_frac | 28 | 0.4179 | 0.0269 |
| wrinkle_mouthcorner_frac | 28 | 0.7579 | 0.0 |
| wrinkle_total_frac | 28 | 0.6169 | 0.0005 |
| crease_area_mean | 28 | 0.2091 | 0.2856 |
| crease_area_p95 | 28 | 0.0947 | 0.6317 |
| crease_area_frac | 28 | 0.4171 | 0.0272 |
| crease_nasolabial_mean | 28 | 0.2113 | 0.2805 |
| crease_nasolabial_p95 | 28 | 0.2436 | 0.2117 |
| crease_nasolabial_frac | 28 | 0.1867 | 0.3413 |
| crease_cheek_crease_mean | 28 | 0.1984 | 0.3114 |
| crease_cheek_crease_p95 | 28 | 0.2578 | 0.1853 |
| crease_cheek_crease_frac | 28 | 0.2549 | 0.1905 |

## 重複對

| 原對 | 重複 | 原答 | 重複答（左右已對調） | 同一張 |
|---|---|---|---|---|
| 41 | 79 | tie | right | False |
| 30 | 87 | left | right | True |
| 21 | 90 | right | right | False |
| 47 | 94 | left | right | True |
| 64 | 97 | right | left | True |
| 53 | 106 | right | left | True |
| 77 | 109 | right | right | False |
| 73 | 113 | left | right | True |
| 78 | 116 | left | right | True |
| 14 | 117 | left | right | True |
| 74 | 123 | right | left | True |
