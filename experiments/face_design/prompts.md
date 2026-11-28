# 臉部重新設計實驗：prompt 全文（#13）

> 程式 `scripts/lumen/face_design.py` 直接讀本檔「## Prompt A」「## Prompt B」「### G1..G3」「### E1..E3」下面的第一個 ```text 區塊
> （不要改這些標題與區塊格式）。改 prompt＝改實驗條件，需要 Jacky 決定，並在 #13 留言。

## Prompt A

掛 Ref1（`reference\ref1.png`，唯讀）；`{GAZE}` 換成下面三種眼神之一。

```text
Using the woman in the reference image as the same person, create a new photo of her.
Front-facing head-and-shoulders portrait, head held level, looking directly at the camera.
Calm, relaxed expression, lips gently closed, the faintest hint of a smile.
Keep her identity: same eye shape and warm brown eye color, same nose, same lips,
same full cheeks and jawline, same long wavy brown hair with soft blonde highlights.
Change: natural light makeup only, no winged eyeliner, no heavy lashes, soft neutral lips.
{GAZE}
She looks about 24 years old, fresh-faced, with smooth youthful skin and no smile lines.
Simple cream crew-neck knit sweater. Soft diffused window light, plain light background.
Realistic photograph, sharp focus on the face, natural skin texture.
```

### G1

```text
Her gaze is soft, gentle and warm.
```

### G2

```text
Relaxed lower lids and a tender, kind look in her eyes.
```

### G3

```text
A calm, quiet gaze, as if she is listening to a friend.
```

## Prompt B

不掛參考圖；`{EYES}` 換成下面三種眼睛之一。

```text
Front-facing head-and-shoulders portrait of a fair-skinned woman of European descent, about 24 years old and fresh-faced,
head held level, looking directly at the camera.
Long wavy brown hair with soft blonde highlights, warm brown eyes, softly rounded full cheeks, a gently defined jawline,
slightly pointed chin, naturally full lips. {EYES} Calm, relaxed expression, lips gently closed, the faintest hint of a smile.
Her eyes are soft, gentle and warm, with a kind and calm gaze.
Natural light makeup, no eyeliner wings. Smooth youthful skin, no smile lines.
Simple cream crew-neck knit sweater. Soft diffused window light, plain light background.
Realistic photograph, sharp focus on the face, natural skin texture.
```

### E1

```text
Slightly downturned outer corners, soft and gentle eyes.
```

### E2

```text
Round doe-like eyes with a calm, warm gaze.
```

### E3

```text
Almond-shaped eyes, relaxed lids, a quiet and kind gaze.
```

## 配額（正式生成 run `20261128_fd002`；Jacky 2026-11-28 冒煙後修改）

| 工具 | Prompt A（G1／G2／G3） | Prompt B（E1／E2／E3） | 合計 |
| --- | --- | --- | --- |
| gpt-image（`gpt-image-2.5-sunburst-2026-09-08`） | 4／4／4 | 1／1／1 | 15 |
| Nano Banana Pro（`gemini-3-pro-image`） | 4／4／4 | 1／1／1 | 15 |
| Seedream（`bytedance/seedream-v5.5`，WaveSpeed） | 4／4／4 | 1／1／1 | 15 |

## 修改紀錄

- 2026-11-28 冒煙後（Jacky）：
  - A 加眼神變化 `{GAZE}`，取代「Her gaze is soft, gentle and warm.」
  - A 的頭髮加上 soft blonde highlights，並加 head held level
  - B 第一句加 fair-skinned、European descent、head held level；B 的頭髮加上 soft blonde highlights
  - A、B 年齡改成 about 24 years old, fresh-faced；a faint soft smile 改成 the faintest hint of a smile
  - 理由：fd_G_A_01 像 Luna 但稍微老一點；過去資料顯示笑容越明顯越顯老
- 冒煙（run `20261128_fd001`）用的是修改前的版本，全文在 git 歷史（commit 7bf5dfe）與 fd001 的 `plan.json`
