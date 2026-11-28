# 臉部重新設計實驗：prompt 全文（#13，Jacky 2026-11-28）

> 程式 `scripts/lumen/face_design.py` 直接讀本檔下面的程式碼區塊（不要改標題與區塊格式）。
> 改 prompt＝改實驗條件，需要 Jacky 決定，並在 #13 留言。

## Prompt A

掛 Ref1（`reference\ref1.png`，唯讀）。

```text
Using the woman in the reference image as the same person, create a new photo of her.
Front-facing head-and-shoulders portrait, looking directly at the camera.
Calm, relaxed expression, lips gently closed, a faint soft smile.
Keep her identity: same eye shape and warm brown eye color, same nose, same lips,
same full cheeks and jawline, same long wavy brown hair.
Change: natural light makeup only, no winged eyeliner, no heavy lashes, soft neutral lips.
Her gaze is soft, gentle and warm.
She looks like a woman in her mid-twenties, smooth youthful skin, no smile lines.
Simple cream crew-neck knit sweater. Soft diffused window light, plain light background.
Realistic photograph, sharp focus on the face, natural skin texture.
```

## Prompt B

不掛參考圖；`{EYES}` 換成下面三種眼睛之一。

```text
Front-facing head-and-shoulders portrait of a woman in her mid-twenties, looking directly at the camera.
Long wavy brown hair, warm brown eyes, softly rounded full cheeks, a gently defined jawline, slightly pointed chin,
naturally full lips. {EYES} Calm, relaxed expression, lips gently closed, a faint soft smile.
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

## 配額（Jacky 2026-11-28）

| 工具 | Prompt A | Prompt B（E1／E2／E3） | 合計 |
| --- | --- | --- | --- |
| gpt-image（`gpt-image-2.5-sunburst-2026-09-08`） | 6 | 3／3／3 | 15 |
| Nano Banana Pro（`gemini-3-pro-image`） | 6 | 3／3／3 | 15 |

冒煙：gpt-image 用 Prompt A 第 1 張、Nano Banana Pro 用 Prompt B 的 E1 第 1 張。
