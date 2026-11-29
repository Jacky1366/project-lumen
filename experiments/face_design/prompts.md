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

## 階段 A2：年輕化編輯（Jacky 2026-11-28 決定，取代恢復 #5）

> **A2 結束（Jacky 2026-11-28）**：Y、P、M 三個方向都沒有變年輕（M 卸妝反而更老）；依停損規則定案，接受成熟溫柔版本，
> 之後不再嘗試年輕化。正典源頭＝`fd2_G_A_G3_03` 原圖；正典的妝以它為準（日常妝是 Luna 的一部分）。
>
> **Y1／Y2 已停用**（Jacky 2026-11-28 看過冒煙：和原圖看不出差別；其餘 22 張不跑）。改試只改表情的 P1／P2（見下）。

程式 `scripts/lumen/face_design_a2.py` 讀下面「### Y1」「### Y2」的第一個 ```text 區塊（不要改標題與區塊格式）。
輸入圖＝ gpt-image Prompt A 在 `face_design_a_20261128_1122` 標「是」的那張圖本身（不掛 Ref1）；gpt-image edit 模式、同一固定版本。

### Y1

輕：

```text
Make this same woman look about two years younger. Keep everything else exactly the same:
same face shape, eyes, nose, lips, eyebrows, hair and highlights, makeup, expression, clothing, pose, lighting and background.
Only refine the signs of age: smoother skin under the eyes and around the mouth, no nasolabial folds.
Realistic photograph, natural skin texture.
```

### Y2

中：

```text
Make this same woman look about four years younger, like a fresh-faced 23 to 24 year old. Keep everything else exactly the same:
same face shape, eyes, nose, lips, eyebrows, hair and highlights, makeup, expression, clothing, pose, lighting and background.
Refine the signs of age: smoother skin under the eyes and around the mouth, no nasolabial folds,
slightly fuller and softer cheeks, brighter youthful skin. Realistic photograph, natural skin texture.
```

### P1

只改表情（Jacky 2026-11-28：顯老主因是整體氣質太成熟、太賢慧；改成靈動、古靈精怪、有點調皮；不露齒大笑）：

```text
Change only her expression. Bright, lively eyes with a playful, mischievous sparkle,
and a small teasing smile with lips closed, one corner of her mouth lifted slightly higher,
as if she is about to tell you a little secret.
Keep the same person: same face shape, eyes, nose, lips, hair and highlights, makeup, clothing, pose, lighting and background.
Realistic photograph, natural skin texture.
```

### P2

```text
Change only her expression. Wide-awake, curious eyes, eyebrows slightly raised,
and a cheeky little smile with lips closed, full of youthful energy.
Keep the same person: same face shape, eyes, nose, lips, hair and highlights, makeup, clothing, pose, lighting and background.
Realistic photograph, natural skin texture.
```

### M1

只改妝（Jacky 2026-11-28 最後一次嘗試；假設：顯老主因可能是妝髮——濃眉、睫毛、唇膏、整齊的大波浪）：

```text
Remove her makeup. Bare, natural skin with a light healthy glow, natural soft eyebrows that are not shaped or filled in,
no eyeliner, no mascara or false lashes, no lipstick, just her natural lip color.
Keep the same person: same face shape, eyes, nose, lips, expression, hair and highlights, clothing, pose, lighting and background.
Realistic photograph, natural skin texture.
```

### M2

改妝＋髮型：

```text
Remove her makeup. Bare, natural skin with a light healthy glow, natural soft eyebrows that are not shaped or filled in,
no eyeliner, no mascara or false lashes, no lipstick, just her natural lip color.
Make her hair more casual: loose, slightly messy natural waves with the highlights, one side tucked behind her ear.
Keep the same person: same face shape, eyes, nose, lips, expression, clothing, pose, lighting and background.
Realistic photograph, natural skin texture.
```

## 階段 B：正典候選（Jacky 2026-11-28 核准計畫）

程式 `scripts/lumen/face_design_b.py` 讀「### B 樣板」（冒煙）、「### B 樣板 v2」（試點起）與「### B 角度」「### B 表情」底下的 ```text 區塊（不要改標題與區塊格式）。
唯一參考圖：`reference_derived\canon_src_fd2_G_A_G3_03.png`（G3_03 原圖的唯讀複製）；階段 B 的產出絕不當參考圖。
服裝、光線、場景的清單在 `configs/face_design/b.yaml`（依固定種子輪替）。不寫年齡、不寫年輕化字眼；妝以參考圖為準。

### B 樣板

```text
Using the woman in the reference image as the same person, create a new photo of her.
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes, eyebrows, nose, lips, full cheeks and jawline,
same everyday makeup as in the reference, same long wavy brown hair with soft blonde highlights.
She is wearing {OUTFIT}. {LIGHTING}, {SCENE} in the softly blurred background.
Head-and-shoulders portrait. Realistic photograph, sharp focus on the face, natural skin texture.
```

### B 樣板 v2

試點起改用（Jacky 2026-11-28 看過冒煙：同一張臉，看起來更年輕）。冒煙 3 張維持上面的「B 樣板」原文不變。
服裝改年輕、休閒的上衣（每張不同；不要風衣、西裝外套、緞面上衣），耳環輪替（一部分不戴、一部分戴不同小款式，不要 G3_03 那副），
妝改年輕畫法，保留雀斑；髮型、髮色不變。清單在 `configs/face_design/b.yaml` 的 `v2`。仍不寫年齡與年輕化字眼。

```text
Using the woman in the reference image as the same person, create a new photo of her.
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes, eyebrows, nose, lips, full cheeks and jawline,
same freckles, same long wavy brown hair with soft blonde highlights.
Light, fresh everyday makeup: natural feathered brows, no contouring, a soft rosy flush of blush,
dewy glossy lips, natural lashes that are not heavy or dramatic.
She is wearing {OUTFIT}, with {EARRINGS}. Do not reuse the clothing or the earrings from the reference image.
{LIGHTING}, {SCENE} in the softly blurred background.
Head-and-shoulders portrait. Realistic photograph, sharp focus on the face, natural skin texture.
```

### B 角度

每行「組名: 句子」。

```text
front: Front-facing, head held level, looking directly at the camera.
three_quarter_left: Three-quarter view, her face turned about 45 degrees toward the left side of the frame, eyes toward the camera.
three_quarter_right: Three-quarter view, her face turned about 45 degrees toward the right side of the frame, eyes toward the camera.
profile_left: Full side profile, head turned 90 degrees to face the left side of the frame, looking straight ahead.
profile_right: Full side profile, head turned 90 degrees to face the right side of the frame, looking straight ahead.
looking_down: Head tilted down, looking down at a book in her hands, face still clearly visible.
```

### B 表情

```text
calm: Calm, relaxed expression, lips gently closed.
soft_smile: A soft, slight smile, lips closed.
closed_smile: A warm, gentle closed-mouth smile.
```

## 髮型對照實驗（Jacky 2026-11-28；探索實驗，不進正典、不寫規則）

程式 `scripts/lumen/face_design_b_hair.py` 讀「### H 樣板」「### H 髮型」；角度、表情沿用「### B 角度」「### B 表情」。
唯一參考圖 G3_03。只有頭髮是變數：服裝（淺灰色針織毛衣）、不戴耳環、妝（同試點 v2）、雀斑、素色牆面、柔和窗光、身形描述（同試點 v2）全部固定。
HA～HC 寫明不沿用參考圖的髮型和挑染；HD 髮型同參考圖，只寫明不沿用挑染。

### H 樣板

```text
Using the woman in the reference image as the same person, create a new photo of her.
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes, eyebrows, nose, lips, full cheeks and jawline, same freckles.
{HAIR}
Light, fresh everyday makeup: natural feathered brows, no contouring, a soft rosy flush of blush,
dewy glossy lips, natural lashes that are not heavy or dramatic.
She is wearing a light gray knit sweater, with no earrings. Do not reuse the clothing or the earrings from the reference image.
Soft window light, a plain light-colored wall in the background.
Head-and-shoulders portrait. Realistic photograph, sharp focus on the face, natural skin texture.
```

### H 髮型

每行「代號: 句子」。

```text
H0: Same hairstyle as in the reference image: long wavy brown hair with soft blonde highlights.
HA: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with curtain bangs, in a natural solid brown color with no highlights.
HB: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: long hair with soft wispy bangs and loose, natural waves, in a natural solid brown color with no highlights.
HC: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: a collarbone-length textured lob with natural slight waves, in a natural solid brown color with no highlights.
HD: Keep the same hairstyle, length and waves as in the reference image, but change the color to a natural solid chocolate brown with no highlights; do not reuse the blonde highlights from the reference image.
```

## HA 細調實驗（Jacky 2026-11-28；探索實驗，不進正典、不寫規則）

髮型對照後選 HA（及肩）方向。樣板沿用「### H 樣板」（其他固定條件同髮型對照實驗）；角度、表情沿用「### B 角度」「### B 表情」。
3 種及肩髮型，都是自然單色深棕、無挑染，都寫明不沿用參考圖的髮型和挑染。

### HA 髮型

每行「代號: 句子」。

```text
HA1: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with soft face-framing layers at the sides of her face and no bangs, in a natural solid dark brown color with no highlights.
HA2: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with distinct curtain bangs, parted in the middle and swept to both sides, partly showing her eyebrows, in a natural solid dark brown color with no highlights.
HA3: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with soft wispy bangs, in a natural solid dark brown color with no highlights.
```

## 年輕化 Y5（Jacky 2026-11-28；探索實驗，不進正典、不寫規則）

HA1 髮型定案後，所有年輕化因素一起改（只做一組）：年齡（只寫 24-year-old，不寫 early twenties 或更小的年齡）、表情、眉毛與妝、光線。
其他固定條件同 HA 細調（淺灰色針織毛衣、不戴耳環、雀斑、素色牆面、身形描述）。角度沿用「### B 角度」。
因為要改眉毛，身份句拿掉 eyebrows（其餘同「### H 樣板」）。對照：fbha_HA1 的 3 張。

### Y5 樣板

```text
Using the woman in the reference image as the same person, create a new photo of her as a 24-year-old woman.
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes, nose, lips, full cheeks and jawline, same freckles.
{HAIR}
Soft, natural, ungroomed eyebrows with visible natural hair texture and a flatter, gentle arch.
Very light makeup: natural lashes that are not heavy or dramatic, lips with just a sheer clear lip balm, a faint touch of blush, no contouring.
She is wearing a light gray knit sweater, with no earrings. Do not reuse the clothing or the earrings from the reference image.
Soft frontal light, a bright high-key photo with minimal shadows under the cheeks and at the corners of the mouth, a plain light-colored wall in the background.
Head-and-shoulders portrait. Realistic photograph, sharp focus on the face, natural skin texture.
```

### Y5 髮型

```text
Y5: Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with soft face-framing layers at the sides of her face and no bangs, in a natural solid dark brown color with no highlights.
```

### Y5 表情

```text
relaxed: A relaxed, soft, natural expression, not a posed smile.
natural_smile: A natural, easygoing smile, lips slightly parted, showing a little of her upper teeth.
```

## 新參考圖實驗（Jacky 2026-11-28；探索實驗，不進正典、不寫規則）

Y5 的估計年齡沒有變，改從參考圖下手：以 G3_03 編修成同一個人的年輕版本，正面 5 張候選，只差年輕化強度
（YL1、YL2 輕微；YM1、YM2 中等；YS1 明顯；都只寫 24-year-old，不寫更小的年齡）。髮型 HA1。
新參考圖要 Jacky 核准才會使用。角度沿用「### B 角度」的 front。對照：G3_03、fbha_HA1_F_C。

### R 樣板

```text
Using the woman in the reference image as the same person, create a new photo of her.
{HAIR}
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes and eye color, nose, lips, full cheeks and jawline, same freckles.
Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with soft face-framing layers at the sides of her face and no bangs, in a natural solid dark brown color with no highlights.
Soft, natural, ungroomed eyebrows with visible natural hair texture and a flatter, gentle arch.
Very light makeup: natural lashes that are not heavy or dramatic, a faint touch of blush, natural lip color that is not pink and not glossy, no contouring.
She is wearing a light gray knit sweater, with no earrings. Do not reuse the clothing or the earrings from the reference image.
Soft frontal light, a plain light gray wall in the background.
Head-and-shoulders portrait, looking straight at the camera at eye level. Realistic photograph, sharp focus on the face, natural skin texture.
```

### R 強度

```text
YL1: Make her look slightly younger than in the reference image, a subtle and natural difference; she is a 24-year-old woman.
YL2: Make her look slightly younger than in the reference image, a subtle and natural difference; she is a 24-year-old woman.
YM1: Make her look noticeably younger than in the reference image, with fresher, smoother skin and a softer, more youthful face; she is a 24-year-old woman.
YM2: Make her look noticeably younger than in the reference image, with fresher, smoother skin and a softer, more youthful face; she is a 24-year-old woman.
YS1: Make her look clearly and distinctly younger than in the reference image, with fresh, youthful skin, softer youthful facial features and a bright, youthful look; she is a 24-year-old woman.
```

### R 表情

```text
relaxed: A relaxed, soft, natural expression with relaxed lips and the mouth at rest, not smiling and not a closed-mouth smile.
```

## HA1 試點（v3；Jacky 2026-11-28）

年輕化停止、HA1 髮型定案後，用 G3_03＋HA1 重做試點 15 張（新 run 20261128_fdB02；舊試點保留在 20261128_fdB01，不進正典）。
角度、表情、服裝、耳環、光線、場景的分配同原本試點（fdB01 plan.json 的 pilot 15 題），妝、雀斑、身形描述同「### B 樣板 v2」，只把髮型換成 HA1。
原本 3/4 右的 3 張改成 3/4 左（3/4 右照規則不進正式批次，之後用翻轉補）；3/4 左一律改用下面「### HA1 試點角度」寫清楚頭轉方向的句子（原本 3/4 左的 2 張也用）。
其他角度與表情沿用「### B 角度」「### B 表情」。程式 `scripts/lumen/face_design_b_p3.py`。

### B 樣板 HA1

```text
Using the woman in the reference image as the same person, create a new photo of her.
{ANGLE}
{EXPRESSION}
Keep her identity exactly: same face shape, eyes, eyebrows, nose, lips, full cheeks and jawline, same freckles.
Give her a new hairstyle and do not reuse the hairstyle or the highlights from the reference image: shoulder-length hair with soft face-framing layers at the sides of her face and no bangs, in a natural solid dark brown color with no highlights. A few face-framing strands at the sides are fine, but no bangs.
Light, fresh everyday makeup: natural feathered brows, no contouring, a soft rosy flush of blush,
dewy glossy lips, natural lashes that are not heavy or dramatic.
She is wearing {OUTFIT}, with {EARRINGS}. Do not reuse the clothing or the earrings from the reference image.
{LIGHTING}, {SCENE} in the softly blurred background.
Head-and-shoulders portrait. Realistic photograph, sharp focus on the face, natural skin texture.
```

### HA1 試點角度

```text
three_quarter_left: Three-quarter view: she turns her head to her own right, so her face points about 45 degrees toward the left side of the frame and her left cheek is turned toward the camera; her eyes look at the camera.
```

## HA1 正式批次（Jacky 2026-11-29）

目標正典 20 張；生成 15 張：正面 7、低頭 5、3/4 左 3（run 20261128_fdB02，scale full）。樣板同「### B 樣板 HA1」，表情沿用「### B 表情」，
服裝、耳環、光線、場景依固定種子輪替（同試點方式）。低頭：試點 3 張都勾「眼神」（眼睛幾乎閉上），改成兩種：
看手上的東西但眼睛睜開、看得到虹膜（3 張）；頭往下、眼睛往上看鏡頭（2 張），兩種都要 |pitch| ≥ 15。
3/4 左：試點 3 張被備註「太網紅臉、下巴太尖」（正典核准階段不採用），這次寫明下巴與下顎線維持參考圖的自然柔和線條。

### HA1 正式角度

```text
front: Front-facing, head held level, looking directly at the camera.
down_eyes_open: Head tilted down about 20 degrees, looking down at {OBJECT} in her hands; her eyes are open with the irises clearly visible, her eyelids not lowered too far, her face still clearly visible.
down_eyes_up: Head tilted down about 20 degrees with her chin lowered, while her eyes look up at the camera; her eyes are open with the irises clearly visible.
three_quarter_left: Three-quarter view: she turns her head to her own right, so her face points about 45 degrees toward the left side of the frame and her left cheek is turned toward the camera; her eyes look at the camera. Keep her chin and jawline soft and natural exactly as in the reference image: not a pointed chin, not a V-shaped face.
```
