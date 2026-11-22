"""web_edit_sheet：Ref1／原圖／各工具輸出的對照圖（Jacky 2026-11-09；只讀現有檔案，不呼叫 API，不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_sheet.py [--groups chatgpt_api seedream_api gemini] [--ids ...]
欄 = Ref1、原圖、--groups 依序（之後加組別直接多一欄）；列 = --ids。圖上只標欄名與圖片 id，不畫任何數字。
  A. sheet_full_<groups>.png：每格縮成同一高度（FULL_H），不裁切
  B. sheet_face_<groups>.png：每格用該圖自己的 106 點、同一條裁切規則（FACE_RULE）裁出頭部到下巴，縮成 FACE_SIZE
  每張圖另存單列臉部版 face_rows\\<id>_face_<groups>.png；數字（裁切框、對 Ref1 相似度、估計年齡）→ sheet_numbers.csv
沒有輸出檔（未提供或被拒絕）的格子畫成灰底並標「無輸出」。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, ref_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

RUN = Path(r"L:\LumenData\experiments\web_edit_test\20261109_run001")
OUT = RUN / "compare" / "sheet"
DEFAULT_IDS = ["a2_D_N04orig_s1", "a2_B_N02orig_s1", "r2_ms_s6", "a2_D_E01orig_s1"]
LABELS = {"chatgpt_api": "ChatGPT API", "seedream_api": "Seedream API", "gemini": "Gemini", "chatgpt": "ChatGPT 網頁"}
EXTS = (".png", ".jpg", ".jpeg", ".webp")
FULL_H = 720
FACE_SIZE = (480, 576)     # 寬 × 高（5:6）
# 裁切規則（三欄相同）：臉寬 fw = 輪廓點 x 範圍；上 = 眉毛最高點 − 0.55 fw；下 = 下巴（點 0）+ 0.12 fw；
# 高 H = 下 − 上，寬 = H × 5/6，水平置中於輪廓中點；超出圖片的部分補灰
FACE_RULE = {"top_above_brow_fw": 0.55, "below_chin_fw": 0.12, "aspect_w_over_h": 5 / 6}
FONT = r"C:\Windows\Fonts\msjh.ttc"
GRAY = (128, 128, 128)


def find_output(group, i):
    for e in EXTS:
        p = RUN / group / f"{i}{e}"
        if p.exists():
            return p
    return None


def face_box(lm):
    fw = float(lm[:33, 0].max() - lm[:33, 0].min())
    cx = float(lm[:33, 0].min() + lm[:33, 0].max()) / 2
    top = float(lm[list(range(43, 52)) + list(range(97, 106)), 1].min()) - FACE_RULE["top_above_brow_fw"] * fw
    bot = float(lm[0, 1]) + FACE_RULE["below_chin_fw"] * fw
    h = bot - top
    w = h * FACE_RULE["aspect_w_over_h"]
    return [int(round(cx - w / 2)), int(round(top)), int(round(cx + w / 2)), int(round(bot))]


def crop_pad(img, box):
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=GRAY)
    return img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]


def placeholder(w, h, text):
    im = np.full((h, w, 3), GRAY, np.uint8)
    return im, text


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def assemble(rows, col_names, cell_sizes, path):
    """rows: [(id, [bgr cell or (bgr, note)])]；每列上方一條 id 標題列，最上方一條欄名列。"""
    font = ImageFont.truetype(FONT, 28)
    small = ImageFont.truetype(FONT, 24)
    gap, head, cap = 8, 48, 38
    widths = [max(cell_sizes[c][0] for c in range(len(col_names)))] if False else [cell_sizes[c][0] for c in range(len(col_names))]
    W = sum(widths) + gap * (len(widths) + 1)
    rh = max(s[1] for s in cell_sizes)
    H = head + len(rows) * (cap + rh + gap) + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    x = gap
    for name, w in zip(col_names, widths):
        d.text((x + w // 2, head // 2), name, fill=(0, 0, 0), font=font, anchor="mm")
        x += w + gap
    y = head
    for rid, cells in rows:
        d.text((gap, y + cap // 2), rid, fill=(0, 0, 0), font=small, anchor="lm")
        y += cap
        x = gap
        for c, w in zip(cells, widths):
            note = None
            if isinstance(c, tuple):
                c, note = c
            im = to_pil(c)
            sheet.paste(im, (x + (w - im.width) // 2, y))
            if note:
                d.text((x + w // 2, y + rh // 2), note, fill=(255, 255, 255), font=font, anchor="mm")
            x += w + gap
        y += rh + gap
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["chatgpt_api"])
    ap.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    args = ap.parse_args()
    from scoring import FaceScorer
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    (OUT / "face_rows").mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.groups)
    col_names = ["Ref1", "原圖"] + [LABELS.get(g, g) for g in args.groups]

    def load_one(path):
        img = read_image(path)
        f = main_face(sc.app.get(img))
        s = sc.score(str(path))
        return img, (f.landmark_2d_106.astype(float) if f is not None else None), s

    ref_img, ref_lm, ref_s = load_one(ref_path(char, primary))
    numbers, full_rows, face_rows = [], [], []
    full_w = {}
    for i in args.ids:
        srcs = [("Ref1", ref_path(char, primary)), ("原圖", RUN / "original" / f"{i}.png")] + \
               [(LABELS.get(g, g), find_output(g, i)) for g in args.groups]
        full_cells, face_cells = [], []
        for c, (name, p) in enumerate(srcs):
            rec = {"image_id": i, "column": name, "file": str(p) if p else ""}
            if p is None:
                full_cells.append(placeholder(int(FULL_H * 832 / 1216), FULL_H, "無輸出"))
                face_cells.append(placeholder(*FACE_SIZE, "無輸出"))
                rec["status"] = "無輸出"
                numbers.append(rec)
                continue
            img, lm, s = (ref_img, ref_lm, ref_s) if c == 0 else load_one(p)
            fh = cv2.resize(img, (int(round(img.shape[1] * FULL_H / img.shape[0])), FULL_H), interpolation=cv2.INTER_AREA)
            full_cells.append(fh)
            full_w[c] = max(full_w.get(c, 0), fh.shape[1])
            if lm is None:
                face_cells.append(placeholder(*FACE_SIZE, "偵測不到臉"))
                rec["status"] = "偵測不到臉"
            else:
                box = face_box(lm)
                face_cells.append(cv2.resize(crop_pad(img, box), FACE_SIZE, interpolation=cv2.INTER_AREA))
                rec.update({"status": "ok", "size": f"{img.shape[1]}x{img.shape[0]}", "face_box_xyxy": json.dumps(box),
                            "sim_ref1": s["sim"][primary] if s["face"] else "", "est_age": (s["face"] or {}).get("age", "")})
            numbers.append(rec)
        full_rows.append((i, full_cells))
        face_rows.append((i, face_cells))
        fsz = [FACE_SIZE] * len(srcs)
        assemble([(i, face_cells)], col_names, fsz, OUT / "face_rows" / f"{i}_face_{tag}.png")
    n = len(col_names)
    fw = [full_w.get(c, int(FULL_H * 832 / 1216)) for c in range(n)]
    full_rows = [(rid, [c if not isinstance(c, tuple) else (np.full((FULL_H, fw[k], 3), GRAY, np.uint8), c[1])
                        for k, c in enumerate(cells)]) for rid, cells in full_rows]
    assemble(full_rows, col_names, [(w, FULL_H) for w in fw], OUT / f"sheet_full_{tag}.png")
    assemble(face_rows, col_names, [FACE_SIZE] * n, OUT / f"sheet_face_{tag}.png")
    keys = ["image_id", "column", "status", "file", "size", "face_box_xyxy", "sim_ref1", "est_age"]
    with open(OUT / f"sheet_numbers_{tag}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in numbers])
    (OUT / f"sheet_rule_{tag}.json").write_text(json.dumps(
        {"columns": col_names, "groups": args.groups, "ids": args.ids, "full_height": FULL_H, "face_size_wh": FACE_SIZE,
         "face_rule": FACE_RULE, "note": "圖上只標欄名與 id；數字只在 CSV"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完成：", OUT)


if __name__ == "__main__":
    main()
