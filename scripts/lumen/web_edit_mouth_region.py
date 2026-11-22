"""web_edit_mouth_region：第 3 輪各工具「嘴角到臉頰區域」相對原圖的像素差異（Jacky 2026-11-12；只記錄，不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_mouth_region.py --run 20261110_run001
區域 = web_edit_measure.py 的 zoom2x 框（x：106 點 10～12 到 26～28；y：點 73 到下巴點 0 + 0.03×臉寬）
       ∩ 臉部區域（face_region）∩ 輸出覆蓋範圍（valid），再扣掉嘴唇（點 52～71 多邊形，外擴 0.02×臉寬）。
輸出與原圖的對齊方式和 web_edit_measure.py 相同（align）。欄位：
  mouth_mean_absdiff   區域內 RGB 平均絕對差（0～255）
  mouth_changed_frac   區域內 RGB 差總和 > 30 的像素比例
  mouth_texture_ratio  區域內灰階 Laplacian 絕對值平均，處理後 ÷ 原圖（細節／紋路量；< 1 = 細節變少，> 1 = 變多）
  mouth_dL             區域內 Lab L* 平均差（處理後 − 原圖）
注意：Seedream 輸出 1696×2480 先縮回 832×1216（INTER_AREA）再算，縮圖本身也會讓 texture_ratio 偏低一些。
→ <run>\\eval\\mouth_region.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_edit_measure as wm  # noqa: E402
from web_edit_measure import LIPS, align, face_region, find_output  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

GROUPS = ["seedream_api", "chatgpt_api"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261110_run001")
    args = ap.parse_args()
    wm.RUN = run = wm.BASE / args.run
    items = json.loads((run / "input" / "inputs.json").read_text(encoding="utf-8"))["items"]
    from common import load
    from scoring import FaceScorer
    char, pipe = load("luna")
    app = FaceScorer(char, pipe).app
    rows = []
    for it in items:
        i = it["id"]
        orig = read_image(run / "original" / f"{i}.png")
        lm0 = main_face(app.get(orig)).landmark_2d_106.astype(float)
        fr, fw = face_region(orig.shape, lm0)
        x0, x1 = int(lm0[[10, 11, 12]][:, 0].min()), int(lm0[[26, 27, 28]][:, 0].max())
        y0, y1 = int(lm0[73, 1]), int(lm0[0, 1] + 0.03 * fw)
        box = np.zeros(orig.shape[:2], bool)
        box[max(0, y0):min(orig.shape[0], y1), max(0, x0):min(orig.shape[1], x1)] = True
        lip = np.zeros(orig.shape[:2], np.uint8)
        cv2.fillPoly(lip, [cv2.convexHull(lm0[LIPS].astype(np.int32))], 255)
        k = max(1, int(0.02 * fw))
        lip = cv2.dilate(lip, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        g0 = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        lap0 = np.abs(cv2.Laplacian(g0, cv2.CV_32F))
        L0 = cv2.cvtColor(orig.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[..., 0]
        for g in GROUPS:
            p = find_output(g, i)
            al, how, valid = align(read_image(p), orig)
            m = box & fr & valid & ~lip
            d = np.abs(al.astype(np.int16) - orig.astype(np.int16))
            lap1 = np.abs(cv2.Laplacian(cv2.cvtColor(al, cv2.COLOR_BGR2GRAY), cv2.CV_32F))
            L1 = cv2.cvtColor(al.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[..., 0]
            rows.append({"no": it["no"], "role": it["role"], "image_id": i, "group": g, "region_px": int(m.sum()),
                         "mouth_mean_absdiff": round(float(d[m].mean()), 2),
                         "mouth_changed_frac": round(float((d.sum(2)[m] > 30).mean()), 4),
                         "mouth_texture_ratio": round(float(lap1[m].mean() / lap0[m].mean()), 3),
                         "mouth_dL": round(float(L1[m].mean() - L0[m].mean()), 2), "align": how})
            print(rows[-1]["no"], i, g, rows[-1]["mouth_mean_absdiff"], rows[-1]["mouth_texture_ratio"], flush=True)
    out = run / "eval" / "mouth_region.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("→", out)


if __name__ == "__main__":
    main()
