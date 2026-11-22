"""web_edit_noop_baseline：「什麼都沒改」的基準（Jacky 2026-11-12；費用 $0，不呼叫 API；只記錄，不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_noop_baseline.py --run 20261110_run001
每張原圖放大到「該張 Seedream 實際輸出的尺寸」，再用與量測相同的 align()（INTER_AREA 縮回；長寬比不同時 ECC）縮回 832 寬，
用 web_edit_mouth_region.py 同一個區域與同一組指標量測，與 Seedream 實際輸出並排。
放大方法 Seedream 未公開，記錄兩種：INTER_CUBIC、INTER_LANCZOS4（各自一欄）。
→ <run>\\eval\\noop_baseline.csv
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

UPSCALE = {"cubic": cv2.INTER_CUBIC, "lanczos4": cv2.INTER_LANCZOS4}


def region(orig, lm0):
    fr, fw = face_region(orig.shape, lm0)
    x0, x1 = int(lm0[[10, 11, 12]][:, 0].min()), int(lm0[[26, 27, 28]][:, 0].max())
    y0, y1 = int(lm0[73, 1]), int(lm0[0, 1] + 0.03 * fw)
    box = np.zeros(orig.shape[:2], bool)
    box[max(0, y0):min(orig.shape[0], y1), max(0, x0):min(orig.shape[1], x1)] = True
    lip = np.zeros(orig.shape[:2], np.uint8)
    cv2.fillPoly(lip, [cv2.convexHull(lm0[LIPS].astype(np.int32))], 255)
    k = max(1, int(0.02 * fw))
    lip = cv2.dilate(lip, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    return box & fr & ~lip


def metrics(orig, al, m):
    d = np.abs(al.astype(np.int16) - orig.astype(np.int16))
    lap = lambda im: np.abs(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F))  # noqa: E731
    L = lambda im: cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[..., 0]  # noqa: E731
    return {"absdiff": round(float(d[m].mean()), 2), "changed_frac": round(float((d.sum(2)[m] > 30).mean()), 4),
            "texture_ratio": round(float(lap(al)[m].mean() / lap(orig)[m].mean()), 3),
            "dL": round(float(L(al)[m].mean() - L(orig)[m].mean()), 2)}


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
        out = read_image(find_output("seedream_api", i))
        oh, ow = out.shape[:2]
        row = {"no": it["no"], "role": it["role"], "image_id": i, "seedream_size": f"{ow}x{oh}"}
        al, how, valid = align(out, orig)
        m = region(orig, lm0) & valid
        row.update({f"seedream_{k}": v for k, v in metrics(orig, al, m).items()})
        row["seedream_align"] = how
        for name, interp in UPSCALE.items():
            up = cv2.resize(orig, (ow, oh), interpolation=interp)
            bl, bhow, bvalid = align(up, orig)
            mb = region(orig, lm0) & bvalid
            row.update({f"noop_{name}_{k}": v for k, v in metrics(orig, bl, mb).items()})
            row[f"noop_{name}_align"] = bhow
        rows.append(row)
        print(it["no"], i, {k: v for k, v in row.items() if k.endswith(("absdiff", "texture_ratio"))}, flush=True)
    out = run / "eval" / "noop_baseline.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("→", out)


if __name__ == "__main__":
    main()
