"""web_edit_prompt_test：Seedream 指令強度測試的量測與對照圖（Jacky 2026-11-12；只讀現有檔案，不呼叫 API，不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_prompt_test.py --run 20261112_run001
條件（每張圖）：r3 = 第 3 輪 Seedream 輸出（20261110_run001\\seedream_api）、p1 = 指令 1、p2 = 指令 2，
以及「什麼都沒改」的基準 noop：原圖以 INTER_CUBIC 放大到「該條件輸出的實際尺寸」，再用同一個 align() 縮回（每個條件各自一個基準）。
量測：輸出先用 web_edit_measure.align() 對齊回原圖尺寸，再量
  - 對 Ref1 相似度、估計年齡（FaceScorer）；規則 11 硬規則：處理後估計年齡 < 24 →「淘汰（規則 11）」，不放進對照圖
    （Ref1 實測年齡必須等於 24，否則停止）
  - 嘴角到臉頰區（與 web_edit_mouth_region.py／web_edit_noop_baseline.py 同一個區域）：平均差、改動比例（差 > 30）、細節比、ΔL*
→ eval\\prompt_test.csv、eval\\prompt_test.json
對照圖：每列「原圖、第 3 輪、指令 1、指令 2」，只標欄名與圖片 id，不畫數字
→ compare\\sheet_full.png（整張縮成同高）、compare\\sheet_face.png（與 web_edit_sheet.py 同一條臉部裁切規則）
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, now_iso, write_json  # noqa: E402
from web_edit_measure import RULE11_MIN_AGE, align  # noqa: E402
from web_edit_noop_baseline import metrics, region  # noqa: E402
from web_edit_sheet import FACE_SIZE, FULL_H, GRAY, assemble, crop_pad, face_box  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

BASE = Path(r"L:\LumenData\experiments\web_edit_test")
COLS = [("r3", "第 3 輪"), ("p1", "指令 1"), ("p2", "指令 2")]


def out_path(run, cond, i):
    d = BASE / "20261110_run001" / "seedream_api" if cond == "r3" else run / f"seedream_api_{cond}"
    for e in (".png", ".jpg"):
        if (d / f"{i}{e}").exists():
            return d / f"{i}{e}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261112_run001")
    args = ap.parse_args()
    run = BASE / args.run
    inp = json.loads((run / "input" / "inputs.json").read_text(encoding="utf-8"))
    from scoring import FaceScorer
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    ref_age = sc.refs[primary]["metrics"]["age"]
    if ref_age != RULE11_MIN_AGE:
        sys.exit(f"Ref1 實測估計年齡 {ref_age} ≠ {RULE11_MIN_AGE}：規則 11 基準不符，停止")
    tmpd = run / "eval" / "_tmp"
    tmpd.mkdir(parents=True, exist_ok=True)

    def score(img, name):
        p = tmpd / f"{name}.png"
        cv2.imwrite(str(p), img)
        s = sc.score(str(p))
        p.unlink()
        return s

    rows, full_rows, face_rows = [], [], []
    for it in inp["items"]:
        i = it["id"]
        orig = read_image(run / "original" / f"{i}.png")
        f0 = main_face(sc.app.get(orig))
        lm0 = f0.landmark_2d_106.astype(float)
        s0 = score(orig, f"{i}_orig")
        m_reg = region(orig, lm0)
        row = {"no": it["no"], "image_id": i, "sim_before": s0["sim"][primary], "age_before": s0["face"]["age"]}
        full_cells, face_cells = [], []

        def add_cell(img, note=None):
            if note:
                w = int(round(orig.shape[1] * FULL_H / orig.shape[0]))
                full_cells.append((np.full((FULL_H, w, 3), GRAY, np.uint8), note))
                face_cells.append((np.full((FACE_SIZE[1], FACE_SIZE[0], 3), GRAY, np.uint8), note))
                return
            full_cells.append(cv2.resize(img, (int(round(img.shape[1] * FULL_H / img.shape[0])), FULL_H),
                                         interpolation=cv2.INTER_AREA))
            f = main_face(sc.app.get(img))
            if f is None:
                face_cells.append((np.full((FACE_SIZE[1], FACE_SIZE[0], 3), GRAY, np.uint8), "偵測不到臉"))
            else:
                face_cells.append(cv2.resize(crop_pad(img, face_box(f.landmark_2d_106.astype(float))), FACE_SIZE,
                                             interpolation=cv2.INTER_AREA))

        add_cell(orig)
        for cond, _ in COLS:
            p = out_path(run, cond, i)
            if p is None:
                row[f"{cond}_status"] = "無輸出"
                add_cell(None, "無輸出")
                continue
            out = read_image(p)
            oh, ow = out.shape[:2]
            al, how, valid = align(out, orig)
            if al is None:
                row[f"{cond}_status"] = "無法對齊"
                add_cell(None, "無法對齊")
                continue
            s = score(al, f"{i}_{cond}")
            row.update({f"{cond}_size": f"{ow}x{oh}", f"{cond}_align": how})
            if not s["face"]:
                row[f"{cond}_status"] = "偵測不到臉"
                add_cell(None, "偵測不到臉")
                continue
            row.update({f"{cond}_sim": s["sim"][primary], f"{cond}_sim_change": round(s["sim"][primary] - row["sim_before"], 4),
                        f"{cond}_age": s["face"]["age"]})
            mm = metrics(orig, al, m_reg & valid)
            row.update({f"{cond}_mouth_{k}": v for k, v in mm.items()})
            up = cv2.resize(orig, (ow, oh), interpolation=cv2.INTER_CUBIC)
            bl, _, bvalid = align(up, orig)
            row.update({f"{cond}_noop_mouth_{k}": v for k, v in metrics(orig, bl, m_reg & bvalid).items()})
            if s["face"]["age"] < RULE11_MIN_AGE:
                row[f"{cond}_status"] = "淘汰（規則 11）"
                add_cell(None, "規則 11 淘汰")
            else:
                row[f"{cond}_status"] = "成功"
                add_cell(al)
        rows.append(row)
        full_rows.append((i, full_cells))
        face_rows.append((i, face_cells))
        print(i, {k: v for k, v in row.items() if k.endswith(("_status", "_age", "_mouth_absdiff"))}, flush=True)
    tmpd.rmdir()
    names = ["原圖"] + [n for _, n in COLS]
    fw = int(round(832 * FULL_H / 1216))
    (run / "compare").mkdir(exist_ok=True)
    assemble(full_rows, names, [(fw, FULL_H)] * 4, run / "compare" / "sheet_full.png")
    assemble(face_rows, names, [FACE_SIZE] * 4, run / "compare" / "sheet_face.png")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(run / "eval" / "prompt_test.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
    write_json(run / "eval" / "prompt_test.json", {
        "made_at": now_iso(), "run": args.run, "ref1_est_age": ref_age, "variants": inp.get("variants"),
        "columns": names, "noop": "原圖 INTER_CUBIC 放大到該條件輸出尺寸 → align() 縮回", "rows": rows,
        "rule11_rejected": [{"image_id": r["image_id"], "cond": c} for r in rows for c, _ in COLS
                            if r.get(f"{c}_status") == "淘汰（規則 11）"]})
    print("完成：", run / "eval", run / "compare")


if __name__ == "__main__":
    main()
