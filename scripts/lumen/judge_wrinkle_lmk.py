"""皺紋分割的 landmark（qc 環境，InsightFace CPU；docs/judge-featsel-plan.md 10.3）。不生成任何圖片。

模式：
    landmarks --shas <清單檔>：每張圖的主臉（同 judge_dataset 的 main_face 選法）→ <資料夾>\\wrinkle\\landmarks.jsonl（可續跑）
              lm68 = landmark_3d_68 的 x、y（FFHQ 對齊用）；lm106 = landmark_2d_106（分區用，同 skin_retouch）
    features：landmark 經 masks\\<sha>.json 的仿射轉到對齊空間 → 分區（featsel.yaml candidates.wrinkle 的定義）→ <資料夾>\\wrinkle.csv
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, now_iso  # noqa: E402

CFG = yaml.safe_load((APP_DIR / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
STAGE = os.environ.get("LUMEN_JUDGE_STAGE", "stage3_v3")
# LUMEN_WRINKLE_DATA：改用另一個資料夾（需有 images.csv：sha256、path；m6_base 試點用，不動評審資料）；
# 此時 features 的列數檢查改為 images.csv 的列數（featsel.yaml 的 expected_images 只適用評審資料）
OVERRIDE = os.environ.get("LUMEN_WRINKLE_DATA")
DATA = Path(OVERRIDE) if OVERRIDE else Path(CFG["out_dir"]) / CFG[STAGE].get("data_subdir", "")
WDIR = DATA / "wrinkle"


def peak_wset_mib():
    """本程序的峰值工作集（Windows GetProcessMemoryInfo；qc 環境沒有 psutil，不另外安裝）。"""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                           "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    f = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20)


def do_landmarks(args):
    sys.path.insert(0, str(SCRIPTS_DIR))
    from scoring import FaceScorer, main_face, read_image
    imgs = {r["sha256"]: r for r in csv.DictReader(open(DATA / "images.csv", encoding="utf-8"))}
    shas = [s.strip() for s in open(args.shas, encoding="utf-8") if s.strip()]
    miss = [s for s in shas if s not in imgs]
    if miss:
        sys.exit(f"images.csv 沒有 {len(miss)} 張：{miss[:3]}")
    WDIR.mkdir(parents=True, exist_ok=True)
    part = WDIR / "landmarks.jsonl"
    done = set()
    if part.exists():
        done = {json.loads(x)["sha256"] for x in open(part, encoding="utf-8") if x.strip()}
    char, pipe = load("luna")
    scorer = FaceScorer(char, pipe)
    todo = [s for s in shas if s not in done]
    print(f"{now_iso()} {len(shas)} 張，已完成 {len(done)}，待算 {len(todo)}", flush=True)
    with open(part, "a", encoding="utf-8") as fp:
        for n, s in enumerate(todo, 1):
            path = imgs[s]["path"]
            img = read_image(path)
            faces = scorer.app.get(img)
            f = main_face([x for x in faces if x.det_score >= scorer.min_det * 0.5])
            if f is None:
                sys.exit(f"沒有臉：{s} {path}")
            d = {"sha256": s, "path": path, "size": [int(img.shape[1]), int(img.shape[0])],
                 "bbox": [round(float(v), 1) for v in f.bbox],
                 "lm68": np.round(f.landmark_3d_68[:, :2].astype(np.float64), 2).tolist(),
                 "lm106": np.round(f.landmark_2d_106.astype(np.float64), 2).tolist()}
            fp.write(json.dumps(d) + "\n")
            fp.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"{now_iso()} {n}/{len(todo)}", flush=True)
    print(f"{now_iso()} process peak working set {peak_wset_mib()} MiB", flush=True)


COLS = ["wrinkle_forehead_frac", "wrinkle_periocular_frac", "wrinkle_nasolabial_frac", "wrinkle_mouthcorner_frac",
        "wrinkle_total_frac"]
MIN_VISIBLE = 0.25


def regions(lm68, lm106, shape, crease_cfg):
    """對齊空間的分區（configs/judge/featsel.yaml candidates.wrinkle 的定義）→ {區域: [(側, 二值遮罩), ...]}、臉寬。"""
    import cv2
    import skin_retouch as sr
    h, w = shape
    fw = float(lm106[sr.CONTOUR, 0].max() - lm106[sr.CONTOUR, 0].min())
    mid = float(lm106[[72, 73, 74, 80], 0].mean())
    xs = np.arange(w)[None, :]
    left, right = np.broadcast_to(xs < mid, (h, w)), np.broadcast_to(xs >= mid, (h, w))
    out = {}
    for key, name in (("nasolabial", "nasolabial"), ("mouthcorner", "cheek_crease")):
        m = sr.region_mask((h, w), lm106, crease_cfg, [name])[0] > 0.5
        out[key] = [("L", m & left), ("R", m & right)]
    fh = np.zeros((h, w), np.uint8)
    brow = lm68[17:27]
    poly = np.vstack([brow - [0, 0.03 * fw], (brow - [0, 0.28 * fw])[::-1]])
    cv2.fillPoly(fh, [np.round(poly).astype(np.int32)], 1)
    out["forehead"] = [("all", fh > 0)]
    peri = []
    for side, corner, lid in (("L", 36, [36, 41, 40, 39]), ("R", 45, [42, 47, 46, 45])):
        m = np.zeros((h, w), np.uint8)
        p = lm68[corner]
        sgn = np.sign(p[0] - mid) or 1.0
        c = p + [sgn * 0.07 * fw, 0.0]
        cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(round(0.07 * fw))), max(1, int(round(0.06 * fw)))),
                    0, 0, 360, 1, -1)
        L = lm68[lid]
        band = np.vstack([L + [0, 0.015 * fw], (L + [0, 0.07 * fw])[::-1]])
        cv2.fillPoly(m, [np.round(band).astype(np.int32)], 1)
        peri.append((side, m > 0))
    out["periocular"] = peri
    return out, fw


def do_features(args):
    """皺紋特徵欄位 → <資料夾>\\wrinkle.csv（featsel.yaml candidates.wrinkle；必須剛好 expected_images 列）。"""
    from PIL import Image
    import time
    sys.path.insert(0, str(SCRIPTS_DIR))
    fcfg = yaml.safe_load((APP_DIR / "configs" / "judge" / "featsel.yaml").read_text(encoding="utf-8"))["candidates"]["wrinkle"]
    if fcfg["columns"] != COLS:
        sys.exit(f"featsel.yaml 欄位與程式不符：{fcfg['columns']}")
    crease_cfg = yaml.safe_load((APP_DIR / CFG["features"]["crease_config"]).read_text(encoding="utf-8"))
    imgs = [r["sha256"] for r in csv.DictReader(open(DATA / "images.csv", encoding="utf-8"))]
    expected = len(imgs) if OVERRIDE else fcfg["expected_images"]
    if len(imgs) != expected:
        sys.exit(f"images.csv {len(imgs)} 列 ≠ {expected}")
    lms = {d["sha256"]: d for d in map(json.loads, filter(str.strip, open(WDIR / "landmarks.jsonl", encoding="utf-8")))}
    masks = WDIR / "masks"
    miss = [s for s in imgs if s not in lms or not (masks / f"{s}.json").exists()]
    if miss:
        sys.exit(f"缺 landmark 或遮罩 {len(miss)} 張：{miss[:3]}")
    t0 = time.time()
    rows = []
    for n, s in enumerate(imgs, 1):
        A = np.asarray(json.loads((masks / f"{s}.json").read_text(encoding="utf-8"))["affine_orig_to_aligned"])
        tf = lambda p: np.asarray(p, np.float64) @ A[:, :2].T + A[:, 2]  # noqa: E731
        wr = np.asarray(Image.open(masks / f"{s}.png")) > 0
        skin = np.asarray(Image.open(masks / f"{s}_skin.png")) > 0
        R, fw = regions(tf(lms[s]["lm68"]), tf(lms[s]["lm106"]), wr.shape, crease_cfg)
        d = {"sha256": s}
        union = np.zeros_like(wr)
        for key in ("forehead", "periocular", "nasolabial", "mouthcorner"):
            eff = np.zeros_like(wr)
            vis = []
            for side, m in R[key]:
                tot = int(m.sum())
                inside = int((m & skin).sum())
                ok = tot > 0 and inside / tot >= MIN_VISIBLE
                vis.append(f"{side}:{'1' if ok else '0'}:{round(inside / tot, 3) if tot else 0}")
                if ok:
                    eff |= m & skin
            npx = int(eff.sum())
            d[f"wrinkle_{key}_frac"] = round(float((wr & eff).sum()) / npx, 5) if npx else ""
            d[f"diag_{key}_visible"] = " ".join(vis)
            d[f"diag_{key}_px"] = npx
            union |= eff
        nu = int(union.sum())
        d["wrinkle_total_frac"] = round(float((wr & union).sum()) / nu, 5) if nu else ""
        d["diag_total_px"] = nu
        d["diag_fw_aligned"] = round(fw, 1)
        d["diag_wrinkle_px_in_skin"] = int((wr & skin).sum())
        rows.append(d)
        if n % 100 == 0 or n == len(imgs):
            print(f"{now_iso()} {n}/{len(imgs)}", flush=True)
    out = DATA / fcfg["file"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"finished_at": now_iso(), "images": len(rows), "seconds": round(time.time() - t0, 1), "file": str(out),
            "process_peak_wset_mib": peak_wset_mib(),
            "missing": {c: sum(1 for r in rows if r[c] == "") for c in COLS},
            "any_missing_images": sum(1 for r in rows if any(r[c] == "" for c in COLS)),
            "stats": {c: {"mean": round(float(np.mean(v)), 5), "median": round(float(np.median(v)), 5),
                          "p95": round(float(np.percentile(v, 95)), 5), "zero_frac": round(float(np.mean(np.asarray(v) == 0)), 4)}
                      for c in COLS for v in [[r[c] for r in rows if r[c] != ""]] if v}}
    (DATA / "wrinkle_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    if len(rows) != expected:
        sys.exit(f"STOP：wrinkle.csv {len(rows)} 列 ≠ {expected}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["landmarks", "features"])
    ap.add_argument("--shas")
    args = ap.parse_args()
    if args.mode == "landmarks" and not args.shas:
        sys.exit("landmarks 需要 --shas")
    {"landmarks": do_landmarks, "features": do_features}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
