"""皺紋分割的 landmark（qc 環境，InsightFace CPU；docs/judge-featsel-plan.md 10.3）。不生成任何圖片。

模式：
    landmarks --shas <清單檔>：每張圖的主臉（同 judge_dataset 的 main_face 選法）→ <資料夾>\\wrinkle\\landmarks.jsonl（可續跑）
              lm68 = landmark_3d_68 的 x、y（FFHQ 對齊用）；lm106 = landmark_2d_106（分區用，同 skin_retouch）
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
DATA = Path(CFG["out_dir"]) / CFG[STAGE].get("data_subdir", "")
WDIR = DATA / "wrinkle"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["landmarks"])
    ap.add_argument("--shas", required=True)
    args = ap.parse_args()
    {"landmarks": do_landmarks}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
