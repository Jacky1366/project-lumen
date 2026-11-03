"""Lumen Judge：凍結評審的擬合與預測（docs/judge-plan.md 第 12～14 節；Jacky 2026-11-02 採用 P(是) 的 hand 特徵組）。

模式：
    fit             （train 環境）以全部 train_yes 標記（760 列）擬合 hand 模型（同 judge_train.py：補值中位數 → 標準化 →
                    L2 logistic regression，C 由分組內層交叉驗證選）→ configs\\judge\\models\\<name>.json（commit 即凍結）。
                    另以 numpy 重算訓練列的機率，與 scikit-learn 比對（差異必須 < 1e-9）。
    check-features  （qc 環境）抽 n 張已在 features.csv 的圖，用同一個特徵程式（judge_dataset.Extractor）重算，逐欄比對。
    predict         （qc 環境，CPU，不載入 CLIP）對評估組 summary.json 的圖算 hand 特徵並預測 P(是)（只用 numpy）
                    → <out>\\predictions.csv、predictions_meta.json。不存任何圖片。
                    in_training：該圖的像素 SHA-256 是否已在評審的資料表（labels.csv）中。

用法：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge.py fit
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge.py check-features --n 5
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge.py predict --summary <summary.json> [...] --out <dir>
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
OUT = Path(CFG["out_dir"])   # main() 依 --stage 改為 <out_dir>[\<data_subdir>]
MODEL_DIR = APP / "configs" / "judge" / "models"


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=APP, capture_output=True, text=True).stdout.strip()
        return c + (" (dirty)" if dirty else "")
    except OSError:
        return None


def model_path(name):
    return MODEL_DIR / f"{name}.json"


def prob(model, feats):
    """numpy 預測：缺值補中位數 → 標準化 → logistic。feats：dict 列表（特徵名 → 值）。"""
    X = np.array([[_num(f.get(k)) for k in model["features"]] for f in feats])
    med = np.array(model["median"])
    X = np.where(np.isnan(X), med, X)
    Z = (X - np.array(model["mean"])) / np.array(model["sd"])
    return 1 / (1 + np.exp(-(Z @ np.array(model["coef"]) + model["intercept"])))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def do_fit(args):
    import judge_train as jt
    from sklearn.metrics import roc_auc_score
    if jt.OUT != OUT:
        sys.exit(f"資料夾不一致：{jt.OUT} vs {OUT}")
    rows = [r for r in jt.LABELS if r["train_yes"] == "1"]
    y = np.array([1.0 if r["label"] == "yes" else 0.0 for r in rows])
    groups = np.array([r["group"] for r in rows])
    d, m, C = jt.fit("hand", rows, y, np.ones(len(rows)), groups, np.ones(len(rows), bool))
    model = {"name": args.name, "judge": "P(是)", "fset": "hand", "features": d.names(),
             "median": d.med.tolist(), "mean": d.mu.tolist(), "sd": d.sd.tolist(),
             "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "C": C,
             "train": {"rows": len(rows), "pos": int(y.sum()), "groups": len(set(groups)),
                       "labels_csv_sha256": file_sha(OUT / "labels.csv"),
                       "features_csv_sha256": file_sha(OUT / "features.csv")},
             "stage": jt.STAGE, "data_dir": str(OUT), "stage3_cfg": jt.S3, "fitted_at": now_iso(), "git_commit": git_commit(),
             "decision": "Jacky 2026-11-02：P(是) 採用 hand 特徵組（docs/judge-plan.md 12.1）"}
    feats = [jt.FEATS[r["sha256"]] for r in rows]
    p_np = prob(model, feats)
    p_sk = m.predict_proba(d(rows))[:, 1]
    diff = float(np.abs(p_np - p_sk).max())
    model["check"] = {"numpy_vs_sklearn_max_abs_diff": diff,
                      "train_auc_in_sample": round(float(roc_auc_score(y, p_sk)), 4)}
    if diff >= 1e-9:
        sys.exit(f"numpy 與 scikit-learn 的預測不同（{diff}）；不存檔")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = model_path(args.name)
    if path.exists() and not args.overwrite:
        sys.exit(f"{path} 已存在（凍結的模型不覆蓋）")
    path.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: model[k] for k in ("name", "C", "intercept", "train", "check")}, ensure_ascii=False, indent=1))
    print("係數（標準化）：", ", ".join(f"{k} {c:+.3f}" for k, c in
                                   sorted(zip(model["features"], model["coef"]), key=lambda t: -abs(t[1]))))
    print(f"→ {path}")


def do_check_features(args):
    from judge_dataset import Extractor
    imgs = list(csv.DictReader(open(OUT / "images.csv", encoding="utf-8")))
    feats = {r["sha256"]: r for r in csv.DictReader(open(OUT / "features.csv", encoding="utf-8"))}
    rng = np.random.default_rng(20261102)
    pick = [imgs[i] for i in rng.choice(len(imgs), args.n, replace=False)]
    ex = Extractor(CFG, clip=False)
    bad = []
    for r in pick:
        d, _ = ex(r["path"], r["sha256"])
        old = feats[r["sha256"]]
        for k, v in d.items():
            if k == "bbox":
                same = json.loads(old[k]) == v if old[k] else v is None
            elif isinstance(v, (int, float)) and v is not None:
                same = abs(float(old[k]) - float(v)) < 1e-9
            else:
                same = str(old.get(k, "")) == ("" if v is None else str(v))
            if not same:
                bad.append((r["sha256"][:12], k, old.get(k), v))
    print(f"重算 {len(pick)} 張；不同的欄位 {len(bad)}")
    for b in bad[:20]:
        print(" ", b)
    if bad:
        sys.exit(1)


def do_predict(args):
    from judge_dataset import Extractor, sha256_pixels
    model = json.loads(model_path(args.name).read_text(encoding="utf-8"))
    out = Path(args.out)
    if (out / "predictions.csv").exists():
        sys.exit(f"{out / 'predictions.csv'} 已存在（封存的預測不覆蓋）")
    labels = list(csv.DictReader(open(OUT / "labels.csv", encoding="utf-8")))
    seen = {r["sha256"] for r in labels}
    seen_yes = {r["sha256"] for r in labels if r["train_yes"] == "1"}
    items = []
    for sp in args.summary:
        s = json.loads(Path(sp).read_text(encoding="utf-8"))
        for im in sorted(s["images"].values(), key=lambda r: r["image_id"]):
            if im.get("cond") == "base":
                continue
            items.append({"set": s["set"], "image_id": im["image_id"], "prompt_id": im["prompt_id"],
                          "cond": im["cond"], "seed": im["seed"], "group": im["group"], "file": im["file"]})
    ex = Extractor(CFG, clip=False)
    rows = []
    for n, it in enumerate(items, 1):
        psha = sha256_pixels(it["file"])
        d, _ = ex(it["file"], psha)
        p = float(prob(model, [d])[0]) if d["face"] else None
        band = None if p is None else ("low" if p < 0.3 else ("high" if p > 0.7 else "mid"))
        rows.append({**it, "file_sha256": file_sha(it["file"]), "pixel_sha256": psha,
                     "in_training_table": int(psha in seen), "in_train_yes": int(psha in seen_yes),
                     "face": d["face"], "p_yes": None if p is None else round(p, 6), "band": band,
                     **{k: d.get(k) for k in model["features"]}})
        print(f"{n}/{len(items)} {it['set']} {it['image_id']} P(是)={rows[-1]['p_yes']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    meta = {"created_at": now_iso(), "model": args.name, "model_file_sha256": file_sha(model_path(args.name)),
            "stage": args.stage, "labels_csv": str(OUT / "labels.csv"), "labels_csv_sha256": file_sha(OUT / "labels.csv"),
            "summaries": args.summary, "n": len(rows), "no_face": sum(not r["face"] for r in rows),
            "in_training_table": sum(r["in_training_table"] for r in rows),
            "bands": {b: sum(r["band"] == b for r in rows) for b in ("low", "mid", "high")},
            "predictions_csv_sha256": file_sha(out / "predictions.csv"), "git_commit": git_commit()}
    (out / "predictions_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "check-features", "predict"])
    ap.add_argument("--name", default="judge_yes_hand_v1", help="模型名稱（configs\\judge\\models\\<name>.json）")
    ap.add_argument("--overwrite", action="store_true", help="fit：覆蓋既有模型檔（只在明確指示時用）")
    ap.add_argument("--n", type=int, default=5, help="check-features：重算張數")
    ap.add_argument("--summary", nargs="+", help="predict：評估組的 summary.json")
    ap.add_argument("--out", help="predict：輸出資料夾")
    ap.add_argument("--stage", default="stage3", help="judge.yaml 的 stage（stage3 = v1 資料；stage3_v2 = v2 資料，15.3）")
    args = ap.parse_args()
    global OUT
    os.environ["LUMEN_JUDGE_STAGE"] = args.stage   # judge_train／judge_dataset 匯入時讀取
    OUT = Path(CFG["out_dir"]) / CFG[args.stage].get("data_subdir", "")
    {"fit": do_fit, "check-features": do_check_features, "predict": do_predict}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
