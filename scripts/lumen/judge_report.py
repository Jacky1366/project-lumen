"""Lumen Judge 階段 2 報告（train 或 qc 環境，只用 numpy；docs/judge-plan.md）：唯讀 L:\\LumenData\\judge 的資料表。
每個特徵：分布（n、缺值、平均、標準差、最小、中位數、最大），以及單獨對「是」與 old 的相關（Pearson r、單特徵 AUC）。
「是」：train_yes 的標記（是／不是；FLUX.2 除外）；old：train_old 的標記（v0 試點起的來源）。一個標記一列（兩次標記都算）。
CLIP 768 維：以 train 列做 PCA，列前 5 個主成分。→ <out_dir>\\feature_report.json

用法：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge_report.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
OUT = Path(CFG["out_dir"])
SKIP = {"sha256", "face", "bbox", "vlm_age_text", "vlm_describe"}


def auc(x, y):
    """單特徵 AUC（Mann–Whitney；同值取平均名次）。> 0.5：特徵越大越偏向正類。"""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def stats(v):
    v = v[~np.isnan(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4),
            "min": round(float(v.min()), 4), "p50": round(float(np.median(v)), 4), "max": round(float(v.max()), 4)}


def assoc(v, y):
    ok = ~np.isnan(v)
    v, y = v[ok], y[ok]
    if len(v) < 10 or v.std() == 0:
        return {"n": int(len(v))}
    r = float(np.corrcoef(v, y)[0, 1])
    a = auc(v, y)
    return {"n": int(len(v)), "r": round(r, 3), "auc": round(a, 3) if a is not None else None}


def main():
    labels = list(csv.DictReader(open(OUT / "labels.csv", encoding="utf-8")))
    feats = {r["sha256"]: r for r in csv.DictReader(open(OUT / "features.csv", encoding="utf-8"))}
    vlm = {}
    if (OUT / "vlm_features.csv").exists():
        vlm = {r["sha256"]: r for r in csv.DictReader(open(OUT / "vlm_features.csv", encoding="utf-8"))}
    names = [k for k in next(iter(feats.values())) if k not in SKIP]
    vnames = [k for k in (next(iter(vlm.values())) if vlm else {}) if k not in SKIP]

    def val(r, k):
        d = vlm.get(r["sha256"], {}) if k in vnames else feats[r["sha256"]]
        try:
            return float(d.get(k))
        except (TypeError, ValueError):
            return np.nan
    ty = [r for r in labels if r["train_yes"] == "1"]
    to = [r for r in labels if r["train_old"] == "1"]
    yy = np.array([1.0 if r["label"] == "yes" else 0.0 for r in ty])
    yo = np.array([float(r["old"]) for r in to])
    uniq = list(feats.values())
    rep = {"n_images": len(uniq), "n_faces": sum(r["face"] == "1" for r in uniq),
           "yes_rows": len(ty), "yes_pos": int(yy.sum()), "old_rows": len(to), "old_pos": int(yo.sum()), "features": {}}
    for k in names + vnames:
        src = vlm if k in vnames else feats
        dist = stats(np.array([val({"sha256": s}, k) for s in src]))
        rep["features"][k] = {"dist": dist,
                              "yes": assoc(np.array([val(r, k) for r in ty]), yy),
                              "old": assoc(np.array([val(r, k) for r in to]), yo)}
    clip = np.load(OUT / "clip.npz")
    idx = {s: i for i, s in enumerate(clip["sha256"])}
    for kind in ("tight", "wide"):
        X = clip[kind].astype(np.float32)
        tr = [idx[r["sha256"]] for r in ty if r["sha256"] in idx]
        mu = X[tr].mean(0)
        _, _, vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        for c in range(5):
            pc = (X - mu) @ vt[c]
            k = f"clip_{kind}_pc{c + 1}"
            g = lambda rs: np.array([pc[idx[r["sha256"]]] if r["sha256"] in idx else np.nan for r in rs])  # noqa: E731
            rep["features"][k] = {"dist": stats(pc), "yes": assoc(g(ty), yy), "old": assoc(g(to), yo)}
    (OUT / "feature_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"圖 {rep['n_images']}（有臉 {rep['n_faces']}）；是：{rep['yes_rows']} 列（是 {rep['yes_pos']}）；"
          f"old：{rep['old_rows']} 列（old {rep['old_pos']}）")
    print("| 特徵 | n | 平均 | 標準差 | 最小 | 中位數 | 最大 | 是 r | 是 AUC | old r | old AUC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in rep["features"].items():
        d, a, o = v["dist"], v["yes"], v["old"]
        print(f"| {k} | {d.get('n')} | {d.get('mean')} | {d.get('sd')} | {d.get('min')} | {d.get('p50')} | {d.get('max')} | "
              f"{a.get('r')} | {a.get('auc')} | {o.get('r')} | {o.get('auc')} |")


if __name__ == "__main__":
    sys.exit(main())
