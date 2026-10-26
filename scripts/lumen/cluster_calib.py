"""分群選圖的參數校正（configs\\cluster_calib.yaml；Jacky 2026-10-26，可選部分的小測試）。

只用既有盲測資料回溯：「如果用分群選圖，保留哪些圖、保留圖的盲測『是』比例多少」。
不接進品質關卡、不移動或修改任何既有檔案；結果寫到設定檔的 out_dir（L:）。
演算法同 docs/v01-plan.md 第 2.1 節：ArcFace 兩兩相似度 → 角度校正 pair_offset → 平均連結階層式分群 →
選群（一致性與對 Ref1 相似度加權）→ 依角度補入。身份基準仍是 Ref1（規則 14b）：生成圖彼此的相似度只用來排除。

用法（qc 環境）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\cluster_calib.py
"""
import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, load, now_iso, read_json, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "cluster_calib.yaml"


def yaw_class(yaw, classes):
    a = abs(yaw)
    return next(c for c, (lo, hi) in classes.items() if lo <= a < hi)


def load_v0(d, classes):
    run = Path(d["run"])
    blind = read_json(run / "eval" / "blind_summary.json", None)["images"]
    gate = read_json(run / "eval" / "gate_scores.json", None)
    emb = np.load(run / "eval" / "gate_embeddings.npz")
    rows = []
    for iid, b in sorted(blind.items()):
        g = gate.get(iid)
        if not g or not g.get("face") or iid not in emb.files:
            continue
        if d.get("status") and b["status"] not in d["status"]:
            continue
        rows.append({"id": f"v0:{iid}", "label": b["label"], "note": b.get("note"), "sim_ref1": g["similarity"],
                     "yaw": g["face"]["yaw"], "cls": yaw_class(g["face"]["yaw"], classes), "emb": emb[iid]})
    return rows


def load_experiments(d, classes, cache_dir):
    from scoring import FaceScorer
    char, pipe = load("luna")
    scorer = None
    rows = []
    for run in map(Path, d["runs"]):
        sc = read_json(run / "eval" / "scores.json", None)["images"]
        blind = read_json(run / "eval" / "blind_summary.json", None)["images"]
        cache = cache_dir / f"emb_{run.parent.name}_{run.name}.npz"
        embs = dict(np.load(cache)) if cache.exists() else {}
        for iid, s in sorted(sc.items()):
            if not s.get("face"):
                continue
            if iid not in embs:
                scorer = scorer or FaceScorer(char, pipe)
                embs[iid] = scorer.score(s["file"])["embedding"]
            b = blind[iid]
            rows.append({"id": f"{run.parent.name}:{iid}", "label": b["label"], "note": b.get("note"),
                         "sim_ref1": s["sim_ref1"], "yaw": s["head_yaw"], "cls": yaw_class(s["head_yaw"], classes),
                         "emb": embs[iid]})
        np.savez(cache, **embs)
    return rows


def pair_offsets(rows, classes, min_pairs):
    yes = [r for r in rows if r["label"] == "yes"]
    S = np.array([r["emb"] for r in yes]) @ np.array([r["emb"] for r in yes]).T
    med, cnt = {}, {}
    for a, b in itertools.combinations_with_replacement(list(classes), 2):
        v = [S[i, j] for i, j in itertools.combinations(range(len(yes)), 2)
             if {yes[i]["cls"], yes[j]["cls"]} == {a, b} and (a != b or yes[i]["cls"] == a)]
        key = "|".join(sorted((a, b)))
        cnt[key] = len(v)
        med[key] = float(np.median(v)) if v else None
    base = med["front|front"]
    off = {k: (round(base - m, 4) if m is not None and cnt[k] >= min_pairs else 0.0) for k, m in med.items()}
    off["front|front"] = 0.0
    return off, {k: (round(m, 4) if m is not None else None) for k, m in med.items()}, cnt


def run_select(rows, off, cut, w, min_size):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(rows)
    E = np.array([r["emb"] for r in rows])
    S = E @ E.T
    O = np.array([[off["|".join(sorted((rows[i]["cls"], rows[j]["cls"])))] for j in range(n)] for i in range(n)])
    Sp = S + O                     # 校正：跨角度相似度加回差距（offset = 正面–正面中位數 − 該配對中位數）
    D = np.clip(1 - Sp, 0, None)
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), method="average"), t=cut, criterion="distance")
    best = None
    for c in sorted(set(lab)):
        idx = np.where(lab == c)[0]
        if len(idx) < min_size:
            continue
        coh = float(np.mean([Sp[i, j] for i, j in itertools.combinations(idx, 2)]))
        ref1 = float(np.mean([rows[i]["sim_ref1"] for i in idx]))
        score = w * coh + (1 - w) * ref1
        if best is None or (score, len(idx)) > (best["score"], best["n"]):
            best = {"cluster": int(c), "n": len(idx), "cohesion": round(coh, 4), "ref1_mean": round(ref1, 4),
                    "score": round(score, 4), "idx": idx}
    n_clusters = len(set(lab))
    if best is None:
        return {"n_clusters": n_clusters, "chosen": None, "kept": []}
    admit_min = 1 - cut
    admitted = [i for i in range(n) if i not in set(best["idx"]) and float(np.mean(Sp[i, best["idx"]])) >= admit_min]
    kept = sorted(set(best["idx"].tolist()) | set(admitted))
    return {"n_clusters": n_clusters, "chosen": {k: v for k, v in best.items() if k != "idx"},
            "admitted": len(admitted), "kept": kept}


def stats(rows, kept):
    k = [rows[i] for i in kept]
    n, nk = len(rows), len(k)
    yes_all = sum(r["label"] == "yes" for r in rows)
    no_all = sum(r["label"] == "no" for r in rows)
    yes_k = sum(r["label"] == "yes" for r in k)
    no_k = sum(r["label"] == "no" for r in k)
    return {"kept": nk, "keep_frac": round(nk / n, 4), "yes_rate_kept": round(yes_k / nk, 4) if nk else None,
            "yes_rate_all": round(yes_all / n, 4), "yes_retained": round(yes_k / yes_all, 4) if yes_all else None,
            "no_removed": round(1 - no_k / no_all, 4) if no_all else None,
            "ref1_mean_kept": round(st.mean(r["sim_ref1"] for r in k), 4) if k else None,
            "kept_by_class": {c: sum(r["cls"] == c for r in k) for c in ("front", "three_quarter", "profile")},
            # 對照：同樣保留張數、只依對 Ref1 相似度取前 nk 張時的「是」比例（不分群）
            "ref1_topk_yes_rate": round(sum(r["label"] == "yes" for r in
                                            sorted(rows, key=lambda r: -r["sim_ref1"])[:nk]) / nk, 4) if nk else None}


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    classes = cfg["yaw_classes"]
    data = {}
    for name, d in cfg["datasets"].items():
        data[name] = load_v0(d, classes) if d["kind"] == "v0" else load_experiments(d, classes, out)
        print(f"{name}: {len(data[name])} 張（是 {sum(r['label'] == 'yes' for r in data[name])}）", flush=True)
    off, med, cnt = pair_offsets(data[cfg["offset_source"]], classes, cfg["offset_min_pairs"])
    print("pair_offset", off, "pairs", cnt)
    sw = cfg["sweep"]
    results = {}
    for name, rows in data.items():
        results[name] = []
        for cut, w in itertools.product(sw["cut_distance"], sw["w_cohesion"]):
            r = run_select(rows, off, cut, w, sw["min_cluster_size"])
            results[name].append({"cut_distance": cut, "w_cohesion": w, "n_clusters": r["n_clusters"],
                                  "chosen": r["chosen"], "admitted": r.get("admitted", 0), **stats(rows, r["kept"])})
    sg = cfg["suggest"]
    cand = [x for x in results[sg["primary"]] if x["keep_frac"] >= sg["min_keep_frac"] and x["yes_rate_kept"] is not None]
    best = max(cand, key=lambda x: (x["yes_rate_kept"], x["kept"], x["cut_distance"])) if cand else None
    suggestion = None
    if best:
        p = {"cut_distance": best["cut_distance"], "w_cohesion": best["w_cohesion"],
             "min_cluster_size": sw["min_cluster_size"], "admit_min": round(1 - best["cut_distance"], 2),
             "pair_offset": off}
        suggestion = {"params": p, "rule": sg,
                      "on_each_dataset": {n: next(x for x in results[n] if x["cut_distance"] == p["cut_distance"]
                                                  and x["w_cohesion"] == p["w_cohesion"]) for n in results}}
    write_json(out / "calibration.json", {"made_at": now_iso(), "config": cfg, "pair_offset": off,
                                          "pair_median_yes": med, "pair_count_yes": cnt,
                                          "results": results, "suggestion": suggestion})
    for name, rs in results.items():
        print(f"== {name}")
        for x in rs:
            print(f"cut {x['cut_distance']:.2f} w {x['w_cohesion']}: 群 {x['n_clusters']:3} 選中 "
                  f"{(x['chosen'] or {}).get('n')} 補入 {x['admitted']} 保留 {x['kept']} ({x['keep_frac']}) "
                  f"是 {x['yes_rate_kept']} (全部 {x['yes_rate_all']}) 是保留 {x['yes_retained']} 不是移除 {x['no_removed']} "
                  f"Ref1 {x['ref1_mean_kept']} 對照(Ref1 前 {x['kept']} 張) 是 {x['ref1_topk_yes_rate']}")
    print("建議", json.dumps(suggestion["params"] if suggestion else None, ensure_ascii=False))


if __name__ == "__main__":
    main()
