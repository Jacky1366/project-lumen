"""階段 3：品質關卡（qc 環境；ComfyUI 關閉後執行）。

淘汰（M2）：臉（偵測不到／偵測分數低／多張臉）、角度、相似度（對 Ref1，依門檻類別）、年齡、可靠的照抄旗標
只記錄、不淘汰（M4 再訂門檻）：模糊度、臉部大小、重複（與本 run 其他圖的最高相似度）、場景（CLIP）

- 門檻類別：拍攝角度的 angle_classes；looking down、over shoulder 依實測 |yaw| 以中點分類
- 照抄旗標：對 Ref1、Ref2 分別判斷；拍攝角度與該參考圖姿勢相同（same_pose_info_only）時只標註
- 淘汰圖移到 rejected\\<組>\\（不刪除），原因寫入 manifest.csv；入選圖留在 candidates\\
- 錨點相似度寫進 manifest 的 anchor_similarity，只作記錄
- 摘要 eval\\stage3.json：各檢查通過數、淘汰原因分布、配額是否滿、依服裝的淘汰數
- 入選 0 張時停止（不放寬標準）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s3_gate.py --run 20261021_smoke001
"""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EXIT_NO_SELECTION, add_common_args, load, mark_done, now_iso, read_json, read_jsonl,  # noqa: E402
                    require_done, run_dir, write_json, write_manifest)
from scoring import ClipScorer, FaceScorer  # noqa: E402


def in_range(v, lo, hi):
    return lo <= v <= hi


def angle_ok(target, m):
    if "yaw_abs" in target and not in_range(abs(m["yaw"]), *target["yaw_abs"]):
        return False
    if "pitch_abs_min" in target and abs(m["pitch"]) < target["pitch_abs_min"]:
        return False
    return True


def class_by_yaw(yaw, table):
    for cls in ("front", "three_quarter", "profile"):
        lo, hi = table[cls]
        if abs(yaw) >= lo and (hi is None or abs(yaw) < hi):
            return cls
    return None


def age_record(store, min_age):
    """估計年齡與參考臉下限的差距（只記錄；M3 試點時觀察）。"""
    def stats(rows):
        ages = [r["face"]["age"] for r in rows if r["face"]]
        if not ages:
            return None
        mean = round(sum(ages) / len(ages), 1)
        return {"n": len(ages), "mean_est_age": mean, "min": min(ages), "max": max(ages),
                "gap_to_reference_min": round(mean - min_age, 1)}
    return {"reference_min_age": min_age, "all": stats(list(store.values())),
            "selected": stats([r for r in store.values() if r["status"] == "selected"])}


def evaluate(g, sc, char, pipe, scorer, min_age):
    """一張圖的檢查結果：reasons（淘汰原因）與記錄用的量測值。"""
    ac = char["angle_classes"][g["angle"]]
    targets = pipe["scoring"]["angle_targets"]
    thr = char["thresholds"]
    m = sc["face"]
    row = {"angle_target": ac["target"], "threshold_class": None, "angle_ok": None, "measured_facing": None,
           "direction_ok": None, "copy_flags": {}, "reasons": []}
    if m is None:
        row["reasons"].append("no_face")
        return row
    if m["det_score"] < pipe["scoring"]["insightface"]["min_det_score"]:
        row["reasons"].append("low_det_score")
    if sc["n_faces"] > 1:
        row["reasons"].append("multi_face")
    row["angle_ok"] = angle_ok(targets[ac["target"]], m)
    if not row["angle_ok"]:
        row["reasons"].append("angle_mismatch")
    cls = ac["threshold_class"]
    if cls == "by_measured_yaw":
        cls = class_by_yaw(m["yaw"], pipe["scoring"]["threshold_class_by_yaw"])
    row["threshold_class"] = cls
    row["measured_class"] = class_by_yaw(m["yaw"], pipe["scoring"]["threshold_class_by_yaw"])  # 標註用（依實測）
    row["measured_facing"] = scorer.facing_of(m["yaw"]) if abs(m["yaw"]) >= 5 else None
    if g.get("facing"):
        row["direction_ok"] = row["measured_facing"] == g["facing"]
    t = thr["identity"][cls]
    row["identity_threshold"] = t
    if sc["sim"][char["references"]["primary_reference"]] < t:
        row["reasons"].append("low_similarity")
    if m["age"] < min_age:
        row["reasons"].append("age_below_min")
    cf = thr["copy_flag"]
    same_pose = set(cf.get("same_pose_info_only", {}).get(g["angle"], []))
    for r in cf["refs"]:
        d = round(m["yaw"] - scorer.refs[r]["metrics"]["yaw"], 1)
        hit = bool(sc["sim"][r] > cf["sim_min"] and abs(d) < cf["yaw_delta_max"])
        row["copy_flags"][r] = {"sim": sc["sim"][r], "d_yaw": d, "flag": hit, "reliable": hit and r not in same_pose}
    if any(x["reliable"] for x in row["copy_flags"].values()):
        row["reasons"].append("copy_flag")
    return row


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--force", action="store_true", help="重新評分全部圖片（淘汰圖會從 rejected\\ 讀取）")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    require_done(rd, "stage2")
    stage0 = read_json(rd / "eval" / "stage0.json", {})
    min_age = stage0["age_min"]["measured"]
    shots = {s["shot_item"]: s for s in read_json(rd / "plan" / "shot_list.json", [])}
    gen = {}
    for g in read_jsonl(rd / "plan" / "generation.jsonl"):
        gen[g["shot_item"]] = g
    gen = {k: v for k, v in gen.items() if v["status"] == "ok"}
    store_path = rd / "eval" / "gate_scores.json"
    store = {} if args.force else read_json(store_path, {})
    emb_path = rd / "eval" / "gate_embeddings.npz"
    embs = {} if args.force or not emb_path.exists() else dict(np.load(emb_path))

    scorer = FaceScorer(char, pipe)
    clip = ClipScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": char["scene_prompts"]})
    print(f"CLIP 裝置：{clip.device}；年齡下限 {min_age}")
    primary = char["references"]["primary_reference"]
    for iid, g in gen.items():
        if iid in store:
            continue
        cand = Path(g["file"])
        path = cand if cand.exists() else rd / "rejected" / g["group"] / cand.name
        sc = scorer.score(path)
        row = evaluate(g, sc, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        row.update({"image_id": iid, "shot_item": iid, "group": g["group"], "angle": g["angle"],
                    "facing": g.get("facing"), "outfit": g["outfit"], "scene": g["scene"], "seed": g["seed"],
                    "model": g["model"], "reference": g["reference"], "created_at": g["created_at"],
                    "n_faces": sc["n_faces"], "n_faces_all": sc["n_faces_all"], "face": sc["face"],
                    "similarity": sc.get("sim", {}).get(primary), "sims": sc.get("sim"),
                    "anchor_similarity": sc.get("anchor_similarity"),
                    "scene_check": clip(str(path), g["scene"]),
                    "blur": m.get("blur"), "face_size": m.get("face_size")})
        if sc["embedding"] is not None:
            embs[iid] = sc["embedding"]
        store[iid] = row
        write_json(store_path, store)
        np.savez(emb_path, **embs)
        print(f"{iid}  sim={row['similarity']} anchor={row['anchor_similarity']} yaw={m.get('yaw')} "
              f"pitch={m.get('pitch')} 類別={row['threshold_class']} 年齡={m.get('age')} "
              f"場景={row['scene_check']['scene_top1']} → {row['reasons'] or '通過'}")

    # 重複（只記錄）：與本 run 其他圖片的最高相似度
    ids = sorted(embs)
    for iid in ids:
        others = [float(embs[iid] @ embs[o]) for o in ids if o != iid]
        store[iid]["duplicate_max_sim"] = round(max(others), 4) if others else None

    # 淘汰圖移到 rejected\（不刪除）
    for iid, r in store.items():
        src = Path(gen[iid]["file"])
        dst = rd / "rejected" / r["group"] / src.name
        r["status"] = "rejected" if r["reasons"] else "selected"
        if r["status"] == "rejected" and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        r["file"] = str(dst if r["status"] == "rejected" else src)
    write_json(store_path, store)

    rows = []
    for iid, r in sorted(store.items()):
        m = r["face"] or {}
        rows.append({"image_id": iid, "shot_item": r["shot_item"], "outfit": r["outfit"], "group": r["group"],
                     "model": r["model"], "reference": r["reference"], "seed": r["seed"],
                     "similarity": r["similarity"], "anchor_similarity": r["anchor_similarity"],
                     "head_yaw": m.get("yaw"), "head_pitch": m.get("pitch"), "est_age": m.get("age"),
                     "blur": r["blur"], "face_size": r["face_size"], "scene_score": r["scene_check"]["scene_prob"],
                     "status": r["status"], "reject_reason": ";".join(r["reasons"]), "created_at": r["created_at"]})
    write_manifest(rd, rows)

    targets = Counter(s["group"] for s in shots.values() if s["round"] == 0)
    selected = Counter(r["group"] for r in store.values() if r["status"] == "selected")
    by_outfit = {}
    for r in store.values():
        o = by_outfit.setdefault(r["outfit"], {"scored": 0, "rejected": 0, "reasons": {}})
        o["scored"] += 1
        if r["status"] == "rejected":
            o["rejected"] += 1
            for x in r["reasons"]:
                o["reasons"][x] = o["reasons"].get(x, 0) + 1
    checks = ("no_face", "low_det_score", "multi_face", "angle_mismatch", "low_similarity", "age_below_min",
              "copy_flag")
    out = {"scored_at": now_iso(), "images": len(store),
           "selected": sum(selected.values()), "rejected": sum(r["status"] == "rejected" for r in store.values()),
           "failed_checks": {c: sum(c in r["reasons"] for r in store.values()) for c in checks},
           "record_only": {iid: {"blur": r["blur"], "face_size": r["face_size"],
                                 "duplicate_max_sim": r.get("duplicate_max_sim"),
                                 "scene_ok": r["scene_check"]["scene_ok"],
                                 "scene_top1": r["scene_check"]["scene_top1"],
                                 "direction_ok": r["direction_ok"],
                                 "copy_flags_info": {k: v for k, v in r["copy_flags"].items() if v["flag"]}}
                           for iid, r in store.items()},
           "quota": {g: {"target": n, "selected": selected.get(g, 0), "missing": max(n - selected.get(g, 0), 0)}
                     for g, n in targets.items()},
           "by_outfit": by_outfit, "age_min": min_age, "age_record": age_record(store, min_age)}
    out["quota_filled"] = all(v["missing"] == 0 for v in out["quota"].values())
    if out["selected"] == 0:
        write_json(rd / "eval" / "stage3.json", out)
        print("品質關卡入選 0 張，停止（不放寬標準）", file=sys.stderr)
        sys.exit(EXIT_NO_SELECTION)
    mark_done(rd, "stage3", out)
    print(f"階段 3 完成：入選 {out['selected']}／{out['images']}；配額 {out['quota']}；淘汰原因 {out['failed_checks']}")
    if not out["quota_filled"]:
        print("配額未滿：可執行 s1_plan.py --refill → 階段 2 → 階段 3（最多 "
              f"{pipe['gate']['max_refill_rounds']} 輪）")


if __name__ == "__main__":
    main()
