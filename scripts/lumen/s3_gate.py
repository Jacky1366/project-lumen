"""階段 3：品質關卡（qc 環境；ComfyUI 關閉後執行）。

逐張淘汰：臉（偵測不到／偵測分數低／多張臉）、角度、相似度（對 Ref1，依門檻類別）、偏 Ref2（ref2_lean，luna.yaml）、
  年齡、可靠的照抄旗標；
  M3 起另淘汰（pipeline.yaml gate.quality，暫定）：場景（CLIP）、模糊、臉部大小
整批決定（只對本輪新評分的圖；已入選的圖不因後來的圖被換掉）：
  1. 姿勢例外的照抄圖（same_pose_info_only）：角度不在 copy_quota.angles → 淘汰 copy_quota
  2. 重複：整張圖 CLIP 影像向量與已保留的圖 cosine ≥ duplicate_clip_sim → 淘汰 duplicate（保留先入選／image_id 較前者）
  3. 各組各角度的入選目標（plan\\targets.json）：先放沒有照抄旗標的圖（估計年齡低者優先，相同時 image_id），
     再放 copy_quota 候選
     （對姿勢相同參考圖的相似度低 → |Δyaw| 大 → image_id）；名額 = floor(max_ratio × dataset_target)，
     名額用完 → 淘汰 copy_quota；目標已滿的合格圖 → status pending（over_target，留在 candidates\\，不進資料集）

- 門檻類別：拍攝角度的 angle_classes；looking down、over shoulder 依實測 |yaw| 以中點分類
- 照抄旗標：只對該圖實際用來生成的參考圖判斷（copy_flag.only_used_refs）
- 淘汰圖移到 rejected\\<組>\\（不刪除），原因寫入 manifest.csv；入選與 pending 留在 candidates\\
- 錨點相似度寫進 manifest 的 anchor_similarity，只作記錄
- 摘要 eval\\stage3.json：各檢查淘汰數、各角度產出率、配額（各組各角度）、copy_quota、年齡分布（規則 14d 標示）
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
from scoring import ClipImageScorer, FaceScorer  # noqa: E402

CHECKS = ("no_face", "low_det_score", "multi_face", "angle_mismatch", "low_similarity", "ref2_lean", "age_below_min",
          "copy_flag", "scene_mismatch", "blur", "face_too_small", "copy_quota", "duplicate")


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


def age_stats(rows, ref_age, flag_years):
    ages = [r["face"]["age"] for r in rows if r["face"]]
    if not ages:
        return None
    mean = round(sum(ages) / len(ages), 1)
    return {"n": len(ages), "mean_est_age": mean, "min": min(ages), "max": max(ages),
            "gap_to_ref1": round(mean - ref_age, 1), "overage_flag": mean - ref_age >= flag_years}


def age_record(store, min_age, ref_age, flag_years):
    """估計年齡分布（整體、入選、各角度）；平均比 Ref1 高 flag_years 歲以上標示「年齡偏大」（規則 14d，只標示）。"""
    rows = list(store.values())
    sel = [r for r in rows if r["status"] == "selected"]
    return {"reference_min_age": min_age, "ref1_age": ref_age, "overage_flag_years": flag_years,
            "all": age_stats(rows, ref_age, flag_years), "selected": age_stats(sel, ref_age, flag_years),
            "by_angle": {a: age_stats([r for r in rows if r["angle"] == a], ref_age, flag_years)
                         for a in sorted({r["angle"] for r in rows})},
            "selected_by_angle": {a: age_stats([r for r in sel if r["angle"] == a], ref_age, flag_years)
                                  for a in sorted({r["angle"] for r in sel})}}


def used_refs(g, char):
    return g.get("references") or g.get("reference", "").split("+") or char["references"]["generation_references"]


def evaluate(g, sc, scene, char, pipe, scorer, min_age):
    """一張圖的逐張檢查：reasons（淘汰原因）、pose_copy（姿勢例外的照抄旗標）與記錄用的量測值。"""
    ac = char["angle_classes"][g["angle"]]
    targets = pipe["scoring"]["angle_targets"]
    thr = char["thresholds"]
    q = pipe["gate"].get("quality")
    m = sc["face"]
    row = {"angle_target": ac["target"], "threshold_class": None, "angle_ok": None, "measured_facing": None,
           "direction_ok": None, "copy_flags": {}, "pose_copy": [], "reasons": []}
    if q and scene["scene_top1"] != g["scene"] and scene["scene_margin"] < q["scene_min_margin"]:
        row["reasons"].append("scene_mismatch")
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
    rl = thr.get("ref2_lean")
    if rl:
        row["ref2_lean_d"] = round(sc["sim"][rl["ref"]] - sc["sim"][rl["primary"]], 4)
        if row["ref2_lean_d"] > rl["max_d"]:
            row["reasons"].append("ref2_lean")
    if m["age"] < min_age:
        row["reasons"].append("age_below_min")
    if q:
        if m["blur"] is not None and m["blur"] < q["blur_min"]:
            row["reasons"].append("blur")
        if m["face_size"] < q["face_size_min"]:
            row["reasons"].append("face_too_small")
    cf = thr["copy_flag"]
    same_pose = set(cf.get("same_pose_info_only", {}).get(g["angle"], []))
    refs = [r for r in cf["refs"] if not cf.get("only_used_refs") or r in used_refs(g, char)]
    for r in refs:
        d = round(m["yaw"] - scorer.refs[r]["metrics"]["yaw"], 1)
        hit = bool(sc["sim"][r] > cf["sim_min"] and abs(d) < cf["yaw_delta_max"])
        row["copy_flags"][r] = {"sim": sc["sim"][r], "d_yaw": d, "flag": hit, "reliable": hit and r not in same_pose}
        if hit and r in same_pose:
            row["pose_copy"].append(r)
    if any(x["reliable"] for x in row["copy_flags"].values()):
        row["reasons"].append("copy_flag")
    return row


def quota_key(r, targets):
    """copy_quota 候選的保留順序：對姿勢相同參考圖的相似度低 → |Δyaw| 大 → image_id。"""
    f = [r["copy_flags"][x] for x in r["pose_copy"]]
    return (max(x["sim"] for x in f), -min(abs(x["d_yaw"]) for x in f), r["image_id"])


def decide(store, clip_embs, targets, pipe):
    """整批決定本輪新評分的圖（已有 status 的圖不動）。回傳 copy_quota 的使用紀錄。"""
    q = pipe["gate"].get("quality")
    cq = (targets or {}).get("copy_quota")
    by_angle = bool(targets and targets["by_angle"])
    new = sorted(iid for iid, r in store.items() if not r.get("status"))
    for iid in new:
        r = store[iid]
        r["reasons"] = list(r["reasons"])
        if r["pose_copy"] and cq and r["angle"] not in cq["angles"]:
            r["reasons"].append("copy_quota")
    # 重複：與已保留的圖（入選、pending）及本輪先通過的圖比較
    kept = [iid for iid, r in sorted(store.items()) if r.get("status") in ("selected", "pending")]
    survivors = []
    for iid in new:
        r = store[iid]
        if r["reasons"]:
            continue
        if q and iid in clip_embs:
            sims = [(float(clip_embs[iid] @ clip_embs[k]), k) for k in kept if k in clip_embs]
            best = max(sims, default=(0.0, None))
            r["duplicate_of"] = {"image_id": best[1], "clip_sim": round(best[0], 4)} if best[1] else None
            if best[0] >= q["duplicate_clip_sim"]:
                r["reasons"].append("duplicate")
                continue
        kept.append(iid)
        survivors.append(iid)
    # 入選目標與 copy_quota
    selected = Counter((r["group"], r["angle"]) for r in store.values() if r.get("status") == "selected")
    used = sum(1 for r in store.values() if r.get("status") == "selected" and r["pose_copy"])
    slots = cq["slots"] if cq else None
    # 同組同角度合格圖多於名額時，優先保留估計年齡較低的（Jacky 2026-10-22）；相同時依 image_id
    plain = sorted((i for i in survivors if not store[i]["pose_copy"]),
                   key=lambda i: (store[i]["face"]["age"], i))
    quota = sorted((i for i in survivors if store[i]["pose_copy"]), key=lambda i: quota_key(store[i], targets))
    log = {"slots": slots, "used_before": used, "granted": [], "denied": []}

    def target_of(r):
        if not by_angle:
            return None
        return targets["targets"].get(r["group"], {}).get(r["angle"], 0)

    for iid in plain + quota:
        r = store[iid]
        if r["pose_copy"] and slots is not None and used >= slots:
            r["reasons"].append("copy_quota")  # 名額用完：淘汰（m3-plan §8）
            log["denied"].append(iid)
            continue
        t = target_of(r)
        if t is not None and selected[(r["group"], r["angle"])] >= t:
            r["status"] = "pending"  # 目標已滿的合格圖：不佔名額
            r["pending_reason"] = "over_target"
            continue
        if r["pose_copy"] and slots is not None:
            used += 1
            log["granted"].append(iid)
        r["status"] = "selected"
        selected[(r["group"], r["angle"])] += 1
    for iid in new:
        r = store[iid]
        if r["reasons"]:
            r["status"] = "rejected"
    log["used_after"] = used
    return log


def quota_summary(store, targets, shots):
    sel = Counter((r["group"], r["angle"]) for r in store.values() if r["status"] == "selected")
    if targets and targets["by_angle"]:
        out = {}
        for g, angles in targets["targets"].items():
            ba = {a: {"target": n, "selected": sel[(g, a)], "missing": max(n - sel[(g, a)], 0)}
                  for a, n in angles.items()}
            out[g] = {"target": sum(angles.values()), "selected": sum(v["selected"] for v in ba.values()),
                      "missing": sum(v["missing"] for v in ba.values()), "by_angle": ba,
                      "by_angle_missing": {a: v["missing"] for a, v in ba.items()}}
        return out
    targets_g = Counter(s["group"] for s in shots.values() if s["round"] == 0)  # M2 的 run：每組張數 = 第 0 輪項目數
    sel_g = Counter(r["group"] for r in store.values() if r["status"] == "selected")
    return {g: {"target": n, "selected": sel_g.get(g, 0), "missing": max(n - sel_g.get(g, 0), 0)}
            for g, n in targets_g.items()}


def angle_yield(store):
    """各角度（含方向）的候選數、入選、pending、淘汰與原因（試點報告用）。"""
    out = {}
    for r in store.values():
        key = f"{r['angle']}/{r['facing'] or '-'}"
        a = out.setdefault(key, {"candidates": 0, "selected": 0, "pending": 0, "rejected": 0, "reasons": Counter()})
        a["candidates"] += 1
        a[r["status"]] += 1
        a["reasons"].update(r["reasons"])
    for a in out.values():
        a["reasons"] = dict(a["reasons"])
        a["pass_rate"] = round((a["selected"] + a["pending"]) / a["candidates"], 3)
    return dict(sorted(out.items()))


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
    primary = char["references"]["primary_reference"]
    ref_age = stage0["references"][primary]["est_age"]
    flag_years = char["thresholds"]["age"].get("overage_flag_years")
    shots = {s["shot_item"]: s for s in read_json(rd / "plan" / "shot_list.json", [])}
    targets = read_json(rd / "plan" / "targets.json", None)
    gen = {}
    for g in read_jsonl(rd / "plan" / "generation.jsonl"):
        gen[g["shot_item"]] = g
    gen = {k: v for k, v in gen.items() if v["status"] == "ok"}
    store_path = rd / "eval" / "gate_scores.json"
    store = {} if args.force else read_json(store_path, {})
    emb_path = rd / "eval" / "gate_embeddings.npz"
    embs = {} if args.force or not emb_path.exists() else dict(np.load(emb_path))
    clip_path = rd / "eval" / "gate_clip_embeddings.npz"
    clip_embs = {} if args.force or not clip_path.exists() else dict(np.load(clip_path))

    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"],
                            "scene_prompts": char["scene_prompts"]})
    print(f"CLIP 裝置：{clip.device}；年齡下限 {min_age}；Ref1 估計年齡 {ref_age}；"
          f"copy_quota 名額 {(targets or {}).get('copy_quota')}")
    for iid, g in gen.items():
        if iid in store:
            continue
        cand = Path(g["file"])
        path = cand if cand.exists() else rd / "rejected" / g["group"] / cand.name
        sc = scorer.score(path)
        scene, clip_e = clip.score(str(path), g["scene"])
        row = evaluate(g, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        row.update({"image_id": iid, "shot_item": iid, "group": g["group"], "angle": g["angle"],
                    "facing": g.get("facing"), "framing": g.get("framing"), "outfit": g["outfit"],
                    "scene": g["scene"], "seed": g["seed"], "model": g["model"], "reference": g["reference"],
                    "created_at": g["created_at"], "round": g.get("round"),
                    "n_faces": sc["n_faces"], "n_faces_all": sc["n_faces_all"], "face": sc["face"],
                    "similarity": sc.get("sim", {}).get(primary), "sims": sc.get("sim"),
                    "anchor_similarity": sc.get("anchor_similarity"), "scene_check": scene,
                    "blur": m.get("blur"), "face_size": m.get("face_size")})
        if sc["embedding"] is not None:
            embs[iid] = sc["embedding"]
        clip_embs[iid] = clip_e
        store[iid] = row
        write_json(store_path, store)
        np.savez(emb_path, **embs)
        np.savez(clip_path, **clip_embs)
        print(f"{iid}  sim={row['similarity']} anchor={row['anchor_similarity']} yaw={m.get('yaw')} "
              f"pitch={m.get('pitch')} 類別={row['threshold_class']} 年齡={m.get('age')} "
              f"場景={scene['scene_top1']}({scene['scene_margin']}) 模糊={m.get('blur')} 臉={m.get('face_size')} "
              f"→ {row['reasons'] or ('姿勢照抄 ' + str(row['pose_copy']) if row['pose_copy'] else '逐張通過')}")

    # 臉的重複（只記錄）：與本 run 其他圖片的最高 ArcFace 相似度
    ids = sorted(embs)
    for iid in ids:
        others = [float(embs[iid] @ embs[o]) for o in ids if o != iid]
        store[iid]["duplicate_max_sim"] = round(max(others), 4) if others else None

    quota_log = decide(store, clip_embs, targets, pipe)

    # 淘汰圖移到 rejected\（不刪除）；入選與 pending 留在 candidates\
    for iid, r in store.items():
        src = Path(gen[iid]["file"])
        dst = rd / "rejected" / r["group"] / src.name
        if r["status"] == "rejected" and src.exists():
            if dst.exists():  # 不覆蓋 rejected\ 裡既有的圖（規則 3）
                sys.exit(f"{dst} 已存在，{src} 不移動、不覆蓋；停止回報")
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
                     "status": r["status"],
                     "reject_reason": ";".join(r["reasons"]) or r.get("pending_reason", ""),
                     "created_at": r["created_at"]})
    write_manifest(rd, rows)

    by_outfit = {}
    for r in store.values():
        o = by_outfit.setdefault(r["outfit"], {"scored": 0, "rejected": 0, "reasons": {}})
        o["scored"] += 1
        if r["status"] == "rejected":
            o["rejected"] += 1
            for x in r["reasons"]:
                o["reasons"][x] = o["reasons"].get(x, 0) + 1
    quota = quota_summary(store, targets, shots)
    out = {"scored_at": now_iso(), "images": len(store),
           "selected": sum(r["status"] == "selected" for r in store.values()),
           "pending": sum(r["status"] == "pending" for r in store.values()),
           "rejected": sum(r["status"] == "rejected" for r in store.values()),
           "failed_checks": {c: sum(c in r["reasons"] for r in store.values()) for c in CHECKS},
           "only_reason": dict(Counter(r["reasons"][0] for r in store.values() if len(r["reasons"]) == 1)),
           "quality_thresholds": pipe["gate"].get("quality"), "ref2_lean": char["thresholds"].get("ref2_lean"),
           "record_only": {iid: {"duplicate_max_sim": r.get("duplicate_max_sim"),
                                 "duplicate_of": r.get("duplicate_of"),
                                 "scene_top1": r["scene_check"]["scene_top1"],
                                 "direction_ok": r["direction_ok"], "pose_copy": r["pose_copy"],
                                 "copy_flags_info": {k: v for k, v in r["copy_flags"].items() if v["flag"]}}
                           for iid, r in store.items()},
           "quota": quota, "copy_quota": {**((targets or {}).get("copy_quota") or {}), **quota_log},
           "by_angle": angle_yield(store), "by_outfit": by_outfit, "age_min": min_age,
           "age_record": age_record(store, min_age, ref_age, flag_years), "targets": targets}
    out["quota_filled"] = all(v["missing"] == 0 for v in quota.values())
    if out["selected"] == 0:
        write_json(rd / "eval" / "stage3.json", out)
        print("品質關卡入選 0 張，停止（不放寬標準）", file=sys.stderr)
        sys.exit(EXIT_NO_SELECTION)
    mark_done(rd, "stage3", out)
    print(f"階段 3 完成：入選 {out['selected']}、pending {out['pending']}、淘汰 {out['rejected']}（共 {out['images']}）")
    print(f"淘汰原因：{ {k: v for k, v in out['failed_checks'].items() if v} }")
    print(f"copy_quota：{out['copy_quota']}")
    for g, v in quota.items():
        print(f"  配額 {g}：{v['selected']}／{v['target']}" + (f"  {v['by_angle_missing']}（缺額）" if 'by_angle' in v else ""))
    age = out["age_record"]["all"] or {}
    if age.get("overage_flag"):
        print(f"年齡偏大（規則 14d）：平均 {age['mean_est_age']}，Ref1 {ref_age}")
    if not out["quota_filled"]:
        print("配額未滿：可執行 s1_plan.py --refill → 階段 2 → 階段 3")


if __name__ == "__main__":
    main()
