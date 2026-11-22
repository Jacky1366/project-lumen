"""逐張關卡（原 scripts/lumen/s3_gate.py，2026-11-22 搬入，內容不變）：角度、相似度門檻、ref2_lean、
年齡下限（規則 11）、畫質、照抄旗標。s3_gate.py 從這裡匯入。"""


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
