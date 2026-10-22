"""v0 正式資料集（20261021_v0full001）盲測後的整理分析（qc 環境；唯讀，只寫 eval\\v0_review.json）。

    1. 盲測：入選、各角度、pending 的「是」比例；old、same、ref2 備註張數
    2. 臉型比例：InsightFace landmark_3d_68（iBUG 68 點），比較正面各組與 Ref1、Ref2、canonical
       - 影像平面（2D）：受頭部角度影響，只有同角度可直接比
       - 姿態校正（3D 近似）：以 InsightFace 估頭部姿態用的同一個旋轉，把 3D 特徵點轉回正面再量；
         3D 點本身是模型推估的，只能當近似（v0full001 實測與 |yaw| 相關 −0.92，不可靠，只記錄）
       - 依 |yaw| 分組（0–10、10–20、20 以上）比較 2D 比例，讓同角度的圖互相比
    3. 資料集整理清單（提案，不移動任何檔案）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\v0_review.py --run 20261021_v0full001
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "lumen"))
from common import add_common_args, load, read_json, ref_path, run_dir, write_json  # noqa: E402
from m1_score import main_face, read_image  # noqa: E402

OLD = {"old", "a bit old"}
SAME = {"same", "sane"}
REF2 = {"ref2", "ref 2"}


def note_set(note):
    n = (note or "").strip().lower()
    return {"old": n in OLD, "same": n in SAME, "ref2": n in REF2, "raw": n}


# ---- 臉型 ----

def frontalize(lmk, mean_lmk):
    """lmk ≈ s·R·M + t（InsightFace 估姿態的同一組計算）→ 回到平均臉座標系：R^T(lmk − t)/s。"""
    from insightface.utils import transform
    P = transform.estimate_affine_matrix_3d23d(mean_lmk, lmk)
    s, R, t = transform.P2sRt(P)
    return ((lmk - t) @ R) / s


def shape(p):
    """iBUG 68：0～16 下顎輪廓、8 下巴尖、36～41／42～47 雙眼。只用 x、y。"""
    p = p[:, :2]
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
    eye_mid = (p[36:42].mean(0) + p[42:48].mean(0)) / 2
    length = float(np.linalg.norm(eye_mid - p[8]))      # 兩眼中點 → 下巴尖

    def angle(a, b):
        v1, v2 = p[a] - p[8], p[b] - p[8]
        return math.degrees(math.acos(float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))
    return {"jaw_w_over_len": d(4, 12) / length,        # 下顎寬（4–12）÷ 臉長（眼中點→下巴）
            "cheek_w_over_len": d(1, 15) / length,      # 顴頰寬（1–15）÷ 臉長
            "taper": d(6, 10) / d(2, 14),               # 下巴附近寬 ÷ 上方臉寬（越小越尖）
            "chin_angle_6_10": angle(6, 10),            # 下巴角度（越小越尖）
            "chin_angle_5_11": angle(5, 11)}


METRICS = ["jaw_w_over_len", "cheek_w_over_len", "taper", "chin_angle_6_10", "chin_angle_5_11"]
YAW_BINS = [(0, 10), (10, 20), (20, 90)]


class Shaper:
    def __init__(self, pipe):
        from insightface.app import FaceAnalysis
        sc = pipe["scoring"]["insightface"]
        self.app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                                allowed_modules=["detection", "landmark_3d_68"])
        self.app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
        self.mean_lmk = self.app.models["landmark_3d_68"].mean_lmk

    def measure(self, path):
        f = main_face(self.app.get(read_image(path)))
        if f is None:
            return None
        lm = f.landmark_3d_68.astype(np.float64)
        pitch, yaw, roll = [float(v) for v in f.pose]
        return {"yaw": round(yaw, 1), "pitch": round(pitch, 1),
                "img2d": {k: round(v, 4) for k, v in shape(lm).items()},
                "frontal3d": {k: round(v, 4) for k, v in shape(frontalize(lm, self.mean_lmk)).items()}}


def summarize(items):
    out = {"n": len(items)}
    if not items:
        return out
    out["abs_yaw_mean"] = round(st.mean(abs(x["yaw"]) for x in items), 1)
    for space in ("img2d", "frontal3d"):
        out[space] = {}
        for m in METRICS:
            v = [x[space][m] for x in items]
            out[space][m] = {"mean": round(st.mean(v), 4), "sd": round(st.stdev(v), 4) if len(v) > 1 else None}
    return out


# ---- 主程式 ----

def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    scores = read_json(rd / "eval" / "gate_scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not scores or not blind:
        sys.exit("缺少 gate_scores.json 或 blind_summary.json（先執行 blind.py merge）")
    labels = blind["images"]
    if any(v["label"] not in ("yes", "no", "unsure") for v in labels.values()):
        sys.exit("盲測有未標記的圖")

    rows = []
    for iid, r in sorted(scores.items()):
        if not r.get("face"):
            continue
        b = labels.get(iid)
        if b is None:
            sys.exit(f"{iid} 不在盲測結果中")
        rows.append({"image_id": iid, "angle": r["angle"], "status": r["status"], "reasons": r["reasons"],
                     "age": r["face"]["age"], "similarity": r["similarity"], "ref2_lean_d": r.get("ref2_lean_d"),
                     "label": b["label"], **{k: v for k, v in note_set(b["note"]).items()}, "file": r["file"]})

    # 1. 盲測
    def lab(rs):
        n = len(rs)
        c = {k: sum(r["label"] == k for r in rs) for k in ("yes", "unsure", "no")}
        decided = c["yes"] + c["no"]
        return {"n": n, **c, "yes_rate_all": round(c["yes"] / n, 4) if n else None,
                "yes_rate_excl_unsure": round(c["yes"] / decided, 4) if decided else None,
                "old": sum(r["old"] for r in rs), "same": sum(r["same"] for r in rs),
                "ref2_note": sum(r["ref2"] for r in rs)}
    sel = [r for r in rows if r["status"] == "selected"]
    pend = [r for r in rows if r["status"] == "pending"]
    angles = sorted({r["angle"] for r in rows})
    blind_out = {"selected": lab(sel), "selected_by_angle": {a: lab([r for r in sel if r["angle"] == a]) for a in angles},
                 "pending": lab(pend), "all": lab(rows),
                 "pending_images": [{k: r[k] for k in ("image_id", "angle", "age", "similarity", "ref2_lean_d",
                                                       "label", "raw")} for r in sorted(pend, key=lambda r: r["age"])],
                 "selected_images": [{k: r[k] for k in ("image_id", "angle", "age", "label", "raw")} for r in sel]}

    # 2. 臉型
    sh = Shaper(pipe)
    refs = {}
    for name in ("ref1.png", "ref2.png", char["references"]["canonical"], "ref1_flip.png"):
        refs[name] = sh.measure(ref_path(char, name))
    front = [r for r in rows if r["angle"] == "front"]
    for r in front:
        r["shape"] = sh.measure(r["file"])
    front = [r for r in front if r["shape"]]
    groups = {
        "selected_front": [r for r in front if r["status"] == "selected"],
        "ref2_lean_rejected_front": [r for r in front if "ref2_lean" in r["reasons"]],
        "blind_yes_front": [r for r in front if r["label"] == "yes"],
        "blind_no_front": [r for r in front if r["label"] == "no"],
        "blind_unsure_front": [r for r in front if r["label"] == "unsure"],
        "all_front": front,
    }
    shape_out = {"references": refs,
                 "groups": {g: summarize([r["shape"] for r in rs]) for g, rs in groups.items()},
                 "images": {r["image_id"]: {"label": r["label"], "status": r["status"],
                                            "ref2_lean_d": r["ref2_lean_d"], **r["shape"]} for r in front}}
    shape_out["yaw_bins"] = {
        f"{lo}-{hi}": {g: summarize([r["shape"] for r in rs if lo <= abs(r["shape"]["yaw"]) < hi])
                       for g, rs in groups.items() if g != "all_front"}
        for lo, hi in YAW_BINS}
    # 參考：臉型比例與 ref2_lean_d、|yaw| 的相關（正面全部）
    d = np.array([r["ref2_lean_d"] for r in front])
    ay = np.array([abs(r["shape"]["yaw"]) for r in front])
    for name, x in (("corr_with_ref2_lean_d", d), ("corr_with_abs_yaw", ay)):
        shape_out[name] = {
            sp: {m: round(float(np.corrcoef(x, [r["shape"][sp][m] for r in front])[0, 1]), 3) for m in METRICS}
            for sp in ("img2d", "frontal3d")}

    # 3. 整理清單（提案）
    remove = [r for r in sel if r["label"] == "no" or r["old"]]
    keep = [r for r in sel if r not in remove]
    targets = {a: sum(1 for r in sel if r["angle"] == a) for a in angles}   # 正式 40 張的各角度目標（全部達成）
    fill, short = [], {}
    for a in angles:
        need = targets[a] - sum(1 for r in keep if r["angle"] == a)
        cands = sorted([r for r in pend if r["angle"] == a and r["label"] == "yes" and not r["old"]],
                       key=lambda r: (r["age"], r["image_id"]))
        fill += cands[:max(need, 0)]
        short[a] = max(need - len(cands), 0)
    final = keep + fill
    plan = {"remove": [{"image_id": r["image_id"], "angle": r["angle"], "age": r["age"], "label": r["label"],
                        "note": r["raw"], "reason": "blind_no" if r["label"] == "no" else "blind_old"} for r in remove],
            "fill_from_pending": [{"image_id": r["image_id"], "angle": r["angle"], "age": r["age"]} for r in fill],
            "kept_unsure": [r["image_id"] for r in keep if r["label"] == "unsure"],
            "targets": targets, "shortfall": short,
            "final_by_angle": {a: {"n": sum(r["angle"] == a for r in final),
                                   "age_mean": round(st.mean([r["age"] for r in final if r["angle"] == a]), 1)
                                   if any(r["angle"] == a for r in final) else None,
                                   **{k: sum(r["angle"] == a and r["label"] == k for r in final)
                                      for k in ("yes", "unsure", "no")}} for a in angles},
            "final_total": len(final),
            "final_age": {"mean": round(st.mean(r["age"] for r in final), 1), "min": min(r["age"] for r in final),
                          "max": max(r["age"] for r in final)} if final else None,
            "final_yes": sum(r["label"] == "yes" for r in final),
            "final_unsure": sum(r["label"] == "unsure" for r in final)}

    out = {"run": rd.name, "blind": blind_out, "face_shape": shape_out, "dataset_plan": plan}
    write_json(rd / "eval" / "v0_review.json", out)
    print(json.dumps({"blind": {k: blind_out[k] for k in ("selected", "selected_by_angle", "pending")},
                      "pending_images": blind_out["pending_images"],
                      "corr_abs_yaw": shape_out["corr_with_abs_yaw"], "plan": plan}, ensure_ascii=False, indent=1))
    for b, gs in shape_out["yaw_bins"].items():
        for g, s in gs.items():
            if s["n"]:
                print(f"|yaw| {b:6} {g:26} n={s['n']:2} " + " ".join(
                    f"{m}={s['img2d'][m]['mean']}" for m in METRICS))


if __name__ == "__main__":
    main()
