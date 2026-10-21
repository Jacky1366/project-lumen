"""M1 階段 4：自動評分（qc 環境）。讀 plan\\generation.jsonl，對每張候選圖計算：

身份相似度（ArcFace，對 Ref1／Ref2／兩者平均）、頭部角度（1k3d68）、年齡、臉框占比、模糊度、
CLIP 場景分類。結果寫入 eval\\scores.json（每張＋各條件彙整）與 eval\\manifest.csv。
已評分的圖片會跳過（加 --force 重算）。參考圖只讀取。

用法（ComfyUI 關閉後執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1_score.py --run 20261019_smoke001
"""
import argparse
import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_vram import query_vram  # noqa: E402
from m1_common import add_config_arg, load_config, read_json, read_jsonl, ref_items, run_dir, write_json  # noqa: E402

MANIFEST_FIELDS = ["image_id", "shot_item", "group", "model", "reference", "seed", "similarity",
                   "head_yaw", "head_pitch", "est_age", "blur", "face_size", "scene_score", "status",
                   "reject_reason", "created_at"]


def read_image(path):
    """唯讀讀取（cv2.imread 不支援非 ASCII 路徑，改用 imdecode）。"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def area(face):
    return float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def main_face(faces):
    return max(faces, key=area) if faces else None


def face_metrics(face, img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    pitch, yaw, roll = [float(v) for v in face.pose]
    return {
        "det_score": round(float(face.det_score), 3),
        "bbox": [x1, y1, x2, y2],
        "face_size": round((x2 - x1) * (y2 - y1) / (w * h), 4),
        "blur": round(float(cv2.Laplacian(crop, cv2.CV_64F).var()), 1) if crop.size else None,
        "pitch": round(pitch, 1), "yaw": round(yaw, 1), "roll": round(roll, 1),
        "age": int(face.age), "sex": face.sex,
    }


def angle_check(group, m, targets):
    """angle_ok（決策用）：只看 |yaw|、|pitch| 是否落在該角度組的範圍，不看方向。"""
    t = targets.get(group, {})
    if not t:
        return None
    if "yaw_abs" in t:
        lo, hi = t["yaw_abs"]
        if not lo <= abs(m["yaw"]) <= hi:
            return False
    if "pitch_abs_min" in t and abs(m["pitch"]) < t["pitch_abs_min"]:
        return False
    return True


def direction_check(facing, m, frame_left_sign):
    """direction_ok（次要指標）：yaw 正負號是否符合指令的畫面方向；指令沒指定方向時為 None。"""
    if not facing or not frame_left_sign:
        return None
    want = frame_left_sign if facing == "frame-left" else -frame_left_sign
    return float(np.sign(m["yaw"])) == want


class ClipScorer:
    def __init__(self, sc):
        import open_clip
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() and query_vram()["free"] > 3000 else "cpu"
        spec = f"local-dir:{sc['clip_model_dir']}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(spec)
        self.model = self.model.to(self.device).eval()
        self.scenes = list(sc["scene_prompts"])
        tok = open_clip.get_tokenizer(spec)
        with torch.no_grad():
            t = self.model.encode_text(tok([sc["scene_prompts"][s] for s in self.scenes]).to(self.device))
            self.text = t / t.norm(dim=-1, keepdim=True)

    def __call__(self, path, target):
        from PIL import Image
        with open(path, "rb") as fh:
            img = self.preprocess(Image.open(fh).convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            f = self.model.encode_image(img)
            f = f / f.norm(dim=-1, keepdim=True)
            probs = (100 * f @ self.text.T).softmax(dim=-1)[0].tolist()
        ranked = sorted(zip(self.scenes, probs), key=lambda x: -x[1])
        p = dict(ranked)
        best_other = max(v for k, v in p.items() if k != target)
        return {"scene_top1": ranked[0][0], "scene_ok": ranked[0][0] == target,
                "scene_prob": round(p[target], 3), "scene_margin": round(p[target] - best_other, 3)}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def summarize(rows, gen_summary, decision_classes):
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        det = [r for r in rs if r["face"]]
        # 決策用：angle_ok 為 True，且排除可靠的複製旗標（姿勢與 Ref1 不同的題目被標記者）
        ok = [r for r in det if r["angle_ok"] is True and not r["copy_flag_reliable"]]
        directed = [r for r in det if r["direction_ok"] is not None]
        s = {
            "images": len(rs), "detected": len(det),
            "fail_no_face": sum(not r["face"] for r in rs),
            "fail_multi_face": sum(r["n_faces"] > 1 for r in rs),
            "fail_low_det": sum(bool(r["face"]) and r["face"]["det_score"] < r["min_det"] for r in rs),
            "fail_angle": sum(r["angle_ok"] is False for r in rs),
            # 次要指標：有指定方向的圖片中，方向正確的比例（資料集可水平翻轉修正）
            "direction_ok_rate": mean([1.0 if r["direction_ok"] else 0.0 for r in directed]),
            "direction_checked": len(directed),
            "possible_ref_copy": sum(r["possible_ref_copy"] for r in rs),
            # 複製率（決策扣分項）：可靠旗標的比例，分母為全部圖片；可靠旗標的圖已從決策用相似度剔除
            "copy_rate": round(sum(r["copy_flag_reliable"] for r in rs) / len(rs), 4),
            "copy_flag_reliable": sum(r["copy_flag_reliable"] for r in rs),
            # 姿勢與被標記的參考圖相同的題目：旗標不可靠，只標註，不剔除
            "copy_flag_same_pose_info": sum(r["possible_ref_copy"] and not r["copy_flag_reliable"] for r in rs),
            # 決策用相似度：依角度類別（正面、3/4、側面）分開，只計 angle_ok 為 True 的圖片
            "decision_by_class": {},
            "angle_ok_count": len(ok),
            # 參考：所有 angle_ok 的圖片合併、所有偵測到臉的圖片
            "sim_ref1_mean_angle_ok_info": mean([r["sim_ref1"] for r in ok]),
            "sim_ref1_mean_all_detected_info": mean([r["sim_ref1"] for r in det]),
            "sim_ref2_mean_info": mean([r["sim_ref2"] for r in det]),
            "sim_refmean_mean_info": mean([r["sim_refmean"] for r in det]),
            "sim_canonical_mean_info": mean([r.get("sim_canonical") for r in det]),
            "age_mean": mean([r["face"]["age"] for r in det]),
            "age_ok_rate": mean([1.0 if r["age_ok"] else 0.0 for r in det]),
            "scene_top1_rate": mean([1.0 if r["scene"]["scene_ok"] else 0.0 for r in rs]),
            "exec_seconds_mean": mean([r["exec_seconds"] for r in rs]),
            "by_group": {},
        }
        for cls, groups in decision_classes.items():
            cr = [r for r in rs if r["group"] in groups]
            co = [r for r in ok if r["group"] in groups]
            s["decision_by_class"][cls] = {
                "images": len(cr), "angle_ok": len(co),
                "sim_ref1_mean": mean([r["sim_ref1"] for r in co]),
                "sim_ref1_median": round(statistics.median([r["sim_ref1"] for r in co]), 4) if co else None}
        for g in sorted({r["group"] for r in rs}):
            gd = [r for r in det if r["group"] == g]
            go = [r for r in gd if r in ok]
            s["by_group"][g] = {"images": sum(r["group"] == g for r in rs), "detected": len(gd),
                                "angle_ok": len(go), "sim_ref1_mean": mean([r["sim_ref1"] for r in go]),
                                "sim_ref1_mean_all_detected_info": mean([r["sim_ref1"] for r in gd])}
        out[cond] = s
    return {"conditions": out, "generation": gen_summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run 資料夾名稱，預設 <YYYYMMDD>_run001")
    ap.add_argument("--force", action="store_true")
    add_config_arg(ap)
    args = ap.parse_args()

    from insightface.app import FaceAnalysis
    cfg = load_config(args.config)
    sc = cfg["scoring"]
    rd = run_dir(cfg, args.run)
    gen = read_jsonl(rd / "plan" / "generation.jsonl")
    if not gen:
        sys.exit("plan\\generation.jsonl 沒有紀錄；請先執行 m1_generate.py")
    scores_path = rd / "eval" / "scores.json"
    store = {} if args.force else read_json(scores_path, {}).get("images", {})

    app = FaceAnalysis(name=sc["insightface_model"], root=sc["insightface_root"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))

    # 身份基準：Ref1、Ref2 與兩者平均；以 Ref1 與水平翻轉的 Ref1 校正 yaw 方向
    # canonical（M1b）、ref1_flip（m3a）等其他參考圖只作參考相似度與複製旗標，不進身份基準
    ref_paths = {r: path for r, (path, _) in ref_items(cfg).items()}
    ref_names = list(ref_paths)
    ref_img = {r: read_image(ref_paths[r]) for r in ref_names}
    ref_face = {r: main_face(app.get(img)) for r, img in ref_img.items()}
    emb = {r: f.normed_embedding for r, f in ref_face.items()}
    mean_emb = (emb["ref1"] + emb["ref2"]) / np.linalg.norm(emb["ref1"] + emb["ref2"])
    ref1_m = face_metrics(ref_face["ref1"], ref_img["ref1"])
    flip_m = face_metrics(main_face(app.get(cv2.flip(ref_img["ref1"], 1))), cv2.flip(ref_img["ref1"], 1))
    sign = float(np.sign(ref1_m["yaw"]))
    frame_left_sign = sign if sc["ref1_facing"] == "frame-left" else -sign
    calib = {"ref1": ref1_m, "ref1_flipped": flip_m, "ref2": face_metrics(ref_face["ref2"], ref_img["ref2"]),
             "frame_left_yaw_sign": frame_left_sign,
             "reliable": bool(abs(ref1_m["yaw"]) >= 5 and float(np.sign(flip_m["yaw"])) == -sign),
             "sim_ref1_ref2": round(float(emb["ref1"] @ emb["ref2"]), 4)}
    extra_refs = [r for r in ref_names if r not in ("ref1", "ref2")]
    for r in extra_refs:
        calib[r] = face_metrics(ref_face[r], ref_img[r])
        calib[f"sim_ref1_{r}"] = round(float(emb["ref1"] @ emb[r]), 4)
        calib[f"sim_ref2_{r}"] = round(float(emb["ref2"] @ emb[r]), 4)
    ref_yaw = {r: calib[r]["yaw"] for r in ref_names}
    print(f"校正：Ref1 yaw {ref1_m['yaw']}、翻轉後 {flip_m['yaw']} → frame-left 的 yaw 符號 {frame_left_sign:+.0f}"
          f"（可靠={calib['reliable']}）；Ref1 年齡 {ref1_m['age']}；Ref1–Ref2 相似度 {calib['sim_ref1_ref2']}")

    facing = {i["id"]: i.get("facing") for i in cfg["instructions"]}
    # 題目姿勢與哪些參考圖相同（對這些參考圖的複製旗標只標註、不剔除）：
    # same_pose_as（M1b）優先；M1 的 same_pose_as_ref 表示與 Ref1 相同
    same_pose = {i["id"]: set(i["same_pose_as"]) if "same_pose_as" in i
                 else ({"ref1"} if i.get("same_pose_as_ref") else set()) for i in cfg["instructions"]}
    copy_refs = sc["copy_flag"].get("refs", ["ref1"])
    # only_used_refs（m3a）：只對該圖生成時實際使用的參考圖判斷複製旗標；未設定時對 refs 全部判斷（M1、M1b）
    only_used = sc["copy_flag"].get("only_used_refs", False)
    clip = ClipScorer(sc)
    print(f"CLIP 裝置：{clip.device}")
    for g in gen:
        if g["image_id"] in store:
            continue
        img = read_image(g["file"])
        faces = [f for f in app.get(img) if f.det_score >= sc["min_det_score"] * 0.5]
        f = main_face(faces)
        # 多張臉：只計入面積 ≥ 主臉 secondary_face_min_ratio 的臉；更小的視為背景人物
        main_area = area(f) if f is not None else 0
        big = [x for x in faces if x.det_score >= sc["min_det_score"]
               and area(x) >= sc["secondary_face_min_ratio"] * main_area]
        row = {**{k: g[k] for k in ("image_id", "condition", "model", "refs", "prompt_kind", "instruction_id",
                                    "group", "scene", "seed", "file", "exec_seconds", "created_at")},
               "n_faces": len(big), "n_faces_all": len(faces),
               "min_det": sc["min_det_score"], "face": None, "sim_ref1": None, "sim_ref2": None,
               "sim_refmean": None, "angle_ok": None, "direction_ok": None, "age_ok": None,
               "d_yaw_ref1": None, "d_pitch_ref1": None, "possible_ref_copy": False,
               # 題目姿勢與參考圖相同時，對該參考圖的旗標不可靠：只標註，不剔除
               "same_pose_as_ref": "ref1" in same_pose.get(g["instruction_id"], set()),
               "same_pose_as": sorted(same_pose.get(g["instruction_id"], set())), "copy_flag_reliable": False}
        if f is not None:
            m = face_metrics(f, img)
            e = f.normed_embedding
            sim1 = round(float(e @ emb["ref1"]), 4)
            d_yaw = round(m["yaw"] - ref1_m["yaw"], 1)
            cf = sc["copy_flag"]
            row.update({"face": m, "sim_ref1": sim1,
                        "sim_ref2": round(float(e @ emb["ref2"]), 4),
                        "sim_refmean": round(float(e @ mean_emb), 4),
                        "angle_ok": angle_check(g["group"], m, sc["angle_targets"]),
                        "direction_ok": direction_check(facing.get(g["instruction_id"]), m, frame_left_sign),
                        "age_ok": bool(m["age"] >= ref1_m["age"]),
                        "d_yaw_ref1": d_yaw, "d_pitch_ref1": round(m["pitch"] - ref1_m["pitch"], 1)})
            for r in extra_refs:
                row[f"sim_{r}"] = round(float(e @ emb[r]), 4)
            # 複製旗標：對 copy_flag.refs 的每張參考圖分別判斷（M1 只有 ref1）
            flags = {}
            for r in copy_refs:
                if only_used and r not in g["refs"]:
                    continue
                s_r = round(float(e @ emb[r]), 4)
                d_r = round(m["yaw"] - ref_yaw[r], 1)
                hit = bool(s_r > cf["sim_min"] and abs(d_r) < cf["yaw_delta_max"])
                flags[r] = {"sim": s_r, "d_yaw": d_r, "flag": hit,
                            "reliable": hit and r not in same_pose.get(g["instruction_id"], set())}
            row["copy_flags"] = flags
            row["possible_ref_copy"] = any(x["flag"] for x in flags.values())
            row["copy_flag_reliable"] = any(x["reliable"] for x in flags.values())
        row["scene"] = clip(g["file"], g["scene"])
        store[g["image_id"]] = row
        fm = row["face"] or {}
        print(f"{g['image_id']:12s} sim1={row['sim_ref1']} yaw={fm.get('yaw')} pitch={fm.get('pitch')} "
              f"Δyaw={row['d_yaw_ref1']} Δpitch={row['d_pitch_ref1']} angle_ok={row['angle_ok']} "
              f"direction_ok={row['direction_ok']} copy={row['possible_ref_copy']} "
              f"faces={row['n_faces']}/{row['n_faces_all']} age={fm.get('age')} "
              f"scene={row['scene']['scene_top1']}({row['scene']['scene_prob']})")

    rows = list(store.values())
    result = {"scored_at": datetime.now().isoformat(timespec="seconds"), "calibration": calib,
              "summary": summarize(rows, read_json(rd / "logs" / "generate_summary.json", []),
                                   sc["decision_classes"]),
              "images": store}
    write_json(scores_path, result)

    with open(rd / "eval" / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            fm = r["face"] or {}
            w.writerow({"image_id": r["image_id"], "shot_item": r["instruction_id"], "group": r["group"],
                        "model": r["condition"], "reference": "+".join(r["refs"]), "seed": r["seed"],
                        "similarity": r["sim_ref1"], "head_yaw": fm.get("yaw"), "head_pitch": fm.get("pitch"),
                        "est_age": fm.get("age"), "blur": fm.get("blur"), "face_size": fm.get("face_size"),
                        "scene_score": r["scene"]["scene_prob"], "status": "pending", "reject_reason": "",
                        "created_at": r["created_at"]})
    print(f"已寫入 {scores_path} 與 manifest.csv（{len(rows)} 張）")


if __name__ == "__main__":
    main()
