"""Lumen Judge 資料表與特徵（qc 環境；docs/judge-plan.md 階段 2；設定 configs\\judge\\judge.yaml）。不生成任何圖片。

模式：
    table     所有盲測標記 → <out_dir>\\labels.csv（一個標記一列）、images.csv（不重複的圖，依 SHA-256）、table_summary.json
              old／紋路／same 依新規則從備註重算（common.note_flags），只用於評審，已完成的判定不改。
              組（group）：同一原圖的處理、同一題的不同 seed／條件、同像素的圖 → 同組（union-find），切分時不可跨。
    features  逐張（CPU InsightFace ＋ GPU CLIP）：ArcFace 對 Ref1／Ref2／錨點、d、yaw／pitch、估計年齡、模糊、臉大小、
              臉型（v0_review.shape）、摺痕（skin_retouch.crease_map）、笑容幅度、皮膚紋理 → features.csv；
              CLIP 緊裁切與寬裁切（含頭髮）向量 → clip.npz。可續跑（features_partial.jsonl）。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge_dataset.py table
    （features 以 scripts\\run_judge.ps1 -Mode features 獨立程序執行）
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, note_flags, now_iso, read_json, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "judge" / "judge.yaml"
L = Path(r"L:\LumenData")
R = L / "characters" / "luna" / "runs"
E = L / "experiments"
FLUX3, FLUX2, QWEN = "flux3_ref_edit", "flux2_ref_edit", "qwen_edit"
# 表情（指令文字的關鍵字；M1 的指令用字較自由）：其他笑容 → smile_other、neutral／relaxed → neutral_other
EXPRS = [("soft smile", "soft smile"), ("laugh", "laughing"), ("calm", "calm"), ("thoughtful", "thoughtful"),
         ("slight smile", "smile_other"), ("gentle smile", "smile_other"), ("smiling", "smile_other"),
         ("neutral", "neutral_other"), ("relaxed", "neutral_other")]
ANG = {"front": "front", "three-quarter left": "three_quarter", "three-quarter right": "three_quarter",
       "3q_left": "three_quarter", "3q_right": "three_quarter", "three_quarter": "three_quarter", "profile": "profile",
       "profile-left": "profile", "profile-right": "profile", "looking down": "down", "down": "down",
       "over shoulder": "over_shoulder", "over_shoulder": "over_shoulder", "hard_backlit": "hard", "hard_far": "hard",
       "hard_low_light": "hard"}
OLD_SINCE = "2026-10-21"   # P(old) 只用 v0 試點起的來源（Jacky 2026-11-02 決定 2）


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def stage_of(cfg):
    """LUMEN_JUDGE_STAGE（預設 stage3 = v1）：資料夾 <out_dir>[\\<data_subdir>] 與額外來源（docs/judge-plan.md 15.3）。"""
    s = cfg[os.environ.get("LUMEN_JUDGE_STAGE", "stage3")]
    return Path(cfg["out_dir"]) / s.get("data_subdir", ""), s.get("add_sources", [])


def reuse_dirs(cfg):
    """唯讀沿用特徵的資料夾：<out_dir>（v1）＋ judge.yaml 的 reuse_subdirs（例如 v3 沿用 v2 新算的圖）。"""
    s = cfg[os.environ.get("LUMEN_JUDGE_STAGE", "stage3")]
    root = Path(cfg["out_dir"])
    return [root] + [root / d for d in s.get("reuse_subdirs", [])]


# ---- 來源 ----
# kind：dataset（gate_scores ＋ plan\\shot_list.csv）、exp（plan\\generation.jsonl）、eval（test_prompts）、treat（處理實驗）
SOURCES = [
    {"name": "m1_pilot001", "dir": E / "m1/20261020_pilot001", "kind": "exp", "date": "2026-10-20",
     "type": lambda k: FLUX3 if k["condition"] in "AB" else FLUX2},
    {"name": "m1_pilot002", "dir": E / "m1/20261020_pilot002", "kind": "exp", "date": "2026-10-20",
     "type": lambda k: FLUX3 if k["condition"] in "AB" else FLUX2},
    {"name": "m1_run001", "dir": E / "m1/20261020_run001", "kind": "exp", "date": "2026-10-20",
     "type": lambda k: FLUX3 if k["condition"] in "AB" else FLUX2},
    {"name": "m1b_run004", "dir": E / "m1b/20261020_run004", "kind": "exp", "date": "2026-10-20", "type": lambda k: FLUX3},
    {"name": "m3a_run001", "dir": E / "m3a/20261021_run001", "kind": "exp", "date": "2026-10-20", "type": lambda k: FLUX3},
    {"name": "v0_pilot001", "dir": R / "20261021_v0pilot001", "kind": "dataset", "date": "2026-10-21",
     "type": lambda k: FLUX3},
    {"name": "m3b_run001", "dir": E / "m3b/20261021_run001", "kind": "exp", "date": "2026-10-21", "type": lambda k: FLUX3},
    {"name": "v0_full001", "dir": R / "20261021_v0full001", "kind": "dataset", "date": "2026-10-22", "type": lambda k: FLUX3},
    {"name": "v0_eval", "dir": R / "20261021_v0full001", "eval": "v0eval", "kind": "eval", "date": "2026-10-22",
     "type": lambda k: "no_lora" if k["cond"] == "base" else "lora_eval_v0"},
    {"name": "m5_front_run001", "dir": E / "m5_front/20261023_run001", "kind": "exp", "date": "2026-10-23",
     "type": lambda k: FLUX3},
    {"name": "m5_angle_run001", "dir": E / "m5_angle/20261024_run001", "kind": "treat", "date": "2026-10-24",
     "type": lambda k: QWEN},
    {"name": "v01_front_run001", "dir": E / "v01_front/20261025_run001", "kind": "exp", "date": "2026-10-25",
     "type": lambda k: FLUX3},
    {"name": "v01_frontfix_run001", "dir": E / "v01_frontfix/20261026_run001", "kind": "treat", "date": "2026-10-26",
     "type": lambda k: {"O": QWEN, "W": "postproc", "Y": "qwen_young_edit", "WY": "postproc_young_edit"}[k["treatment"]]},
    {"name": "v01_full001", "dir": R / "20261026_v01full001", "kind": "dataset", "date": "2026-10-30",
     "type": lambda k: FLUX3},
    {"name": "v01_skinfix_run002", "dir": E / "v01_skinfix/20261031_run002", "kind": "treat", "date": "2026-10-31",
     "type": lambda k: QWEN if k["treatment"] == "O" else "postproc"},
    {"name": "v01_pilot_eval", "dir": R / "20261026_v01full001", "eval": "pilot_eval", "kind": "eval",
     "date": "2026-11-02", "type": lambda k: "no_lora" if k["cond"] == "base" else "lora_eval_v01"},
]
# 只在指定的 stage 加入（judge.yaml 的 add_sources；v1 的資料表不變）
EXTRA_SOURCES = {
    # 2×2（期末考 80 張，Jacky 2026-11-03 決定加入重訓）：Base 為新的圖片類型；分組用 base_prompt（orig／calm 同題同組，
    # 也與 pilot_eval 的同題合組）；D-orig 與 pilot_eval 像素相同的圖由像素 SHA-256 自動同組
    "v01_age2x2": {"name": "v01_age2x2", "dir": R / "20261026_v01full001", "eval": "age2x2", "kind": "eval",
                   "date": "2026-11-03",
                   "type": lambda k: "lora_eval_v01_base" if k["set"] == "age2x2_b" else "lora_eval_v01"},
    # v01_basestr（第二次考試 80 張，Jacky 2026-11-04 特徵篩選實驗）：S1.0／S1.3／S1.5 為 Base；錨點 D-orig（age2x2_d）為 Distilled。
    # 分組同 2×2（base_prompt）；S1.0 與 2×2 B-calm、D-orig 與 2×2 D-orig／pilot_eval 像素相同，由像素 SHA-256 自動同組
    "v01_basestr": {"name": "v01_basestr", "dir": R / "20261026_v01full001", "eval": "basestr", "kind": "eval",
                    "date": "2026-11-04",
                    "type": lambda k: "lora_eval_v01" if k["set"] == "age2x2_d" else "lora_eval_v01_base"},
}


def expression_of(text):
    t = (text or "").lower()
    hits = [n for w, n in EXPRS if w in t]
    return hits[0] if len(hits) == 1 else ("unspecified" if not hits else "+".join(hits))


def sha256_pixels(p):
    """解碼後 RGB 像素的 SHA-256（同像素、不同 PNG 中繼資料的檔案視為同一張圖）。"""
    from PIL import Image
    with open(p, "rb") as fh:
        im = Image.open(fh).convert("RGB")
        return hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def source_rows(src, prompts):
    ev = src["dir"] / "eval" / src["eval"] if src.get("eval") else src["dir"] / "eval"
    key = json.load(open(ev / "blind_key.json", encoding="utf-8"))["key"]
    res = json.load(open(ev / "blind" / "results.json", encoding="utf-8"))["results"]
    gen, gate, shots = {}, {}, {}
    if src["kind"] == "exp":
        for line in open(src["dir"] / "plan" / "generation.jsonl", encoding="utf-8"):
            if line.strip():
                g = json.loads(line)
                gen[g["image_id"]] = g
    if src["kind"] == "dataset":
        gate = read_json(src["dir"] / "eval" / "gate_scores.json", {})
        with open(src["dir"] / "plan" / "shot_list.csv", encoding="utf-8") as fh:
            shots = {r["shot_item"]: r for r in csv.DictReader(fh)}
    rows = []
    for bid, k in key.items():
        g = res.get(bid) or {}
        iid = k["image_id"]
        tokens = []
        if src["kind"] == "dataset":
            gs = gate[iid]
            path = gs["file"]
            shot = shots.get(gs.get("shot_item")) or {}
            angle, expr, instr = gs.get("angle"), shot.get("expression") or expression_of(shot.get("instruction")), \
                shot.get("instruction")
            tokens.append("instr:" + (instr or f"{src['name']}:{iid}"))
        elif src["kind"] == "exp":
            path = k["file"]
            gi = gen.get(iid, {})
            instr = gi.get("instruction")
            angle, expr = k.get("group") or gi.get("group"), expression_of(instr)
            tokens.append("instr:" + (instr or f"{src['name']}:{iid}"))
        elif src["kind"] == "eval":
            path = k["file"]
            p = prompts[k["prompt_id"]]
            angle, expr = k["group"], p["expression"]
            tokens.append("prompt:" + (k.get("base_prompt") or k["prompt_id"]))   # base_prompt：只有 2×2 的 key 有
        else:   # treat：Qwen 編輯 Ref1（無表情指令）；同一張輸入的處理同組
            path = k["file"]
            angle, expr = "front", "ref1_edit"   # Qwen 編輯 Ref1，沒有表情指令
            inp = k.get("input") or iid
            tokens.append("qwen_input:" + re.sub(r"^front_", "", Path(inp).stem))
        lab = g.get("label")
        if k.get("face_detected") is False:
            lab = "no_face"
        f = note_flags(g.get("note"))
        rows.append({"source": src["name"], "source_date": src["date"], "blind_id": bid, "image_id": iid,
                     "path": str(path), "type": src["type"](k), "angle": ANG.get(angle, "front"),
                     "angle_raw": angle or "", "expression": expr or "unspecified",
                     "condition": k.get("condition") or k.get("cond") or k.get("treatment") or k.get("set") or "",
                     "label": lab or "unlabeled", "note": (g.get("note") or "").strip(),
                     "old": int(f["old"]), "lines": int(f["lines"]), "same": int(f["same"]),
                     "too_young": int(bool(g.get("too_young"))), "too_young_on_page": int("too_young" in g),
                     "_tokens": tokens})
    return rows


def do_table(cfg, args):
    out, extra = stage_of(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tp = yaml.safe_load((APP_DIR / "configs" / "pipeline" / "test_prompts.yaml").read_text(encoding="utf-8"))
    prompts = {p["id"]: p for k in ("v0_eval", "v1_eval", "age2x2") for p in tp[k]}
    rows = [r for s in SOURCES + [EXTRA_SOURCES[n] for n in extra] for r in source_rows(s, prompts)]
    missing = [r["path"] for r in rows if not Path(r["path"]).exists()]
    if missing:
        sys.exit(f"找不到 {len(missing)} 張圖：{missing[:5]}")
    shas, fshas = {}, {}
    for p in sorted({r["path"] for r in rows}):
        shas[p], fshas[p] = sha256_pixels(p), sha256_file(p)
    uf = UF()
    for r in rows:
        r["sha256"], r["file_sha256"] = shas[r["path"]], fshas[r["path"]]   # sha256 = 像素
        for t in r["_tokens"]:
            uf.union("sha:" + r["sha256"], t)
    gid, groups = {}, {}
    for r in rows:
        root = uf.find("sha:" + r["sha256"])
        groups.setdefault(root, f"g{len(groups):04d}")
        r["group"] = groups[root]
    for r in rows:
        r["train_yes"] = int(r["label"] in ("yes", "no") and r["type"] != FLUX2)
        r["train_yes_soft"] = int(r["label"] in ("yes", "no", "unsure") and r["type"] != FLUX2)   # 選項 B（對照）
        r["extra_test_flux2"] = int(r["type"] == FLUX2 and r["label"] in ("yes", "no"))
        r["train_old"] = int(r["source_date"] >= OLD_SINCE and r["label"] != "unlabeled")
        r["y_yes"] = {"yes": 1.0, "no": 0.0, "unsure": 0.5}.get(r["label"], "")
    cols = ["source", "source_date", "blind_id", "image_id", "sha256", "file_sha256", "group", "path", "type", "angle", "angle_raw",
            "expression", "condition", "label", "y_yes", "note", "old", "lines", "same", "too_young",
            "too_young_on_page", "train_yes", "train_yes_soft", "extra_test_flux2", "train_old"]
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    imgs = {}
    for r in rows:
        imgs.setdefault(r["sha256"], {"sha256": r["sha256"], "path": r["path"], "group": r["group"],
                                      "paths": set(), "n_labels": 0})
        imgs[r["sha256"]]["paths"].add(r["path"])
        imgs[r["sha256"]]["n_labels"] += 1
    with open(out / "images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sha256", "path", "group", "n_paths", "n_labels"])
        w.writeheader()
        for v in imgs.values():
            w.writerow({"sha256": v["sha256"], "path": v["path"], "group": v["group"], "n_paths": len(v["paths"]),
                        "n_labels": v["n_labels"]})
    dup_paths = {s: sorted(v["paths"]) for s, v in imgs.items() if len(v["paths"]) > 1}
    multi = Counter(v["n_labels"] for v in imgs.values())
    gsize = Counter(Counter(r["group"] for r in rows).values())
    summ = {"built_at": now_iso(), "labels": len(rows), "unique_paths": len(shas),
            "unique_files_sha256": len(set(fshas.values())), "unique_images_pixel_sha256": len(imgs),
            "same_pixels_different_paths": len(dup_paths), "labels_per_image": dict(sorted(multi.items())),
            "groups": len(groups), "group_size_hist_labels": dict(sorted(gsize.items())),
            "train_yes": sum(r["train_yes"] for r in rows), "train_yes_soft": sum(r["train_yes_soft"] for r in rows),
            "extra_test_flux2": sum(r["extra_test_flux2"] for r in rows),
            "train_old": sum(r["train_old"] for r in rows),
            "train_old_positive": sum(r["train_old"] and r["old"] for r in rows),
            "by_expression": dict(Counter(r["expression"] for r in rows)),
            "dup_examples": dict(list(dup_paths.items())[:5])}
    write_json(out / "table_summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if k != "dup_examples"}, ensure_ascii=False, indent=1))


# ---- 特徵 ----

def mouth_feats(lm, fw):
    """笑容幅度（106 點：嘴角 52、61；嘴唇 52～71）：嘴寬／臉寬、嘴角相對嘴唇中心的上揚（正 = 上揚）、嘴高／臉寬。"""
    lips = lm[52:72]
    c_y = float(lm[[52, 61], 1].mean())
    center_y = float(lips[:, 1].mean())
    return {"mouth_w": round(float(abs(lm[52, 0] - lm[61, 0])) / fw, 4),
            "corner_lift": round((center_y - c_y) / fw, 4),
            "mouth_h": round(float(lips[:, 1].max() - lips[:, 1].min()) / fw, 4)}


def crop_box(bbox, expand, w, h):
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + expand) / 2
    return tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))


class Extractor:
    """逐張特徵（同階段 2；judge.py predict 也用這個，確保特徵計算完全相同）。clip=False：不載入 CLIP（hand 評審不需要）。"""

    def __init__(self, cfg, clip=True):
        import torch
        import skin_retouch as sr
        sys.path.insert(0, str(SCRIPTS_DIR))
        import v0_review as vr
        from scoring import FaceScorer
        self.sr, self.vr, self.torch = sr, vr, torch
        self.fc = cfg["features"]
        char, pipe = load("luna")
        self.scorer = FaceScorer(char, pipe)
        self.dodge_cfg = yaml.safe_load((APP_DIR / self.fc["dodge_config"]).read_text(encoding="utf-8"))
        self.crease_cfg = yaml.safe_load((APP_DIR / self.fc["crease_config"]).read_text(encoding="utf-8"))
        self.refs = {r: self.scorer.refs[r]["emb"] for r in ("ref1.png", "ref2.png")}
        self.clip = None
        self.device = "cpu"
        if clip:
            import open_clip
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            spec = f"local-dir:{pipe['scoring']['clip']['model_dir']}"
            model, _, self.prep = open_clip.create_model_and_transforms(spec)
            self.clip = model.to(self.device).eval()

    def __call__(self, path, sha):
        """→ (特徵 dict, CLIP 向量 [2, 768] 或 None)。不存任何圖片（裁切只在記憶體中）。"""
        import cv2
        from PIL import Image
        from scoring import face_metrics, main_face, read_image
        sr, vr, fc, scorer = self.sr, self.vr, self.fc, self.scorer
        img = read_image(path)
        h, w = img.shape[:2]
        faces = scorer.app.get(img)
        f = main_face([x for x in faces if x.det_score >= scorer.min_det * 0.5])
        d = {"sha256": sha, "face": int(f is not None), "n_faces": len(faces)}
        v = None
        if f is not None:
            m = face_metrics(f, img)
            e = f.normed_embedding
            s1, s2 = float(e @ self.refs["ref1.png"]), float(e @ self.refs["ref2.png"])
            lm = f.landmark_2d_106.astype(np.float64)
            fw = float(lm[sr.CONTOUR, 0].max() - lm[sr.CONTOUR, 0].min())
            d.update({"sim_ref1": round(s1, 4), "sim_ref2": round(s2, 4), "d_ref2_minus_ref1": round(s2 - s1, 4),
                      "sim_anchor": round(float(e @ scorer.anchor), 4), "yaw": m["yaw"], "pitch": m["pitch"],
                      "roll": m["roll"], "est_age": m["age"], "blur": m["blur"], "face_size": m["face_size"],
                      "det_score": m["det_score"], "bbox": m["bbox"], "face_w_px": round(fw, 1)})
            d.update({f"shape_{k}": round(v_, 4) for k, v_ in vr.shape(f.landmark_3d_68.astype(np.float64)).items()})
            d.update(mouth_feats(lm, fw))
            # 摺痕：dodge 預覽的暗線深度 d（低頻）在下半臉兩側範圍、法令紋、嘴角外側摺痕區域內的平均與 95 百分位
            dmap, fine = sr.crease_map(img, lm, fw, self.dodge_cfg)
            area, _ = sr.dodge_area(img.shape, lm, self.dodge_cfg)
            thr = self.dodge_cfg["mark_threshold"]
            for name, msk in (("area", area),
                              ("nasolabial", sr.region_mask(img.shape, lm, self.crease_cfg, ["nasolabial"])[0]),
                              ("cheek_crease", sr.region_mask(img.shape, lm, self.crease_cfg, ["cheek_crease"])[0])):
                sel = dmap[msk > 0.5]
                d[f"crease_{name}_mean"] = round(float(sel.mean()), 3) if sel.size else None
                d[f"crease_{name}_p95"] = round(float(np.percentile(sel, 95)), 3) if sel.size else None
                d[f"crease_{name}_frac"] = round(float((sel > thr).mean()), 4) if sel.size else None
            # 皮膚紋理：皮膚範圍內高頻（L − 高斯 split_sigma × 臉寬）的標準差
            Lc = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
            hf = Lc - cv2.GaussianBlur(Lc, (0, 0), fc["texture_sigma"] * fw)
            skin = sr.skin_mask(img.shape, lm, self.dodge_cfg) > 0.5
            d["skin_texture"] = round(float(hf[skin].std()), 3) if skin.any() else None
            if self.clip is not None:
                # CLIP：緊裁切（同盲測頁）與寬裁切（含頭髮），只在記憶體中裁切，不存檔
                rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ims = [rgb.crop(crop_box(m["bbox"], fc["crop_tight_expand"], w, h)),
                       rgb.crop(crop_box(m["bbox"], fc["crop_wide_expand"], w, h))]
                with self.torch.no_grad():
                    x = self.torch.stack([self.prep(i) for i in ims]).to(self.device)
                    v = self.clip.encode_image(x)
                    v = (v / v.norm(dim=-1, keepdim=True)).float().cpu().numpy()
        return d, v


def do_features(cfg, args):
    out, _ = stage_of(cfg)
    imgs = list(csv.DictReader(open(out / "images.csv", encoding="utf-8")))
    part = out / "features_partial.jsonl"
    root = Path(cfg["out_dir"])
    # v2／v3：先前資料夾已算好的特徵（同一個特徵程式）唯讀沿用，只算新圖；新圖寫到本 stage 的 partial
    reuse = [d for d in reuse_dirs(cfg) if d != out]
    parts = [d / "features_partial.jsonl" for d in reuse] + [part]
    done = {}
    for pp in parts:
        if pp.exists():
            for line in open(pp, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    done[d["sha256"]] = d
    emb_part = out / "clip_partial"
    emb_part.mkdir(exist_ok=True)
    emb_dirs = [emb_part] + [d / "clip_partial" for d in reuse]

    def emb_file(s):
        return next((d / f"{s}.npy" for d in emb_dirs if (d / f"{s}.npy").exists()), None)
    ex = Extractor(cfg, clip=True)
    todo = [r for r in imgs if r["sha256"] not in done]
    if args.limit:   # 測試用：只算前 n 張，不合併
        todo = todo[:args.limit]
    print(f"{now_iso()} 特徵：{len(imgs)} 張，已完成 {len(done)}，待算 {len(todo)}（CLIP {ex.device}）", flush=True)
    with open(part, "a", encoding="utf-8") as fp:
        for n, r in enumerate(todo, 1):
            d, v = ex(r["path"], r["sha256"])
            if v is not None:
                np.save(emb_part / f"{r['sha256']}.npy", v.astype(np.float16))
            fp.write(json.dumps(d, ensure_ascii=False) + "\n")
            fp.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"{now_iso()} {n}/{len(todo)}", flush=True)
            done[r["sha256"]] = d
    if args.limit:
        print(json.dumps(list(done.values())[-1], ensure_ascii=False))
        return
    # 合併 → features.csv、clip.npz
    rows = [done[r["sha256"]] for r in imgs]
    cols = list(dict.fromkeys(k for d in rows for k in d))
    with open(out / "features.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for d in rows:
            wr.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in d.items()})
    have = [r["sha256"] for r in imgs if emb_file(r["sha256"])]
    arr = np.stack([np.load(emb_file(s)) for s in have])
    np.savez(out / "clip.npz", sha256=np.array(have), tight=arr[:, 0], wide=arr[:, 1])
    c = images_on_c_drive()
    write_json(out / "features_summary.json", {"finished_at": now_iso(), "images": len(rows),
                                               "faces": sum(d["face"] for d in rows), "clip": len(have),
                                               "c_drive_images": c})
    print(f"{now_iso()} 完成：{len(rows)} 張（有臉 {sum(d['face'] for d in rows)}）；CLIP {len(have)}；C 槽圖片 {c}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["table", "features"])
    ap.add_argument("--limit", type=int, help="features：只算前 n 張（測試用）")
    args = ap.parse_args()
    cfg = load_cfg()
    {"table": do_table, "features": do_features}[args.mode](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
