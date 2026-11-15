"""v0.1 資料集組成分析＋v0.2 候選池清單（qc 環境，CPU InsightFace；只讀取既有圖片與結果檔，不生成、不訓練、不用 GPU）。
只描述數據，不做判定。輸出一律在 L:\\LumenData\\analysis\\（縮圖也在 L:；C 槽不寫任何圖片）。

模式：
    features  v0.1 資料集 45 張＋所有標過「是」的圖：InsightFace（同 scoring.FaceScorer）重新量測
              對 Ref1 相似度、估計年齡、yaw／pitch、眼睛長寬比（106 點）；臉部與眼部縮圖 → _features\\（可續跑）
    v01       v0.1 資料集組成：v01_composition\\composition.csv、contact_sheet.html（依表情分組）、summary.json／summary.md
              目視表情讀 v01_composition\\expr_visual.json（Claude 目視；不確定標「?」）
    pool      v0.2 候選池：v02_pool\\pool_labels.csv（一個「是」標記一列）、pool_images.csv（像素去重後一張一列）、
              summary.json／summary.md
    eyes      眼睛長寬比排序的縮圖頁（兩份清單的聯集）：eyes\\eyes_sorted.html（門檻由 Jacky 決定，本程式不分類）

用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\pool_analysis.py <mode>
"""
import argparse
import csv
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, note_flags, now_iso, read_json, write_json  # noqa: E402

L = Path(r"L:\LumenData")
OUT = L / "analysis"
FEAT = OUT / "_features"
R = L / "characters" / "luna" / "runs"
E = L / "experiments"
V01 = R / "20261026_v01full001"
JUDGE_LABELS = L / "judge" / "v3" / "labels.csv"
M6 = {"m6_base_run001": E / "m6_base" / "20261105_run001", "m6_base_run002": E / "m6_base" / "20261108_run002"}

# 106 點：左眼 33～42、右眼 87～96（34／38、88／92 為瞳孔中心；Ref1 實測確認）
EYE = {"l": {"corners": (35, 39), "upper": (40, 41, 42), "lower": (33, 36, 37)},
       "r": {"corners": (89, 93), "upper": (94, 95, 96), "lower": (87, 90, 91)}}
FACE_EXPAND, FACE_SIZE = 0.35, 224

# 生成器／LoRA／參考圖／後處理類型（依評審資料表的 type 與條件；如實標示）
GEN = {"flux3_ref_edit": ("FLUX 3 Klein Distilled", "無", "有"),
       "flux2_ref_edit": ("FLUX.2", "無", "有"),
       "qwen_edit": ("Qwen 編輯", "無", "有（Ref1）"),
       "qwen_young_edit": ("Qwen 編輯", "無", "有（Ref1）"),
       "postproc": ("後處理", "無", "有（Ref1）"),
       "postproc_young_edit": ("後處理", "無", "有（Ref1）"),
       "lora_eval_v0": ("FLUX 3 Klein Distilled", "v0", "無"),
       "lora_eval_v01": ("FLUX 3 Klein Distilled", "v0.1", "無"),
       "lora_eval_v01_base": ("FLUX 3 Klein Base", "v0.1", "無"),
       "no_lora": ("FLUX 3 Klein Distilled", "無", "無")}
POST = {("v01_frontfix_run001", "O"): "無", ("v01_frontfix_run001", "W"): "W 變形",
        ("v01_frontfix_run001", "Y"): "Qwen 年輕化編輯", ("v01_frontfix_run001", "WY"): "W 變形＋Qwen 年輕化編輯",
        ("v01_skinfix_run002", "O"): "無", ("v01_skinfix_run002", "D65"): "skinfix D65",
        ("v01_skinfix_run002", "D90"): "skinfix D90", ("v01_skinfix_run002", "W4D65"): "W 變形＋skinfix D65",
        ("v01_skinfix_run002", "W4D90"): "W 變形＋skinfix D90"}
ANGLE_ZH = {"front": "正面", "three-quarter left": "3/4 左", "three-quarter right": "3/4 右", "looking down": "低頭",
            "profile": "側臉", "over shoulder": "回眸", "three_quarter": "3/4（未分左右）", "down": "低頭",
            "over_shoulder": "回眸", "hard": "困難條件"}
KLEIN = ("FLUX 3 Klein Distilled", "FLUX 3 Klein Base")
SELECT_CFG = Path(__file__).resolve().parents[2] / "configs" / "v02_dataset" / "select.yaml"
EYE_OPEN = {"min": None, "source": None}


def set_eye_open(args):
    """睜眼門檻：--eye-open-min 優先；否則讀 configs\\v02_dataset\\select.yaml 的 eyes.open_min；都沒有就不輸出睜眼欄。"""
    if getattr(args, "eye_open_min", None) is not None:
        EYE_OPEN.update(min=args.eye_open_min, source="指令參數 --eye-open-min")
    elif SELECT_CFG.exists():
        import yaml
        v = (yaml.safe_load(SELECT_CFG.read_text(encoding="utf-8")) or {}).get("eyes", {}).get("open_min")
        if v is not None:
            EYE_OPEN.update(min=float(v), source=str(SELECT_CFG))


def eye_open(ear):
    if EYE_OPEN["min"] is None or ear is None:
        return ""
    return "是" if ear >= EYE_OPEN["min"] else "否"


def sha256_pixels(p):
    from PIL import Image
    with open(p, "rb") as fh:
        im = Image.open(fh).convert("RGB")
        return hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()


def eye_ratio(lm, side):
    """眼睛長寬比：上、下眼瞼各 3 點到眼角連線的平均垂直距離之和 ÷ 眼角距離（只記錄數值）。"""
    e = EYE[side]
    a, b = lm[e["corners"][0]], lm[e["corners"][1]]
    v = b - a
    w = float(np.hypot(*v))
    if w < 1e-6:
        return None
    def dist(i):
        p = lm[i] - a
        return abs(float(v[0] * p[1] - v[1] * p[0])) / w
    return round((np.mean([dist(i) for i in e["upper"]]) + np.mean([dist(i) for i in e["lower"]])) / w, 4)


def crop(img_rgb, box, size):
    from PIL import Image
    x1, y1, x2, y2 = box
    return img_rgb.crop((round(x1), round(y1), round(x2), round(y2))).resize(size, Image.LANCZOS)


# ---- 清單 ----

def v01_items():
    m = read_json(V01 / "eval" / "dataset_merge.json", None)
    out = []
    for name, f in m["files"].items():
        out.append({"name": name, "path": f["files"][".png"]["file"], "merge": f, "in_copies": name in m["copies"]})
    want = m["settings"]["expect"]["total"]
    if len(out) != want or len(out) != m["total"]:
        sys.exit(f"dataset_merge.json 有 {len(out)} 張 ≠ expect {want}")
    return out, m


def judge_rows():
    return list(csv.DictReader(open(JUDGE_LABELS, encoding="utf-8")))


def m6_rows():
    """m6_base run001／run002 的盲測（D、B、B'）：一個標記一列，欄位同評審資料表的子集。"""
    rows = []
    for src, rd in M6.items():
        key = read_json(rd / "eval" / "blind_key.json", None)["key"]
        res = read_json(rd / "eval" / "blind" / "results.json", None)["results"]
        for bid, k in key.items():
            g = res.get(bid) or {}
            f = note_flags(g.get("note"))
            rows.append({"source": src, "blind_id": bid, "image_id": k["image_id"], "path": k["file"],
                         "condition": k["condition"], "angle_raw": k.get("angle") or "", "facing": k.get("facing") or "",
                         "expression": k.get("expression") or "", "label": g.get("label") if k.get("face_detected", True) else "no_face",
                         "note": (g.get("note") or "").strip(), "old": int(f["old"]), "lines": int(f["lines"]),
                         "same": int(f["same"]), "too_young": int(bool(g.get("too_young"))),
                         "_rec_sim": k.get("sim_ref1"), "_rec_age": k.get("est_age"),
                         "_gate_pass": k.get("gate_pass"), "_reasons": k.get("reasons") or []})
    return rows


def pool_paths():
    """所有標過「是」的圖（評審資料表 v3 ＋ m6_base）。"""
    ps = {r["path"] for r in judge_rows() if r["label"] == "yes"}
    ps |= {r["path"] for r in m6_rows() if r["label"] == "yes"}
    return sorted(ps)


# ---- features ----

def do_features(args):
    from PIL import Image
    import cv2
    from scoring import FaceScorer, face_metrics, main_face, read_image
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / "face").mkdir(exist_ok=True)
    (FEAT / "eye").mkdir(exist_ok=True)
    cache_p = FEAT / "features.json"
    cache = read_json(cache_p, {})
    paths = sorted({it["path"] for it in v01_items()[0]} | set(pool_paths()))
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"找不到 {len(missing)} 張圖：{missing[:5]}")
    for v in cache.values():   # 同像素的其他路徑：去重
        if "other_paths" in v:
            v["other_paths"] = sorted(set(v["other_paths"]) - {v["path"]})
    by_path = {p: k for k, v in cache.items() for p in [v["path"]] + v.get("other_paths", [])}
    todo = [p for p in paths if p not in by_path]
    print(f"共 {len(paths)} 個路徑；已有 {len(paths) - len(todo)}；待算 {len(todo)}", flush=True)
    if not todo:
        write_json(cache_p, cache)
        return
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    ref1 = sc.refs["ref1.png"]["emb"]
    for i, p in enumerate(todo, 1):
        sha = sha256_pixels(p)
        if sha in cache:   # 同像素、不同路徑：沿用
            cache[sha].setdefault("other_paths", []).append(p)
            by_path[p] = sha
            continue
        img = read_image(p)
        faces = sc.app.get(img)
        f = main_face([x for x in faces if x.det_score >= sc.min_det * 0.5])
        d = {"path": p, "face": f is not None, "n_faces": len(faces)}
        if f is not None:
            m = face_metrics(f, img)
            lm = f.landmark_2d_106.astype(np.float64)
            el, er = eye_ratio(lm, "l"), eye_ratio(lm, "r")
            d.update({"sim_ref1": round(float(f.normed_embedding @ ref1), 4), "est_age": m["age"], "yaw": m["yaw"],
                      "pitch": m["pitch"], "det_score": m["det_score"], "bbox": m["bbox"],
                      "ear_l": el, "ear_r": er,
                      "ear_mean": round((el + er) / 2, 4) if el is not None and er is not None else None})
            rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            x1, y1, x2, y2 = m["bbox"]
            cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * (1 + FACE_EXPAND) / 2
            crop(rgb, (cx - half, cy - half, cx + half, cy + half), (FACE_SIZE, FACE_SIZE)).save(FEAT / "face" / f"{sha[:16]}.jpg", quality=90)
            pts = lm[list(range(33, 43)) + list(range(87, 97))]
            ex1, ey1 = pts.min(0)
            ex2, ey2 = pts.max(0)
            ew = ex2 - ex1
            ecx, ecy = (ex1 + ex2) / 2, (ey1 + ey2) / 2
            hw, hh = ew * 0.65, ew * 0.65 / 3
            crop(rgb, (ecx - hw, ecy - hh, ecx + hw, ecy + hh), (360, 120)).save(FEAT / "eye" / f"{sha[:16]}.jpg", quality=90)
        cache[sha] = d
        by_path[p] = sha
        if i % 25 == 0 or i == len(todo):
            write_json(cache_p, cache)
            print(f"{i}/{len(todo)}", flush=True)
    write_json(cache_p, cache)


def feat_index():
    cache = read_json(FEAT / "features.json", None)
    if cache is None:
        sys.exit("缺少 _features\\features.json（先 features）")
    idx = {}
    for sha, d in cache.items():
        for p in [d["path"]] + d.get("other_paths", []):
            idx[p] = (sha, d)
    return idx


def fmt(v, nd=3):
    return "" if v is None or v == "" else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def mean(xs):
    xs = [x for x in xs if x is not None and x != ""]
    return round(float(np.mean(xs)), 3) if xs else None


# ---- v0.1 資料集組成 ----

def do_v01(args):
    items, merge = v01_items()
    fi = feat_index()
    od = OUT / "v01_composition"
    od.mkdir(parents=True, exist_ok=True)
    ev = read_json(od / "expr_visual.json", {}).get("labels", {})
    shots, gates = {}, {}
    rows = []
    for it in items:
        f = it["merge"]
        run = f["source_run"]
        if run not in shots:
            shots[run] = {r["shot_item"]: r for r in csv.DictReader(open(R / run / "plan" / "shot_list.csv", encoding="utf-8"))}
            gates[run] = read_json(R / run / "eval" / "gate_scores.json", {})
        g = gates[run][f["source_id"]]
        s = shots[run][g["shot_item"]]
        sha, d = fi[it["path"]]
        fl = note_flags(f.get("blind_note"))
        rows.append({"name": it["name"], "source": "v0" if run == "20261021_v0full001" else "v0.1", "source_run": run,
                     "source_id": f["source_id"], "generator": "FLUX 3 Klein Distilled（Ref1／ref1_flip＋Ref2 編輯）",
                     "references": s["references"],
                     "expr_visual": ev.get(it["name"], ""), "expr_prompt": s["expression"],
                     "ear_l": d.get("ear_l"), "ear_r": d.get("ear_r"), "ear_mean": d.get("ear_mean"),
                     "eye_open": eye_open(d.get("ear_mean")),
                     "angle": f["angle"], "angle_zh": ANGLE_ZH.get(f["angle"], f["angle"]), "facing": s["facing"],
                     "yaw_gate": g["face"]["yaw"], "pitch_gate": g["face"]["pitch"], "yaw_remeasured": d.get("yaw"),
                     "scene": s["scene"], "lighting": s["lighting"], "framing": s["framing"], "outfit": s["outfit"],
                     "makeup": s["makeup"],
                     "sim_ref1": f["similarity"], "est_age": f["est_age"],
                     "sim_ref1_remeasured": d.get("sim_ref1"), "est_age_remeasured": d.get("est_age"),
                     "blind_label": f["blind_label"], "blind_note": f.get("blind_note") or "",
                     "old": int(fl["old"]), "lines": int(fl["lines"]),
                     "pose_copy": "+".join(f.get("pose_copy") or []), "copy_quota_slot": "是" if f.get("pose_copy") else "否",
                     "in_merge_copies": "是" if it["in_copies"] else "否",
                     "pixel_sha256": sha, "file": it["path"], "thumb": f"../_features/face/{sha[:16]}.jpg"})
    cols = [c for c in rows[0] if c != "thumb"]
    with open(od / "composition.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    # 摘要
    n = len(rows)
    order = ["大笑露齒", "閉嘴笑", "淺笑", "calm", "?", ""]
    def grp(key):
        out = {}
        for e in sorted({r[key] for r in rows}, key=lambda x: order.index(x) if x in order else 99):
            rs = [r for r in rows if r[key] == e]
            out[e or "（未標）"] = {"n": len(rs), "share": round(len(rs) / n, 4), "old": sum(r["old"] for r in rs),
                                   "old_rate": round(sum(r["old"] for r in rs) / len(rs), 4),
                                   "lines": sum(r["lines"] for r in rs), "est_age_mean": mean([r["est_age"] for r in rs]),
                                   "sim_ref1_mean": mean([r["sim_ref1"] for r in rs]),
                                   "ear_mean": mean([r["ear_mean"] for r in rs])}
        return out
    angles = ["front", "three-quarter left", "three-quarter right", "looking down", "profile"]
    def cross(key):
        exprs = list(grp(key).keys())
        return {ANGLE_ZH[a]: {e: sum(1 for r in rows if r["angle"] == a and (r[key] or "（未標）") == e) for e in exprs}
                for a in angles}
    summ = {"made_at": now_iso(), "n": n, "expr_visual_source": "Claude 目視（expr_visual.json）；不確定標「?」",
            "by_expr_visual": grp("expr_visual"), "by_expr_prompt": grp("expr_prompt"),
            "angle_x_expr_visual": cross("expr_visual"), "angle_x_expr_prompt": cross("expr_prompt"),
            "visual_x_prompt": {pv: dict(Counter(r["expr_visual"] or "（未標）" for r in rows if r["expr_prompt"] == pv))
                                for pv in sorted({r["expr_prompt"] for r in rows})},
            "by_source": dict(Counter(r["source"] for r in rows)), "by_angle": dict(Counter(r["angle_zh"] for r in rows)),
            "blind_label": dict(Counter(r["blind_label"] for r in rows)),
            "old_total": sum(r["old"] for r in rows), "lines_total": sum(r["lines"] for r in rows),
            "copy_quota_slot": sum(r["copy_quota_slot"] == "是" for r in rows),
            "in_merge_copies": sum(r["in_merge_copies"] == "是" for r in rows),
            "by_scene": dict(Counter(r["scene"] for r in rows)), "by_lighting": dict(Counter(r["lighting"] for r in rows)),
            "by_framing": dict(Counter(r["framing"] for r in rows)),
            "est_age": {"mean": mean([r["est_age"] for r in rows]), "min": min(r["est_age"] for r in rows),
                        "max": max(r["est_age"] for r in rows)},
            "sim_ref1_mean": mean([r["sim_ref1"] for r in rows]),
            "eye_open_min": EYE_OPEN["min"], "eye_open_source": EYE_OPEN["source"],
            "eye_closed": sum(r["eye_open"] == "否" for r in rows),
            "eye_closed_items": [r["name"] for r in rows if r["eye_open"] == "否"]}
    write_json(od / "summary.json", summ)
    md = summary_md_v01(summ)
    (od / "summary.md").write_text(md, encoding="utf-8")
    sheet_v01(rows, od, order)
    print(md)


def table_md(d, cols, first="表情"):
    head = f"| {first} | " + " | ".join(c[1] for c in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    for k, v in d.items():
        lines.append(f"| {k} | " + " | ".join(fmt(v.get(c[0])) for c in cols) + " |")
    return lines


def cross_md(d, first="角度"):
    exprs = list(next(iter(d.values())).keys())
    lines = [f"| {first} | " + " | ".join(exprs) + " | 合計 |", "|" + "---|" * (len(exprs) + 2)]
    for a, v in d.items():
        lines.append(f"| {a} | " + " | ".join(str(v[e]) for e in exprs) + f" | {sum(v.values())} |")
    tot = {e: sum(v[e] for v in d.values()) for e in exprs}
    lines.append("| 合計 | " + " | ".join(str(tot[e]) for e in exprs) + f" | {sum(tot.values())} |")
    return lines


def summary_md_v01(s):
    cols = [("n", "張數"), ("share", "占比"), ("old", "old"), ("old_rate", "old 比例"), ("lines", "紋路"),
            ("est_age_mean", "平均估計年齡"), ("sim_ref1_mean", "平均對 Ref1"), ("ear_mean", "平均眼睛長寬比")]
    L_ = [f"# v0.1 資料集組成（{s['n']} 張；只描述數據）", "", f"產生：{s['made_at']}", "",
          f"- 目視表情：{s['expr_visual_source']}", f"- 來源：{s['by_source']}；角度：{s['by_angle']}",
          f"- 盲測標記（入選時的資料集盲測）：{s['blind_label']}；old {s['old_total']}、紋路 {s['lines_total']}",
          f"- copy_quota 名額（pose_copy 非空）：{s['copy_quota_slot']}；dataset_merge 的 copies：{s['in_merge_copies']}",
          f"- 估計年齡（關卡值）：平均 {s['est_age']['mean']}、最小 {s['est_age']['min']}、最大 {s['est_age']['max']}；"
          f"對 Ref1 平均 {s['sim_ref1_mean']}",
          f"- 閉眼（眼睛長寬比 < {s['eye_open_min']}；{s['eye_open_source']}）：{s['eye_closed']} 張 {s['eye_closed_items']}", "",
          "## 依目視表情", ""] + table_md(s["by_expr_visual"], cols) + ["", "## 依 prompt 指定的表情", ""] + \
        table_md(s["by_expr_prompt"], cols) + ["", "## 角度 × 目視表情", ""] + cross_md(s["angle_x_expr_visual"]) + \
        ["", "## 角度 × prompt 表情", ""] + cross_md(s["angle_x_expr_prompt"]) + \
        ["", "## prompt 表情 → 目視表情", ""] + [f"- {k}：{v}" for k, v in s["visual_x_prompt"].items()] + \
        ["", f"- 場景：{s['by_scene']}", f"- 光線：{s['by_lighting']}", f"- 構圖：{s['by_framing']}"]
    return "\n".join(L_) + "\n"


CSS = """<style>
:root{--bg:#fafafa;--fg:#222;--card:#fff;--mut:#666;--bd:#ddd}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--card:#222;--mut:#aaa;--bd:#444}}
body{background:var(--bg);color:var(--fg);font:13px/1.4 system-ui,sans-serif;margin:16px}
h2{margin:24px 0 8px}.grid{display:flex;flex-wrap:wrap;gap:10px}
.c{background:var(--card);border:1px solid var(--bd);border-radius:6px;padding:6px;width:236px}
.c img{display:block;width:224px;height:auto;border-radius:4px}.c .e{width:224px}
.m{color:var(--mut);font-size:12px;white-space:pre-line}.b{font-weight:600}
</style>"""


def sheet_v01(rows, od, order):
    groups = defaultdict(list)
    for r in rows:
        groups[r["expr_visual"] or "（未標）"].append(r)
    keys = sorted(groups, key=lambda x: order.index(x) if x in order else 99)
    H = ["<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         "<title>v0.1 資料集表情</title>", CSS, "</head><body>",
         f"<h1>v0.1 資料集 {len(rows)} 張：依目視表情分組</h1><p class='m'>目視表情為 Claude 判斷（不確定標「?」），供抽查；只描述數據。</p>"]
    for k in keys:
        H.append(f"<h2>{html.escape(k)}（{len(groups[k])}）</h2><div class='grid'>")
        for r in sorted(groups[k], key=lambda r: (r["angle"], r["name"])):
            sha = r["pixel_sha256"][:16]
            meta = (f"{r['name']}（{r['source']}）\nprompt 表情：{r['expr_prompt']}\n眼睛長寬比 L {fmt(r['ear_l'])} R {fmt(r['ear_r'])} 平均 {fmt(r['ear_mean'])}\n"
                    f"{r['angle_zh']}｜yaw {r['yaw_gate']}（重測 {r['yaw_remeasured']}）\n{r['scene']}｜{r['lighting']}｜{r['framing']}\n{r['outfit']}\n"
                    f"對 Ref1 {r['sim_ref1']}｜估計年齡 {r['est_age']}\n盲測 {r['blind_label']}{('｜備註 ' + r['blind_note']) if r['blind_note'] else ''}\n"
                    f"copy_quota：{r['copy_quota_slot']}")
            H.append(f"<div class='c'><img loading='lazy' src='{r['thumb']}' alt=''><img class='e' loading='lazy' src='../_features/eye/{sha}.jpg' alt=''>"
                     f"<div class='m'>{html.escape(meta)}</div></div>")
        H.append("</div>")
    H.append("</body></html>")
    (od / "contact_sheet.html").write_text("\n".join(H), encoding="utf-8")


# ---- v0.2 候選池 ----

def gate_lookup():
    """原本記錄的關卡結果（只讀）：(source, image_id, condition) → (通過與否, 原因, 關卡版本)。沒有紀錄回 None。"""
    cache = {}

    def get(src, iid, key_row):
        if src in ("v0_pilot001", "v0_full001", "v01_full001"):
            run = {"v0_pilot001": "20261021_v0pilot001", "v0_full001": "20261021_v0full001", "v01_full001": "20261026_v01full001"}[src]
            if run not in cache:
                cache[run] = read_json(R / run / "eval" / "gate_scores.json", {})
            g = cache[run].get(iid)
            if not g:
                return None
            st = g.get("status")
            return ({"selected": "通過", "rejected": "未通過", "pending": "待定"}.get(st, st), g.get("reasons") or [],
                    f"s3_gate（{run} 的設定快照）")
        if src in ("m5_front_run001", "v01_front_run001"):
            d = {"m5_front_run001": E / "m5_front/20261023_run001", "v01_front_run001": E / "v01_front/20261025_run001"}[src]
            if src not in cache:
                cache[src] = read_json(d / "eval" / "scores.json", {}).get("images", {})
            g = cache[src].get(iid)
            if not g or "gate_pass" not in g:
                return None
            return ("通過" if g["gate_pass"] else "未通過", g.get("reasons") or [], f"{src} 的關卡（scores.json）")
        if src in ("v0_eval", "v01_pilot_eval", "v01_age2x2", "v01_basestr"):
            run = "20261021_v0full001" if src == "v0_eval" else "20261026_v01full001"
            sets = {"v0_eval": ["v0eval"], "v01_pilot_eval": ["pilot_eval", "pilot_eval_base"]}.get(src)
            if sets is None:
                sets = [key_row.get("set")] if key_row.get("set") else []
            for s in sets:
                ck = (run, s)
                if ck not in cache:
                    cache[ck] = read_json(R / run / "eval" / s / "summary.json", {}).get("images", {})
                im = cache[ck]
                g = im.get(iid) if isinstance(im, dict) else next((x for x in im if x.get("image_id") == iid), None)
                if g and "gate_pass" in g:
                    return ("通過" if g["gate_pass"] else "未通過", g.get("reasons") or [], f"eval_lora 評估關卡（eval\\{s}）")
            return None
        return None
    return get


def eval_keys():
    """eval 類來源的 blind_key（取 set 欄位，用於找關卡紀錄）。"""
    out = {}
    for src, d in (("v01_age2x2", V01 / "eval" / "age2x2"), ("v01_basestr", V01 / "eval" / "basestr")):
        for k in read_json(d / "blind_key.json", {"key": {}})["key"].values():
            out[(src, k["image_id"])] = k
    return out


def do_pool(args):
    fi = feat_index()
    od = OUT / "v02_pool"
    od.mkdir(parents=True, exist_ok=True)
    gl, ek = gate_lookup(), eval_keys()
    ev = read_json(od / "expr_visual.json", {}).get("labels", {})   # 目視表情（Claude；只涵蓋部分圖）
    jr = judge_rows()
    all_labels = []
    for r in jr:
        gen, lora, refs = GEN.get(r["type"], (r["type"], "?", "?"))
        post = POST.get((r["source"], r["condition"]), "無")
        if r["type"] in ("postproc", "postproc_young_edit", "qwen_young_edit") and post == "無":
            post = r["type"]
        gate = gl(r["source"], r["image_id"], ek.get((r["source"], r["image_id"]), {}))
        all_labels.append({**{k: r[k] for k in ("source", "blind_id", "image_id", "path", "condition", "angle_raw",
                                                 "expression", "label", "note", "old", "lines", "same", "too_young")},
                           "angle": r["angle"], "generator": gen, "lora": lora, "references": refs, "postproc": post,
                           "gate": gate})
    for r in m6_rows():
        gen = "FLUX 3 Klein Distilled" if r["condition"] == "D" else "FLUX 3 Klein Base"
        gate = (("通過" if r["_gate_pass"] else "未通過"), r["_reasons"], f"s3_gate（v0.1 設定；{r['source']} 每條件 24 張）") \
            if r["_gate_pass"] is not None else None
        cond = "B'" if r["condition"] == "Bp" else r["condition"]
        all_labels.append({**{k: r[k] for k in ("source", "blind_id", "image_id", "path", "angle_raw", "expression",
                                                 "label", "note", "old", "lines", "same", "too_young")},
                           "condition": cond, "angle": r["angle_raw"], "generator": gen, "lora": "無",
                           "references": "有", "postproc": "無", "gate": gate, "_rec_sim": r["_rec_sim"],
                           "_rec_age": r["_rec_age"]})
    for r in all_labels:
        sha, d = fi.get(r["path"], (None, None)) if r["label"] == "yes" else (None, None)
        r["_sha"], r["_feat"] = sha, d
    yes = [r for r in all_labels if r["label"] == "yes"]
    if any(r["_sha"] is None for r in yes):
        sys.exit("有「是」的圖沒有特徵（先 features）")
    shas = {r["_sha"] for r in yes}
    # 同一張圖（像素相同）的所有標記，包含不是「是」的（只在已算過特徵的路徑中比對）
    for r in all_labels:
        if r["_sha"] is None and r["path"] in fi:
            r["_sha"], r["_feat"] = fi[r["path"]]
    gid = {s: f"p{i:03d}" for i, s in enumerate(sorted(shas, key=lambda s: min(r["source"] + r["image_id"] for r in yes if r["_sha"] == s)))}
    by_img = defaultdict(list)
    for r in all_labels:
        if r["_sha"] in shas:
            by_img[r["_sha"]].append(r)

    def angle_zh(r):
        a = r["angle_raw"] or r["angle"]
        return ANGLE_ZH.get(a, ANGLE_ZH.get(r["angle"], a))

    lab_rows = []
    for r in yes:
        d = r["_feat"]
        g = r["gate"]
        lab_rows.append({"pixel_group": gid[r["_sha"]], "source": r["source"], "condition": r["condition"],
                         "image_id": r["image_id"], "blind_id": r["blind_id"], "generator": r["generator"],
                         "lora": r["lora"], "references": r["references"], "postproc": r["postproc"],
                         "angle": angle_zh(r), "angle_raw": r["angle_raw"], "expression": r["expression"],
                         "ear_l": d.get("ear_l"), "ear_r": d.get("ear_r"), "ear_mean": d.get("ear_mean"),
                         "eye_open": eye_open(d.get("ear_mean")), "expr_visual": ev.get(r["_sha"], {}).get("expr", ""),
                         "yaw": d.get("yaw"), "pitch": d.get("pitch"),
                         "sim_ref1": d.get("sim_ref1"), "est_age": d.get("est_age"),
                         "gate": g[0] if g else "無紀錄", "gate_reasons": "+".join(g[1]) if g else "",
                         "gate_version": g[2] if g else "無紀錄",
                         "note": r["note"], "old": r["old"], "lines": r["lines"], "same": r["same"], "too_young": r["too_young"],
                         "path": r["path"], "pixel_sha256": r["_sha"]})
    cols = list(lab_rows[0])
    with open(od / "pool_labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(lab_rows, key=lambda r: (r["pixel_group"], r["source"])))
    img_rows = []
    for s, rs in by_img.items():
        ys = [r for r in rs if r["label"] == "yes"]
        d = ys[0]["_feat"]
        gates = sorted({(r["gate"][0] if r["gate"] else "無紀錄") for r in ys})
        reasons = sorted({x for r in ys if r["gate"] for x in r["gate"][1]})
        gens = sorted({r["generator"] for r in ys})
        img_rows.append({"pixel_group": gid[s], "sources": "；".join(sorted({f"{r['source']}:{r['condition']}:{r['image_id']}" for r in ys})),
                         "generator": "／".join(gens), "lora": "／".join(sorted({r["lora"] for r in ys})),
                         "references": "／".join(sorted({r["references"] for r in ys})),
                         "postproc": "／".join(sorted({r["postproc"] for r in ys})),
                         "angle": "／".join(sorted({angle_zh(r) for r in ys})),
                         "expression": "／".join(sorted({r["expression"] for r in ys})),
                         "ear_l": d.get("ear_l"), "ear_r": d.get("ear_r"), "ear_mean": d.get("ear_mean"),
                         "eye_open": eye_open(d.get("ear_mean")), "expr_visual": ev.get(s, {}).get("expr", ""),
                         "yaw": d.get("yaw"), "pitch": d.get("pitch"), "sim_ref1": d.get("sim_ref1"), "est_age": d.get("est_age"),
                         "gate": "／".join(gates), "gate_reasons": "+".join(reasons),
                         "gate_versions": "；".join(sorted({r["gate"][2] for r in ys if r["gate"]})) or "無紀錄",
                         "n_labels": len(rs), "n_yes": len(ys), "n_no": sum(r["label"] == "no" for r in rs),
                         "n_unsure": sum(r["label"] == "unsure" for r in rs),
                         "old_any": int(any(r["old"] for r in rs)), "lines_any": int(any(r["lines"] for r in rs)),
                         "too_young_any": int(any(r["too_young"] for r in rs)),
                         "path": d["path"], "pixel_sha256": s})
    img_rows.sort(key=lambda r: r["pixel_group"])
    with open(od / "pool_images.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(img_rows[0]))
        w.writeheader()
        w.writerows(img_rows)
    summ = pool_summary(img_rows, lab_rows)
    write_json(od / "summary.json", summ)
    md = pool_md(summ)
    (od / "summary.md").write_text(md, encoding="utf-8")
    print(md)


def pool_summary(imgs, labs):
    def is_klein(r):
        return r["generator"] in KLEIN
    out = {"made_at": now_iso(), "yes_labels": len(labs), "images_pixel_dedup": len(imgs),
           "unit": "張數 = 像素去重後的圖（同一張圖在多個場次被標「是」只算一次）",
           "by_generator": dict(Counter(r["generator"] for r in imgs)),
           "by_source_labels": dict(sorted(Counter(r["source"] for r in labs).items()))}
    for part, sel in (("klein", [r for r in imgs if is_klein(r)]), ("other", [r for r in imgs if not is_klein(r)])):
        gae = Counter((r["generator"], r["lora"], r["angle"], r["expression"]) for r in sel)
        out[f"{part}_gen_lora_angle_expr"] = [{"generator": k[0], "lora": k[1], "angle": k[2], "expression": k[3], "n": v}
                                              for k, v in sorted(gae.items())]
        out[f"{part}_gen_x_angle"] = {g: dict(Counter(r["angle"] for r in sel if r["generator"] == g))
                                      for g in sorted({r["generator"] for r in sel})}
        out[f"{part}_gen_x_expr"] = {g: dict(Counter(r["expression"] for r in sel if r["generator"] == g))
                                     for g in sorted({r["generator"] for r in sel})}
        out[f"{part}_gate"] = dict(Counter(r["gate"] for r in sel))
        rej = [r for r in sel if "未通過" in r["gate"]]
        out[f"{part}_rejected_reasons"] = dict(Counter(x for r in rej for x in r["gate_reasons"].split("+") if x).most_common())
        out[f"{part}_rejected_reasons_by_gen_angle"] = {
            f"{g}｜{a}": dict(Counter(x for r in rej if r["generator"] == g and r["angle"] == a
                                     for x in r["gate_reasons"].split("+") if x).most_common())
            for g, a in sorted({(r["generator"], r["angle"]) for r in rej})}
        out[f"{part}_rejected_n"] = len(rej)
        out[f"{part}_sim_age"] = {g: {"n": sum(r["generator"] == g for r in sel),
                                      "sim_ref1_mean": mean([r["sim_ref1"] for r in sel if r["generator"] == g]),
                                      "est_age_mean": mean([r["est_age"] for r in sel if r["generator"] == g]),
                                      "ear_mean": mean([r["ear_mean"] for r in sel if r["generator"] == g])}
                                  for g in sorted({r["generator"] for r in sel})}
    out["eye_open_min"], out["eye_open_source"] = EYE_OPEN["min"], EYE_OPEN["source"]
    out["eye_closed_by_generator"] = {g: sum(r["eye_open"] == "否" for r in imgs if r["generator"] == g)
                                      for g in sorted({r["generator"] for r in imgs})}
    out["gate_versions"] = dict(Counter(r["gate_version"] for r in labs))
    out["multi_label_images"] = sum(r["n_labels"] > 1 for r in imgs)
    out["yes_and_no_same_image"] = sum(r["n_yes"] > 0 and r["n_no"] > 0 for r in imgs)
    return out


def pool_md(s):
    L_ = [f"# v0.2 候選池清單（只描述數據）", "", f"產生：{s['made_at']}", "",
          f"- 「是」標記 {s['yes_labels']} 筆；像素去重後 {s['images_pixel_dedup']} 張（{s['unit']}）",
          f"- 生成器：{s['by_generator']}",
          f"- 同一張圖有多個標記：{s['multi_label_images']} 張；同一張圖既有「是」也有「不是」：{s['yes_and_no_same_image']} 張",
          f"- 閉眼（眼睛長寬比 < {s['eye_open_min']}；{s['eye_open_source']}）依生成器：{s['eye_closed_by_generator']}",
          f"- 關卡版本（「是」標記）：{s['gate_versions']}", ""]
    for part, title in (("klein", "FLUX 3 Klein（Distilled／Base）"), ("other", "其他生成器（FLUX.2／Qwen 編輯／後處理）")):
        L_ += [f"## {title}", "", "### 生成器 × LoRA × 角度 × 表情", "", "| 生成器 | LoRA | 角度 | 表情 | 張數 |", "|---|---|---|---|---|"]
        L_ += [f"| {r['generator']} | {r['lora']} | {r['angle']} | {r['expression']} | {r['n']} |" for r in s[f"{part}_gen_lora_angle_expr"]]
        L_ += ["", f"- 生成器 × 角度：{s[f'{part}_gen_x_angle']}", f"- 生成器 × 表情：{s[f'{part}_gen_x_expr']}",
               f"- 對 Ref1／估計年齡／眼睛長寬比（平均）：{s[f'{part}_sim_age']}",
               f"- 關卡：{s[f'{part}_gate']}", "",
               f"### 未通過關卡的「是」（{s[f'{part}_rejected_n']} 張）各原因張數（一張可有多個原因）", "",
               f"- 全部：{s[f'{part}_rejected_reasons']}"]
        L_ += [f"- {k}：{v}" for k, v in s[f"{part}_rejected_reasons_by_gen_angle"].items()]
        L_ += [""]
    return "\n".join(L_) + "\n"


# ---- 眼睛長寬比排序頁 ----

def do_eyes(args):
    cache = read_json(FEAT / "features.json", None)
    v01p = {it["path"] for it in v01_items()[0]}
    poolp = set(pool_paths())
    od = OUT / "eyes"
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for sha, d in cache.items():
        ps = {d["path"], *d.get("other_paths", [])}
        if not d.get("face") or d.get("ear_mean") is None:
            continue
        rows.append((d["ear_mean"], sha, d, ("v0.1 資料集" if ps & v01p else "") + ("／" if ps & v01p and ps & poolp else "")
                     + ("候選池" if ps & poolp else "")))
    rows.sort(key=lambda x: x[0])
    H = ["<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         "<title>眼睛長寬比排序</title>", CSS, "</head><body>",
         f"<h1>眼睛長寬比（106 點）由小到大：{len(rows)} 張</h1>",
         "<p class='m'>數值 = 上、下眼瞼到眼角連線的平均垂直距離之和 ÷ 眼角距離；左右眼各算、取平均。側臉時遠側眼的特徵點可能不準（同時列 yaw）。"
         "只記錄數值，不分類；門檻由 Jacky 決定。序號可用來描述門檻位置。</p><div class='grid'>"]
    for i, (v, sha, d, mem) in enumerate(rows, 1):
        meta = f"#{i}　平均 {fmt(v)}（L {fmt(d.get('ear_l'))}／R {fmt(d.get('ear_r'))}）\nyaw {d.get('yaw')}｜{mem}\n{Path(d['path']).name}"
        H.append(f"<div class='c'><img loading='lazy' src='../_features/face/{sha[:16]}.jpg' alt=''>"
                 f"<img class='e' loading='lazy' src='../_features/eye/{sha[:16]}.jpg' alt=''><div class='m'>{html.escape(meta)}</div></div>")
    H.append("</div></body></html>")
    (od / "eyes_sorted.html").write_text("\n".join(H), encoding="utf-8")
    vals = [r[0] for r in rows]
    write_json(od / "eyes_summary.json", {"made_at": now_iso(), "n": len(rows), "n_no_face_or_no_value": len(cache) - len(rows),
                                          "percentiles": {str(p): round(float(np.percentile(vals, p)), 4) for p in (0, 5, 10, 25, 50, 75, 90, 100)}})
    print(f"eyes_sorted.html：{len(rows)} 張")


# ---- Klein Base 的「是」＋m6 calm 目視比例 ----

def dist(xs):
    xs = [x for x in xs if x is not None and x != ""]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(float(np.mean(xs)), 3), "median": round(float(np.median(xs)), 3),
            "min": round(float(min(xs)), 3), "max": round(float(max(xs)), 3)}


def do_base(args):
    od = OUT / "v02_pool"
    ev = read_json(od / "expr_visual.json", None)
    if ev is None:
        sys.exit("缺少 v02_pool\\expr_visual.json")
    ev = ev["labels"]
    imgs = list(csv.DictReader(open(od / "pool_images.csv", encoding="utf-8-sig")))
    base = [r for r in imgs if r["generator"] == "FLUX 3 Klein Base"]
    dist_ = [r for r in imgs if r["generator"] == "FLUX 3 Klein Distilled"]
    if any(r["pixel_sha256"] not in ev for r in base):
        sys.exit("有 Klein Base 的「是」沒有目視表情")
    exprs = ["大笑露齒", "閉嘴笑", "淺笑", "calm", "?"]
    angles = ["正面", "3/4 左", "3/4 右", "低頭", "側臉", "回眸"]
    fl = lambda r, k: float(r[k]) if r[k] != "" else None   # noqa: E731
    out = {"made_at": now_iso(), "n_base": len(base), "expr_source": "Claude 目視（v02_pool\\expr_visual.json；定義同 v0.1 組成分析）",
           "angle_x_expr": {a: {e: sum(1 for r in base if r["angle"] == a and ev[r["pixel_sha256"]]["expr"] == e) for e in exprs}
                            for a in angles},
           "by_lora": dict(Counter(r["lora"] for r in base)),
           "gate_by_angle": {}, "est_age": {**dist([fl(r, "est_age") for r in base]),
                                            "under_24": sum(fl(r, "est_age") < 24 for r in base)},
           "sim_ref1_by_angle": {}, "eye_open_min": EYE_OPEN["min"],
           "eye_closed": sum(r["eye_open"] == "否" for r in base),
           "eye_closed_items": [r["pixel_group"] for r in base if r["eye_open"] == "否"]}
    for a in angles:
        rs = [r for r in base if r["angle"] == a]
        out["gate_by_angle"][a] = {"n": len(rs), "通過": sum(r["gate"] == "通過" for r in rs),
                                   "未通過": sum(r["gate"] == "未通過" for r in rs), "無紀錄": sum(r["gate"] == "無紀錄" for r in rs),
                                   "其他": sum(r["gate"] not in ("通過", "未通過", "無紀錄") for r in rs),
                                   "未通過原因": dict(Counter(x for r in rs if r["gate"] == "未通過"
                                                         for x in r["gate_reasons"].split("+") if x).most_common())}
        out["sim_ref1_by_angle"][a] = {"Klein Base": dist([fl(r, "sim_ref1") for r in rs]),
                                       "Klein Distilled": dist([fl(r, "sim_ref1") for r in dist_ if r["angle"] == a])}
    out["sim_ref1_all"] = {"Klein Base": dist([fl(r, "sim_ref1") for r in base]),
                           "Klein Distilled": dist([fl(r, "sim_ref1") for r in dist_])}
    out["distilled_other_angles"] = dict(Counter(r["angle"] for r in dist_ if r["angle"] not in angles))
    # m6_base：prompt 指定 calm 的圖（不論盲測標記），目視為 calm 的比例；B 在 run001／run002 是同一批圖
    calm = {}
    for src, rd in M6.items():
        for k in read_json(rd / "eval" / "blind_key.json", None)["key"].values():
            if k.get("expression") == "calm":
                calm.setdefault(k["condition"], {})[k["image_id"]] = k["file"]
    fi = feat_index()
    sha_of = {}
    for c, d in calm.items():
        for iid, p in d.items():
            sha_of[(c, iid)] = fi[p][0] if p in fi else sha256_pixels(p)
    out["m6_prompt_calm"] = {}
    for c in ("D", "B", "Bp"):
        labs = {iid: ev.get(sha_of[(c, iid)], {}).get("expr") for iid in sorted(calm.get(c, {}))}
        if any(v is None for v in labs.values()):
            sys.exit(f"{c} 有 prompt calm 的圖沒有目視表情")
        cnt = Counter(labs.values())
        out["m6_prompt_calm"]["B'" if c == "Bp" else c] = {"n": len(labs), "visual": dict(cnt),
                                                             "calm_rate": round(cnt["calm"] / len(labs), 4), "items": labs}
    write_json(od / "base_report.json", out)
    md = base_md(out)
    (od / "base_report.md").write_text(md, encoding="utf-8")
    print(md)


def base_md(o):
    L_ = [f"# Klein Base 的「是」（{o['n_base']} 張）＋m6 calm 目視（只描述數據）", "", f"產生：{o['made_at']}", "",
          f"- 表情：{o['expr_source']}；LoRA：{o['by_lora']}", "", "## 角度 × 目視表情", ""] + cross_md(o["angle_x_expr"])
    L_ += ["", "## 關卡（各角度）", "", "| 角度 | n | 通過 | 未通過 | 無紀錄 | 其他 | 未通過原因 |", "|---|---|---|---|---|---|---|"]
    L_ += [f"| {a} | {v['n']} | {v['通過']} | {v['未通過']} | {v['無紀錄']} | {v['其他']} | {v['未通過原因']} |"
           for a, v in o["gate_by_angle"].items()]
    e = o["est_age"]
    L_ += ["", f"## 估計年齡：平均 {e['mean']}、中位 {e['median']}、最小 {e['min']}、最大 {e['max']}；低於 24：{e['under_24']} 張", "",
           "## 對 Ref1 相似度（Klein Base vs Klein Distilled 的「是」）", "",
           "| 角度 | Base n | Base 平均 | Base 中位 | Base 最小～最大 | Distilled n | Distilled 平均 | Distilled 中位 | Distilled 最小～最大 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for a, v in list(o["sim_ref1_by_angle"].items()) + [("全部", o["sim_ref1_all"])]:
        b, d = v["Klein Base"], v["Klein Distilled"]
        L_.append(f"| {a} | {b['n']} | {b.get('mean', '')} | {b.get('median', '')} | {b.get('min', '')}～{b.get('max', '')} | "
                  f"{d['n']} | {d.get('mean', '')} | {d.get('median', '')} | {d.get('min', '')}～{d.get('max', '')} |")
    L_ += [f"", f"- Distilled 其他角度標示（未列入上表各角度，計入「全部」）：{o['distilled_other_angles']}",
           f"- 閉眼（< {o['eye_open_min']}）：{o['eye_closed']} 張 {o['eye_closed_items']}", "",
           "## m6_base：prompt 指定 calm 的圖，目視為 calm 的比例", "", "| 條件 | n | 目視 calm | 比例 | 目視分布 |", "|---|---|---|---|---|"]
    L_ += [f"| {c} | {v['n']} | {v['visual'].get('calm', 0)} | {v['calm_rate']} | {v['visual']} |" for c, v in o["m6_prompt_calm"].items()]
    return "\n".join(L_) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["features", "v01", "pool", "eyes", "base"])
    ap.add_argument("--eye-open-min", type=float, help="睜眼門檻（眼睛長寬比 ≥ 此值）；未給則讀 configs\\v02_dataset\\select.yaml")
    args = ap.parse_args()
    set_eye_open(args)
    {"features": do_features, "v01": do_v01, "pool": do_pool, "eyes": do_eyes, "base": do_base}[args.mode](args)


if __name__ == "__main__":
    main()
