"""皮膚修飾（docs/skin-retouch-plan.md；Jacky 2026-10-26）。不使用生成模型；原圖不動。

    preview  configs\\skin_retouch\\preview.yaml 的輸入 × 強度 → out_dir：修飾圖、遮罩、並排（全臉、嘴部放大、差異圖）、指標
             （對 Ref1 相似度、估計年齡、模糊度、下巴角度；相似度下降超過 identity_guard_max_drop 的標示「退回原圖」）
    crease-preview  configs\\skin_retouch\\preview_crease.yaml：嘴角外側摺痕區域 × 強度的並排圖（含遮罩疊加）與相似度下降表
    dodge-preview   configs\\skin_retouch\\preview_dodge.yaml：自動提亮（暗線補回比例 × 3）＋修復（inpaint）的並排圖與指標

方法：InsightFace 106 點 landmark 定義法令紋、嘴角下方紋路、笑紋區域，扣除眼、眉、鼻、嘴唇與臉部輪廓（含安全距離）；
頻率分離：低頻 = 高斯模糊（split_sigma × 臉寬），高頻 = 圖 − 低頻（毛孔、細節，原樣保留）；
區域內的低頻再柔化（smooth_sigma × 臉寬），以 alpha × 羽化遮罩混合。

用法（qc 環境）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\skin_retouch.py preview [--config configs\\skin_retouch\\preview_mid.yaml]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, now_iso, write_json  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
CONFIG = APP_DIR / "configs" / "skin_retouch" / "preview.yaml"
CONTOUR = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27,
           26, 25, 17]   # 106 點的臉部輪廓（左上 → 下巴 → 右上）


def region_mask(shape, lm, cfg, names=None):
    """回傳 (修飾遮罩 0～1, 臉寬)。names：只畫這些區域（預設 cfg["regions"] 全部）；
    只畫單一區域且該區域設定 protect_margin 時，保護區的安全距離改用它（cheek_crease 緊貼嘴角，嘴唇本身仍保護）。"""
    import cv2
    h, w = shape[:2]
    fw = float(lm[CONTOUR, 0].max() - lm[CONTOUR, 0].min())
    mid = np.array([lm[[72, 73, 74, 80], 0].mean(), lm[CONTOUR, 1].mean()])
    reg = np.zeros((h, w), np.uint8)
    names = list(cfg["regions"]) if names is None else names
    R = {k: cfg["regions"][k] for k in names}

    def outward(p, d):   # 從臉中線往外偏移 d × 臉寬
        s = np.sign(p[0] - mid[0]) or 1.0
        return p + np.array([s * d * fw, 0.0])
    n = R.get("nasolabial", {"ala": [], "corner": []})
    for a, c in zip(n["ala"], n["corner"]):
        p0, p1 = outward(lm[a], n["outward"]), outward(lm[c], n["outward"])
        cv2.line(reg, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, max(1, int(n["width"] * fw)))
    m = R.get("marionette", {"corner": []})
    for c in m["corner"]:
        p0 = outward(lm[c], m["outward"])
        p1 = p0 + np.array([0.0, m["down"] * fw])
        cv2.line(reg, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, max(1, int(m["width"] * fw)))
    s = R.get("smile", {"corner": []})
    for c in s["corner"]:
        p = outward(lm[c], s["outward"])
        cv2.ellipse(reg, tuple(int(v) for v in p), (int(s["radius"][0] * fw), int(s["radius"][1] * fw)), 0, 0, 360, 255, -1)
    cc = R.get("cheek_crease", {"corner": []})
    for c in cc["corner"]:   # 嘴角外側摺痕：嘴角 → 往外、往上到臉頰的折線（path 每點 = [往外, 往下] × 臉寬）
        sgn = np.sign(lm[c][0] - mid[0]) or 1.0
        pts = np.array([lm[c] + np.array([sgn * dx * fw, dy * fw]) for dx, dy in cc["path"]], np.int32)
        cv2.polylines(reg, [pts], False, 255, max(1, int(cc["width"] * fw)))
    # 不得修改的區域（外擴 protect_margin）＋臉部輪廓內縮 contour_inset 以外
    P = cfg["protect"]
    prot = np.zeros((h, w), np.uint8)
    for lo, hi in (P["eyes_brows"], P["eyes_brows_r"], P["nose"], P["lips"]):
        cv2.fillConvexPoly(prot, cv2.convexHull(lm[lo:hi].astype(np.int32)), 255)
    # 軟性扣除：保護區先外擴（安全距離＋羽化半徑）再羽化，乘上去 → 保護區本身仍為 0、邊緣沒有硬切線
    kf = int(cfg["feather"] * fw) | 1
    soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (kf * 2 + 1, kf * 2 + 1), 0)  # noqa: E731
    margin = R[names[0]].get("protect_margin", P["protect_margin"]) if len(names) == 1 else P["protect_margin"]
    k = max(1, int(margin * fw)) + kf
    prot = cv2.dilate(prot, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    face = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face, [lm[CONTOUR].astype(np.int32)], 255)
    ki = max(1, int(P["contour_inset"] * fw)) + kf
    face = cv2.erode(face, np.ones((2 * ki + 1, 2 * ki + 1), np.uint8))
    mask = soft(reg > 0) * (1 - soft(prot > 0)) * soft(face > 0)
    return np.clip(mask, 0, 1), fw


def retouch(img, lm, cfg, strength):
    """回傳 (修飾後的圖, 遮罩)。強度的 regions 可替個別區域指定自己的 alpha／smooth_sigma（Jacky 2026-10-31）：
    這些區域另外畫遮罩，在其他區域修飾之後再混合（低頻一律從原圖的低頻柔化）；遮罩回傳各區域的最大值（顯示用）。
    沒有 regions 時與先前完全相同。"""
    import cv2
    st = cfg["strengths"][strength]
    over = st.get("regions") or {}
    mask, fw = region_mask(img.shape, lm, cfg, [n for n in cfg["regions"] if n not in over])
    f = img.astype(np.float32)
    low = cv2.GaussianBlur(f, (0, 0), cfg["split_sigma"] * fw)
    high = f - low
    low_s = cv2.GaussianBlur(low, (0, 0), st["smooth_sigma"] * fw)
    a = (mask * st["alpha"])[..., None]
    out = (1 - a) * low + a * low_s
    for name, o in over.items():
        m, _ = region_mask(img.shape, lm, cfg, [name])
        a = (m * o["alpha"])[..., None]
        out = (1 - a) * out + a * cv2.GaussianBlur(low, (0, 0), o["smooth_sigma"] * fw)
        mask = np.maximum(mask, m)
    return np.clip(out + high, 0, 255).astype(np.uint8), mask


def do_preview(cfg, args):
    import cv2
    import v0_review as vr
    from m1_score import main_face, read_image
    from scoring import FaceScorer
    from insightface.app import FaceAnalysis
    char, pipe = load("luna")
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    scorer, shaper = FaceScorer(char, pipe), vr.Shaper(pipe)
    primary = char["references"]["primary_reference"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    def metrics(p):
        s = scorer.score(p)
        sh = shaper.measure(p)
        return {"sim_ref1": s["sim"][primary] if s["face"] else None, "est_age": (s["face"] or {}).get("age"),
                "blur": (s["face"] or {}).get("blur"), "chin": round(sh["img2d"]["chin_angle_6_10"], 2) if sh else None,
                "width": sh["img2d"]["cheek_w_over_len"] if sh else None}
    rows, panels = {}, []
    for tag, path in cfg["inputs"].items():
        img = read_image(path)
        f = main_face(app.get(img))
        lm = f.landmark_2d_106.astype(float)
        base = metrics(path)
        rows[tag] = {"none": base}
        x1, y1, x2, y2 = f.bbox
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, int(max(x2 - x1, y2 - y1) * 0.75)
        mx, my = lm[[52, 61], 0].mean(), lm[[52, 61, 53], 1].mean()
        mh = int((x2 - x1) * 0.45)
        face_c = lambda im: cv2.resize(im[int(cy - half):int(cy + half), int(cx - half):int(cx + half)], (420, 420))  # noqa
        mouth_c = lambda im: cv2.resize(im[int(my - mh * 0.8):int(my + mh * 0.8), int(mx - mh):int(mx + mh)], (520, 420),  # noqa
                                        interpolation=cv2.INTER_CUBIC)
        row_imgs = [[face_c(img), mouth_c(img), np.zeros((420, 520, 3), np.uint8)]]
        labels = [f"{tag} original"]
        for strength in cfg["strengths"]:
            res, mask = retouch(img, lm, cfg, strength)
            p = out / f"cu_s6_{tag}_{strength}.png"
            cv2.imwrite(str(p), res)
            cv2.imwrite(str(out / f"cu_s6_{tag}_mask.png"), (mask * 255).astype(np.uint8))
            m = metrics(p)
            m["sim_drop"] = round(base["sim_ref1"] - m["sim_ref1"], 4)
            m["guard_revert"] = m["sim_drop"] > cfg["identity_guard_max_drop"]
            m["changed_px_frac"] = round(float((np.abs(res.astype(int) - img.astype(int)).sum(2) > 6).mean()), 4)
            rows[tag][strength] = m
            diff = np.clip(np.abs(res.astype(int) - img.astype(int)).sum(2) * 6, 0, 255).astype(np.uint8)
            row_imgs.append([face_c(res), mouth_c(res), mouth_c(cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR))])
            labels.append(f"{tag} {strength}")
        for imgs, lab in zip(row_imgs, labels):
            for im in imgs[:2]:
                cv2.putText(im, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
                cv2.putText(im, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        panels.append(np.vstack([np.hstack([cv2.resize(a, (420, 420)), b, c]) for a, b, c in row_imgs]))
    for tag, pan in zip(cfg["inputs"], panels):
        cv2.imwrite(str(out / f"cu_s6_{tag}_preview.png"), pan)
    write_json(out / "preview.json", {"made_at": now_iso(), "config": cfg, "metrics": rows})
    for tag, d in rows.items():
        for k, v in d.items():
            print(tag, k, v)


def do_crease_preview(cfg, args):
    """嘴角外側摺痕（cheek_crease）預覽（Jacky 2026-10-31）：panel_inputs 每張一張並排圖
    （每列一種強度：修飾後全臉、遮罩疊加、嘴部與臉頰放大、差異圖 ×8）；number 輸入的相似度下降表 → out_dir\\crease_preview.json。"""
    import cv2
    import v0_review as vr
    from m1_score import main_face, read_image
    from scoring import FaceScorer
    from insightface.app import FaceAnalysis
    char, pipe = load("luna")
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    scorer, shaper = FaceScorer(char, pipe), vr.Shaper(pipe)
    primary = char["references"]["primary_reference"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp.png"

    def scfg(name):   # 強度 name 用的設定（without：不畫這些區域）
        st = cfg["strengths"][name]
        regions = {k: v for k, v in cfg["regions"].items() if k not in st.get("without", [])}
        return {**cfg, "regions": regions}

    def metrics(p):
        s = scorer.score(p)
        sh = shaper.measure(p)
        return {"sim_ref1": s["sim"][primary] if s["face"] else None, "est_age": (s["face"] or {}).get("age"),
                "blur": (s["face"] or {}).get("blur"), "chin": round(sh["img2d"]["chin_angle_6_10"], 2) if sh else None,
                "width": sh["img2d"]["cheek_w_over_len"] if sh else None}

    def run_one(img, lm, name, dest):
        res, mask = retouch(img, lm, scfg(name), name)
        cv2.imwrite(str(dest), res)
        return res, mask
    # 相似度下降表（全部 number 輸入 × 強度）
    table = {}
    for name in cfg["number_inputs"]:
        for tag, sub in cfg["number_tags"].items():
            path = Path(cfg["number_dir"]) / sub / f"{name}.png"
            img = read_image(path)
            lm = main_face(app.get(img)).landmark_2d_106.astype(float)
            base = metrics(path)
            row = {"none": base}
            for st in cfg["strengths"]:
                run_one(img, lm, st, tmp)
                m = metrics(tmp)
                m["sim_drop"] = round(base["sim_ref1"] - m["sim_ref1"], 4)
                m["guard_revert"] = m["sim_drop"] > cfg["identity_guard_max_drop"]
                row[st] = m
            table[f"{tag}_{name}"] = row
            print(tag, name, {st: row[st]["sim_drop"] for st in cfg["strengths"]}, flush=True)
    tmp.unlink(missing_ok=True)
    # 並排圖
    for tag, path in cfg["panel_inputs"].items():
        img = read_image(path)
        f = main_face(app.get(img))
        lm = f.landmark_2d_106.astype(float)
        x1, y1, x2, y2 = f.bbox
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, int(max(x2 - x1, y2 - y1) * 0.75)
        my = lm[[52, 61], 1].mean()
        mh = int((x2 - x1) * 0.6)   # 嘴部＋兩側臉頰（比 preview 的嘴部放大更寬，含摺痕往上延伸處）
        face_c = lambda im: cv2.resize(im[int(cy - half):int(cy + half), int(cx - half):int(cx + half)], (420, 420))  # noqa
        mouth_c = lambda im: cv2.resize(im[int(my - mh * 0.75):int(my + mh * 0.45), int(cx - mh):int(cx + mh)], (600, 360),  # noqa
                                        interpolation=cv2.INTER_CUBIC)

        def overlay(im, mask):
            o = im.astype(np.float32) * (1 - 0.5 * mask[..., None]) + np.array([255, 0, 255], np.float32) * 0.5 * mask[..., None]
            return o.astype(np.uint8)
        rows = [(f"{tag} original", img, None)]
        for st in cfg["strengths"]:
            res, mask = run_one(img, lm, st, out / f"{tag}_{st}.png")
            rows.append((f"{tag} {st}", res, mask))
        strips = []
        for lab, im, mask in rows:
            if mask is None:
                cells = [face_c(im), face_c(im), mouth_c(im), np.zeros((360, 600, 3), np.uint8)]
            else:
                diff = np.clip(np.abs(im.astype(int) - img.astype(int)).sum(2) * 8, 0, 255).astype(np.uint8)
                cells = [face_c(im), face_c(overlay(img, mask)), mouth_c(im), mouth_c(cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR))]
            cells = [cv2.resize(c, (c.shape[1] * 420 // c.shape[0], 420)) for c in cells]
            key = f"O_front_{tag}"
            d = table.get(key, {}).get(lab.split(" ", 1)[1], {}) if mask is not None else {}
            txt = lab + (f"  drop {d['sim_drop']:+.4f}" if d else "")
            for c in cells[:3]:
                cv2.putText(c, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 3)
                cv2.putText(c, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 1)
            strips.append(np.hstack([np.pad(c, ((3, 3), (3, 3), (0, 0)), constant_values=255) for c in cells]))
        cv2.imwrite(str(out / f"{tag}_crease_preview.png"), np.vstack(strips))
    write_json(out / "crease_preview.json", {"made_at": now_iso(), "config": cfg, "metrics": table})


# ---- 自動提亮（auto-dodge）與修復（healing）（Jacky 2026-10-31：低頻平滑看不出差別 → 提亮暗線，目標「變淺」不是消除） ----

def dodge_area(shape, lm, cfg):
    """搜尋範圍（0～1，羽化）：下半臉兩側（鼻翼高度往上 top 到嘴角高度往下 bottom，離臉中線 > lateral × 鼻翼半寬），
    扣除鼻、嘴唇（外擴 protect_margin）與臉部輪廓內縮 contour_inset 以外。回傳 (範圍, 臉寬)。"""
    import cv2
    h, w = shape[:2]
    A = cfg["dodge"]["area"]
    fw = float(lm[CONTOUR, 0].max() - lm[CONTOUR, 0].min())
    mid = float(lm[[72, 73, 74, 80], 0].mean())
    ala_y, corner_y = float(lm[[77, 83], 1].mean()), float(lm[[52, 61], 1].mean())
    half_ala = abs(float(lm[77, 0] - lm[83, 0])) / 2
    ys, xs = np.mgrid[0:h, 0:w]
    area = ((ys > ala_y - A["top"] * fw) & (ys < corner_y + A["bottom"] * fw)
            & (np.abs(xs - mid) > A["lateral"] * half_ala))
    face = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face, [lm[CONTOUR].astype(np.int32)], 255)
    ki = max(1, int(A["contour_inset"] * fw))
    face = cv2.erode(face, np.ones((2 * ki + 1, 2 * ki + 1), np.uint8))
    prot = np.zeros((h, w), np.uint8)
    for lo, hi in (cfg["protect"]["nose"], cfg["protect"]["lips"]):
        cv2.fillConvexPoly(prot, cv2.convexHull(lm[lo:hi].astype(np.int32)), 255)
    k = max(1, int(A["protect_margin"] * fw))
    prot = cv2.dilate(prot, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    m = (area & (face > 0) & (prot == 0)).astype(np.float32)
    kf = int(A["feather"] * fw) | 1
    return np.clip(cv2.GaussianBlur(m, (kf * 2 + 1, kf * 2 + 1), 0) * m, 0, 1), fw


def skin_mask(shape, lm, cfg):
    """周圍亮度只從皮膚取樣：臉部輪廓內（內縮 skin_inset），扣除眼、眉、鼻、嘴唇（外擴 skin_margin）。
    否則周圍的模糊會混入頭髮、背景、嘴唇（都比皮膚暗），把「周圍」拉暗、暗線就偵測不到。"""
    import cv2
    h, w = shape[:2]
    A = cfg["dodge"]["area"]
    fw = float(lm[CONTOUR, 0].max() - lm[CONTOUR, 0].min())
    face = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face, [lm[CONTOUR].astype(np.int32)], 255)
    ki = max(1, int(A["skin_inset"] * fw))
    face = cv2.erode(face, np.ones((2 * ki + 1, 2 * ki + 1), np.uint8))
    prot = np.zeros((h, w), np.uint8)
    for lo, hi in (cfg["protect"]["eyes_brows"], cfg["protect"]["eyes_brows_r"], cfg["protect"]["nose"],
                   cfg["protect"]["lips"]):
        cv2.fillConvexPoly(prot, cv2.convexHull(lm[lo:hi].astype(np.int32)), 255)
    k = max(1, int(A["skin_margin"] * fw))
    prot = cv2.dilate(prot, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    return ((face > 0) & (prot == 0)).astype(np.float32)


def crease_map(img, lm, fw, cfg):
    """暗線深度 d（Lab 的 L，0～255 尺度）：周圍平滑皮膚（只從皮膚取樣的 surround_sigma 模糊）− 局部亮度
    （fine_sigma 模糊，去毛孔）− floor，只取正值（比周圍暗）。只看低頻，不含高頻紋理。回傳 (d, 局部亮度)。"""
    import cv2
    D = cfg["dodge"]
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    fine = cv2.GaussianBlur(L, (0, 0), D["fine_sigma"] * fw)
    skin = skin_mask(img.shape, lm, cfg)
    sig = D["surround_sigma"] * fw
    surround = cv2.GaussianBlur(L * skin, (0, 0), sig) / np.maximum(cv2.GaussianBlur(skin, (0, 0), sig), 1e-3)
    return np.maximum(0, surround - fine - D["floor"]), fine


def dodge(img, lm, cfg, ratio):
    """搜尋範圍內把暗線提亮，補回 ratio × d（亮度增益乘在 RGB 上，保留色相與高頻紋理）；只提亮、不壓暗。
    回傳 (處理後, 範圍, d)。"""
    area, fw = dodge_area(img.shape, lm, cfg)
    d, fine = crease_map(img, lm, fw, cfg)
    gain = 1 + area * ratio * d / np.maximum(fine, 1)
    out = img.astype(np.float32) * gain[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), area, d


def heal(img, lm, cfg):
    """修復（對照）：範圍內 d > heal.threshold 的暗線像素（外擴 heal.dilate）以 cv2.inpaint（Telea）從周圍皮膚補上；
    只修補低頻層（split_sigma），高頻紋理原樣保留；以羽化遮罩混合。回傳 (處理後, 範圍, 修補遮罩)。"""
    import cv2
    H = cfg["heal"]
    area, fw = dodge_area(img.shape, lm, cfg)
    d, _ = crease_map(img, lm, fw, cfg)
    hole = ((d > H["threshold"]) & (area > 0.5)).astype(np.uint8) * 255
    k = max(1, int(H["dilate"] * fw))
    hole = cv2.dilate(hole, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    f = img.astype(np.float32)
    low = cv2.GaussianBlur(f, (0, 0), cfg["split_sigma"] * fw)
    high = f - low
    healed = cv2.inpaint(np.clip(low, 0, 255).astype(np.uint8), hole, max(3, int(H["radius"] * fw)),
                         cv2.INPAINT_TELEA).astype(np.float32)
    kf = int(cfg["dodge"]["area"]["feather"] * fw) | 1
    a = (cv2.GaussianBlur(hole.astype(np.float32) / 255, (kf * 2 + 1, kf * 2 + 1), 0) * area)[..., None]
    out = (1 - a) * low + a * healed + high
    return np.clip(out, 0, 255).astype(np.uint8), area, hole


def do_dodge_preview(cfg, args):
    """提亮 3 種比例＋修復 1 種：每張輸入一張並排圖。第一列：原圖、放大、搜尋範圍（洋紅輪廓）與偵測到的暗線（青色）、暗線深度圖；
    其後每列一種處理：全臉、嘴部與臉頰放大（處理後｜原圖）、差異圖 ×8。指標 → out_dir\\dodge_preview.json。
    預覽不套用 0.02 界線，只記錄。"""
    import cv2
    from m1_score import main_face, read_image
    from scoring import FaceScorer
    from insightface.app import FaceAnalysis
    char, pipe = load("luna")
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    scorer = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    def metrics(p):
        s = scorer.score(p)
        return {"sim_ref1": s["sim"][primary] if s["face"] else None, "blur": (s["face"] or {}).get("blur"),
                "est_age": (s["face"] or {}).get("age")}

    def label(im, txt):
        cv2.putText(im, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(im, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        return im
    table = {}
    for tag, path in cfg["inputs"].items():
        img = read_image(path)
        f = main_face(app.get(img))
        lm = f.landmark_2d_106.astype(float)
        base = metrics(path)
        table[tag] = {"none": base}
        x1, y1, x2, y2 = f.bbox
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, int(max(x2 - x1, y2 - y1) * 0.75)
        my = lm[[52, 61], 1].mean()
        mh = int((x2 - x1) * 0.6)
        face_c = lambda im: cv2.resize(im[int(cy - half):int(cy + half), int(cx - half):int(cx + half)], (360, 360))  # noqa
        zoom = lambda im: cv2.resize(im[int(my - mh * 0.75):int(my + mh * 0.45), int(cx - mh):int(cx + mh)], (600, 360),  # noqa
                                     interpolation=cv2.INTER_CUBIC)
        area, fw = dodge_area(img.shape, lm, cfg)
        d, _ = crease_map(img, lm, fw, cfg)
        mark = img.copy()
        mark[(d * area) > cfg["mark_threshold"]] = (255, 255, 0)
        edge = cv2.dilate(cv2.Canny((area > 0.05).astype(np.uint8) * 255, 50, 150), np.ones((2, 2), np.uint8))
        mark[edge > 0] = (255, 0, 255)
        heat = cv2.applyColorMap(np.clip(d * area * 30, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(out / f"{tag}_crease_mark.png"), mark)
        cv2.imwrite(str(out / f"{tag}_heal_hole.png"), heal(img, lm, cfg)[2])
        strips = [np.hstack([label(face_c(img), f"{tag} original"), label(zoom(img), "original"),
                             label(zoom(mark), "area (magenta) / dark line (cyan)"),
                             label(zoom(heat), "darkness d in area (x30)")])]
        variants = [(f"dodge {int(r * 100)}%", f"dodge{int(r * 100)}", lambda r=r: dodge(img, lm, cfg, r)[0])
                    for r in cfg["dodge"]["ratios"]] + [("heal", "heal", lambda: heal(img, lm, cfg)[0])]
        for txt, key, fn in variants:
            res = fn()
            p = out / f"{tag}_{key}.png"
            cv2.imwrite(str(p), res)
            m = metrics(p)
            m["sim_drop"] = round(base["sim_ref1"] - m["sim_ref1"], 4)
            m["changed_px_frac"] = round(float((np.abs(res.astype(int) - img.astype(int)).sum(2) > 6).mean()), 4)
            table[tag][key] = m
            diff = np.clip(np.abs(res.astype(int) - img.astype(int)).sum(2) * 8, 0, 255).astype(np.uint8)
            strips.append(np.hstack([label(face_c(res), txt), label(zoom(res), f"{txt}  drop {m['sim_drop']:+.4f}"),
                                     label(zoom(img), "original"),
                                     label(zoom(cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)), "diff x8")]))
            print(tag, key, m, flush=True)
        strips = [np.pad(st, ((3, 3), (0, 0), (0, 0)), constant_values=255) for st in strips]
        cv2.imwrite(str(out / f"{tag}_dodge_preview.png"), np.vstack(strips))
    write_json(out / "dodge_preview.json", {"made_at": now_iso(), "config": cfg, "metrics": table})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preview", "crease-preview", "dodge-preview"])
    ap.add_argument("--config", type=Path, default=CONFIG)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    {"preview": do_preview, "crease-preview": do_crease_preview,
     "dodge-preview": do_dodge_preview}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
