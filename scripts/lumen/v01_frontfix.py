"""v01_frontfix：正面修正實驗（configs\\v01_frontfix\\experiment.yaml；Jacky 2026-10-26）。

    prepare   從 m5_angle run 複製 5 張輸入到 input\\（原檔不動，記錄 SHA-256）＋C 槽基準
    preview   W 幅度預覽：preview_input 以 preview_amounts 各變形一次 → preview\\（臉部並排、格線疊圖、指標），停下等 Jacky 選定

用法（qc 環境）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v01_frontfix.py preview
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, now_iso, read_json, sha256, write_json  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
CONFIG = APP_DIR / "configs" / "v01_frontfix" / "experiment.yaml"


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def run_dir(cfg):
    rd = Path(cfg["experiment_root"]) / cfg["run"]
    for sub in ("input", "W", "Y", "WY", "eval", "logs", "preview"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    return rd


def landmark_app(pipe):
    from insightface.app import FaceAnalysis
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    return app


# ---- W：幾何變形 ----

def warp(img, lm, wc, amount):
    """回傳 (變形後的圖, 位移場資訊)。位移只在下半臉輪廓點設定，五官與外圍一圈固定，薄板樣條內插。"""
    import cv2
    from scipy.interpolate import RBFInterpolator
    h, w = img.shape[:2]
    mid = float(lm[wc["midline"], 0].mean())
    eye_y = float(lm[33:52, 1].mean()) if len(lm) > 52 else float(lm[:, 1].min())
    chin_y = float(lm[wc["chin"], 1])
    y0 = eye_y + wc["ramp_start"] * (chin_y - eye_y)
    y1 = eye_y + wc["ramp_full"] * (chin_y - eye_y)
    contour = wc["contour_left"] + wc["contour_right"] + [wc["chin"]]
    src, dst = [], []
    for i in contour:
        x, y = lm[i]
        wt = float(np.clip((y - y0) / max(y1 - y0, 1e-6), 0, 1))
        nx = mid + (x - mid) * (1 - amount * wt)
        src.append((x, y))
        dst.append((nx, y))
    feats = [i for i in range(len(lm)) if i not in contour]      # 眼、眉、鼻、嘴：固定
    cx, cy = float(lm[contour, 0].mean()), float(lm[contour, 1].mean())
    ring = [((x - cx) * wc["outer_ring"] + cx, (y - cy) * wc["outer_ring"] + cy) for x, y in lm[contour]]
    border = [(x, y) for x in np.linspace(0, w - 1, 6) for y in (0, h - 1)] + \
             [(x, y) for y in np.linspace(0, h - 1, 8) for x in (0, w - 1)]
    fixed = [tuple(lm[i]) for i in feats] + ring + border
    # 反向對應：在輸出座標 dst，取樣來源 src → 位移 = src − dst
    P = np.array(dst + fixed, float)
    D = np.array([(s[0] - d[0], s[1] - d[1]) for s, d in zip(src, dst)] + [(0.0, 0.0)] * len(fixed))
    _, keep = np.unique(np.round(P, 1), axis=0, return_index=True)   # 重複的 landmark（例如 34、38 同一點）只留一個
    keep = np.sort(keep)
    P, D = P[keep], D[keep]
    rbf = RBFInterpolator(P, D, kernel="thin_plate_spline", smoothing=0.0)
    g = wc["grid_step"]
    gy, gx = np.mgrid[0:h:g, 0:w:g]
    disp = rbf(np.column_stack([gx.ravel(), gy.ravel()]).astype(float)).reshape(gy.shape[0], gy.shape[1], 2)
    dx = cv2.resize(disp[..., 0].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(disp[..., 1].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    # 只在臉部輪廓附近變形：輪廓往外 falloff_ring 倍的多邊形內為 1，向外羽化到 0（頭髮、背景不動）
    poly = np.array([((x - cx) * wc["falloff_ring"] + cx, (y - cy) * wc["falloff_ring"] + cy)
                     for x, y in lm[wc["contour_left"] + [wc["chin"]] + wc["contour_right"][::-1]]], np.int32)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [poly], 1.0)
    fw = float(lm[contour, 0].max() - lm[contour, 0].min())
    k = int(wc["falloff_feather"] * fw) | 1
    m = cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0)
    dx, dy = dx * m, dy * m
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(img, X + dx, Y + dy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # 扭曲檢查：對應的 Jacobian 行列式（1 = 面積不變；離 1 越遠越扭曲）、最大位移
    jx = np.gradient(X + dx, axis=1), np.gradient(X + dx, axis=0)
    jy = np.gradient(Y + dy, axis=1), np.gradient(Y + dy, axis=0)
    det = jx[0] * jy[1] - jx[1] * jy[0]
    mag = np.hypot(dx, dy)
    info = {"amount": amount, "midline_x": round(mid, 1), "ramp_y": [round(y0), round(y1)],
            "max_shift_px": round(float(mag.max()), 2), "det_min": round(float(det.min()), 4),
            "det_max": round(float(det.max()), 4), "moved_px_frac": round(float((mag > 0.5).mean()), 4),
            "control_points": len(contour), "fixed_points": len(fixed)}
    return out, info, (dx, dy)


def grid_overlay(img, step=24):
    import cv2
    g = img.copy()
    g[::step, :] = (0, 255, 255)
    g[:, ::step] = (0, 255, 255)
    return cv2.addWeighted(img, 0.6, g, 0.4, 0)


# ---- 模式 ----

def do_prepare(cfg, rd, args):
    src = Path(cfg["source_run"]) / "candidates"
    rec = read_json(rd / "input" / "inputs.json", {})
    out = {}
    for i in cfg["inputs"]:
        s, d = src / f"{i}.png", rd / "input" / f"{i}.png"
        h = sha256(s)
        if d.exists():
            if sha256(d) != h:
                sys.exit(f"{d} 已存在且與來源不同；停止")
        else:
            d.write_bytes(s.read_bytes())
        out[i] = {"source": str(s), "sha256": h}
    if rec and {k: v["sha256"] for k, v in rec["files"].items()} != {k: v["sha256"] for k, v in out.items()}:
        sys.exit("輸入的 SHA-256 與上次 prepare 不同；停止")
    write_json(rd / "input" / "inputs.json", {"prepared_at": rec.get("prepared_at", now_iso()), "files": out})
    if not (rd / "logs" / "c_drive_baseline.json").exists():
        write_json(rd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso()})
    print(f"輸入 {len(out)} 張 → {rd / 'input'}（原檔不動）")


def do_preview(cfg, rd, args):
    import cv2
    import v0_review as vr
    from m1_score import main_face, read_image
    from scoring import FaceScorer
    char, pipe = load(cfg["character"])
    wc, smc = cfg["warp"], cfg["scoring"]
    name = wc["preview_input"]
    path = rd / "input" / f"{name}.png"
    if not path.exists():
        sys.exit("先執行 prepare")
    img = read_image(path)
    app = landmark_app(pipe)
    f = main_face(app.get(img))
    lm = f.landmark_2d_106.astype(float)
    scorer, shaper = FaceScorer(char, pipe), vr.Shaper(pipe)
    primary = char["references"]["primary_reference"]

    def metrics(p):
        s = scorer.score(p)
        sh = shaper.measure(p)
        return {"sim_ref1": s["sim"][primary] if s["face"] else None, "est_age": (s["face"] or {}).get("age"),
                "blur": (s["face"] or {}).get("blur"), "width": sh["img2d"][smc["width_metric"]] if sh else None,
                "chin": sh["img2d"][smc["chin_metric"]] if sh else None, "yaw": sh["yaw"] if sh else None}
    rows = {"orig": metrics(path)}
    x1, y1, x2, y2 = f.bbox
    fw, fh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = int(max(fw, fh) * 0.85)
    crop = lambda im: im[max(0, int(cy - half)):int(cy + half), max(0, int(cx - half)):int(cx + half)]  # noqa: E731
    tiles, grids, diffs = [crop(img)], [crop(grid_overlay(img))], [crop(np.zeros_like(img))]
    infos = {}
    for a in wc["preview_amounts"]:
        out, info, (dx, dy) = warp(img, lm, wc, a)
        X, Y = np.meshgrid(np.arange(img.shape[1], dtype=np.float32), np.arange(img.shape[0], dtype=np.float32))
        gwarp = cv2.remap(grid_overlay(img), X + dx, Y + dy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        diff = np.clip(np.abs(out.astype(int) - img.astype(int)).sum(2) * 4, 0, 255).astype(np.uint8)
        tag = f"{int(round(a * 100))}pct"
        p = rd / "preview" / f"{name}_W{tag}.png"
        cv2.imwrite(str(p), out)
        rows[tag] = metrics(p)
        infos[tag] = info
        tiles.append(crop(out))
        grids.append(crop(gwarp))     # 格線先畫在原圖再用同一個位移變形：格線彎曲 = 變形位置
        diffs.append(crop(cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)))   # 與原圖的差異（×4）：亮 = 有改變
    labels = ["original"] + [f"W {int(round(a * 100))}%" for a in wc["preview_amounts"]]

    def strip(ims):
        ims = [cv2.resize(t, (520, 520)) for t in ims]
        for t, lab in zip(ims, labels):
            cv2.putText(t, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            cv2.putText(t, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1)
        return np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in ims])
    cv2.imwrite(str(rd / "preview" / f"{name}_preview.png"), np.vstack([strip(tiles), strip(grids), strip(diffs)]))
    write_json(rd / "preview" / "preview.json", {"made_at": now_iso(), "input": name, "metrics": rows, "warp": infos,
                                                 "definition": "amount = 下半臉輪廓點到臉中線距離的縮減比例（下巴與兩頰下半部）"})
    print(json.dumps({"metrics": rows, "warp": infos}, ensure_ascii=False, indent=1))
    print(f"預覽：{rd / 'preview' / (name + '_preview.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "preview"])
    args = ap.parse_args()
    cfg = load_cfg()
    rd = run_dir(cfg)
    {"prepare": do_prepare, "preview": do_preview}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
