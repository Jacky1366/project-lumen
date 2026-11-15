"""v01_frontfix：正面修正實驗（configs\\v01_frontfix\\experiment.yaml；Jacky 2026-10-26）。

    prepare   從 m5_angle run 複製 5 張輸入到 input\\（原檔不動，記錄 SHA-256）＋C 槽基準
    preview   W 幅度預覽：preview_input 以 preview_amounts 各變形一次 → preview\\（臉部並排、格線疊圖、指標），停下等 Jacky 選定
    warp      （qc）以選定的 warp.amount 變形 5 張 → W\\（位移與扭曲指標 → W\\warp.json）
    preflight （comfy）Qwen 生成前檢查 VRAM／RAM（不足就等 5 分鐘再查，最多 3 次）
    generate  （comfy，ComfyUI 已啟動）Y：input\\ → Qwen 年輕化 → Y\\；WY：W\\ → Qwen 年輕化 → WY\\（已有的跳過）
    score     （qc）20 張（O、W、Y、WY）：對 Ref1 相似度、估計年齡、臉寬／臉長、下巴角度、模糊度 → eval\\scores.json
    blind-build  20 張臉部裁切打亂、隱藏條件，只放 Ref1；每張多一個「too young」勾選 → eval\\blind\\
    blind-serve  本機伺服器（blind.port）
    decide    盲測後套用 decision（事先定好，跑完不改）＋比較表（依處理、依原圖；備註與 old、紋路的對照）→ eval\\decision.json
由 scripts\\run_v01_frontfix.ps1 以獨立程序執行 warp → preflight → ComfyUI → generate → score → blind-build → C 槽檢查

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
from common import (APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, note_flags, now_iso, read_json, sha256,  # noqa: E402
                    write_json)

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


def image_path(rd, treatment, name):
    return rd / ("input" if treatment == "O" else treatment) / f"{name}.png"


def do_warp(cfg, rd, args):
    import cv2
    from m1_score import main_face, read_image
    _, pipe = load(cfg["character"])
    wc = cfg["warp"]
    if wc["amount"] is None:
        sys.exit("warp.amount 尚未選定")
    app = landmark_app(pipe)
    infos = read_json(rd / "W" / "warp.json", {}).get("images", {})
    for name in cfg["inputs"]:
        dest = image_path(rd, "W", name)
        if dest.exists():
            continue
        img = read_image(image_path(rd, "O", name))
        f = main_face(app.get(img))
        if f is None:
            sys.exit(f"{name}：偵測不到臉")
        out, info, _ = warp(img, f.landmark_2d_106.astype(float), wc, wc["amount"])
        cv2.imwrite(str(dest), out)
        infos[name] = info
        print(f"{name}：{info}", flush=True)
    write_json(rd / "W" / "warp.json", {"amount": wc["amount"], "made_at": now_iso(), "images": infos})


def qwen_cfg(cfg):
    """m5_angle 同一組模型與取樣，LoRA 換成 young.loras（不掛 Multiple-Angles）。"""
    import m5_angle
    base = m5_angle.load_cfg()
    return {**base, "models": {**base["models"], "loras": cfg["young"]["loras"]}}


def do_preflight(cfg, rd, args):
    import m5_angle
    m5_angle.do_preflight({"preflight": cfg["young"]["preflight"], "preflight_retry": cfg["young"]["preflight_retry"]},
                          rd, args)


def do_generate(cfg, rd, args):
    import time
    import m5_angle
    from comfy_api import Comfy, VramSampler, exec_seconds
    _, pipe = load(cfg["character"])
    qc = qwen_cfg(cfg)
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    y = cfg["young"]
    log = rd / "logs" / "generation.jsonl"
    for tr, src_tr in (("Y", "O"), ("WY", "W")):
        for name in cfg["inputs"]:
            dest = image_path(rd, tr, name)
            if dest.exists():
                continue
            src = image_path(rd, src_tr, name)
            if not src.exists():
                sys.exit(f"缺少輸入 {src}")
            up_name = comfy.upload_image(src, f"lumen_v01ff_{src_tr}_{name}.png")
            up = Path(pipe["comfy"]["input_dir"]) / up_name
            if sha256(up) != sha256(src):
                sys.exit(f"上傳的 {up} 與 {src} 的 SHA-256 不同")
            job = {"id": f"{tr}_{name}", "prompt": y["prompt"], "seed": y["seed"]}
            graph = m5_angle.build_graph(qc, job, up_name, f"v01_frontfix/{cfg['run']}/{job['id']}")
            s = VramSampler(0.5)
            s.start()
            t0 = time.perf_counter()
            entry = comfy.run(graph, y["timeout_seconds"])
            secs = round(time.perf_counter() - t0, 1)
            vram = s.stop()
            imgs = entry["outputs"]["15"]["images"]
            comfy.fetch_image(imgs[0], dest)
            rec = {"at": now_iso(), **job, "treatment": tr, "input": str(src), "input_sha256": sha256(src),
                   "file": str(dest), "loras": [lo["name"] for lo in qc["models"]["loras"]], "seconds": secs,
                   "exec_seconds": exec_seconds(entry), "vram_peak_mib": vram, "ram_peak_mib": s.ram_peak}
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{now_iso()}] {job['id']}：{secs} s，VRAM 峰值 {vram} MiB，RAM 峰值 {s.ram_peak} MiB", flush=True)
    comfy.free()


def do_score(cfg, rd, args):
    import statistics as st
    import v0_review as vr
    from scoring import FaceScorer
    char, pipe = load(cfg["character"])
    scorer, shaper = FaceScorer(char, pipe), vr.Shaper(pipe)
    primary = char["references"]["primary_reference"]
    smc = cfg["scoring"]
    gen = {}
    if (rd / "logs" / "generation.jsonl").exists():
        for line in (rd / "logs" / "generation.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gen[r["id"]] = r
    rows = {}
    for tr in cfg["treatments"]:
        for name in cfg["inputs"]:
            p = image_path(rd, tr, name)
            if not p.exists():
                sys.exit(f"缺少 {p}")
            s = scorer.score(p)
            sh = shaper.measure(p)
            m = s["face"] or {}
            iid = f"{tr}_{name}"
            g = gen.get(iid) or {}
            rows[iid] = {"image_id": iid, "treatment": tr, "input": name, "file": str(p), "face": bool(m),
                         "bbox": m.get("bbox"), "sim_ref1": s["sim"][primary] if m else None, "est_age": m.get("age"),
                         "blur": m.get("blur"), "yaw": m.get("yaw"),
                         "width": sh["img2d"][smc["width_metric"]] if sh else None,
                         "chin": sh["img2d"][smc["chin_metric"]] if sh else None,
                         "seconds": g.get("seconds"), "ram_peak_mib": g.get("ram_peak_mib")}
            print(iid, {k: rows[iid][k] for k in ("sim_ref1", "est_age", "blur", "width", "chin", "yaw")}, flush=True)

    def mean(v):
        v = [x for x in v if x is not None]
        return round(st.mean(v), 4) if v else None
    summary = {}
    for tr in cfg["treatments"]:
        rs = [r for r in rows.values() if r["treatment"] == tr]
        summary[tr] = {"n": len(rs), "faces": sum(r["face"] for r in rs),
                       **{f"{k}_mean": mean(r[k] for r in rs) for k in ("sim_ref1", "est_age", "blur", "width", "chin")}}
    write_json(rd / "eval" / "scores.json", {"scored_at": now_iso(), "summary": summary, "images": rows,
                                             "ref1_bbox": scorer.refs[primary]["metrics"]["bbox"]})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


TOO_YOUNG_INPUT = '<input placeholder="備註（可選）" value="${(s.note || "").replace(/"/g, "&quot;")}">'
TOO_YOUNG_HANDLER = ('card.querySelector("input").oninput = e => { state[id] = {...(state[id] || {}), '
                     'note: e.target.value}; persist(true); };')
TOO_YOUNG_BOX = ('<label class="ty" style="display:block;margin-top:4px">'
                 '<input type="checkbox" ${s.too_young ? "checked" : ""}> too young</label>')
TOO_YOUNG_ON = ('\n  card.querySelector(".ty input").onchange = e => { state[id] = {...(state[id] || {}), '
                'too_young: e.target.checked}; persist(true); };')


def blind_page(m1b, items, run_name):
    """盲測頁（2026-11-14 起為加速頁 m1b.fast_page：鍵盤標記、理由勾選含 too young、標記時間、存檔狀態）。
    too young 仍寫入 state[id].too_young；已建好的舊頁面不受影響。"""
    return m1b.fast_page(items, run_name)


def blind_page_v1(m1b, items, run_name):
    """舊版（M1 盲測頁＋每張一個「too young」勾選）；保留供對照，新盲測不使用。"""
    page = m1b.PAGE
    if page.count(TOO_YOUNG_INPUT) != 1 or page.count(TOO_YOUNG_HANDLER) != 1:
        sys.exit("m1_blind_page 的頁面格式不同，無法加入 too young 勾選")
    page = page.replace(TOO_YOUNG_INPUT, TOO_YOUNG_INPUT + TOO_YOUNG_BOX).replace(TOO_YOUNG_HANDLER,
                                                                                  TOO_YOUNG_HANDLER + TOO_YOUNG_ON)
    return page.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", run_name)


def do_blind_build(cfg, rd, args):
    import random
    import m1_blind_page as m1b
    from common import ref_path
    char, pipe = load(cfg["character"])
    sc = read_json(rd / "eval" / "scores.json", None)
    bd, key_path = rd / "eval" / "blind", rd / "eval" / "blind_key.json"
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(sc["images"].values(), key=lambda r: r["image_id"])
    (bd / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["blind"]["shuffle_seed"])
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        if r["face"]:
            m1b.face_crop(r["file"], r["bbox"], fc["expand"], fc["size"], bd / "img" / f"{bid}.png")
        key[bid] = {k: r[k] for k in ("image_id", "treatment", "input", "file", "sim_ref1")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    m1b.face_crop(ref_path(char, char["references"]["primary_reference"]), sc["ref1_bbox"], fc["expand"], fc["size"],
                  bd / "ref1.png")
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "order": list(key),
                          "key": key})
    (bd / "index.html").write_text(blind_page(m1b, items, f"v01_frontfix_{rd.name}"), encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張；含 too young 勾選）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=False, folder=rd / "eval" / "blind")


LINE_WORDS = ("line", "wrinkle", "crease", "fold", "紋", "皺")   # 備註中提到紋路的字（大小寫不分）


def do_decide(cfg, rd, args):
    """盲測後：套用 decision（事先定好，跑完不改）＋比較表（依處理、依原圖）→ eval\\decision.json。"""
    import statistics as st
    import v0_review as vr
    dec = cfg["decision"]
    # old：decision.old_match = contains → 備註含 old（common.note_flags，2026-10-31 起的盲測）；
    #   未設定 = 完全等於 old／a bit old（v0_review.note_set；已完成的判定照原規則保留）
    old_of = ((lambda n: note_flags(n)["old"]) if dec.get("old_match") == "contains"
              else (lambda n: vr.note_set(n)["old"]))
    sc = read_json(rd / "eval" / "scores.json", None)
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    if not sc or not key or not res:
        sys.exit("缺少 scores.json、blind_key.json 或 blind\\results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        if k["face_detected"] and got.get("label") not in ("yes", "no", "unsure"):
            sys.exit(f"{k['image_id']} 沒有標記")
        note = got.get("note") or ""
        s = sc["images"][k["image_id"]]
        rows.append({"image_id": k["image_id"], "treatment": k["treatment"], "input": k["input"], "label": got.get("label"),
                     "note": note, "old": old_of(note), "too_young": bool(got.get("too_young")),
                     "lines_note": any(w in note.lower() for w in LINE_WORDS),
                     **{x: s[x] for x in ("sim_ref1", "est_age", "blur", "width", "chin")}})

    def tab(rs):
        n = len(rs)
        out = {"n": n, **{k: sum(r["label"] == k for r in rs) for k in ("yes", "no", "unsure")},
               "old": sum(r["old"] for r in rs), "too_young": sum(r["too_young"] for r in rs),
               "lines_note": sum(r["lines_note"] for r in rs)}
        for k in ("yes", "no", "unsure", "old", "too_young"):
            out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
        for k in ("sim_ref1", "est_age", "blur", "width", "chin"):
            v = [r[k] for r in rs if r[k] is not None]
            out[f"{k}_mean"] = round(st.mean(v), 4) if v else None
        return out
    by_tr = {t: tab([r for r in rows if r["treatment"] == t]) for t in cfg["treatments"]}
    by_in = {i: tab([r for r in rows if r["input"] == i]) for i in cfg["inputs"]}
    by_in_tr = {i: {t: next(({"label": r["label"], "old": r["old"], "too_young": r["too_young"], "note": r["note"],
                              "sim_ref1": r["sim_ref1"], "est_age": r["est_age"]} for r in rows
                             if r["input"] == i and r["treatment"] == t), None) for t in cfg["treatments"]}
                for i in cfg["inputs"]}
    base = by_tr[dec["baseline"]]
    checks = {}
    for t in dec["candidates"]:
        x = by_tr[t]
        c = {"yes_rate_not_below_baseline": {"value": x["yes_rate"], "baseline": base["yes_rate"],
                                             "ok": x["yes_rate"] >= base["yes_rate"]},
             "old_rate_below_baseline": {"value": x["old_rate"], "baseline": base["old_rate"],
                                         "ok": x["old_rate"] < base["old_rate"]},
             "min_sim_ref1_mean": {"value": x["sim_ref1_mean"], "min": dec["min_sim_ref1_mean"],
                                   "ok": x["sim_ref1_mean"] is not None and x["sim_ref1_mean"] >= dec["min_sim_ref1_mean"]}}
        checks[t] = {"checks": c, "effective": all(v["ok"] for v in c.values())}
    eff = [t for t in dec["candidates"] if checks[t]["effective"]]
    if eff:
        rec = sorted(eff, key=lambda t: (-by_tr[t]["yes_rate"], by_tr[t]["old_rate"], dec["candidates"].index(t)))[0]
        why = f"有效處理 {eff}；「是」最高（平手看 old 較低）→ {rec}"
    else:
        rec, why = None, "沒有有效的處理"
    out = {"decided_at": now_iso(), "rules": dec, "by_treatment": by_tr, "by_input": by_in, "by_input_treatment": by_in_tr,
           "checks": checks, "effective": eff, "recommended": rec, "reason": why,
           "too_young_images": [r["image_id"] for r in rows if r["too_young"]],
           "notes": sorted(({"image_id": r["image_id"], "label": r["label"], "note": r["note"], "old": r["old"],
                             "lines_note": r["lines_note"]} for r in rows if r["note"]), key=lambda x: x["image_id"])}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps({k: out[k] for k in ("checks", "effective", "recommended", "reason", "too_young_images", "notes")},
                     ensure_ascii=False, indent=1))
    for name, tb in (("處理", by_tr), ("原圖", by_in)):
        for k, v in tb.items():
            print(name, k, {x: v[x] for x in ("yes_rate", "no_rate", "unsure_rate", "old_rate", "too_young_rate",
                                             "sim_ref1_mean", "est_age_mean")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "preview", "warp", "preflight", "generate", "score", "blind-build",
                                     "blind-serve", "decide"])
    args = ap.parse_args()
    cfg = load_cfg()
    rd = run_dir(cfg)
    {"prepare": do_prepare, "preview": do_preview, "warp": do_warp, "preflight": do_preflight, "generate": do_generate,
     "score": do_score, "blind-build": do_blind_build, "blind-serve": do_blind_serve,
     "decide": do_decide}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
