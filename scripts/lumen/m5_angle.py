"""m5_angle：Qwen-Image-Edit-2511 ＋ Multiple-Angles LoRA 可行性實驗（configs\\m5_angle\\experiment.yaml；Jacky 2026-10-24）。

只是可行性實驗：結果不進資料集，不改正式流程、不改規則。輸入一律只用 Ref1 原圖（規則 4）。
    preflight    （comfy）生成前檢查 VRAM／RAM，不足就等 preflight_retry.wait_seconds 秒再查，最多 retries 次
    generate     （comfy）--scope smoke|full；ComfyUI 已啟動；上傳 Ref1 並比對 SHA-256；逐張生成 → candidates\\，
                 紀錄 logs\\generation.jsonl（秒數、VRAM／RAM 峰值）；已有的圖跳過（可續跑）；開始前記錄 C 槽圖片基準
    check-smoke  （qc）冒煙通過條件：無錯誤、RAM 峰值 ≤ smoke_pass.max_ram_peak_mib、偵測得到臉、C 槽無新圖
    score        （qc）對 Ref1、Ref2、canonical 相似度與 d、yaw／pitch、估計年齡、模糊度 → eval\\scores.json、report.html
    compare      Ref1 與每張正面圖並排 → eval\\compare\\（L:，不進 repo）
    blind-build  正面 16 張臉部裁切盲測頁（只和 Ref1 比）→ eval\\blind\\
    blind-serve  本機伺服器（blind.port），標記自動儲存到 eval\\blind\\results.json
    decide       盲測標完後：合併盲測並套用 decision（事先定好，跑完不改）→ eval\\decision.json；只套用、不做結論
    shape        判定後：正面 16 張與 Ref1、Ref2 的臉型指標（v0_review.py 同一方法）→ eval\\face_shape.json；只計算
    ref-cands    判定後：依 ref_candidates 從盲測「是」中提出正面參考圖候選 → eval\\ref_candidates\\（含並排圖）

用法（一般由 scripts\\run_m5_angle.ps1 以獨立程序依序執行）：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe -X utf8 scripts\\lumen\\m5_angle.py generate --scope smoke
"""
import argparse
import html
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, now_iso, read_json, ref_path,  # noqa: E402
                    sha256, write_json)

sys.path.insert(0, str(SCRIPTS_DIR))
CONFIG = APP_DIR / "configs" / "m5_angle" / "experiment.yaml"


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def run_dir(cfg):
    rd = Path(cfg["experiment_root"]) / cfg["run"]
    for sub in ("candidates", "eval", "logs", "plan"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    return rd


def jobs(cfg):
    out = []
    for s in cfg["sets"]:
        for i in range(s["seeds"]):
            out.append({"id": f"{s['id']}_s{i + 1}", "set": s["id"], "kind": s["kind"], "prompt": s["prompt"],
                        "seed": cfg["seeds"][i]})
    return out


def scope_jobs(cfg, scope):
    js = jobs(cfg)
    return [j for j in js if j["id"] in cfg["smoke"]] if scope == "smoke" else js


def mean(vals, nd=4):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), nd) if vals else None


# ---- preflight、generate ----

def do_preflight(cfg, rd, args):
    import psutil
    from check_vram import query_vram
    lim, pr = cfg["preflight"], cfg["preflight_retry"]
    for attempt in range(pr["retries"] + 1):
        v = query_vram()["free"]
        ram = round(psutil.virtual_memory().available / 2**20)
        ok = v >= lim["min_free_vram_mib"] and ram >= lim["min_free_ram_mib"]
        print(f"[{now_iso()}] 第 {attempt + 1} 次檢查：可用 VRAM {v} MiB（需要 ≥ {lim['min_free_vram_mib']}）、"
              f"可用 RAM {ram} MiB（需要 ≥ {lim['min_free_ram_mib']}）→ {'通過' if ok else '不足'}", flush=True)
        if ok:
            return
        if attempt < pr["retries"]:
            time.sleep(pr["wait_seconds"])
    sys.exit("VRAM／RAM 重試後仍不足；停止")


def build_graph(cfg, job, image_name, prefix):
    m, s = cfg["models"], cfg["sampling"]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": m["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["4", 0]}},
        "6": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": s["shift"]}},
        "7": {"class_type": "CFGNorm", "inputs": {"model": ["6", 0], "strength": s["cfg_norm"]}},
    }
    model = ["7", 0]
    for i, lo in enumerate(m["loras"]):
        nid = str(20 + i)
        g[nid] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": model, "lora_name": lo["name"], "strength_model": lo["strength"]}}
        model = [nid, 0]
    for nid, text in (("8", job["prompt"]), ("9", s["negative"])):
        g[nid] = {"class_type": "TextEncodeQwenImageEditPlus",
                  "inputs": {"clip": ["2", 0], "prompt": text, "vae": ["3", 0], "image1": ["5", 0]}}
    g["10"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["8", 0], "reference_latents_method": s["ref_method"]}}
    g["11"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["9", 0], "reference_latents_method": s["ref_method"]}}
    g["12"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["3", 0]}}
    g["13"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["10", 0], "negative": ["11", 0], "latent_image": ["12", 0], "seed": job["seed"],
        "steps": s["steps"], "cfg": s["cfg"], "sampler_name": s["sampler"], "scheduler": s["scheduler"],
        "denoise": s["denoise"]}}
    g["14"] = {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}}
    g["15"] = {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}}
    return g


def do_generate(cfg, rd, args):
    from comfy_api import Comfy, VramSampler, exec_seconds
    char, pipe = load(cfg["character"])
    base = rd / "logs" / "c_drive_baseline.json"
    if not base.exists():
        write_json(base, {"at": now_iso(), "images": images_on_c_drive()})
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    src = ref_path(char, cfg["input_reference"])
    name = comfy.upload_image(src, cfg["upload_name"])
    up = Path(pipe["comfy"]["input_dir"]) / name
    if sha256(up) != sha256(src):
        sys.exit(f"上傳的 {up} 與 {src} 的 SHA-256 不同")
    write_json(rd / "plan" / "plan.json", {"created_at": now_iso(), "config_sha256": sha256(CONFIG), "input": str(src),
                                           "input_sha256": sha256(src), "jobs": jobs(cfg)})
    log = rd / "logs" / "generation.jsonl"
    todo = [j for j in scope_jobs(cfg, args.scope) if not (rd / "candidates" / f"{j['id']}.png").exists()]
    print(f"[{now_iso()}] {args.scope}：{len(todo)} 張待生成", flush=True)
    for j in todo:
        dest = rd / "candidates" / f"{j['id']}.png"
        graph = build_graph(cfg, j, name, f"m5_angle/{cfg['run']}/{j['id']}")
        s = VramSampler(0.5)
        s.start()
        t0 = time.perf_counter()
        entry = comfy.run(graph, cfg["timeout_seconds"])
        secs = round(time.perf_counter() - t0, 1)
        vram = s.stop()
        imgs = entry["outputs"]["15"]["images"]
        comfy.fetch_image(imgs[0], dest)
        rec = {"at": now_iso(), **j, "file": str(dest), "comfy_output": imgs[0], "seconds": secs,
               "exec_seconds": exec_seconds(entry), "vram_peak_mib": vram, "ram_peak_mib": s.ram_peak,
               "input_sha256": sha256(up)}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{now_iso()}] {j['id']}：{secs} s，VRAM 峰值 {vram} MiB，RAM 峰值 {s.ram_peak} MiB", flush=True)
    comfy.free()


def gen_records(rd):
    p = rd / "logs" / "generation.jsonl"
    if not p.exists():
        return {}
    recs = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["id"]] = r
    return recs


# ---- 評分 ----

def do_score(cfg, rd, args):
    from m5_pony import score_image
    from scoring import FaceScorer
    char, pipe = load(cfg["character"])
    scorer = FaceScorer(char, pipe)
    pc = cfg["scoring"]
    recs = gen_records(rd)
    rows = {}
    for j in jobs(cfg):
        p = rd / "candidates" / f"{j['id']}.png"
        if not p.exists():
            continue
        r, _ = score_image(scorer, p, pc, {})
        r.pop("meta", None)
        r.update({"set": j["set"], "kind": j["kind"], "seed": j["seed"], "prompt": j["prompt"]})
        if r["face"]:
            r["d_canonical"] = round(r["sim_canonical"] - r["sim_ref1"], 4)
            r["abs_yaw_below"] = abs(r["yaw"]) < cfg["decision"]["abs_yaw_below"]
        g = recs.get(j["id"], {})
        r.update({k: g.get(k) for k in ("seconds", "vram_peak_mib", "ram_peak_mib")})
        rows[r["image_id"]] = r
        print(f"{p.name}: 臉 {r['face']} Ref1 {r['sim_ref1']} Ref2 {r['sim_ref2']} canonical {r['sim_canonical']} "
              f"d {r.get('d')} yaw {r['yaw']} pitch {r['pitch']} 年齡 {r['est_age']} 模糊 {r['blur']}", flush=True)

    def summ(rs):
        f = [r for r in rs if r["face"]]
        ages = [r["est_age"] for r in f]
        return {"n": len(rs), "faces": len(f),
                "abs_yaw_below_rate": round(sum(r.get("abs_yaw_below", False) for r in rs) / len(rs), 4) if rs else None,
                "abs_yaw_mean": mean([abs(r["yaw"]) for r in f], 1),
                "sim_ref1_mean": mean([r["sim_ref1"] for r in f]), "sim_ref2_mean": mean([r["sim_ref2"] for r in f]),
                "sim_canonical_mean": mean([r["sim_canonical"] for r in f]), "d_mean": mean([r["d"] for r in f]),
                "age_mean": mean(ages, 1), "age_min": min(ages, default=None), "age_max": max(ages, default=None),
                "blur_mean": mean([r["blur"] for r in f], 1),
                "seconds_mean": mean([r["seconds"] for r in rs if r.get("seconds")], 1),
                "ram_peak_mib": max((r["ram_peak_mib"] or 0 for r in rs), default=None),
                "vram_peak_mib": max((r["vram_peak_mib"] or 0 for r in rs), default=None)}
    vals = list(rows.values())
    summary = {s["id"]: summ([r for r in vals if r["set"] == s["id"]]) for s in cfg["sets"]}
    summary["front"] = summ([r for r in vals if r["kind"] == "front"])
    summary["side"] = summ([r for r in vals if r["kind"] == "side"])
    summary["all"] = summ(vals)
    out = {"scored_at": now_iso(), "n": len(rows), "summary": summary,
           "ref1_bbox": scorer.refs[cfg["input_reference"]]["metrics"]["bbox"], "images": rows}
    write_json(rd / "eval" / "scores.json", out)
    write_report(rd, out, cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def write_report(rd, out, cfg):
    e = html.escape
    cols = ["n", "faces", "abs_yaw_below_rate", "abs_yaw_mean", "sim_ref1_mean", "sim_ref2_mean", "sim_canonical_mean",
            "d_mean", "age_mean", "age_min", "age_max", "blur_mean", "seconds_mean", "ram_peak_mib", "vram_peak_mib"]
    head = "".join(f"<th>{c}</th>" for c in cols)
    srows = "".join(f"<tr><td>{e(k)}</td>" + "".join(f"<td>{v.get(c)}</td>" for c in cols) + "</tr>"
                    for k, v in out["summary"].items())
    icols = ["set", "seed", "face", "sim_ref1", "sim_ref2", "sim_canonical", "d", "yaw", "pitch", "est_age", "blur",
             "face_size", "seconds", "ram_peak_mib"]
    irows = "".join(f"<tr><td>{e(k)}</td>" + "".join(f"<td>{r.get(c)}</td>" for c in icols)
                    + f"<td><img src='{Path(r['file']).as_uri()}' style='height:96px'></td></tr>"
                    for k, r in sorted(out["images"].items()))
    page = f"""<!doctype html><meta charset="utf-8"><title>m5_angle 評分</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse;margin-bottom:16px}}
td,th{{border:1px solid #ccc;padding:3px 6px;text-align:right}}td:first-child{{text-align:left}}</style>
<h1>m5_angle 評分（{e(rd.name)}，{out['n']} 張）</h1>
<p>{e(out['scored_at'])}；可行性實驗，結果不進資料集；只列數字，不做結論。d = 對 Ref2 − 對 Ref1</p>
<h2>依組</h2><table><tr><th>組</th>{head}</tr>{srows}</table>
<h2>每張</h2><table><tr><th>圖</th>{''.join(f'<th>{c}</th>' for c in icols)}<th></th></tr>{irows}</table>"""
    (rd / "eval" / "report.html").write_text(page, encoding="utf-8")


def do_check_smoke(cfg, rd, args):
    recs = gen_records(rd)
    sc = read_json(rd / "eval" / "scores.json", {}) or {}
    problems = []
    base = set(read_json(rd / "logs" / "c_drive_baseline.json", {}).get("images", []))
    new_c = sorted(set(images_on_c_drive()) - base)
    for jid in cfg["smoke"]:
        r = recs.get(jid)
        if not r:
            problems.append(f"{jid}：沒有生成紀錄")
            continue
        if r["ram_peak_mib"] > cfg["smoke_pass"]["max_ram_peak_mib"]:
            problems.append(f"{jid}：RAM 峰值 {r['ram_peak_mib']} MiB > {cfg['smoke_pass']['max_ram_peak_mib']}")
        if not (sc.get("images", {}).get(jid) or {}).get("face"):
            problems.append(f"{jid}：偵測不到臉")
    if new_c:
        problems.append(f"C 槽新圖片：{new_c[:5]}")
    out = {"checked_at": now_iso(), "passed": not problems, "problems": problems, "c_drive_new": new_c,
           "records": {k: recs.get(k) for k in cfg["smoke"]}}
    write_json(rd / "eval" / "smoke_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if problems:
        sys.exit(1)


# ---- 並排、盲測、判定 ----

def do_compare(cfg, rd, args):
    from PIL import Image, ImageDraw
    char, _ = load(cfg["character"])
    sc = read_json(rd / "eval" / "scores.json", None)
    ref = Image.open(ref_path(char, cfg["input_reference"])).convert("RGB")
    od = rd / "eval" / "compare"
    od.mkdir(parents=True, exist_ok=True)
    n = 0
    for iid, r in sorted(sc["images"].items()):
        if r["kind"] != "front":
            continue
        im = Image.open(r["file"]).convert("RGB")
        h = 768
        a = ref.resize((round(ref.width * h / ref.height), h))
        b = im.resize((round(im.width * h / im.height), h))
        bar = 48
        out = Image.new("RGB", (a.width + b.width, h + bar), "white")
        out.paste(a, (0, bar))
        out.paste(b, (a.width, bar))
        d = ImageDraw.Draw(out)
        d.text((8, 6), "Ref1 (input)", fill="black")
        d.text((a.width + 8, 6), f"{iid}  Ref1 {r['sim_ref1']}  d {r.get('d')}  yaw {r['yaw']}  age {r['est_age']}",
               fill="black")
        out.save(od / f"{iid}.png")
        n += 1
    print(f"並排圖 {n} 張 → {od}")


def do_blind_build(cfg, rd, args):
    import m1_blind_page as m1b
    char, pipe = load(cfg["character"])
    sc = read_json(rd / "eval" / "scores.json", None)
    bd, key_path = rd / "eval" / "blind", rd / "eval" / "blind_key.json"
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted((r for r in sc["images"].values() if r["kind"] == "front"), key=lambda r: r["image_id"])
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
        key[bid] = {k: r.get(k) for k in ("image_id", "set", "seed", "file", "sim_ref1", "est_age", "d", "yaw")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    m1b.face_crop(ref_path(char, cfg["input_reference"]), sc["ref1_bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "order": list(key),
                          "key": key})
    page = m1b.PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", f"m5_angle_{rd.name}")
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（正面 {len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=not args.no_browser,
              folder=rd / "eval" / "blind")


def do_decide(cfg, rd, args):
    dec = cfg["decision"]
    sc = read_json(rd / "eval" / "scores.json", None)
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    if not sc or not key or not res:
        sys.exit("缺少 scores.json、blind_key.json 或 blind\\results.json")
    labels = {k["image_id"]: ((res["results"].get(bid) or {}).get("label") if k["face_detected"] else None)
              for bid, k in key["key"].items()}
    notes = {k["image_id"]: (res["results"].get(bid) or {}).get("note", "") for bid, k in key["key"].items()}
    unl = [i for i, k in zip(labels, key["key"].values()) if k["face_detected"] and labels[i] not in ("yes", "unsure", "no")]
    if unl:
        sys.exit(f"盲測有 {len(unl)} 張沒有標記：{unl}")
    front = [r for r in sc["images"].values() if r["kind"] == "front"]
    n = len(front)
    f = [r for r in front if r["face"]]
    yes = sum(labels[r["image_id"]] == "yes" for r in front)
    no = sum(labels[r["image_id"]] == "no" for r in front)
    ages = [r["est_age"] for r in f]
    checks = {
        "abs_yaw_below_rate": {"value": round(sum(r.get("abs_yaw_below", False) for r in front) / n, 4),
                               "min": dec["min_abs_yaw_below_rate"]},
        "blind_yes_rate": {"value": round(yes / n, 4), "min": dec["min_blind_yes_rate"],
                           "excl_unsure": round(yes / (yes + no), 4) if yes + no else None},
        "age_mean": {"value": mean(ages, 1), "max": dec["max_age_mean"]},
        "age_min": {"value": min(ages, default=None), "min": dec["min_age"]},
        "sim_ref1_mean": {"value": mean([r["sim_ref1"] for r in f]), "min": dec["min_sim_ref1_mean"]},
    }
    for c in checks.values():
        v = c["value"]
        c["ok"] = v is not None and (v >= c["min"] if "min" in c else v <= c["max"])
    out = {"decided_at": now_iso(), "rules": dec, "n_front": n, "faces": len(f), "checks": checks,
           "all_ok": all(c["ok"] for c in checks.values()),
           "labels": {i: {"label": labels[i], "note": notes[i]} for i in sorted(labels)},
           "old_notes": sum("old" in (notes[i] or "").lower() for i in labels)}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps({k: out[k] for k in ("n_front", "faces", "checks", "all_ok", "old_notes")}, ensure_ascii=False,
                     indent=1))


def do_shape(cfg, rd, args):
    """判定後（Jacky 2026-10-25）：正面 16 張與 Ref1、Ref2 的臉型指標（v0_review.py 同一方法，影像平面 2D；只計算）。"""
    import v0_review as vr
    char, pipe = load(cfg["character"])
    sc = read_json(rd / "eval" / "scores.json", None)
    dec = read_json(rd / "eval" / "decision.json", None)
    if not sc or not dec:
        sys.exit("缺少 scores.json 或 decision.json")
    sh = vr.Shaper(pipe)
    refs = {n: sh.measure(ref_path(char, n)) for n in ("ref1.png", "ref2.png")}
    imgs = {}
    for iid, r in sorted(sc["images"].items()):
        if r["kind"] != "front":
            continue
        m = sh.measure(r["file"])
        imgs[iid] = {"set": r["set"], "label": dec["labels"][iid]["label"], "note": dec["labels"][iid]["note"],
                     "sim_ref1": r["sim_ref1"], "est_age": r["est_age"], "blur": r["blur"], "yaw": r["yaw"],
                     "shape": m}
    write_json(rd / "eval" / "face_shape.json", {"measured_at": now_iso(), "space": "img2d",
                                                 "metrics": vr.METRICS, "references": refs, "images": imgs})
    for n, m in refs.items():
        print(n, m["yaw"], m["img2d"])
    for iid, r in imgs.items():
        print(iid, r["label"], r["shape"]["yaw"], r["shape"]["img2d"])


def do_ref_cands(cfg, rd, args):
    """判定後（Jacky 2026-10-25）：從盲測「是」中提出正面參考圖候選（ref_candidates）＋並排圖。不複製、不改參考圖。"""
    from PIL import Image, ImageDraw
    rc = cfg["ref_candidates"]
    char, _ = load(cfg["character"])
    fs = read_json(rd / "eval" / "face_shape.json", None)
    if not fs:
        sys.exit("缺少 face_shape.json（先執行 shape）")
    pool = {i: r for i, r in fs["images"].items() if r["label"] == rc["label"]}
    for i, r in pool.items():
        r["image_id"] = i
        r["w_len"] = r["shape"]["img2d"][rc["width_metric"]]
        r["chin"] = r["shape"]["img2d"][rc["chin_metric"]]

    def rank(rs, key):   # 1 = 最小
        order = sorted(rs, key=lambda r: (r[key], r["image_id"]))
        return {r["image_id"]: k + 1 for k, r in enumerate(order)}
    rows = list(pool.values())
    rw, rch = rank(rows, "w_len"), rank(rows, "chin")
    for r in rows:
        r["rank_w_len"], r["rank_chin"] = rw[r["image_id"]], rch[r["image_id"]]
        r["thin_score"] = (r["rank_w_len"] + r["rank_chin"]) / 2   # 兩個瘦臉指標名次平均（越小越瘦）
        r["age_ok"] = r["est_age"] <= rc["max_age"]
    key = lambda r: (r["thin_score"], -r["sim_ref1"], -r["blur"], r["image_id"])  # noqa: E731
    elig = sorted([r for r in rows if r["age_ok"]], key=key)
    backup = sorted([r for r in rows if not r["age_ok"]], key=lambda r: (r["est_age"],) + key(r))
    pick = []
    for s in rc["require_sets"]:   # 每個 set 至少 1 張：先取該 set 最前面的
        c = [r for r in elig if r["set"] == s and r not in pick]
        if c:
            pick.append(c[0])
    for r in elig:
        if len(pick) >= rc["n"]:
            break
        if r not in pick:
            pick.append(r)
    pick.sort(key=key)
    missing_sets = [s for s in rc["require_sets"] if not any(r["set"] == s for r in pick)]
    thinnest = min(rows, key=key)["image_id"]
    youngest_age = min(r["est_age"] for r in rows)
    youngest = sorted(r["image_id"] for r in rows if r["est_age"] == youngest_age)
    out = {"proposed_at": now_iso(), "rules": rc, "pool": sorted(rows, key=key),
           "picked": [r["image_id"] for r in pick], "short": max(rc["n"] - len(pick), 0),
           "missing_sets": missing_sets,
           "backup_age_over": [r["image_id"] for r in backup] if len(pick) < rc["n"] else [],
           "thinnest_in_pool": thinnest, "youngest_in_pool": youngest,
           "thinnest_is_youngest": thinnest in youngest}
    od = rd / "eval" / "ref_candidates"
    od.mkdir(parents=True, exist_ok=True)
    write_json(od / "proposal.json", out)
    ref = Image.open(ref_path(char, cfg["input_reference"])).convert("RGB")
    h, bar = 768, 48
    for r in rows:
        im = Image.open(rd / "candidates" / f"{r['image_id']}.png").convert("RGB")
        a = ref.resize((round(ref.width * h / ref.height), h))
        b = im.resize((round(im.width * h / im.height), h))
        o = Image.new("RGB", (a.width + b.width, h + bar), "white")
        o.paste(a, (0, bar))
        o.paste(b, (a.width, bar))
        d = ImageDraw.Draw(o)
        d.text((8, 6), "Ref1", fill="black")
        tag = "PICK" if r in pick else "pool"
        d.text((a.width + 8, 6), f"{r['image_id']} [{tag}]  age {r['est_age']}  w/len {r['w_len']}  chin {r['chin']}  "
                                 f"Ref1 {r['sim_ref1']}  blur {r['blur']}", fill="black")
        o.save(od / f"{r['image_id']}.png")
    print(json.dumps({k: v for k, v in out.items() if k != "pool"}, ensure_ascii=False, indent=1))
    for r in out["pool"]:
        print(r["image_id"], r["set"], r["est_age"], r["w_len"], r["rank_w_len"], r["chin"], r["rank_chin"],
              r["thin_score"], r["sim_ref1"], r["blur"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preflight", "generate", "check-smoke", "score", "compare", "blind-build",
                                     "blind-serve", "decide", "shape", "ref-cands"])
    ap.add_argument("--scope", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--run", help="覆蓋設定檔的 run（只用於測試程式路徑）")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.run:
        cfg["run"] = args.run
    rd = run_dir(cfg)
    {"preflight": do_preflight, "generate": do_generate, "check-smoke": do_check_smoke, "score": do_score,
     "compare": do_compare, "blind-build": do_blind_build, "blind-serve": do_blind_serve,
     "decide": do_decide, "shape": do_shape, "ref-cands": do_ref_cands}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
