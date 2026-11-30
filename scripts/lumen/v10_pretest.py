"""#8 前置測試：Qwen-Image-Edit-2511（本機）以同角度正典為參考，做 6 張難角度訓練圖候選（configs\\v10\\pretest.yaml）。

模式：
    generate      （comfy；ComfyUI 需已啟動，由 scripts\\run_v10_pretest.ps1 執行）參考正典上傳後比對 SHA-256 → 逐張編輯
    score         （qc）實測角度、估計年齡、對正典（同角度最近、全部平均）、對參考正典（照抄檢查，只記錄）→ scores.json
    import        （qc）圖、量測、臉部裁切寫進 lumen.db（先備份）
    build-review  （qc）「是不是她（上方為正典）」：臉部裁切、隨機、上方正典正面、不放舊錨點題
    decide        （qc）事先定好的判定（decision）→ decision.json

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v10_pretest.py score
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, load, now_iso, sha256  # noqa: E402
import bench  # noqa: E402

CONFIG = APP_DIR / "configs" / "v10" / "pretest.yaml"
GRAPH_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "LoadImage", "FluxKontextImageScale", "ModelSamplingAuraFlow",
               "CFGNorm", "LoraLoaderModelOnly", "TextEncodeQwenImageEditPlus", "FluxKontextMultiReferenceLatentMethod",
               "VAEEncode", "KSampler", "VAEDecode", "SaveImage"}


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def run_dir(cfg):
    d = Path(cfg["experiment_root"]) / cfg["run"]
    if not str(d).upper().startswith("L:"):
        sys.exit("輸出必須在 L:（規則 12）")
    for s in ("candidates", "crops", "logs"):
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


def canon_rows():
    with open(APP_DIR / "docs" / "canon" / "v1.0.csv", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def jobs(cfg):
    out = []
    for n, it in enumerate(cfg["items"], 1):
        text = cfg["template"].format(outfit=it["outfit"], scene=it["scene"], lighting=it["lighting"],
                                      expression=cfg["expression_words"][it["expression"]])
        out.append({**it, "n": n, "seed": cfg["seed_base"] + n, "prompt": " ".join(text.split())})
    return out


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


def do_generate(cfg, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler
    from common import images_on_c_drive
    from lumen.db import load_config
    _, pipe = load("luna")
    rd = run_dir(cfg)
    root = Path(load_config()["data_root"])
    canon = canon_rows()
    log = rd / "logs" / "generation.jsonl"
    done = {r["id"] for r in bench.read_jsonl(log) if r["status"] == "ok"}
    todo = [j for j in jobs(cfg) if j["id"] not in done and not (rd / "candidates" / f"{j['id']}.png").exists()]
    print(f"[{now_iso()}] {len(todo)} 張待生成", flush=True)
    if not todo:
        return
    bench.preflight_retry(cfg["preflight"]["min_free_vram_mib"], cfg["preflight"]["min_free_ram_mib"], cfg["preflight_retry"])
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    bench.wj(rd / "plan.json", {"created_at": now_iso(), "config_sha256": sha256(CONFIG), "generator": cfg["generator"],
                                "jobs": jobs(cfg)})
    before_c = set(images_on_c_drive())
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    failed = []
    for j in todo:
        c = canon[j["ref"]]
        src = root / c["path"]
        if sha256(src) != c["file_sha256"]:
            sys.exit(f"參考正典 {j['ref']} 的 SHA-256 與清單不符；停止")
        name = comfy.upload_image(src, f"lumen_v10_pretest_{j['ref']}.png")
        up = Path(pipe["comfy"]["input_dir"]) / name
        if sha256(up) != sha256(src):
            sys.exit(f"上傳的 {up} 與 {src} 的 SHA-256 不同；停止")
        graph = build_graph(cfg, j, name, f"v10_pretest/{cfg['run']}/{j['id']}")
        nodes = sorted({v["class_type"] for v in graph.values()})
        if not set(nodes) <= GRAPH_NODES:
            sys.exit(f"{j['id']}：圖形含未預期的節點 {sorted(set(nodes) - GRAPH_NODES)}；停止")
        dest = rd / "candidates" / f"{j['id']}.png"
        s = VramSampler(pipe["comfy"]["poll_interval"])
        s.start()
        t0 = time.perf_counter()
        rec = {"id": j["id"], **{k: j[k] for k in ("angle", "ref", "expression", "outfit", "scene", "lighting", "seed", "prompt")},
               "ref_flip_of": c["flip_of"] or None, "ref_file": str(src), "ref_sha256": c["file_sha256"], "upload": name,
               "generator": cfg["generator"], "models": cfg["models"], "sampling": cfg["sampling"], "graph_nodes": nodes,
               "file": str(dest)}
        try:
            entry = comfy.run(graph, cfg["timeout_seconds"])
            imgs = entry["outputs"]["15"]["images"]
            comfy.fetch_image(imgs[0], dest)
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(j["id"])
        finally:
            s.stop()
        rec.update({"seconds": round(time.perf_counter() - t0, 1), "vram_peak_mib": s.peak, "ram_peak_mib": s.ram_peak,
                    "created_at": now_iso()})
        bench.append_jsonl(log, rec)
        print(f"[{now_iso()}] {j['id']} {rec['status']} {rec['seconds']} s，VRAM 峰值 {s.peak} MiB，RAM 峰值 {s.ram_peak} MiB",
              flush=True)
        if failed:
            break
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


def do_score(cfg, args):
    import numpy as np
    from lumen.db import pixel_sha
    from scoring import FaceScorer
    char, pipe = load("luna")
    bcfg = bench.cfg_load()
    rd = run_dir(cfg)
    gens = {r["id"]: r for r in bench.read_jsonl(rd / "logs" / "generation.jsonl") if r["status"] == "ok"}
    scorer = FaceScorer(char, pipe)
    canon = bench.canon_embeddings(bcfg, scorer)
    emb = {c["image_id"]: c for c in canon}
    out = {}
    for k, g in sorted(gens.items()):
        sc = scorer.score(g["file"])
        m = sc["face"] or {}
        bb = m.get("bbox")
        ang = bench.angle_of(bcfg, m.get("yaw"), m.get("pitch")) if bb else None
        row = {"id": k, "angle_prompt": g["angle"], "ref": g["ref"], "expression": g["expression"], "file": g["file"],
               "n_faces": sc["n_faces"], "bbox": bb, "yaw": m.get("yaw"), "pitch": m.get("pitch"), "angle_measured": ang,
               "angle_hit": ang == g["angle"], "est_age": m.get("age"), "blur": m.get("blur"),
               "face_box_px": max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None,
               "sim_ref1": (sc.get("sim") or {}).get("ref1.png"), "similarity": None, "anchor_similarity": None,
               "sim_to_ref_canon": None}
        row["pixel_sha"], row["width"], row["height"] = pixel_sha(g["file"])
        if sc.get("embedding") is not None:
            e = sc["embedding"]
            sims = [(c["image_id"], c["angle"], float(np.dot(e, c["emb"]))) for c in canon]
            same = [s for s in sims if s[1] == ang]
            best = max(same, key=lambda s: s[2]) if same else None
            row.update({"similarity": round(best[2], 4) if best else None, "similarity_canon": best[0] if best else None,
                        "anchor_similarity": round(sum(s[2] for s in sims) / len(sims), 4),
                        "sim_to_ref_canon": round(float(np.dot(e, emb[g["ref"]]["emb"])), 4)})
        out[k] = row
        print(json.dumps({x: row[x] for x in ("id", "angle_prompt", "angle_measured", "yaw", "pitch", "est_age", "similarity",
                                              "anchor_similarity", "sim_to_ref_canon", "sim_ref1")}, ensure_ascii=False), flush=True)
    bench.wj(rd / "scores.json", {"canon": bcfg["canon_reference"], "score_tool": bcfg["score_tool"], "scored_at": now_iso(),
                                  "images": out})


def do_import(cfg, args):
    import face_design as fd
    from lumen.db import connect, load_config, rel
    bcfg = bench.cfg_load()
    rd = run_dir(cfg)
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    gens = {r["id"]: r for r in bench.read_jsonl(rd / "logs" / "generation.jsonl") if r["status"] == "ok"}
    sc = bench.rj(rd / "scores.json", {"images": {}})["images"]
    miss = [k for k in gens if k not in sc]
    if miss:
        sys.exit(f"{miss} 還沒量測（先 score）")
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    todo = [k for k in sorted(gens) if sc[k]["pixel_sha"] not in have]
    print(f"匯入：{len(gens)} 張，資料庫還沒有 {len(todo)} 張", flush=True)
    if not todo:
        return
    fd.snapshot_db("v10_pretest_import")
    now, src = now_iso(), rel(rd / "scores.json", root)
    for k in todo:
        g, s = gens[k], sc[k]
        params = {"experiment": "#8 v1.0 前置測試（本機工具）", "run": cfg["run"], "image_id": k, "angle": g["angle"],
                  "reference": g["ref"], "reference_flip_of": g["ref_flip_of"], "reference_sha256": g["ref_sha256"],
                  "expression": g["expression"], "outfit": g["outfit"], "scene": g["scene"], "lighting": g["lighting"],
                  "models": g["models"], "sampling": g["sampling"]}
        path = rel(g["file"], root)
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, 0, ?, ?)""",
                    (s["pixel_sha"], s["width"], s["height"], path, "Qwen-Image-Edit-2511", g["prompt"], g["seed"],
                     json.dumps(params, ensure_ascii=False), rel(rd, root), rel(rd / "logs" / "generation.jsonl", root), now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, s["pixel_sha"], Path(g["file"]).stat().st_size, now))
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("face_bbox_long", None, s["face_box_px"]), ("blur", None, s["blur"]), ("similarity", "ref1.png", s["sim_ref1"]),
              ("similarity", bcfg["canon_reference"], s["similarity"]),
              ("anchor_similarity", bcfg["canon_reference"], s["anchor_similarity"]),
              ("similarity", f"{bcfg['canon_reference']}:{g['ref']}", s["sim_to_ref_canon"])]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (s["pixel_sha"], metric, v, bcfg["score_tool"], ref, src, now, now))
        if s["bbox"]:
            dest = rd / "crops" / f"{k}.png"
            if not dest.exists():
                bench.make_crop(bcfg, g["file"], s["bbox"], dest)
            con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                           VALUES (?, ?, 'crop', ?, 'v10_pretest.py', ?)""", (rel(dest, root), s["pixel_sha"], dest.stat().st_size, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張")


def do_build_review(cfg, args):
    import face_design as fd
    from lumen.db import connect, init_schema, load_config, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    rv = cfg["review"]
    rd = run_dir(cfg)
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{rv['batch_prefix']}%",)).fetchone()[0]:
        sys.exit(f"已有 {rv['batch_prefix']} 場次；不重建")
    sc = bench.rj(rd / "scores.json", {"images": {}})["images"]
    base, no_crop = [], []
    for k in sorted(sc):
        crop = rd / "crops" / f"{k}.png"
        if not crop.exists():
            no_crop.append(k)
            continue
        base.append({"image_sha": sc[k]["pixel_sha"], "crop": rel(crop, root), "source_ref": k})
    if no_crop:
        print(f"沒有臉部裁切、不放進審核（判定算不是）：{no_crop}")
    fd.snapshot_db("v10_pretest_review")
    init_schema(con)
    batch = f"{rv['batch_prefix']}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, rv["task"], base, batch, rv["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def do_decide(cfg, args):
    from lumen.db import connect, load_config
    rd = run_dir(cfg)
    con = connect(load_config()["db_path"])
    sc = bench.rj(rd / "scores.json", {"images": {}})["images"]
    sha2id = {v["pixel_sha"]: k for k, v in sc.items()}
    rows = con.execute("""SELECT l.image_sha, l.label, l.old, l.reasons, i.is_repeat FROM v_labels_current l
                          JOIN sessions s ON s.id = l.session_id
                          JOIN session_items i ON i.session_id = l.session_id AND i.item_id = l.blind_id
                          WHERE s.batch LIKE ?""", (f"{cfg['review']['batch_prefix']}%",)).fetchall()
    per = {}
    for sha, label, old, reasons, rep in rows:
        if rep or sha not in sha2id:
            continue
        per[sha2id[sha]] = {"label": label, "old": bool(old), "reasons": reasons}
    d = cfg["decision"]
    ok = [k for k in sc if per.get(k, {}).get("label") == "yes" and not per[k]["old"]]
    passed = len(ok) >= d["min_yes_no_k"]
    out = {"decided_at": now_iso(), "rule": d, "answered": len(per), "of": d["of"], "yes_no_k": sorted(ok),
           "n_yes_no_k": len(ok), "passed": passed, "result": d["pass"] if passed else d["fail"], "labels": per}
    bench.wj(rd / "decision.json", out)
    print(json.dumps({k: out[k] for k in ("answered", "n_yes_no_k", "passed", "result")}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["generate", "score", "import", "build-review", "decide"])
    args = ap.parse_args()
    cfg = load_cfg()
    {"generate": do_generate, "score": do_score, "import": do_import, "build-review": do_build_review,
     "decide": do_decide}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
