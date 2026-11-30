"""評估基準 bench_v1（#6；計畫與決定：issue #6、docs\\decisions\\0005-bench-v1.md）。

設定：configs\\bench\\bench.yaml（受測 LoRA、量測、審核）、bench_v1_spec.yaml（題目規格）、
bench_v1.yaml（凍結的 108 題）＋ bench_v1.sha256、rules_v1.yaml（判定規則）。

模式：
    build          依規格產生 bench_v1.yaml 與 SHA-256（已存在就停止：凍結後不改，只能另開 bench_v2）
    verify         比對 bench_v1.yaml 的 SHA-256，並重新由規格產生、逐題比對
    generate       （comfy 環境；ComfyUI 需已啟動，由 scripts\\run_bench.ps1 執行）--model v02 --scale smoke|full
                   文字生圖：不掛參考圖、不經 upsampler、Distilled、LoRA ＋ 每題固定 seed
    score          （qc）逐張量測：臉數、臉框、角度（實測）、估計年齡、模糊；
                   相似度對正典 v1.0（similarity = 實測角度同組最近的正典；anchor_similarity = 對全部正典平均）；
                   舊標準（對 Ref1）另欄 → scores.json
    import         （qc）圖、量測（reference = canon:v1.0）、臉部裁切寫進 lumen.db（先備份資料庫）
    build-review   （qc）--session A：「是不是她」（頁面上方固定放正典正面）、臉部裁切、隨機、10% 重複、不放舊錨點
                   --session B／C --model v10 --base v02：同題同 seed 的成對比較（B 哪張比較像她、C 哪張比較老），左右平衡、10% 重複
    status         題數、已生成、已量測、已匯入

輸出：L:\\LumenData\\characters\\luna\\runs\\<run>\\eval\\bench_v1\\（img\\、crops\\、generation.jsonl、scores.json）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\bench.py score --model v02 --scale smoke
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, load, now_iso, sha256  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))   # repo 根目錄：lumen 套件（放最後，不遮住既有模組）
from lumen.bench.build import build_questions, questions_sha, smoke_ids  # noqa: E402

CFG = APP_DIR / "configs" / "bench" / "bench.yaml"
GRAPH_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "ConditioningZeroOut",
               "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "SaveImage", "LoraLoaderModelOnly"}


def rj(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def wj(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def read_jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def append_jsonl(p, rec):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cfg_load():
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def spec_path(cfg):
    return APP_DIR / "configs" / "bench" / f"{cfg['bench']}_spec.yaml"


# ---- 題目 ----

def canon_combos(spec):
    """正典 16 張的（服裝、場景、光線），場景與光線換成本規格的文字。"""
    plan = {i["image_id"]: i for i in rj(spec["canon_plan"])["items"]}
    out = set()
    with open(APP_DIR / spec["canon_csv"], encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i = plan[r["flip_of"] or r["image_id"]]
            out.add((i["outfit"], spec["canon_scene_map"].get(i["scene"], i["scene"]),
                     spec["canon_lighting_map"].get(i["lighting"], i["lighting"])))
    return out


def make_questions(spec):
    from captions import check_caption
    char, _ = load("luna")
    qs = build_questions(spec, char["trigger_word"], canon_combos(spec))
    bad = [f"{q['id']}：{p}" for q in qs for p in check_caption(q["text"], char)]
    if bad:
        sys.exit("題目文字檢查未通過：\n  " + "\n  ".join(bad))
    return qs


def file_sha(p):
    """檔案 SHA-256（換行一律以 LF 計：.gitattributes 固定 eol=lf，另外防止 Windows 取出時改成 CRLF）。"""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def do_build(cfg, args):
    qp, sp = APP_DIR / cfg["questions"], APP_DIR / cfg["questions_sha"]
    if qp.exists() or sp.exists():
        sys.exit(f"{qp.name} 已存在（凍結後不改；要改題目請另開新版本）")
    spec = yaml.safe_load(spec_path(cfg).read_text(encoding="utf-8"))
    qs = make_questions(spec)
    sm = smoke_ids(spec, qs)
    head = (f"# {spec['version']}：凍結的固定題目（#6；由 scripts\\lumen\\bench.py build 依 {spec_path(cfg).name} 產生，"
            f"{now_iso()}）\n# 不得修改：bench.py 每次執行先比對 {sp.name}；要改題目只能另開新版本\n")
    body = {"version": spec["version"], "canon": spec["canon"], "n": len(qs), "content_sha256": questions_sha(qs),
            "smoke": sm, "questions": qs}
    lines = [head, yaml.safe_dump({k: v for k, v in body.items() if k != "questions"}, allow_unicode=True, sort_keys=False),
             "questions:\n"]
    lines += ["  - " + json.dumps(q, ensure_ascii=False) + "\n" for q in qs]   # 一題一行（JSON 是合法的 YAML 流式寫法）
    qp.write_text("".join(lines), encoding="utf-8", newline="\n")   # LF（.gitattributes eol=lf）
    sp.write_text(f"{file_sha(qp)}  {qp.name}\n", encoding="utf-8", newline="\n")
    print(f"已產生 {qp}（{len(qs)} 題；冒煙 {sm}）；SHA-256 {file_sha(qp)}")


def load_questions(cfg):
    qp, sp = APP_DIR / cfg["questions"], APP_DIR / cfg["questions_sha"]
    if not qp.exists() or not sp.exists():
        sys.exit(f"缺少 {qp.name} 或 {sp.name}（先 build）")
    want = sp.read_text(encoding="utf-8").split()[0]
    got = file_sha(qp)
    if got != want:
        sys.exit(f"{qp.name} 的 SHA-256 {got} 與 {sp.name} 的 {want} 不同（題目已凍結，不得修改）；停止")
    d = yaml.safe_load(qp.read_text(encoding="utf-8"))
    if questions_sha(d["questions"]) != d["content_sha256"]:
        sys.exit("題目內容的 SHA-256 與檔頭不符；停止")
    return d


def do_verify(cfg, args):
    d = load_questions(cfg)
    spec = yaml.safe_load(spec_path(cfg).read_text(encoding="utf-8"))
    qs = make_questions(spec)
    diff = [q["id"] for q, r in zip(qs, d["questions"]) if q != r]
    if diff or len(qs) != len(d["questions"]):
        sys.exit(f"由規格重新產生的題目與凍結版不同：{diff[:10]}")
    print(f"{cfg['bench']}：{d['n']} 題，SHA-256 相符，由規格重新產生逐題相同")


def selected(d, scale):
    if scale == "smoke":
        ids = set(d["smoke"])
        return [q for q in d["questions"] if q["id"] in ids]
    return list(d["questions"])


# ---- 受測模型與輸出位置 ----

def model_info(cfg, pipe, name):
    if name not in cfg["models"]:
        sys.exit(f"bench.yaml 的 models 沒有 {name}（有：{list(cfg['models'])}）")
    m = cfg["models"][name]
    rd = Path(pipe["paths"]["characters_dir"]) / "luna" / "runs" / m["run"]
    s5 = rj(rd / "eval" / "stage5.json")
    if not s5:
        sys.exit(f"缺少 {rd / 'eval' / 'stage5.json'}")
    f = None
    for c in s5["checkpoints"]:
        if (c["step"] if c["step"] is not None else s5["steps_target"]) == m["checkpoint"]:
            f = c["file"]
    if not f:
        sys.exit(f"{m['run']} 沒有步數 {m['checkpoint']} 的 checkpoint")
    od = rd / "eval" / cfg["bench"]
    if not str(od).upper().startswith("L:"):
        sys.exit(f"輸出必須在 L:（規則 12）：{od}")
    return {**m, "name": name, "run_dir": rd, "out": od, "lora_file": f}


def image_id(q, mi):
    return f"{q['id']}_{mi['name']}"


# ---- generate ----

def preflight_retry(min_v, min_r, pr):
    import psutil
    from check_vram import query_vram
    for attempt in range(pr["retries"] + 1):
        v = query_vram()["free"]
        ram = round(psutil.virtual_memory().available / 2**20)
        ok = v >= min_v and ram >= min_r
        print(f"[{now_iso()}] 第 {attempt + 1} 次檢查：可用 VRAM {v} MiB（需要 ≥ {min_v}）、可用 RAM {ram} MiB（需要 ≥ {min_r}）"
              f" → {'通過' if ok else '不足'}", flush=True)
        if ok:
            return
        if attempt < pr["retries"]:
            time.sleep(pr["wait_seconds"])
    sys.exit("VRAM／RAM 重試後仍不足；停止（不降低門檻、不關閉程式）")


def do_generate(cfg, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler
    from common import images_on_c_drive
    from eval_lora import copy_lora
    from s6_eval import t2i_graph
    char, pipe = load("luna")
    d = load_questions(cfg)
    mi = model_info(cfg, pipe, args.model)
    od = mi["out"]
    (od / "img").mkdir(parents=True, exist_ok=True)
    log = od / "generation.jsonl"
    done = {r["image_id"] for r in read_jsonl(log) if r["status"] == "ok"}
    items = selected(d, args.scale)
    todo = [q for q in items if image_id(q, mi) not in done and not (od / "img" / f"{image_id(q, mi)}.png").exists()]
    print(f"{cfg['bench']} {mi['label']}（{args.scale}）：{len(items)} 題，待做 {len(todo)}", flush=True)
    if not todo:
        return
    preflight_retry(pipe["preflight"]["min_free_vram_mib"], pipe["preflight"]["min_free_ram_mib"], cfg["preflight_retry"])
    lsha = sha256(mi["lora_file"])
    cp = copy_lora(pipe["evaluation"], mi["lora_file"])
    if not cp["match"] or cp["sha256"] != lsha:
        sys.exit(f"LoRA 複本 SHA-256 不符：{cp}")
    wj(od / "checkpoint_copy.json", cp)
    gen = {**char["models"]["generation"], **char["generation"]}
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    print(f"生成設定：unet {gen['unet']}、{gen['steps']} 步、cfg {gen['cfg']}、{gen['sampler']}/{gen['scheduler']}、"
          f"{gen['width']}×{gen['height']}；LoRA {cp['lora_name']} 強度 {mi['lora_strength']}", flush=True)
    before_c = set(images_on_c_drive())
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed = []
    for n, q in enumerate(todo, 1):
        iid = image_id(q, mi)
        t0 = time.perf_counter()
        prefix = pipe["comfy"]["output_prefix"].format(character="luna", run=mi["run"]) + f"/{cfg['bench']}/{iid}"
        graph = t2i_graph(gen, q["text"], q["seed"], prefix, cp["lora_name"], mi["lora_strength"])
        nodes = sorted({v["class_type"] for v in graph.values()})
        if not set(nodes) <= GRAPH_NODES:
            sys.exit(f"{iid}：圖形含未預期的節點 {sorted(set(nodes) - GRAPH_NODES)}（不得掛參考圖）；停止")
        isamp = VramSampler(pipe["comfy"]["poll_interval"])
        isamp.start()
        rec = {"image_id": iid, "bench": cfg["bench"], "question": q["id"], "model": mi["name"], "seed": q["seed"],
               "prompt": q["text"], "lora": cp["lora_name"], "lora_file": mi["lora_file"], "lora_sha256": lsha,
               "lora_strength": mi["lora_strength"], "checkpoint": mi["checkpoint"], "unet": gen["unet"],
               "steps": gen["steps"], "cfg": gen["cfg"], "sampler": gen["sampler"], "scheduler": gen["scheduler"],
               "width": gen["width"], "height": gen["height"], "negative": "zero_out", "graph_nodes": nodes,
               "file": str(od / "img" / f"{iid}.png")}
        try:
            entry = comfy.run(graph, pipe["timeouts"]["generate"])
            images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
            comfy.fetch_image(images[0], rec["file"])
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(iid)
        finally:
            isamp.stop()
        rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "vram_peak_mib": isamp.peak,
                    "ram_peak_mib": isamp.ram_peak, "created_at": now_iso()})
        append_jsonl(log, rec)
        print(f"[{n}/{len(todo)}] {iid} {rec['status']} {rec['wall_seconds']}s VRAM {isamp.peak} RAM {isamp.ram_peak}", flush=True)
        if failed:
            break
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    summ = rj(od / "generate_summary.json", [])
    summ.append({"scale": args.scale, "model": mi["name"], "images": len(todo), "failed": failed,
                 "seconds": round(time.perf_counter() - t_all, 1), "vram_peak_mib": peak, "ram_peak_mib": sampler.ram_peak,
                 "c_drive_new_images": new_c, "finished_at": now_iso()})
    wj(od / "generate_summary.json", summ)
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


# ---- score ----

def angle_of(cfg, yaw, pitch):
    a = cfg["angles"]
    if yaw is None:
        return None
    if abs(pitch) >= a["down_pitch_abs_min"]:
        return "looking_down"
    if abs(yaw) < a["front_max"]:
        return "front"
    side = "left" if yaw < 0 else "right"
    return f"three_quarter_{side}" if abs(yaw) < a["profile_min"] else f"profile_{side}"


def canon_embeddings(cfg, scorer):
    """正典 v1.0 每張（含翻轉圖）的臉部特徵：[{image_id, angle, flip_of, emb}]。"""
    from lumen.db import load_config
    from scoring import main_face, read_image
    root = Path(load_config()["data_root"])
    out = []
    with open(APP_DIR / "docs" / "canon" / f"v{cfg['canon_version'].lstrip('v')}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = root / r["path"]
            if sha256(p) != r["file_sha256"]:
                sys.exit(f"正典 {r['image_id']} 的檔案 SHA-256 與清單不符；停止")
            face = main_face(scorer.app.get(read_image(p)))
            if face is None:
                sys.exit(f"正典 {r['image_id']} 偵測不到臉；停止")
            out.append({"image_id": r["image_id"], "angle": r["angle"], "flip_of": r["flip_of"] or None,
                        "emb": face.normed_embedding})
    return out


def do_score(cfg, args):
    import numpy as np
    from lumen.db import pixel_sha
    from scoring import FaceScorer
    char, pipe = load("luna")
    d = load_questions(cfg)
    mi = model_info(cfg, pipe, args.model)
    od = mi["out"]
    qs = {q["id"]: q for q in d["questions"]}
    gens = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    scores = rj(od / "scores.json", {"images": {}})
    todo = [k for k in gens if k not in scores["images"]]
    if not todo:
        print("沒有新圖要量")
        return
    scorer = FaceScorer(char, pipe)
    canon = canon_embeddings(cfg, scorer)
    m_ = cfg["measure"]
    blur_min = pipe["gate"]["quality"]["blur_min"]
    for k in sorted(todo):
        g = gens[k]
        q = qs[g["question"]]
        sc = scorer.score(g["file"])
        m = sc["face"] or {}
        bb = m.get("bbox")
        yaw, pitch = m.get("yaw"), m.get("pitch")
        ang = angle_of(cfg, yaw, pitch) if bb else None
        row = {"image_id": k, "question": q["id"], "model": mi["name"], "file": g["file"], "pixel_sha": None,
               "angle_prompt": q["angle"], "expression": q["expression"], "n_faces": sc["n_faces"], "bbox": bb,
               "face_box_px": max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None, "yaw": yaw, "pitch": pitch,
               "angle_measured": ang, "angle_hit": (ang == q["angle"]) if ang else False, "est_age": m.get("age"),
               "blur": m.get("blur"), "sim_ref1": (sc.get("sim") or {}).get("ref1.png")}
        if sc.get("embedding") is not None:
            e = sc["embedding"]
            sims = [(c["image_id"], c["angle"], float(np.dot(e, c["emb"]))) for c in canon]
            same = [s for s in sims if s[1] == ang]
            best = max(same, key=lambda s: s[2]) if same else None
            row.update({"similarity": round(best[2], 4) if best else None, "similarity_canon": best[0] if best else None,
                        "anchor_similarity": round(sum(s[2] for s in sims) / len(sims), 4),
                        "max_any_canon": round(max(s[2] for s in sims), 4)})
        row["gates"] = {"single_face": sc["n_faces"] == 1, "age_ok": bool(m.get("age") is not None and m["age"] >= m_["age_min"]),
                        "face_box_ok": bool(row["face_box_px"] and row["face_box_px"] >= m_["face_box_min_px"]),
                        "blur_ok": bool(m.get("blur") is not None and m["blur"] >= blur_min)}
        row["pixel_sha"], row["width"], row["height"] = pixel_sha(g["file"])
        scores["images"][k] = row
        print(json.dumps({x: v for x, v in row.items() if x not in ("file", "bbox", "pixel_sha")}, ensure_ascii=False), flush=True)
    scores.update({"canon": cfg["canon_reference"], "canon_images": [{x: c[x] for x in ("image_id", "angle", "flip_of")} for c in canon],
                   "score_tool": cfg["score_tool"], "scored_at": now_iso()})
    wj(od / "scores.json", scores)


# ---- import ----

def make_crop(cfg, src, bbox, dest):
    from PIL import Image
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + cfg["measure"]["crop_expand"]) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    with open(src, "rb") as fh:
        img = Image.open(fh).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.crop(box).resize((cfg["measure"]["crop_size"],) * 2, Image.LANCZOS).save(dest)


def do_import(cfg, args):
    import face_design as fd
    from lumen.db import connect, load_config, rel
    _, pipe = load("luna")
    d = load_questions(cfg)
    mi = model_info(cfg, pipe, args.model)
    od = mi["out"]
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    ids = {image_id(q, mi) for q in selected(d, args.scale)}
    gens = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok" and r["image_id"] in ids}
    sc = rj(od / "scores.json", {"images": {}})["images"]
    miss = [k for k in gens if k not in sc]
    if miss:
        sys.exit(f"{miss} 還沒量測（先 score）")
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    have_files = {r[0] for r in con.execute("SELECT path FROM image_files")}
    todo = [k for k in sorted(gens) if sc[k]["pixel_sha"] not in have]
    crop_todo = [k for k in sorted(gens) if sc[k]["bbox"] and rel(od / "crops" / f"{k}.png", root) not in have_files]
    print(f"匯入：{len(gens)} 張，資料庫還沒有 {len(todo)} 張；要做的臉部裁切 {len(crop_todo)} 張", flush=True)
    if not todo and not crop_todo:
        return
    fd.snapshot_db(f"bench_import_{mi['name']}")
    now = now_iso()
    src = rel(od / "scores.json", root)
    for k in todo:
        g, s = gens[k], sc[k]
        w, h = s["width"], s["height"]
        params = {"bench": cfg["bench"], "question": g["question"], "model": mi["name"], "lora_strength": g["lora_strength"],
                  "lora_sha256": g["lora_sha256"], "steps": g["steps"], "cfg": g["cfg"], "sampler": g["sampler"],
                  "scheduler": g["scheduler"], "unet": g["unet"]}
        path = rel(g["file"], root)
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                    (s["pixel_sha"], w, h, path, "FLUX 3 Klein Distilled", g["lora"], g["checkpoint"], g["prompt"], g["seed"],
                     json.dumps(params, ensure_ascii=False), rel(mi["run_dir"], root), rel(od / "generation.jsonl", root), now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, s["pixel_sha"], Path(g["file"]).stat().st_size, now))
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("face_bbox_long", None, s["face_box_px"]), ("blur", None, s["blur"]),
              ("similarity", "ref1.png", s["sim_ref1"]),
              ("similarity", cfg["canon_reference"], s.get("similarity")),
              ("anchor_similarity", cfg["canon_reference"], s.get("anchor_similarity"))]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (s["pixel_sha"], metric, v, cfg["score_tool"], ref, src, now, now))
    for k in crop_todo:
        dest = od / "crops" / f"{k}.png"
        if not dest.exists():
            make_crop(cfg, gens[k]["file"], sc[k]["bbox"], dest)
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'crop', ?, 'bench.py', ?)""", (rel(dest, root), sc[k]["pixel_sha"], dest.stat().st_size, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張、臉部裁切 {len(crop_todo)} 張")


# ---- build-review ----

def do_build_review(cfg, args):
    import face_design as fd
    from lumen.db import connect, init_schema, load_config, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    if args.session in ("B", "C"):
        return build_pairs(cfg, args)
    _, pipe = load("luna")
    rcfg = review_config()
    d = load_questions(cfg)
    mi = model_info(cfg, pipe, args.model)
    od = mi["out"]
    rv = cfg["review"]["A"]
    task = rcfg["tasks"].get(rv["task"])
    if not task or not task.get("ref"):
        sys.exit(f"configs\\review.yaml 沒有 {rv['task']}（或沒有 ref）")
    root = Path(load_config()["data_root"])
    if not (root / task["ref"]["path"]).exists():
        sys.exit(f"正典正面圖不存在：{task['ref']['path']}")
    con = connect(load_config()["db_path"])
    prefix = f"{rv['batch_prefix']}_{mi['name']}_{args.scale}"
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    sc = rj(od / "scores.json", {"images": {}})["images"]
    base, no_crop = [], []
    have_files = {r[0] for r in con.execute("SELECT path FROM image_files WHERE role = 'crop'")}
    for q in selected(d, args.scale):
        k = image_id(q, mi)
        crop = od / "crops" / f"{k}.png"
        if k not in sc:
            sys.exit(f"{k} 還沒量測／匯入（先 score、import）")
        if not crop.exists() or rel(crop, root) not in have_files:
            no_crop.append(k)
            continue
        base.append({"image_sha": sc[k]["pixel_sha"], "crop": rel(crop, root), "source_ref": k})
    if no_crop:
        print(f"沒有臉部裁切、不放進審核（判定時算「不是」）：{no_crop}")
    fd.snapshot_db(f"bench_review_{mi['name']}")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, rv["task"], base, batch, cfg["review"]["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def pair_base(d, scale, new, old, seed):
    """同題同 seed 的新版 vs 對照版：兩邊都要有臉部裁切；左右用固定種子洗牌後一半新版在左（左右平衡）。
    回傳 (base, 缺裁切的題)。source_ref = <題>|L=<模型>|R=<模型>。"""
    import random
    qs = [q for q in selected(d, scale)]
    rng = random.Random(seed)
    sides = [True] * (len(qs) // 2) + [False] * (len(qs) - len(qs) // 2)
    rng.shuffle(sides)
    base, miss = [], []
    for q, new_left in zip(qs, sides):
        a, b = new["crops"].get(q["id"]), old["crops"].get(q["id"])
        if not a or not b:
            miss.append(q["id"])
            continue
        L, R = (new, old) if new_left else (old, new)
        base.append({"left_sha": L["sha"][q["id"]], "right_sha": R["sha"][q["id"]], "left_crop": L["crops"][q["id"]],
                     "right_crop": R["crops"][q["id"]], "source_ref": f"{q['id']}|L={L['name']}|R={R['name']}"})
    return base, miss


def build_pairs(cfg, args):
    """B 場「哪張比較像她」、C 場「哪張比較老」：--model（新版）vs --base（對照版，預設 v02）；不放正典、10% 重複。"""
    import face_design as fd
    from lumen.db import connect, init_schema, load_config, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    _, pipe = load("luna")
    rcfg = review_config()
    d = load_questions(cfg)
    rv = cfg["review"][args.session]
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    have_files = {r[0] for r in con.execute("SELECT path FROM image_files WHERE role = 'crop'")}
    side = {}
    for name in (args.model, args.base):
        mi = model_info(cfg, pipe, name)
        sc = rj(mi["out"] / "scores.json", {"images": {}})["images"]
        crops, shas = {}, {}
        for q in selected(d, args.scale):
            k = image_id(q, mi)
            c = mi["out"] / "crops" / f"{k}.png"
            if k in sc and c.exists() and rel(c, root) in have_files:
                crops[q["id"]], shas[q["id"]] = rel(c, root), sc[k]["pixel_sha"]
        side[name] = {"name": name, "crops": crops, "sha": shas}
    prefix = f"{rv['batch_prefix']}_{args.model}_vs_{args.base}_{args.scale}"
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}_2%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    seed = cfg["review"]["seed"] + (1 if args.session == "B" else 2)
    base, miss = pair_base(d, args.scale, side[args.model], side[args.base], seed)
    if miss:
        print(f"任一邊沒有臉部裁切、不放進成對比較：{miss}")
    fd.snapshot_db(f"bench_review_{args.session}_{args.model}")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, rv["task"], base, batch, seed, anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        left_new = sum(1 for b in base if f"|L={args.model}|" in b["source_ref"])
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}；新版在左 {left_new}／{len(base)}）；"
              f"http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def do_status(cfg, args):
    _, pipe = load("luna")
    d = load_questions(cfg)
    mi = model_info(cfg, pipe, args.model)
    od = mi["out"]
    ids = [image_id(q, mi) for q in selected(d, args.scale)]
    gens = {r["image_id"] for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    sc = rj(od / "scores.json", {"images": {}})["images"]
    print(f"{cfg['bench']} {mi['label']}（{args.scale}）：{len(ids)} 題；已生成 {sum(i in gens for i in ids)}、"
          f"已量測 {sum(i in sc for i in ids)}；輸出 {od}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "verify", "generate", "score", "import", "build-review", "status"])
    ap.add_argument("--model", default="v02")
    ap.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--session", default="A", choices=["A", "B", "C"])
    ap.add_argument("--base", default="v02", help="B、C 場的對照版")
    args = ap.parse_args()
    cfg = cfg_load()
    {"build": do_build, "verify": do_verify, "generate": do_generate, "score": do_score, "import": do_import,
     "build-review": do_build_review, "status": do_status}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
