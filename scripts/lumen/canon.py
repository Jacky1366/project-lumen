"""正典圖庫 v1.0（issue #5；設定 configs\\canon\\v1.yaml；docs/architecture.md 第 5 節）。

補生成（L:\\LumenData\\experiments\\canon_v1\\<gen_run>\\；v0.2 LoRA ck1750 ＋ Distilled，同 v0.2 評估 v02_D 的做法）：
    plan          （qc）220 題：角度組 × 表情 1/3、保守服裝、訓練場景；檢查 forbidden 與標註規則 → plan.json
    generate      （comfy；ComfyUI 需已啟動，由 scripts\\run_canon.ps1 執行）--scale smoke|pilot|full
                  smoke = 前 3 題、pilot = 前 20 題（含冒煙）、full = 全部；已完成的跳過
    smoke-check   （qc）冒煙通過條件：3 張成功、PNG 832×1216、RAM 峰值、C 槽沒有新圖
    score         （qc，CPU）InsightFace：臉框、yaw／pitch、年齡、對 Ref1 相似度、眼睛長寬比 → scores.json
    import        （qc）生成圖匯入 lumen.db（images、image_files、measurements；只新增）
候選與審核：
    pool          （qc）資料庫所有標「是」的圖＋補生成圖 → 自動篩選（設定 filters）→ pool.json、pool.md；
                  通過的圖做臉部裁切（臉框 ×1.35 的正方形，512 px）→ <root>\\crops\\，登記到 image_files
    build-screen  （qc）粗篩「是不是她」場次（審核 App；錨點、重複題、拆段沿用 configs/review.yaml）
                  --source existing|gen；已在粗篩場次出現過的圖不再出
資料庫寫入前先在 db\\snapshots\\ 留一份備份。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\canon.py pool
"""
import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, now_iso, sha256, templates  # noqa: E402
sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import append_jsonl, images_on_c_drive, read_json, read_jsonl, write_json  # noqa: E402
sys.path.append(str(APP_DIR))   # repo 根目錄：lumen 套件
from lumen.db import connect, load_config, pixel_sha, rel  # noqa: E402

CONFIG = APP_DIR / "configs" / "canon" / "v1.yaml"
TOOL = "InsightFace buffalo_l（CPU）"
GENERATOR = "FLUX 3 Klein Distilled"
GROUP_KEY = {"front": "F", "profile-left": "PL", "profile-right": "PR", "looking down": "LD"}
ANGLE_ZH = {"front": "正面", "three-quarter left": "3/4 左", "three-quarter right": "3/4 右", "looking down": "低頭",
            "profile-left": "側臉 左", "profile-right": "側臉 右", "unknown": "未知"}


def cfg_load():
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_root():
    return Path(load_config()["data_root"])


def root_dir(cfg):
    return data_root() / cfg["root"]


def gen_dir(cfg):
    return root_dir(cfg) / cfg["gen_run"]


def angle_of(cfg, yaw, pitch):
    """同 v0.2 reclassify：|pitch| ≥ 15 低頭；|yaw| < 17.5 正面；< 57.5 3/4；其餘側臉；yaw 負 = 畫面左。"""
    if yaw is None or pitch is None:
        return "unknown"
    if abs(pitch) >= cfg["filters"]["down_pitch_abs_min"]:
        return "looking down"
    a, side = abs(yaw), ("left" if yaw < 0 else "right")
    if a < cfg["angles"]["front_max"]:
        return "front"
    if a < cfg["angles"]["profile_min"]:
        return f"three-quarter {side}"
    return f"profile-{side}"


def crop_px(cfg, bbox):
    if not bbox:
        return None
    return round(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * (1 + cfg["filters"]["crop_expand"]))


def snapshot_db(tag):
    dbc = load_config()
    src, out = Path(dbc["db_path"]), Path(dbc["snapshot_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"lumen_{time.strftime('%Y%m%d_%H%M%S')}_before_{tag}.db"
    with closing(sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)) as s, closing(sqlite3.connect(dst)) as d:
        s.backup(d)
    print(f"資料庫備份：{dst}")


# ---------------------------------------------------------------- 補生成

def make_item(g, gname, i, expr, rng, tpl, cp, char, problems):
    from captions import angle_phrase, check_caption
    gs = g["groups"][gname]
    facing = gs["facing"][i % 2] if isinstance(gs["facing"], list) else gs["facing"]
    it = {"group": gname, "angle_class": gs["angle_class"], "facing": facing, "pose": gs.get("pose"),
          "expression": expr, "outfit": rng.choice(g["outfits"]), "scene": rng.choice(g["scenes"]),
          "lighting": rng.choice(g["lighting"]), "framing": g["framing"], "makeup": g["makeup"]}
    desc = tpl["caption_description"].format(
        angle=angle_phrase(cp, it["angle_class"], facing, it["pose"]), framing=cp["framing"][it["framing"]],
        outfit=it["outfit"], expression=g["expressions"][it["expression"]], makeup=it["makeup"],
        scene=cp["scene"][it["scene"]], lighting=cp["lighting"][it["lighting"]])
    it["text"] = char["caption_template"].format(description=desc)
    problems += [f"{gname} {i}：{x}" for x in check_caption(it["text"], char)]
    return it


def realloc_group(g, gname, done, rest, n_rest, tpl, cp, char, problems):
    """正式批次改配額（full_alloc；試點後依事先定好的規則）：試點題不動，正式題截短或補題，表情維持各 1/3。
    截短：依原順序保留表情還沒滿的題；補題：用另一個亂數序列（shuffle_seed + 1 + 組序）產生新題。"""
    exprs = list(g["expressions"])
    total = len(done) + n_rest
    target = {e: total // len(exprs) + (1 if k < total % len(exprs) else 0) for k, e in enumerate(exprs)}
    have = Counter(i["expression"] for i in done)
    keep = []
    for it in rest:
        if len(keep) < n_rest and have[it["expression"]] < target[it["expression"]]:
            keep.append(it)
            have[it["expression"]] += 1
    if len(keep) < n_rest:
        need = [e for e in exprs for _ in range(max(0, target[e] - have[e]))]
        rng = random.Random(g["shuffle_seed"] + 1 + list(g["groups"]).index(gname))
        rng.shuffle(need)
        base = len(done) + len(rest)
        keep += [make_item(g, gname, base + j, e, rng, tpl, cp, char, problems) for j, e in enumerate(need[:n_rest - len(keep)])]
    return keep


def do_plan(cfg, args):
    from captions import angle_phrase, check_caption
    import re
    char, pipe = load("luna")
    g = cfg["generation"]
    tpl = templates(pipe)
    cp = tpl["caption_phrases"]
    forbidden = char["outfit_rules"]["forbidden"]
    problems = [f"服裝「{o}」用到 forbidden {w}" for o in g["outfits"] for w in forbidden
                if re.search(rf"\b{re.escape(w)}", o, re.I)]
    rng = random.Random(g["shuffle_seed"])
    exprs = list(g["expressions"])
    per_group = {}
    for gname, gs in g["groups"].items():
        ex = [exprs[i % len(exprs)] for i in range(gs["n"])]
        rng.shuffle(ex)
        per_group[gname] = [make_item(g, gname, i, ex[i], rng, tpl, cp, char, problems) for i in range(gs["n"])]
    # 順序：前 pilot 題各組輪流（試點每組 5 張；冒煙 = 前 3 題），其餘依組
    order, groups = [], list(per_group)
    idx = {k: 0 for k in groups}
    while len(order) < g["pilot"]:
        for k in groups:
            if len(order) < g["pilot"] and idx[k] < len(per_group[k]):
                order.append(per_group[k][idx[k]])
                idx[k] += 1
    alloc = g.get("full_alloc")
    for k in groups:
        rest = per_group[k][idx[k]:]
        if alloc and k in alloc:
            rest = realloc_group(g, k, per_group[k][:idx[k]], rest, alloc[k], tpl, cp, char, problems)
        order += rest
    lrd =data_root() / "characters" / "luna" / "runs" / g["lora_run"]
    s5 = read_json(lrd / "eval" / "stage5.json", None)
    lora = next(c["file"] for c in s5["checkpoints"]
                if (c["step"] if c["step"] is not None else s5["steps_target"]) == g["checkpoint"])
    od = gen_dir(cfg)
    counts = Counter()
    for n, it in enumerate(order):
        counts[it["group"]] += 1
        it["image_id"] = f"cv1_{GROUP_KEY[it['group']]}_{counts[it['group']]:03d}"
        it["seed"] = g["seed_base"] + n
        it["scale"] = "smoke" if n < g["smoke"] else ("pilot" if n < g["pilot"] else "full")
        it["file"] = str(od / "candidates" / f"{it['image_id']}.png")
    if problems:
        sys.exit("plan 檢查未通過：\n  " + "\n  ".join(problems))
    out = {"prepared_at": now_iso(), "config": str(CONFIG.relative_to(APP_DIR)), "lora": lora,
           "lora_sha256": sha256(lora), "lora_strength": g["lora_strength"], "checkpoint": g["checkpoint"],
           "counts": {"by_group": Counter(i["group"] for i in order),
                      "by_group_expr": Counter(f"{i['group']}|{i['expression']}" for i in order),
                      "by_scale": Counter(i["scale"] for i in order)},
           "items": order}
    if alloc:
        out["full_alloc"] = {"alloc": alloc, "rule": g.get("full_alloc_rule")}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["seed"], i["text"])
    if old and [key(i) for i in old["items"]] != [key(i) for i in order]:
        # 已生成（候選檔存在）的題目必須原封不動；只有還沒生成的題目可以改（改配額），舊版另存
        new = {i["image_id"]: key(i) for i in order}
        made = [i for i in old["items"] if Path(i["file"]).exists()]
        bad = [i["image_id"] for i in made if new.get(i["image_id"]) != key(i)]
        if bad or not alloc:
            sys.exit(f"既有 {od / 'plan.json'} 與重新產生的題目不同（已生成而不同：{bad or '無'}；"
                     f"full_alloc：{'有' if alloc else '無'}）；不覆寫，停止")
        rev = old.get("revision", 0) + 1
        prev = od / f"plan_rev{rev - 1}.json"
        if prev.exists():
            sys.exit(f"{prev} 已存在；不覆寫，停止")
        write_json(prev, old)
        out["revision"], out["previous"] = rev, prev.name
        print(f"plan 改版 {rev}：已生成 {len(made)} 題不變；舊版存為 {prev.name}")
    elif old and old.get("revision"):
        out["revision"], out["previous"] = old["revision"], old.get("previous")
    od.mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    print(json.dumps(out["counts"], ensure_ascii=False, indent=1))
    for it in order[:3]:
        print(it["image_id"], it["seed"], it["text"])


def scale_items(plan, scale):
    keep = {"smoke": {"smoke"}, "pilot": {"smoke", "pilot"}, "full": {"smoke", "pilot", "full"}}[scale]
    return [i for i in plan["items"] if i["scale"] in keep]


def do_generate(cfg, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler
    from eval_lora import GRAPH_NODES, copy_lora
    from s6_eval import t2i_graph
    from v02 import preflight_retry
    char, pipe = load("luna")
    od = gen_dir(cfg)
    plan = read_json(od / "plan.json", None)
    if not plan:
        sys.exit("缺少 plan.json（先 plan）")
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    log_path = od / "generation.jsonl"
    done = {r["image_id"] for r in read_jsonl(log_path) if r["status"] == "ok"}
    items = scale_items(plan, args.scale)
    todo = [i for i in items if i["image_id"] not in done and not Path(i["file"]).exists()]
    print(f"補生成（{args.scale}）：{len(items)} 張，待做 {len(todo)}", flush=True)
    if not todo:
        return
    preflight_retry(pipe["preflight"]["min_free_vram_mib"], pipe["preflight"]["min_free_ram_mib"],
                    {"wait_seconds": 600, "retries": 1})
    c = copy_lora(pipe["evaluation"], plan["lora"])
    if not c["match"] or c["sha256"] != plan["lora_sha256"]:
        sys.exit(f"LoRA 複本 SHA-256 不符：{c}")
    write_json(od / "checkpoint_copy.json", c)
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    gen = {**char["models"]["generation"], **char["generation"]}
    before_c = set(images_on_c_drive())
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed = []
    for n, it in enumerate(todo, 1):
        t0 = time.perf_counter()
        prefix = f"luna/canon_v1/{cfg['gen_run']}/{it['image_id']}"
        graph = t2i_graph(gen, it["text"], it["seed"], prefix, c["lora_name"], plan["lora_strength"])
        nodes = sorted({v["class_type"] for v in graph.values()})
        if not set(nodes) <= GRAPH_NODES:
            sys.exit(f"{it['image_id']}：圖形含未預期的節點（不得掛參考圖）；停止")
        rec = {"image_id": it["image_id"], "group": it["group"], "expression": it["expression"], "seed": it["seed"],
               "prompt": it["text"], "lora": c["lora_name"], "lora_sha256": plan["lora_sha256"], "step": plan["checkpoint"],
               "lora_strength": plan["lora_strength"], "unet": gen["unet"], "steps": gen["steps"], "cfg": gen["cfg"],
               "sampler": gen["sampler"], "scheduler": gen["scheduler"], "width": gen["width"], "height": gen["height"],
               "negative": "zero_out", "graph_nodes": nodes, "scale": args.scale, "file": it["file"]}
        try:
            entry = comfy.run(graph, pipe["timeouts"]["generate"])
            images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
            comfy.fetch_image(images[0], it["file"])
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(it["image_id"])
        rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "created_at": now_iso()})
        append_jsonl(log_path, rec)
        print(f"[{n}/{len(todo)}] {it['image_id']} {rec['status']} {rec['wall_seconds']}s", flush=True)
        if failed:
            break
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    summ = read_json(od / "generate_summary.json", [])
    summ.append({"scale": args.scale, "images": len(todo), "failed": failed, "seconds": round(time.perf_counter() - t_all, 1),
                 "vram_peak_mib": peak, "ram_peak_mib": sampler.ram_peak, "c_drive_new_images": new_c,
                 "finished_at": now_iso()})
    write_json(od / "generate_summary.json", summ)
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"補生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


def do_smoke_check(cfg, args):
    from PIL import Image
    od = gen_dir(cfg)
    plan = read_json(od / "plan.json", None)
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl")}
    gate = cfg["generation"]["smoke_gate"]
    problems = []
    for i in scale_items(plan, "smoke"):
        r = recs.get(i["image_id"])
        if not r or r["status"] != "ok" or not Path(i["file"]).exists():
            problems.append(f"{i['image_id']}：沒有成功的紀錄或檔案")
            continue
        with Image.open(i["file"]) as im:
            if im.format != "PNG" or list(im.size) != gate["size"]:
                problems.append(f"{i['image_id']}：{im.format} {im.size}")
    summ = read_json(od / "generate_summary.json", [])
    ram = max((x["ram_peak_mib"] or 0 for x in summ), default=None)
    if ram is None or ram > gate["max_ram_peak_mib"]:
        problems.append(f"RAM 峰值 {ram}")
    if any(x["c_drive_new_images"] for x in summ):
        problems.append("C 槽有新圖片")
    out = {"checked_at": now_iso(), "problems": problems, "ram_peak_mib": ram,
           "seconds": {k: r.get("wall_seconds") for k, r in recs.items()}}
    write_json(od / "smoke_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if problems:
        sys.exit(f"冒煙未通過：{problems}")


def do_score(cfg, args):
    from scoring import FaceScorer
    from v02 import eye_measure
    char, pipe = load("luna")
    od = gen_dir(cfg)
    plan = read_json(od / "plan.json", None)
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    scores = read_json(od / "scores.json", {"images": {}})
    todo = [i for i in plan["items"] if i["image_id"] in recs and i["image_id"] not in scores["images"]]
    print(f"量測：已有 {len(scores['images'])}，待做 {len(todo)}", flush=True)
    if not todo:
        return
    primary = char["references"]["primary_reference"]
    scorer = FaceScorer(char, pipe)
    for i in todo:
        sc = scorer.score(i["file"])
        m = sc["face"] or {}
        eye = eye_measure(scorer, i["file"]) if m else {"ear_mean": None}
        psha, w, h = pixel_sha(i["file"])
        row = {"image_id": i["image_id"], "group": i["group"], "expression": i["expression"], "file": i["file"],
               "pixel_sha": psha, "width": w, "height": h, "n_faces": sc["n_faces"], "bbox": m.get("bbox"),
               "yaw": m.get("yaw"), "pitch": m.get("pitch"), "est_age": m.get("age"),
               "sim_ref1": (sc.get("sim") or {}).get(primary), "sims": sc.get("sim"),
               "anchor_similarity": sc.get("anchor_similarity"), **eye}
        row["angle"] = angle_of(cfg, row["yaw"], row["pitch"])
        row["crop_px"] = crop_px(cfg, row["bbox"])
        scores["images"][i["image_id"]] = row
        print(f"{i['image_id']}: {ANGLE_ZH[row['angle']]}（目標 {i['group']}）臉框裁切 {row['crop_px']} 年齡 {row['est_age']} "
              f"EAR {row.get('ear_mean')} Ref1 {row['sim_ref1']}", flush=True)
    scores["scored_at"] = now_iso()
    scores["tool"] = TOOL
    write_json(od / "scores.json", scores)


def do_import(cfg, args):
    od = gen_dir(cfg)
    root = data_root()
    plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    scores = read_json(od / "scores.json", {"images": {}})["images"]
    con = connect(load_config()["db_path"])
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    todo = [k for k in scores if scores[k]["pixel_sha"] not in have]
    print(f"匯入：量測過 {len(scores)} 張，資料庫還沒有的 {len(todo)} 張", flush=True)
    if not todo:
        return
    snapshot_db("canon_import")
    now = now_iso()
    src_gen, src_sc = rel(od / "generation.jsonl", root), rel(od / "scores.json", root)
    for k in todo:
        s, r, p = scores[k], recs[k], plan[k]
        path = rel(s["file"], root)
        params = {k2: r[k2] for k2 in ("unet", "steps", "cfg", "sampler", "scheduler", "width", "height", "negative",
                                       "lora_strength", "lora_sha256")}
        params.update({"group": p["group"], "expression": p["expression"], "outfit": p["outfit"], "scene": p["scene"],
                       "lighting": p["lighting"], "image_id": k})
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                    (s["pixel_sha"], s["width"], s["height"], path, GENERATOR, r["lora"], f"ck{r['step']}", r["prompt"],
                     r["seed"], json.dumps(params, ensure_ascii=False), rel(od, root), src_gen, now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, s["pixel_sha"], Path(s["file"]).stat().st_size, now))
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("ear_mean", None, s.get("ear_mean")), ("face_bbox_long", None,
                                                      max(s["bbox"][2] - s["bbox"][0], s["bbox"][3] - s["bbox"][1]) if s["bbox"] else None),
              ("similarity", "anchor(ref1+ref2)", s.get("anchor_similarity"))]
        ms += [("similarity", ref, v) for ref, v in (s.get("sims") or {}).items()]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (s["pixel_sha"], metric, v, TOOL, ref, src_sc, now, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張（images、image_files、measurements）")


# ---------------------------------------------------------------- 候選池

def existing_measurements(con, root):
    """標「是」的既有圖的量測：features.json（像素 SHA）＞ v0.2 scores.json ＞ 資料庫 measurements（同 #5 計畫的分析）。"""
    M = {}
    feat = read_json(root / "analysis" / "_features" / "features.json", {})
    for sha, f in feat.items():
        if f.get("face"):
            M[sha] = {"yaw": f["yaw"], "pitch": f["pitch"], "age": f["est_age"], "bbox": f["bbox"], "ear": f.get("ear_mean"),
                      "src": "analysis/_features/features.json"}
    path2sha = {r[0]: r[1] for r in con.execute("SELECT path, image_sha FROM image_files WHERE image_sha IS NOT NULL")}
    for p in ("experiments/v02/20261115_b001/eval/scores.json",
              "characters/luna/runs/20261115_v02full001/eval/v02eval/scores.json"):
        ims = read_json(root / p, {}).get("images", {})
        for e in (ims.values() if isinstance(ims, dict) else ims):
            f = e.get("file") or e.get("path")
            sha = path2sha.get(rel(f, root)) if f else None
            if not sha or sha in M:
                continue
            face = e.get("face") or {}
            M[sha] = {"yaw": e.get("head_yaw", face.get("yaw")), "pitch": e.get("head_pitch", face.get("pitch")),
                      "age": e.get("est_age", face.get("age")), "bbox": e.get("bbox") or face.get("bbox"),
                      "ear": e.get("ear_mean"), "src": p}
    for r in con.execute("""SELECT image_sha, metric, value FROM v_measurements_latest
                            WHERE metric IN ('est_age', 'head_yaw', 'head_pitch')"""):
        m = M.setdefault(r[0], {"src": "lumen.db measurements"})
        m.setdefault({"est_age": "age", "head_yaw": "yaw", "head_pitch": "pitch"}[r[1]], r[2])
    return M


def check(cfg, c):
    """自動篩選；回傳不通過的原因（空 = 通過）。"""
    f = cfg["filters"]
    why = []
    if c["generator"] not in f["generators"] or c["edited"] == 1:
        why.append("後製／外部修圖或生成器不在範圍")
    if f["never_old"] and c["ever_old"]:
        why.append("曾被標 old")
    if f["never_no"] and c["ever_no"]:
        why.append("曾被標不是")
    if c["age"] is None or c["age"] < f["age_min"]:
        why.append(f"年齡 < {f['age_min']} 或沒有量測")
    down = c["pitch"] is not None and abs(c["pitch"]) >= f["down_pitch_abs_min"]
    if c["ear"] is not None and c["ear"] < f["eye_open_min"] and not down:
        why.append("閉眼（眼睛長寬比）")
    if c["crop_px"] is None or c["crop_px"] < f["crop_min_px"]:
        why.append(f"臉部裁切 < {f['crop_min_px']} px")
    return why


def make_crop(cfg, src, bbox, dest):
    from PIL import Image
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + cfg["filters"]["crop_expand"]) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    with open(src, "rb") as fh:
        img = Image.open(fh).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.crop(box).resize((cfg["crop"]["size"],) * 2, Image.LANCZOS).save(dest)


def do_pool(cfg, args):
    root = data_root()
    con = connect(load_config()["db_path"])
    M = existing_measurements(con, root)
    cands = {}
    for r in con.execute("""SELECT l.image_sha sha, i.path, i.generator, i.edited, i.params,
                                   SUM(l.label = 'yes') yes_n, MAX(l.old) ever_old, SUM(l.label = 'no') no_n
                            FROM v_labels_current l JOIN images i ON i.sha = l.image_sha
                            WHERE IFNULL(l.is_anchor, 0) = 0
                            GROUP BY l.image_sha HAVING yes_n > 0"""):
        m = M.get(r["sha"], {})
        cands[r["sha"]] = {"sha": r["sha"], "source": "existing", "path": r["path"], "generator": r["generator"],
                           "edited": r["edited"], "ever_old": bool(r["ever_old"]), "ever_no": (r["no_n"] or 0) > 0,
                           "yaw": m.get("yaw"), "pitch": m.get("pitch"), "age": m.get("age"), "bbox": m.get("bbox"),
                           "ear": m.get("ear"), "measure_src": m.get("src")}
    od = gen_dir(cfg)
    scores = read_json(od / "scores.json", {"images": {}})["images"]
    indb = {r[0] for r in con.execute("SELECT sha FROM images")}
    not_imported = [k for k, s in scores.items() if s["pixel_sha"] not in indb]
    if not_imported:
        print(f"注意：{len(not_imported)} 張補生成圖還沒匯入資料庫，這次不列入（先 import）")
    for k, s in scores.items():
        if s["pixel_sha"] not in indb:
            continue
        labs = con.execute("""SELECT SUM(label = 'no'), MAX(old) FROM v_labels_current WHERE image_sha = ?""",
                           (s["pixel_sha"],)).fetchone()
        cands.setdefault(s["pixel_sha"], {
            "sha": s["pixel_sha"], "source": "gen", "image_id": k, "target_group": s["group"],
            "path": rel(s["file"], root), "generator": GENERATOR, "edited": 0, "ever_old": bool(labs[1]),
            "ever_no": (labs[0] or 0) > 0, "yaw": s["yaw"], "pitch": s["pitch"], "age": s["est_age"], "bbox": s["bbox"],
            "ear": s.get("ear_mean"), "measure_src": rel(od / "scores.json", root)})
    for c in cands.values():
        c["angle"] = angle_of(cfg, c["yaw"], c["pitch"])
        c["crop_px"] = crop_px(cfg, c["bbox"])
        c["fail"] = check(cfg, c)
        c["pass"] = not c["fail"]
        c["generator_priority"] = cfg["filters"]["generators"].get(c["generator"])
    # 通過的做裁切並登記（已存在就沿用）
    crops_dir = root_dir(cfg) / cfg["crop"]["dir"]
    new_rows = []
    now = now_iso()
    for c in cands.values():
        if not c["pass"]:
            continue
        dest = crops_dir / f"{c['sha'][:16]}.png"
        c["crop"] = rel(dest, root)
        if not dest.exists():
            make_crop(cfg, root / c["path"], c["bbox"], dest)
        new_rows.append((c["crop"], c["sha"], dest.stat().st_size, now))
    have = {r[0] for r in con.execute("SELECT path FROM image_files WHERE path LIKE ?", (f"{cfg['root']}/{cfg['crop']['dir']}/%",))}
    add = [r for r in new_rows if r[0] not in have]
    if add:
        snapshot_db("canon_pool")
        con.executemany("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                           VALUES (?, ?, 'crop', ?, 'canon.py', ?)""", add)
        con.commit()
    rows = sorted(cands.values(), key=lambda c: (c["source"], c["sha"]))
    C = Counter
    summ = {"built_at": now_iso(), "filters": cfg["filters"], "n": len(rows),
            "by_source": C(c["source"] for c in rows),
            "pass_by_source": C(c["source"] for c in rows if c["pass"]),
            "pass_by_angle": {s: C(ANGLE_ZH[c["angle"]] for c in rows if c["pass"] and c["source"] == s) for s in ("existing", "gen")},
            "pass_by_generator": C(c["generator"] for c in rows if c["pass"]),
            "fail_reasons": C(w for c in rows for w in c["fail"]),
            "crops_added": len(add)}
    write_json(root_dir(cfg) / "pool.json", {**summ, "candidates": rows})
    L = [f"# 正典 v1.0 候選池（{summ['built_at']}）", "", f"設定：configs/canon/v1.yaml；全部 {len(rows)} 張，通過 "
         f"{sum(c['pass'] for c in rows)} 張", "", "| 來源 | 全部 | 通過 |", "| --- | --- | --- |"]
    for s in ("existing", "gen"):
        L.append(f"| {s} | {summ['by_source'].get(s, 0)} | {summ['pass_by_source'].get(s, 0)} |")
    L += ["", "| 角度 | 既有通過 | 補生成通過 |", "| --- | --- | --- |"]
    for a in ANGLE_ZH.values():
        e, g = summ["pass_by_angle"]["existing"].get(a, 0), summ["pass_by_angle"]["gen"].get(a, 0)
        if e or g:
            L.append(f"| {a} | {e} | {g} |")
    L += ["", "不通過原因（可重複計）：", ""] + [f"- {k}：{v}" for k, v in summ["fail_reasons"].most_common()]
    L += ["", "通過的生成器：", ""] + [f"- {k}：{v}" for k, v in summ["pass_by_generator"].most_common()]
    (root_dir(cfg) / "pool.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def do_build_screen(cfg, args):
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    pool = read_json(root_dir(cfg) / "pool.json", None)
    if not pool:
        sys.exit("缺少 pool.json（先 pool）")
    from lumen.db import init_schema
    con = connect(load_config()["db_path"])
    snapshot_db("canon_screen")
    init_schema(con)   # 正式資料庫升級到 schema v2（只新增表與欄位；同審核 App 開啟時）
    prefix = cfg["review"]["batch_prefix"]
    seen = {r[0] for r in con.execute("""SELECT DISTINCT si.image_sha FROM session_items si JOIN sessions s ON s.id = si.session_id
                                          WHERE s.batch LIKE ? AND si.is_anchor = 0""", (f"{prefix}%",))}
    base = [{"image_sha": c["sha"], "crop": c["crop"], "source_ref": c.get("image_id") or c["sha"][:16]}
            for c in pool["candidates"] if c["pass"] and c["source"] == args.source and c["sha"] not in seen]
    if args.scale and args.source == "gen":
        plan = read_json(gen_dir(cfg) / "plan.json", None)
        ids = {i["image_id"] for i in scale_items(plan, args.scale)}
        base = [b for b in base if b["source_ref"] in ids]
    if not base:
        sys.exit(f"沒有待粗篩的候選（source={args.source}）")
    batch = f"{prefix}_{args.source}{'_' + args.scale if args.scale and args.source == 'gen' else ''}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, "yes_no", base, batch, cfg["review"]["screen_seed"])
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_anchor), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        note = json.loads(con.execute("SELECT note FROM sessions WHERE id = ?", (sid,)).fetchone()[0])
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1] - n[2]}、錨點 {n[1]}、重複 {n[2]}），預估 {note['est_minutes']} 分；"
              f"http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "generate": do_generate, "smoke-check": do_smoke_check, "score": do_score,
             "import": do_import, "pool": do_pool, "build-screen": do_build_screen}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--scale", choices=["smoke", "pilot", "full"])
    ap.add_argument("--source", choices=["existing", "gen"], default="existing")
    args = ap.parse_args()
    if args.mode == "generate" and not args.scale:
        sys.exit("generate 需要 --scale")
    modes[args.mode](cfg_load(), args)


if __name__ == "__main__":
    main()
