"""臉部重新設計實驗 階段 B：正典候選（issue #13；設定 configs\\face_design\\b.yaml；prompt 全文 experiments\\face_design\\prompts.md）。

唯一參考圖：reference_derived\\canon_src_fd2_G_A_G3_03.png（G3_03 原圖的唯讀複製；送出前比對 SHA-256）。
階段 B 的產出絕不當參考圖。gpt-image（a.yaml 的 tools.gpt，同一固定版本）edit 模式。
6 角度 × 3 表情；冒煙 3 → 試點 18（含冒煙）→ 正式 72；服裝、光線、場景依固定種子輪替。
資料：L:\\LumenData\\experiments\\face_design\\<run>\\（plan.json、candidates\\、calls.jsonl、scores.json）。

    plan       → plan.json（已存在且內容不同就停止；--replan：已送過的題目必須完全不變，舊檔存成 plan_v<n>.json 後改寫）
               v2（b.yaml）：試點、正式改用「B 樣板 v2」＋ v2 的服裝與耳環；角度、表情、光線、場景分配不變
    sheet      --scale：G3_03＋該規模的圖縮圖總覽 → compare\\<scale>.jpg
    manifest   plan＋scores＋目視標記 leak_marks.json（服裝、配件是否仍有參考圖滲透；HA1 試點另標髮型是否符合；只標記、不淘汰）→ manifest.csv
    estimate   --scale：已花費（本 run）＋到該規模為止還沒完成的題目 × 每張預估，對照上限
    generate   --scale smoke | pilot（含冒煙）| full（全部）；每張最多 max_attempts 次；
               OpenAI 額度用完（stop_on）不重試、直接停止；calls.jsonl 只新增
    score      （CPU）InsightFace：臉框、臉部裁切、yaw／pitch、實測角度、估計年齡、
               Ref1 相似度（規則 14b）、對 G3_03 的相似度與 Δyaw／Δpitch（只記錄，不參與判定）→ scores.json

金鑰只從環境變數讀，不寫檔、不印出。
用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\face_design_b.py generate --scale smoke
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_design as fd  # noqa: E402
from common import APP_DIR, load, now_iso, sha256  # noqa: E402
from m1_common import append_jsonl, images_on_c_drive, read_json, read_jsonl, write_json  # noqa: E402
from lumen.db import load_config, pixel_sha  # noqa: E402

CONFIG = APP_DIR / "configs" / "face_design" / "b.yaml"
GA = {"front": "F", "three_quarter_left": "TL", "three_quarter_right": "TR", "profile_left": "PL",
      "profile_right": "PR", "looking_down": "D"}
EA = {"calm": "C", "soft_smile": "S", "closed_smile": "M"}
SCALES = {"smoke": {"smoke"}, "pilot": {"smoke", "pilot"}, "full": {"smoke", "pilot", "full"}}


def cfg_load():
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["a"] = fd.cfg_load()
    return cfg


def run_dir(cfg):
    return Path(load_config()["data_root"]) / cfg["root"] / cfg["run"]


def read_prompts(cfg):
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    blk = {m.group(1): m.group(2).strip()
           for m in re.finditer(r"^### (B 樣板(?: v2)?|B 角度|B 表情)\s*$.*?^```text\n(.*?)^```", text, re.M | re.S)}
    need = {"B 樣板", "B 角度", "B 表情"} | ({cfg["v2"]["template"]} if cfg.get("v2") else set())
    if not need <= set(blk):
        sys.exit(f"prompts.md 解析失敗：找到 {sorted(blk)}")
    lines = lambda s: dict(ln.split(": ", 1) for ln in s.splitlines() if ln.strip())   # noqa: E731
    ang, exp = lines(blk["B 角度"]), lines(blk["B 表情"])
    if set(ang) != set(cfg["groups"]) or set(exp) != set(cfg["expressions"]):
        sys.exit(f"prompts.md 的角度／表情和 b.yaml 不一致：{sorted(ang)} {sorted(exp)}")
    return blk, ang, exp


def cycler(rng, xs, n):
    """把清單洗牌後重複接起來，取前 n 個（各值出現次數平均）。"""
    out = []
    while len(out) < n:
        ys = list(xs)
        rng.shuffle(ys)
        out += ys
    return out[:n]


def do_plan(cfg, args):
    blk, ang, exp = read_prompts(cfg)
    v2 = cfg.get("v2")
    od = run_dir(cfg)
    smoke = {tuple(x) for x in cfg["smoke"]}
    cells = [(g, e) for g in cfg["groups"] for e in cfg["expressions"]]
    slots = [(g, e, 1, "smoke" if (g, e) in smoke else "pilot") for g, e in cells]
    slots += [(g, e, k, "full") for k in range(2, 2 + cfg["full_per_cell"]) for g, e in cells]
    rng = random.Random(cfg["shuffle_seed"])
    outs, lights, scenes = (cycler(rng, cfg[k], len(slots)) for k in ("outfits", "lighting", "scenes"))
    ears = [None] * len(slots)
    if v2:   # v2 只換服裝、耳環與樣板；試點排在正式前面，試點 15 張服裝各不相同
        idx = [n for n, s in enumerate(slots) if s[3] in v2["scales"]]
        rng2 = random.Random(v2["shuffle_seed"])
        for n, o2, e2 in zip(idx, cycler(rng2, v2["outfits"], len(idx)), cycler(rng2, v2["earrings"], len(idx))):
            outs[n], ears[n] = o2, e2
    items = []
    for (g, e, k, scale), o, ea, li, sc in zip(slots, outs, ears, lights, scenes):
        ver = "v2" if v2 and scale in v2["scales"] else "v1"
        tpl = blk[v2["template"]] if ver == "v2" else blk["B 樣板"]
        text = (tpl.replace("{ANGLE}", ang[g]).replace("{EXPRESSION}", exp[e]).replace("{OUTFIT}", o)
                .replace("{EARRINGS}", ea or "").replace("{LIGHTING}", li).replace("{SCENE}", sc))
        items.append({"image_id": f"fb1_{GA[g]}_{EA[e]}_{k:02d}", "tool": cfg["tool"], "scale": scale, "group": g,
                      "expression": e, "prompt_version": ver, "outfit": o, "earrings": ea, "lighting": li, "scene": sc,
                      "reference": None, "reference_id": cfg["reference_id"], "input_file": cfg["reference"],
                      "input_sha256": cfg["reference_sha256"], "text": text})
    out = {"prepared_at": now_iso(), "config": str(CONFIG.relative_to(APP_DIR)), "prompts": cfg["prompts"],
           "prompts_sha256": sha256(APP_DIR / cfg["prompts"]), "items": items}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["text"], i["input_sha256"], i["scale"])   # noqa: E731
    if old:
        if [key(i) for i in old["items"]] == [key(i) for i in items]:
            print("plan.json 已存在且相同")
            return
        if not args.replan:
            sys.exit(f"既有 {od / 'plan.json'} 內容不同；不覆寫，停止（確定要改未送出的題目才加 --replan）")
        sent = {c["image_id"] for c in read_jsonl(od / "calls.jsonl")}
        oldk, newk = {i["image_id"]: key(i) for i in old["items"]}, {i["image_id"]: key(i) for i in items}
        bad = sorted(i for i in sent if oldk.get(i) != newk.get(i))
        if bad:
            sys.exit(f"--replan：已送過的題目內容會變 {bad}；停止")
        n = 1
        while (od / f"plan_v{n}.json").exists():
            n += 1
        (od / f"plan_v{n}.json").write_bytes((od / "plan.json").read_bytes())
        out["replaced"] = {"previous": f"plan_v{n}.json", "changed": sum(oldk.get(i) != v for i, v in newk.items())}
        write_json(od / "plan.json", out)
        print(f"plan：舊檔存成 plan_v{n}.json；{out['replaced']['changed']} 題改變（已送過的 {len(sent)} 題不變）")
        return
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    from collections import Counter
    print(f"plan：{len(items)} 題 → {od / 'plan.json'}；{dict(Counter(i['scale'] for i in items))}")


def shared_spent(cfg):
    """同一個階段 B 預算裡其他 run 的花費（b.yaml 的 shared_budget_runs，例如髮型對照實驗）。"""
    return sum(fd.spent(read_jsonl(run_dir(dict(cfg, run=r)) / "calls.jsonl")) for r in cfg.get("shared_budget_runs", []))


def unit_est(cfg, calls):
    return max([c["cost_usd"] for c in calls if c.get("cost_usd")] + [cfg["estimate_usd"]])


def todo_items(cfg, plan, calls, scale):
    done = {c["image_id"] for c in calls if c["status"] == "ok"}
    return [i for i in plan["items"] if i["scale"] in SCALES[scale] and i["image_id"] not in done]


def do_estimate(cfg, args):
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    calls = read_jsonl(od / "calls.jsonl")
    todo = todo_items(cfg, plan, calls, args.scale or "full")
    tot, u = fd.spent(calls) + shared_spent(cfg), unit_est(cfg, calls)
    print(f"已花費（B，含 {cfg.get('shared_budget_runs', [])}）：${tot:.4f}；到 {args.scale or 'full'} 為止剩 {len(todo)} 張 × ${u:.4f}；"
          f"預估總額 ${tot + len(todo) * u:.2f}／上限 ${cfg['budget_usd']}（剩 ${cfg['budget_usd'] - tot:.2f}）")
    if tot + len(todo) * u > cfg["budget_usd"]:
        sys.exit("超過上限")


def do_generate(cfg, args):
    t = cfg["a"]["tools"][cfg["tool"]]
    key = fd.get_key(t["key_env"])
    if not key:
        sys.exit(f"{t['key_env']}：沒有；停止")
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    calls = read_jsonl(od / "calls.jsonl")
    other = shared_spent(cfg)
    before_c = images_on_c_drive()
    for it in [i for i in plan["items"] if i["scale"] in SCALES[args.scale]]:
        mine = [c for c in calls if c["image_id"] == it["image_id"]]
        if any(c["status"] == "ok" for c in mine):
            continue
        if len(mine) >= cfg["max_attempts"]:
            print(f"{it['image_id']}：已送 {len(mine)} 次都失敗，不再送")
            continue
        unit, tot = unit_est(cfg, calls), fd.spent(calls) + other
        if tot + unit > cfg["budget_usd"]:
            print(f"預算：已花 ${tot:.4f}＋這張約 ${unit:.3f} > ${cfg['budget_usd']}，停止")
            break
        if sha256(Path(it["input_file"])) != cfg["reference_sha256"]:
            sys.exit(f"參考圖 {it['input_file']} 的 SHA-256 和 b.yaml 不同；停止")
        t0 = time.perf_counter()
        try:
            rec, img, usd = fd.call_gpt(t, it, key)
        except (requests.RequestException, KeyError, ValueError) as e:
            rec, img, usd = {"status": "error", "error": f"{type(e).__name__}: {e}"}, None, 0.0
        rec = {"image_id": it["image_id"], "tool": cfg["tool"], "model": t["model"], "attempt": len(mine) + 1,
               "started_at": now_iso(), "seconds": round(time.perf_counter() - t0, 1), **rec,
               "input_image": cfg["reference_id"], "cost_usd": round(usd, 6)}
        if img:
            dest = od / "candidates" / f"{it['image_id']}.{fd.ext_of(img)}"
            if dest.exists():
                sys.exit(f"{dest} 已存在；不覆寫，停止")
            dest.write_bytes(img)
            psha, w, h = pixel_sha(dest)
            rec.update({"file": str(dest), "width": w, "height": h, "pixel_sha": psha, "file_sha256": sha256(dest)})
        append_jsonl(od / "calls.jsonl", rec)
        calls.append(rec)
        print(f"{it['image_id']}：{rec['status']} {rec['seconds']}s ${usd:.4f}"
              + (f" {rec.get('width')}×{rec.get('height')}" if img else f" {str(rec.get('error'))[:300]}"), flush=True)
        err = json.dumps(rec.get("error"), ensure_ascii=False) if not img else ""
        if any(s in err for s in cfg["stop_on"]):
            print("OpenAI 額度用完：不重試，停止")
            break
    new_c = sorted(set(images_on_c_drive()) - set(before_c))
    print(f"本 run ${fd.spent(calls):.4f}；B 累計花費（含共用預算的 run）${fd.spent(calls) + other:.4f}／上限 ${cfg['budget_usd']}；C 槽新圖片：{new_c or '無'}")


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


def do_score(cfg, args):
    from scoring import FaceScorer, main_face, read_image, face_metrics
    char, pipe = load("luna")
    od = run_dir(cfg)
    plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
    calls = [c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"]
    scores = read_json(od / "scores.json", {"images": {}})
    todo = [c for c in calls if c["image_id"] not in scores["images"]]
    if not todo:
        print("沒有新圖要量")
        return
    scorer = FaceScorer(char, pipe)
    rimg = read_image(cfg["reference"])
    rf = main_face(scorer.app.get(rimg))
    r_emb, r_m = rf.normed_embedding, face_metrics(rf, rimg)
    m_ = cfg["measure"]
    for c in todo:
        sc = scorer.score(c["file"])
        m = sc["face"] or {}
        bb = m.get("bbox")
        crop = round(max(bb[2] - bb[0], bb[3] - bb[1]) * (1 + m_["crop_expand"])) if bb else None
        p = plan[c["image_id"]]
        yaw, pitch = m.get("yaw"), m.get("pitch")
        row = {"image_id": c["image_id"], "tool": c["tool"], "file": c["file"], "width": c["width"], "height": c["height"],
               "group": p["group"], "expression": p["expression"], "n_faces": sc["n_faces"], "bbox": bb,
               "crop_px": crop, "crop_ok": bool(crop and crop >= m_["crop_min_px"]), "yaw": yaw, "pitch": pitch,
               "angle_measured": angle_of(cfg, yaw, pitch) if bb else None, "est_age": m.get("age"),
               "age_ok": bool(m.get("age") is not None and m["age"] >= m_["age_min"]),
               "sim_ref1": (sc.get("sim") or {}).get("ref1.png"),
               "sim_g3_03": round(float(sc["embedding"] @ r_emb), 4) if sc.get("embedding") is not None else None,
               "d_yaw_g3_03": round(yaw - r_m["yaw"], 1) if yaw is not None else None,
               "d_pitch_g3_03": round(pitch - r_m["pitch"], 1) if pitch is not None else None}
        scores["images"][c["image_id"]] = row
        print(json.dumps({k: v for k, v in row.items() if k not in ("file", "bbox", "tool")}, ensure_ascii=False))
    scores["reference"] = {"id": cfg["reference_id"], "yaw": r_m["yaw"], "pitch": r_m["pitch"], "age": r_m.get("age")}
    scores["scored_at"] = now_iso()
    write_json(od / "scores.json", scores)


def do_sheet(cfg, args):
    from PIL import Image, ImageDraw, ImageFont
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None)["items"]
    ok = {c["image_id"]: c["file"] for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    sc = read_json(od / "scores.json", {"images": {}})["images"]
    ids = [i["image_id"] for i in plan if i["scale"] == args.scale and i["image_id"] in ok]
    tiles = [(cfg["reference_id"], cfg["reference"])] + [(i, ok[i]) for i in ids]
    w, h, cols = 400, 600, 6
    rows = -(-len(tiles) // cols)
    dest = od / "compare" / f"{args.scale}.jpg"
    if dest.exists():
        sys.exit(f"{dest} 已存在；不覆寫")
    canvas = Image.new("RGB", (w * cols, (h + 40) * rows), "white")
    font = ImageFont.truetype("arial.ttf", 22)
    d = ImageDraw.Draw(canvas)
    for n, (i, f) in enumerate(tiles):
        x, y = w * (n % cols), (h + 40) * (n // cols)
        canvas.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
        s = sc.get(i)
        d.text((x + 6, y + h + 8), f"{i}  age {s['est_age']}" if s else i, fill="black", font=font)
    dest.parent.mkdir(exist_ok=True)
    canvas.save(dest, quality=90)
    print(f"縮圖總覽（{len(ids)} 張＋G3_03）：{dest}")


MANIFEST = ["image_id", "shot_item", "outfit", "group", "model", "reference", "seed", "similarity", "anchor_similarity",
            "head_yaw", "head_pitch", "est_age", "blur", "face_size", "scene_score", "status", "reject_reason", "created_at",
            # 階段 B 另加（只記錄）
            "scale", "prompt_version", "expression", "earrings", "angle_measured", "sim_g3_03",
            "outfit_leak", "earring_leak", "hair_mark", "leak_note", "leak_judged_by"]


def do_manifest(cfg, args):
    import csv
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None)["items"]
    ok = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    sc = read_json(od / "scores.json", {"images": {}})["images"]
    marks = read_json(od / "leak_marks.json", {"judged_by": "", "marks": {}})
    rows = []
    for it in plan:
        c, s, m = ok.get(it["image_id"]), sc.get(it["image_id"], {}), marks["marks"].get(it["image_id"], {})
        if not c:
            continue
        bb = s.get("bbox")
        rows.append({"image_id": it["image_id"], "shot_item": f"{it['group']}/{it['expression']}", "outfit": it["outfit"],
                     "group": it["group"], "model": c["model"], "reference": cfg["reference_id"], "seed": "",
                     "similarity": s.get("sim_ref1"), "anchor_similarity": "", "head_yaw": s.get("yaw"),
                     "head_pitch": s.get("pitch"), "est_age": s.get("est_age"), "blur": "",
                     "face_size": round(max(bb[2] - bb[0], bb[3] - bb[1])) if bb else "", "scene_score": "",
                     "status": "pending", "reject_reason": "", "created_at": c["started_at"], "scale": it["scale"],
                     "prompt_version": it.get("prompt_version", "v1"), "expression": it["expression"],
                     "earrings": it.get("earrings") or "", "angle_measured": s.get("angle_measured"),
                     "sim_g3_03": s.get("sim_g3_03"), "outfit_leak": m.get("outfit_leak", ""),
                     "earring_leak": m.get("earring_leak", ""), "hair_mark": m.get("hair_mark", ""), "leak_note": m.get("note", ""),
                     "leak_judged_by": marks["judged_by"] if m else ""})
    with open(od / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, MANIFEST)
        wr.writeheader()
        wr.writerows(rows)
    print(f"manifest.csv：{len(rows)} 列；有目視標記 {sum(1 for r in rows if r['outfit_leak'])} 張 → {od / 'manifest.csv'}")


def do_import(cfg, args):
    """本 run 指定規模的圖＋臉部裁切寫進 lumen.db（同 face_design.py 的 import；外部生成、只當實驗）。"""
    from lumen.db import connect, rel
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    od = run_dir(cfg)
    plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
    calls = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"
             and plan[c["image_id"]]["scale"] == args.scale}
    sc = read_json(od / "scores.json", {"images": {}})["images"]
    miss = [k for k in calls if k not in sc]
    if miss:
        sys.exit(f"{miss} 還沒量測（先 score）")
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    have_files = {r[0] for r in con.execute("SELECT path FROM image_files")}
    todo = [k for k in calls if calls[k]["pixel_sha"] not in have]
    crop_todo = [k for k in calls if sc[k]["bbox"] and sc[k]["crop_ok"]
                 and rel(od / "crops" / f"{k}.png", root) not in have_files]
    print(f"匯入：{len(calls)} 張，資料庫還沒有 {len(todo)} 張；要做的臉部裁切 {len(crop_todo)} 張", flush=True)
    if not todo and not crop_todo:
        return
    fd.snapshot_db("face_design_b_import")
    now = now_iso()
    for k in todo:
        c, p, s = calls[k], plan[k], sc[k]
        t = cfg["a"]["tools"][c["tool"]]
        params = {"experiment": "#13 face_design stage B", "external_generated": True, "commercial": "experiment_only",
                  "tool": t["name"], "model": c["model"], "reference": cfg["reference_id"], "image_id": k,
                  "scale": p["scale"], "prompt_version": p.get("prompt_version"), "hair": p.get("hair"),
                  "group": p["group"], "expression": p["expression"], "outfit": p["outfit"], "earrings": p.get("earrings"),
                  "lighting": p["lighting"], "scene": p["scene"], "cost_usd": c.get("cost_usd"),
                  "request_id": c.get("request_id") or c.get("response_id")}
        path = rel(c["file"], root)
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL, ?, ?, 0, ?, ?)""",
                    (c["pixel_sha"], c["width"], c["height"], path, t["generator"], p["text"],
                     json.dumps(params, ensure_ascii=False), rel(od, root), rel(od / "calls.jsonl", root), now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, c["pixel_sha"], Path(c["file"]).stat().st_size, now))
        bb = s["bbox"]
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("face_bbox_long", None, max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None),
              ("similarity", "ref1.png", s["sim_ref1"]), ("similarity", cfg["reference_id"], s["sim_g3_03"])]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (c["pixel_sha"], metric, v, fd.SCORE_TOOL, ref, rel(od / "scores.json", root), now, now))
    for k in crop_todo:
        dest = od / "crops" / f"{k}.png"
        if not dest.exists():
            fd.make_crop(cfg, calls[k]["file"], sc[k]["bbox"], dest)
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'crop', ?, 'face_design_b.py', ?)""", (rel(dest, root), calls[k]["pixel_sha"], dest.stat().st_size, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張、臉部裁切 {len(crop_todo)} 張")


def do_build_review(cfg, args):
    """粗篩場（#13 計畫第 5 節）：問「是不是她」、臉部裁切、隨機、10% 重複、不放錨點；只放本 run 指定規模的圖。"""
    from lumen.db import connect, init_schema, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    root = Path(load_config()["data_root"])
    od = run_dir(cfg)
    rv = cfg.get("review_run") or cfg["review"]
    con = connect(load_config()["db_path"])
    prefix = rv["batch_prefix"]
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
    base = []
    for c in read_jsonl(od / "calls.jsonl"):
        if c["status"] != "ok" or plan[c["image_id"]]["scale"] != args.scale:
            continue
        crop = od / "crops" / f"{c['image_id']}.png"
        if not crop.exists():
            print(f"{c['image_id']}：沒有臉部裁切，不放進粗篩場")
            continue
        base.append({"image_sha": c["pixel_sha"], "crop": rel(crop, root), "source_ref": c["image_id"]})
    fd.snapshot_db("face_design_b_review")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, rv.get("task", "yes_no"), base, batch, rv["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "estimate": do_estimate, "generate": do_generate, "score": do_score,
             "sheet": do_sheet, "manifest": do_manifest}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--scale", choices=list(SCALES))
    ap.add_argument("--replan", action="store_true")
    args = ap.parse_args()
    if args.mode in ("generate", "sheet") and not args.scale:
        sys.exit(f"{args.mode} 需要 --scale")
    modes[args.mode](cfg_load(), args)


if __name__ == "__main__":
    main()
