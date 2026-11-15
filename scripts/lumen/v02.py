"""v0.2（docs/v02-plan.md；設定 configs\\v02_dataset\\plan.yaml、判定規則 configs\\v02_dataset\\decision.yaml）。

B 生成（L:\\LumenData\\experiments\\v02\\<run>\\；擴寫 scripts\\m1_upsample.py、生成 scripts\\m1_generate.py）：
    prepare        依 draw 規則重新抽題並與設定檔的 48 題逐項比對；upsampler、flux3base 對 luna.yaml／m6 run002 比對；
                   參考圖 SHA-256、C 槽基準
    preflight      VRAM／RAM（不足就等 preflight_retry.wait_seconds 再查，最多 retries 次，仍不足就停止）
    dry-run        （comfy）每張工作的參考圖接線、擴寫文字、seed、解析度、模型、negative、不掛 LoRA；unet 全檔 SHA-256
    score          （qc）s3_gate.evaluate 逐張＋預篩（prescreen）＋角度重新歸類＋眼睛長寬比 → eval\\scores.json
    check-smoke    冒煙 3 張的通過條件
    blind1-build／blind1-serve／blind1-merge   第 1 場盲測（預篩通過的 B；加速盲測頁）
    expr-sheet     預篩通過的 B 臉部裁切接觸表（Claude 目視表情用）→ eval\\expr_review\\
資料集與訓練（L:\\LumenData\\characters\\luna\\runs\\<v02_run>\\）：
    assemble       A＋B → 睜眼、表情、重複、照抄上限 → dataset\\（圖＋標註）、eval\\assemble.json；< min_images 就停止
評估（<v02_run>\\eval\\<out>\\）：
    eval-prepare   選 20 題（與 expected 比對）、v0.1 重用圖的設定比對 → plan.json
    eval-generate  （comfy）v02_D、v02_B、v01_B 新生成（--scale smoke／full）
    eval-smoke-check、eval-score（qc）
    blind2-build／blind2-serve／blind2-merge   第 2 場盲測（80 張）
    pw-build／pw-serve／pw-analyze             成對比較（年齡；只記錄）
    decide         decision.yaml → decision.json
    c-check        C 槽新圖片／新模型檔

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v02.py <mode> [--scale smoke|full] [--tag x]
"""
import argparse
import json
import math
import random
import shutil
import statistics as st
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, note_flags, now_iso, ref_path, sha256  # noqa: E402
from common import run_dir as luna_run_dir  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import (append_jsonl, images_on_c_drive, jobs, load_config, read_json, read_jsonl, ref_items,  # noqa: E402
                       upsample_key, write_json)
from m1_common import run_dir as exp_run_dir  # noqa: E402

DEFAULT_CONFIG = "configs/v02_dataset/plan.yaml"
DECISION = APP_DIR / "configs" / "v02_dataset" / "decision.yaml"
ANGLE_ZH = {"front": "正面", "three-quarter left": "3/4 左", "three-quarter right": "3/4 右", "looking down": "低頭",
            "profile": "側臉", "profile-left": "側臉（左）", "profile-right": "側臉（右）"}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), 4) if vals else None


def v01_dir(cfg):
    _, pipe = load("luna")
    return Path(pipe["paths"]["characters_dir"]) / "luna" / "runs" / cfg["v01_run"]


def v02_dir(cfg, create=False):
    _, pipe = load("luna")
    d = Path(pipe["paths"]["characters_dir"]) / "luna" / "runs" / cfg["v02_run"]
    if create:
        return luna_run_dir(pipe, "luna", cfg["v02_run"])
    if not d.exists():
        sys.exit(f"{d} 不存在（先 assemble）")
    return d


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


def c_new(base):
    import judge_wrinkle as jw
    return sorted(set(images_on_c_drive()) - set(base["images"])), jw.c_drive_new_files(base["epoch"])


# ---------------- B：prepare、preflight、dry-run ----------------

def draw_instructions(cfg):
    """依 draw 規則從 v0.1 拍攝清單重新抽 48 題（prepare 用來比對設定檔）。"""
    shots = sorted(read_json(v01_dir(cfg) / "plan" / "shot_list.json", []), key=lambda s: s["shot_item"])
    m6 = {i["id"] for i in yaml.safe_load((APP_DIR / cfg["m6_config"]).read_text(encoding="utf-8"))["instructions"]}
    _, pipe = load("luna")
    tpl = yaml.safe_load((APP_DIR / pipe["instruction_templates_file"]).read_text(encoding="utf-8"))
    old_expr = tpl["instruction_phrases"]["expression"]
    dr = cfg["draw"]
    rng = random.Random(dr["seed"])
    out, n = [], 0
    for spec in dr["order"]:
        pool = [s for s in shots if s["angle"] == spec["angle"] and s["shot_item"] not in m6]
        pick = rng.sample(pool, spec["n"])
        exprs = [e for e, k in spec["expressions"].items() for _ in range(k)]
        if len(exprs) != spec["n"]:
            sys.exit(f"draw {spec['angle']}：表情張數 {len(exprs)} ≠ {spec['n']}")
        for s, e in zip(pick, exprs):
            n += 1
            old = old_expr[s["expression"]]
            if s["instruction"].count(old) != 1:
                sys.exit(f"{s['shot_item']}：指令中表情片段「{old}」不是剛好 1 次")
            out.append({"id": f"V{n:02d}", "source_shot_item": s["shot_item"], "group": s["group"], "angle": spec["angle"],
                        "facing": s["facing"], "scene": s["scene"], "lighting": s["lighting"], "framing": s["framing"],
                        "expression": e, "source_expression": s["expression"], "makeup": s["makeup"],
                        "outfit": s["outfit"], "references": s["references"], "seeds": [dr["seed_base"] + n],
                        "source_seed": s["seed"], "text": s["instruction"].replace(old, dr["expression_text"][e])})
    return out


def do_prepare(cfg, rd, args):
    char, _ = load("luna")
    problems = []
    want = draw_instructions(cfg)
    got = cfg["instructions"]
    if len(want) != len(got):
        problems.append(f"題數 {len(got)} ≠ 抽題 {len(want)}")
    for w, g in zip(want, got):
        diff = [k for k in w if w[k] != g.get(k)]
        if diff:
            problems.append(f"{g.get('id')}：與抽題結果不同 {diff}")
        flip = cfg["ref_rotation"]["r1"].get(f"{g['id']}_s0")
        if (flip == "ref1_flip") != (g["references"][0] == "ref1_flip.png") or g["references"][1:] != ["ref2.png"]:
            problems.append(f"{g['id']}：ref_rotation {flip} 與 v0.1 拍攝清單參考圖 {g['references']} 不符")
        if (g["facing"] == "frame-right") != (flip == "ref1_flip"):
            problems.append(f"{g['id']}：朝右才用 ref1_flip（facing {g['facing']}、{flip}）")
    if cfg["upsampler"] != char["models"]["upsampler"]:
        problems.append("upsampler 設定與 luna.yaml models.upsampler 不同")
    m6 = yaml.safe_load((APP_DIR / cfg["m6_config"]).read_text(encoding="utf-8"))
    if cfg["models"]["flux3base"] != m6["models"]["flux3base"]:
        problems.append("flux3base 與 m6 run002 的 B 設定不同")
    if problems:
        sys.exit("prepare 未通過：\n  " + "\n  ".join(problems))
    if not (rd / "logs" / "c_drive_baseline.json").exists():
        write_json(rd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso(),
                                                            "epoch": time.time()})
    ref_sha = {r: sha256(p) for r, (p, _) in ref_items(cfg).items()}
    src = v01_dir(cfg) / "plan" / "shot_list.json"
    prev = read_json(rd / "plan" / "source.json", {})
    if prev and (prev["reference_sha256"] != ref_sha or prev["shot_list_sha256"] != sha256(src)):
        sys.exit("參考圖或 v0.1 拍攝清單的 SHA-256 與上次 prepare 不同；停止")
    write_json(rd / "plan" / "source.json", {"shot_list": str(src), "shot_list_sha256": sha256(src),
                                             "reference_sha256": ref_sha, "config": str(APP_DIR / DEFAULT_CONFIG),
                                             "prepared_at": prev.get("prepared_at", now_iso())})
    print(f"prepare 通過：48 題與抽題結果逐項相同 {dict(Counter((i['angle'], i['expression']) for i in got))}")


def do_preflight(cfg, rd, args):
    preflight_retry(cfg["min_free_vram_mib"], cfg["min_free_ram_mib"], cfg["preflight_retry"])


def do_dry_run(cfg, rd, args):
    from m1_generate import GRAPH, prompt_for
    from m6_base import check_unet
    upsampled = read_json(rd / "plan" / "upsampled.json", {})
    names = cfg["references"]["upload_names"]
    m = cfg["models"]["flux3base"]
    ins = {i["id"]: i for i in cfg["instructions"]}
    problems = []
    js = jobs(cfg, args.scale)
    for j in js:
        key = upsample_key(j)
        u = upsampled.get(key)
        if not u or u["instruction"] != ins[j["instruction_id"]]["text"]:
            problems.append(f"{j['image_id']}：缺少擴寫或擴寫用的指令不同")
            continue
        prompt = prompt_for(j, upsampled)
        g = GRAPH[j["model"]](cfg, prompt, [names[r] for r in j["refs"]], j["seed"], f"dry/{j['image_id']}")
        wired = [g[v[0]]["inputs"]["image"] for k, v in sorted(g["7"]["inputs"].items()) if k.startswith("images.image")]
        want_refs = ["ref1_flip" if ins[j["instruction_id"]]["facing"] == "frame-right" else "ref1", "ref2"]
        ks = g["9"]["inputs"]
        ok = {"refs": j["refs"] == want_refs and wired == [names[r] for r in want_refs] and u["refs"] == want_refs,
              "prompt": g["4"]["inputs"]["text"] == u["upsampled"],
              "seed": ks["seed"] == ins[j["instruction_id"]]["seeds"][0],
              "size": g["8"]["inputs"]["width"] == 832 and g["8"]["inputs"]["height"] == 1216,
              "model": g["1"]["inputs"]["unet_name"] == m["unet"] and ks["steps"] == m["steps"] and ks["cfg"] == m["cfg"]
              and ks["sampler_name"] == m["sampler"] and ks["scheduler"] == m["scheduler"],
              "negative": g["5"]["class_type"] == "CLIPTextEncode" and g["5"]["inputs"]["text"] == ""
              and ks["negative"] == ["7", 1] and g["7"]["inputs"].get("negative") == ["5", 0],
              "no_lora": not any(v["class_type"].startswith("Lora") for v in g.values())}
        print(f"{j['image_id']}：{wired}；seed {ks['seed']} → {'正確' if all(ok.values()) else '不符 ' + str([k for k, v in ok.items() if not v])}")
        if not all(ok.values()):
            problems.append(j["image_id"])
    print("unet 檢查（全檔 SHA-256，約 1～2 分鐘）…", flush=True)
    unet = check_unet(m["unet_check"])
    write_json(rd / "logs" / "unet_check.json", unet)
    if not unet["ok"]:
        problems.append(f"unet 檢查未通過：{unet}")
    write_json(rd / "logs" / f"dry_run_{args.scale}.json", {"scale": args.scale, "jobs": len(js), "problems": problems,
                                                            "unet_check": unet, "checked_at": now_iso()})
    if problems:
        sys.exit(f"dry-run 不符：{problems}；停止")
    print(f"dry-run {args.scale}：{len(js)} 張全部正確；unet SHA-256 相符、非蒸餾版")


# ---------------- B：score（預篩）、冒煙 ----------------

def reclassify(cfg, scorer, yaw, pitch):
    rc = cfg["reclassify"]
    a = abs(yaw)
    cls = "front" if a < rc["yaw_mid"]["front_max"] else ("three_quarter" if a < rc["yaw_mid"]["profile_min"] else "profile")
    facing = scorer.facing_of(yaw) if cls != "front" else None
    down = abs(pitch) >= rc["down_pitch_abs_min"]
    if down:
        angle = "looking down"
    elif cls == "front":
        angle = "front"
    elif cls == "three_quarter":
        angle = "three-quarter left" if facing == "frame-left" else "three-quarter right"
    else:
        angle = "profile-left" if facing == "frame-left" else "profile-right"
    return {"angle_v02": angle, "yaw_class": cls, "facing_v02": facing, "down": down}


def eye_measure(scorer, path):
    import numpy as np
    from pool_analysis import eye_ratio
    from scoring import main_face, read_image
    img = read_image(path)
    f = main_face([x for x in scorer.app.get(img) if x.det_score >= scorer.min_det * 0.5])
    if f is None:
        return {"ear_l": None, "ear_r": None, "ear_mean": None}
    lm = f.landmark_2d_106.astype(np.float64)
    el, er = eye_ratio(lm, "l"), eye_ratio(lm, "r")
    return {"ear_l": el, "ear_r": er, "ear_mean": round((el + er) / 2, 4) if el is not None and er is not None else None}


def eye_open_min(cfg):
    return float(yaml.safe_load((APP_DIR / cfg["assemble"]["eye_open_min_from"]).read_text(encoding="utf-8"))["eyes"]["open_min"])


def eye_down_exception(cfg):
    """select.yaml eyes.down_exception（Jacky 2026-11-15）：低頭圖改用目視標記；沒有設定就回傳 None。"""
    ex = yaml.safe_load((APP_DIR / cfg["assemble"]["eye_open_min_from"]).read_text(encoding="utf-8"))["eyes"].get("down_exception")
    if not ex:
        return None
    if float(ex["pitch_abs_min"]) != float(cfg["reclassify"]["down_pitch_abs_min"]):
        sys.exit("select.yaml down_exception.pitch_abs_min 與 plan.yaml reclassify.down_pitch_abs_min 不同；停止")
    doc = read_json(ex["visual_file"], None)
    if not doc:
        sys.exit(f"缺少低頭目視檔 {ex['visual_file']}")
    return {**ex, "labels": doc["labels"]}


def eye_closed_reason(r, eo, dex, ex_log):
    """回傳排除原因或 None。低頭圖（r['down']）有例外時用目視；其他用長寬比 ≥ eo。ex_log 記錄例外改變結果的圖。"""
    by_ear = r["ear_mean"] is None or r["ear_mean"] < eo
    if dex is None or not r["down"]:
        return "eye_closed" if by_ear else None
    lab = dex["labels"].get(r["name"])
    if lab is None:
        sys.exit(f"{r['name']} 是低頭圖但目視檔沒有標記；停止")
    closed = lab == dex["closed_label"]
    if closed != by_ear:
        ex_log.append({"name": r["name"], "ear_mean": r["ear_mean"], "head_pitch": r["head_pitch"], "visual": lab,
                       "by_ear": "eye_closed" if by_ear else "open", "by_rule": "eye_closed_visual" if closed else "open"})
    return "eye_closed_visual" if closed else None


def copy_info(row):
    flagged = {r: v for r, v in (row.get("copy_flags") or {}).items() if v.get("flag")}
    is_copy = bool(row.get("pose_copy")) or "copy_flag" in (row.get("reasons") or [])
    return is_copy, (max(v["sim"] for v in flagged.values()) if is_copy and flagged else None), sorted(flagged)


def do_score(cfg, rd, args):
    import s3_gate
    from scoring import ClipImageScorer, FaceScorer
    char, pipe = load("luna")
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    if not gen:
        sys.exit("plan\\generation.jsonl 沒有紀錄")
    stage0 = read_json(v01_dir(cfg) / "eval" / "stage0.json", None)
    min_age = stage0["age_min"]["measured"]
    primary = char["references"]["primary_reference"]
    ins = {i["id"]: i for i in cfg["instructions"]}
    pc = cfg["prescreen"]
    eo = eye_open_min(cfg)
    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": char["scene_prompts"]})
    rows = {}
    for iid, g in sorted(gen.items()):
        it = ins[g["instruction_id"]]
        gg = {"angle": it["angle"], "facing": it["facing"], "scene": it["scene"],
              "references": [cfg["references"][r] for r in g["refs"]]}
        sc = scorer.score(g["file"])
        scene, _ = clip.score(g["file"], it["scene"])
        ev = s3_gate.evaluate(gg, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        sim = (sc.get("sim") or {}).get(primary)
        reasons = [x for x in ev["reasons"] if x not in pc["not_rejecting"]]
        if m and sim is not None and sim < pc["sim_min"]:
            reasons.append(f"sim_below_{pc['sim_min']}")
        is_copy, csim, cref = copy_info(ev)
        row = {**ev, "image_id": iid, "instruction_id": g["instruction_id"], "angle": it["angle"], "facing": it["facing"],
               "expression_prompt": it["expression"], "framing": it["framing"], "outfit": it["outfit"], "makeup": it["makeup"],
               "scene": it["scene"], "lighting": it["lighting"], "seed": g["seed"], "refs": g["refs"], "file": g["file"],
               "file_sha256": sha256(g["file"]), "face": sc["face"], "bbox": m.get("bbox"), "n_faces": sc["n_faces"],
               "sim_ref1": sim, "sims": sc.get("sim"), "anchor_similarity": sc.get("anchor_similarity"),
               "head_yaw": m.get("yaw"), "head_pitch": m.get("pitch"), "est_age": m.get("age"), "blur": m.get("blur"),
               "face_size": m.get("face_size"), "scene_check": scene, "gate_reasons_v01": ev["reasons"],
               "prescreen_reasons": reasons, "prescreen_pass": bool(m) and not reasons,
               "is_copy": is_copy, "copy_sim": csim, "copy_refs": cref,
               "wall_seconds": g.get("wall_seconds"), "vram_peak_mib": g.get("vram_peak_mib"), "ram_peak_mib": g.get("ram_peak_mib")}
        if m:
            row.update(reclassify(cfg, scorer, m["yaw"], m["pitch"]))
            row.update(eye_measure(scorer, g["file"]))
            row["eye_open"] = row["ear_mean"] is not None and row["ear_mean"] >= eo
        rows[iid] = row
        print(f"{iid}: Ref1 {sim} yaw {m.get('yaw')} pitch {m.get('pitch')} 年齡 {m.get('age')} → "
              f"{'預篩通過' if row['prescreen_pass'] else '預篩淘汰 ' + str(reasons)}"
              f"{'（照抄 ' + str(csim) + '）' if is_copy else ''}；歸類 {row.get('angle_v02')}；眼 {row.get('ear_mean')}", flush=True)
    base = read_json(rd / "logs" / "c_drive_baseline.json", None)
    comfy_new, files_new = c_new(base)
    out = {"scored_at": now_iso(), "min_age": min_age, "prescreen": pc, "eye_open_min": eo, "images": rows,
           "c_drive_new_images": comfy_new, "c_drive_new_files": files_new}
    write_json(rd / "eval" / "scores.json", out)
    rs = list(rows.values())
    print(f"評分 {len(rs)} 張：預篩通過 {sum(r['prescreen_pass'] for r in rs)}；淘汰原因 "
          f"{dict(Counter(x for r in rs for x in r['prescreen_reasons']))}；照抄 {sum(r['is_copy'] for r in rs)}")
    if comfy_new or files_new:
        sys.exit(f"C 槽有新圖片／新檔：{comfy_new + files_new}")


def do_check_smoke(cfg, rd, args):
    from PIL import Image
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    problems = []
    for j in jobs(cfg, "smoke"):
        g = gen.get(j["image_id"])
        f = rd / "candidates" / j["condition"] / f"{j['image_id']}.png"
        if not g or not f.exists():
            problems.append(f"{j['image_id']}：沒有生成紀錄或檔案")
            continue
        with Image.open(f) as im:
            if im.format != "PNG" or im.size != (cfg["width"], cfg["height"]):
                problems.append(f"{j['image_id']}：格式 {im.format} {im.size}")
    dr = read_json(rd / "logs" / "dry_run_smoke.json", {})
    if not dr or dr.get("problems"):
        problems.append(f"dry-run（冒煙）有問題或沒有紀錄：{dr.get('problems')}")
    up_dir = Path(cfg["references"]["comfy_input_dir"])
    for r, (p, n) in ref_items(cfg).items():
        if not (up_dir / n).exists() or sha256(up_dir / n) != sha256(p):
            problems.append(f"ComfyUI input 的 {n} 與 {p} 不同")
    summ = read_json(rd / "logs" / "generate_summary.json", [])
    ram_peak = max((x["ram_peak_mib"] or 0 for x in summ), default=None)
    if ram_peak is None or ram_peak > cfg["smoke_pass"]["max_ram_peak_mib"]:
        problems.append(f"RAM 峰值 {ram_peak} MiB（需 ≤ {cfg['smoke_pass']['max_ram_peak_mib']}）")
    comfy_new, files_new = c_new(read_json(rd / "logs" / "c_drive_baseline.json", None))
    if comfy_new or files_new:
        problems.append(f"C 槽新圖片／新檔：{comfy_new + files_new}")
    secs = [gen[j]["wall_seconds"] for j in gen]
    out = {"checked_at": now_iso(), "problems": problems, "seconds": secs, "ram_peak_mib": ram_peak,
           "re_estimate_hours_45_more": round(45 * st.median(secs[1:] or secs) / 3600, 2) if secs else None}
    write_json(rd / "logs" / "check_smoke.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if problems:
        sys.exit(f"冒煙未通過：{problems}")
    print("冒煙通過")


# ---------------- 盲測（共用） ----------------

def build_blind(rows, bd, key_path, seed, run_name, placeholder, key_fields):
    import m1_blind_page as m1b
    import html as H
    char, pipe = load("luna")
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    (bd / "img").mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["_id"])
    rng = random.Random(seed)
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        if r.get("bbox"):
            m1b.face_crop(r["file"], r["bbox"], fc["expand"], fc["size"], bd / "img" / f"{bid}.png")
        key[bid] = {k: r.get(k) for k in key_fields}
        key[bid]["face_detected"] = bool(r.get("bbox"))
        items.append({"id": bid, "face": bool(r.get("bbox"))})
    s0 = read_json(Path(pipe["paths"]["characters_dir"]) / "luna" / "runs" / "20261026_v01full001" / "eval" / "stage0.json", {})
    primary = char["references"]["primary_reference"]
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    page = m1b.fast_page(items, run_name)
    old_ph = 'placeholder="備註（可選）"'
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入備註提示")
    page = page.replace(old_ph, f'placeholder="{H.escape(placeholder)}"')
    write_json(key_path, {"shuffle_seed": seed, "built_at": now_iso(), "note_rule": "old = 備註含 old（common.note_flags）",
                          "page": "m1_blind_page.fast_page", "build_id": m1b.build_id(items), "order": list(key), "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張；build {m1b.build_id(items)}）")


def merged(bd, key_path):
    key, res = read_json(key_path, None), read_json(bd / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
                     "note": got.get("note", ""), **note_flags(got.get("note")), "too_young": bool(got.get("too_young")),
                     "reasons_ticked": got.get("reasons"), "ms": got.get("ms")})
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    return key, rows, unl


def brate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    out = {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows)}
    for k in ("yes", "no", "unsure"):
        out[f"{k}_rate"] = round(c[k] / n, 4) if n else None
    for k in ("old", "lines", "same", "too_young"):
        out[k] = sum(bool(r[k]) for r in rows)
        out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
    return out


def serve(port, rd, folder):
    import m1_blind_page as m1b
    m1b.serve({"blind": {"server_port": port}}, rd, open_browser=False, folder=folder)


# ---------------- 第 1 場盲測（B） ----------------

def b1_dirs(rd):
    return rd / "eval" / "blind", rd / "eval" / "blind_key.json"


def do_blind1_build(cfg, rd, args):
    sc = read_json(rd / "eval" / "scores.json", None)
    rows = [dict(r, _id=r["image_id"]) for r in sc["images"].values() if r["prescreen_pass"]]
    if len(sc["images"]) != len(cfg["instructions"]):
        sys.exit(f"評分 {len(sc['images'])} 張 ≠ {len(cfg['instructions'])}；停止")
    bd, kp = b1_dirs(rd)
    build_blind(rows, bd, kp, cfg["blind1"]["shuffle_seed"], f"v02_{rd.name}", cfg["blind1"]["note_placeholder"],
                ("image_id", "instruction_id", "angle", "angle_v02", "expression_prompt", "seed", "file", "file_sha256",
                 "sim_ref1", "est_age", "is_copy", "copy_sim", "eye_open", "ear_mean"))


def do_blind1_serve(cfg, rd, args):
    bd, _ = b1_dirs(rd)
    serve(cfg["blind1"]["port"], rd, bd)


def do_blind1_merge(cfg, rd, args):
    bd, kp = b1_dirs(rd)
    key, rows, unl = merged(bd, kp)
    sc = read_json(rd / "eval" / "scores.json", None)["images"]
    allr = list(sc.values())
    by = {}
    for a in ("looking down", "profile", "three-quarter left", "three-quarter right"):
        ra = [r for r in rows if r["angle"] == a]
        by[a] = {"generated": sum(r["angle"] == a for r in allr), "prescreen_pass": len(ra), **brate(ra)}
    out = {"merged_at": now_iso(), "unlabeled": unl, "note_rule": key["note_rule"], "all": brate(rows), "by_prompt_angle": by,
           "by_angle_v02": {a: brate([r for r in rows if r["angle_v02"] == a]) for a in sorted({r["angle_v02"] for r in rows})},
           "by_expression_prompt": {e: brate([r for r in rows if r["expression_prompt"] == e])
                                    for e in sorted({r["expression_prompt"] for r in rows})},
           "images": {r["blind_id"]: {k: r[k] for k in ("image_id", "angle", "angle_v02", "expression_prompt", "label", "note",
                                                        "old", "lines", "same", "too_young", "reasons_ticked", "sim_ref1",
                                                        "is_copy", "eye_open")} for r in rows}}
    # 只記錄：預篩門檻 0.58 的保留率（盲測頁只有通過預篩的圖，所以只記錄通過者中「是」的相似度分布）
    ys = [r["sim_ref1"] for r in rows if r["label"] == "yes"]
    out["sim_ref1_of_yes"] = {"n": len(ys), "min": min(ys) if ys else None, "median": round(st.median(ys), 4) if ys else None}
    write_json(rd / "eval" / "blind_summary.json", out)
    print(json.dumps({k: out[k] for k in ("all", "by_prompt_angle", "sim_ref1_of_yes")}, ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_expr_sheet(cfg, rd, args):
    """預篩通過的 B 臉部裁切（每張 6×5 格）→ eval\\expr_review\\sheet_NN.jpg（Claude 目視表情用；只讀原圖）。"""
    from PIL import Image, ImageDraw
    sc = read_json(rd / "eval" / "scores.json", None)["images"]
    rows = sorted((r for r in sc.values() if r["prescreen_pass"]), key=lambda r: r["image_id"])
    od = rd / "eval" / "expr_review"
    od.mkdir(parents=True, exist_ok=True)
    cell, cols, per = 300, 5, 15
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        sheet = Image.new("RGB", (cols * cell, math.ceil(len(chunk) / cols) * (cell + 24)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            x1, y1, x2, y2 = r["bbox"]
            cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.8
            with Image.open(r["file"]) as im:
                c = im.convert("RGB").crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))
            c = c.resize((cell, cell))
            x, y = (i % cols) * cell, (i // cols) * (cell + 24)
            sheet.paste(c, (x, y + 24))
            d.text((x + 4, y + 4), f"{r['image_id']} ({r['expression_prompt']})", fill="black")
        sheet.save(od / f"sheet_{s // per + 1:02d}.jpg", quality=90)
    write_json(od / "index.json", {"made_at": now_iso(), "images": [r["image_id"] for r in rows]})
    print(f"接觸表：{od}（{len(rows)} 張）")


# ---------------- 組資料集 ----------------

def a_descriptor(cfg, a, m6_ins, tprompts):
    if a["kind"] == "m6":
        i = m6_ins[a["instruction_id"]]
        return {k: i[k] for k in ("framing", "outfit", "makeup", "scene", "lighting")} | {"scene_text": None,
                                                                                          "expression_prompt": i["expression"]}
    p = tprompts[a["prompt_id"]]
    return {k: p[k] for k in ("framing", "outfit", "makeup", "scene", "lighting")} | {
        "scene_text": p.get("scene_text"), "expression_prompt": p["expression"]}


def caption_for(cfg, char, tpl, r):
    from captions import angle_phrase
    cp = tpl["caption_phrases"]
    cls, facing = r["yaw_class"], r["facing_v02"]
    angle = angle_phrase(cp, cls, facing, "looking down" if r["down"] else None)
    desc = cfg["caption"]["description"].format(
        angle=angle, framing=cp["framing"][r["framing"]], outfit=r["outfit"], makeup=r["makeup"],
        scene=r["scene_text"] or cp["scene"][r["scene"]], lighting=cp["lighting"][r["lighting"]])
    return char["caption_template"].format(description=f"{cfg['caption']['expression_words'][r['expr_visual']]}, {desc}")


def do_assemble(cfg, rd, args):
    import numpy as np
    from captions import check_caption
    from common import mark_done, snapshot, templates, write_manifest
    from eval_lora import test_prompts
    from pool_analysis import sha256_pixels
    from scoring import ClipImageScorer, FaceScorer
    char, pipe = load("luna")
    ac = cfg["assemble"]
    tpl = templates(pipe)
    eo = eye_open_min(cfg)
    dex, ex_log = eye_down_exception(cfg), []
    primary, rl = char["references"]["primary_reference"], char["thresholds"]["ref2_lean"]
    q = pipe["gate"]["quality"]
    min_age = read_json(v01_dir(cfg) / "eval" / "stage0.json", None)["age_min"]["measured"]
    lrd_path = Path(pipe["paths"]["characters_dir"]) / "luna" / "runs" / cfg["v02_run"]
    if (lrd_path / "eval" / "assemble.json").exists():
        sys.exit(f"{lrd_path}\\eval\\assemble.json 已存在；不覆蓋，停止")
    m6_ins = {i["id"]: i for i in yaml.safe_load((APP_DIR / cfg["m6_config"]).read_text(encoding="utf-8"))["instructions"]}
    tp, _ = test_prompts(char, pipe, {"prompts": ["age2x2"]})
    tprompts = {p["id"]: p for p in tp}
    expr_a = {k: v["expr"] for k, v in read_json(ac["a_expression_file"], {})["labels"].items()}
    expr_b_doc = read_json(ac["b_expression_file"], None)
    if not expr_b_doc:
        sys.exit(f"缺少 B 的表情目視 {ac['b_expression_file']}")
    expr_b = expr_b_doc["labels"]
    m6_scores = {k: read_json(Path(v) / "eval" / "scores.json", None)["images"] for k, v in cfg["m6_runs"].items()}
    run_key = {Path(v).name: k for k, v in cfg["m6_runs"].items()}
    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": char["scene_prompts"]})
    cands, excluded = [], []
    # A
    for a in cfg["a_pool"]:
        p = Path(a["path"])
        if not p.exists() or sha256_pixels(p) != a["pixel_sha256"]:
            sys.exit(f"A {a['pid']}：檔案不存在或像素 SHA-256 不符")
        sc = scorer.score(p)
        m = sc["face"]
        if not m:
            sys.exit(f"A {a['pid']}：偵測不到臉")
        r = {"name": f"a_{a['pid']}", "source": "A", "pid": a["pid"], "file": str(p), "file_sha256": sha256(p),
             "origin": {k: a[k] for k in a if k not in ("path",)}, "sim_ref1": sc["sim"][primary],
             "ref2_lean_d": round(sc["sim"][rl["ref"]] - sc["sim"][rl["primary"]], 4), "est_age": m["age"],
             "blur": m["blur"], "head_yaw": m["yaw"], "head_pitch": m["pitch"], **reclassify(cfg, scorer, m["yaw"], m["pitch"]),
             **eye_measure(scorer, p), **a_descriptor(cfg, a, m6_ins, tprompts), "expr_visual": expr_a.get(a["pixel_sha256"])}
        if a["kind"] == "m6":
            row = m6_scores[run_key[a["run"]]][a["image_id"]]
            r["is_copy"], r["copy_sim"], r["copy_refs"] = copy_info(row)
            r["gate_reasons_m6"] = row["reasons"]
        else:
            r["is_copy"], r["copy_sim"], r["copy_refs"] = False, None, []
        why = []
        if (er := eye_closed_reason(r, eo, dex, ex_log)):
            why.append(er)
        if a["pid"] in ac["a_exclude_scene_mismatch"]:
            why.append("scene_mismatch")
        if a["pid"] in ac["a_exclude_expr_unknown"] or r["expr_visual"] in ac["exclude_expressions"] or not r["expr_visual"]:
            why.append(f"expression:{r['expr_visual']}")
        if m["age"] < min_age:
            why.append("age_below_min")
        if r["ref2_lean_d"] > rl["max_d"]:
            why.append("ref2_lean")
        if m["blur"] is not None and m["blur"] < q["blur_min"]:
            why.append("blur")
        (excluded if why else cands).append({**r, "excluded": why})
    # B
    bsc = read_json(rd / "eval" / "scores.json", None)["images"]
    bsum = read_json(rd / "eval" / "blind_summary.json", None)
    if not bsum or bsum.get("unlabeled"):
        sys.exit("第 1 場盲測沒有合併結果或還有沒標記的圖")
    labels = {v["image_id"]: v["label"] for v in bsum["images"].values()}
    for iid, b in sorted(bsc.items()):
        if not b["prescreen_pass"]:
            continue
        r = {"name": f"b_{iid}", "source": "B", "file": b["file"], "file_sha256": b["file_sha256"], "origin": {"image_id": iid,
             "instruction_id": b["instruction_id"], "seed": b["seed"], "run": rd.name}, "sim_ref1": b["sim_ref1"],
             "ref2_lean_d": b.get("ref2_lean_d"), "est_age": b["est_age"], "blur": b["blur"], "head_yaw": b["head_yaw"],
             "head_pitch": b["head_pitch"], **{k: b[k] for k in ("angle_v02", "yaw_class", "facing_v02", "down", "ear_l",
                                                                  "ear_r", "ear_mean", "is_copy", "copy_sim", "copy_refs")},
             **{k: b[k] for k in ("framing", "outfit", "makeup", "scene", "lighting")}, "scene_text": None,
             "expression_prompt": b["expression_prompt"], "expr_visual": expr_b.get(iid), "blind_label": labels.get(iid)}
        if sha256(b["file"]) != b["file_sha256"]:
            sys.exit(f"B {iid}：檔案 SHA-256 與評分時不同")
        why = []
        if r["blind_label"] != "yes":
            why.append(f"blind:{r['blind_label']}")
        if (er := eye_closed_reason(r, eo, dex, ex_log)):
            why.append(er)
        if r["expr_visual"] in ac["exclude_expressions"] or not r["expr_visual"]:
            why.append(f"expression:{r['expr_visual']}")
        (excluded if why else cands).append({**r, "excluded": why})
    # 重複（CLIP 整張圖）
    for r in cands:
        _, r["_clip"] = clip.score(r["file"], next(iter(char["scene_prompts"])))
    order = sorted(cands, key=lambda r: (r["is_copy"], r["copy_sim"] or 0, -(r["sim_ref1"] or 0), r["name"]))
    kept = []
    for r in order:
        sims = [(float(np.dot(r["_clip"], k["_clip"])), k["name"]) for k in kept]
        best = max(sims, default=(0.0, None))
        r["duplicate_check"] = {"max_clip_sim": round(best[0], 4), "with": best[1]}
        if best[0] >= ac["duplicate_clip_sim"]:
            excluded.append({**r, "excluded": [f"duplicate_of:{best[1]}"]})
        else:
            kept.append(r)
    # 照抄上限：超額時先扣照抄相似度最高的
    cap_log = []
    while True:
        copies = sorted((r for r in kept if r["is_copy"]), key=lambda r: (-(r["copy_sim"] or 0), r["name"]))
        cap = math.floor(ac["copy_cap"]["max_ratio"] * len(kept) + 1e-9)
        if len(copies) <= cap:
            break
        drop = copies[0]
        kept.remove(drop)
        cap_log.append({"removed": drop["name"], "copy_sim": drop["copy_sim"], "n_before": len(kept) + 1,
                        "copies_before": len(copies), "cap_before": cap})
        excluded.append({**drop, "excluded": ["copy_cap"]})
    for r in kept + excluded:
        r.pop("_clip", None)
    kept.sort(key=lambda r: r["name"])
    n = len(kept)
    summary = {"assembled_at": now_iso(), "config": DEFAULT_CONFIG, "n": n, "min_images": ac["min_images"],
               "target": ac["target"], "eye_open_min": eo,
               "eye_down_exception": None if dex is None else {k: dex[k] for k in ("pitch_abs_min", "visual_file", "closed_label")},
               "eye_down_exception_changed": ex_log,
               "by_source": dict(Counter(r["source"] for r in kept)),
               "by_angle_v02": dict(Counter(r["angle_v02"] for r in kept)),
               "by_expression": dict(Counter(r["expr_visual"] for r in kept)),
               "by_source_angle": {s: dict(Counter(r["angle_v02"] for r in kept if r["source"] == s)) for s in ("A", "B")},
               "copies": {"n": sum(r["is_copy"] for r in kept), "cap": math.floor(ac["copy_cap"]["max_ratio"] * n + 1e-9),
                          "removed_by_cap": cap_log},
               "excluded_reasons": dict(Counter(x.split(":")[0] for r in excluded for x in r["excluded"])),
               "est_age": {"mean": round(st.mean(r["est_age"] for r in kept), 1), "min": min(r["est_age"] for r in kept),
                           "max": max(r["est_age"] for r in kept)} if kept else None,
               "sim_ref1_mean": mean(r["sim_ref1"] for r in kept),
               "images": kept, "excluded": excluded}
    stop = n < ac["min_images"]
    if stop:
        out_p = rd / "eval" / "assemble_stop.json"
        write_json(out_p, summary)
        print(json.dumps({k: summary[k] for k in ("n", "by_source", "by_angle_v02", "excluded_reasons")}, ensure_ascii=False))
        print(f"STOP：資料集 {n} 張 < {ac['min_images']}（{out_p}）", file=sys.stderr)
        sys.exit(5)
    lrd = v02_dir(cfg, create=True)
    snapshot(lrd, "luna")
    shutil.copyfile(v01_dir(cfg) / "eval" / "stage0.json", lrd / "eval" / "stage0.json")
    if list((lrd / "dataset").glob("*")):
        sys.exit(f"{lrd}\\dataset 不是空的；停止")
    rows = []
    for r in kept:
        r["caption"] = caption_for(cfg, char, tpl, r)
        bad = check_caption(r["caption"], char)
        if bad:
            sys.exit(f"{r['name']} 標註檢查不通過：{bad}")
        shutil.copyfile(r["file"], lrd / "dataset" / f"{r['name']}.png")
        if sha256(lrd / "dataset" / f"{r['name']}.png") != r["file_sha256"]:
            sys.exit(f"{r['name']} 複本 SHA-256 不符")
        (lrd / "dataset" / f"{r['name']}.txt").write_text(r["caption"], encoding="utf-8")
        rows.append({"image_id": r["name"], "shot_item": r["origin"].get("instruction_id") or r["origin"].get("prompt_id"),
                     "outfit": r["outfit"], "group": r["source"], "model": "FLUX 3 Klein Base",
                     "reference": "B 參考圖編輯" if r["source"] == "B" else
                     ("v0.1 LoRA（不掛參考圖）" if r["origin"]["kind"] == "lora_eval" else "m6 參考圖編輯"),
                     "seed": r["origin"].get("seed"), "similarity": r["sim_ref1"], "anchor_similarity": None,
                     "head_yaw": r["head_yaw"], "head_pitch": r["head_pitch"], "est_age": r["est_age"], "blur": r["blur"],
                     "face_size": None, "scene_score": None, "status": "selected", "reject_reason": "",
                     "created_at": now_iso()})
    write_manifest(lrd, rows)
    summary["dataset_dir"] = str(lrd / "dataset")
    write_json(lrd / "eval" / "assemble.json", summary)
    st_ = read_json(lrd / "state.json", {})
    st_["stage0"] = {"done_at": now_iso(), "note": f"v0.2：stage0.json 從 {cfg['v01_run']} 複製"}
    write_json(lrd / "state.json", st_)
    for stg, note in (("stage1", "v0.2：B 的題目見 configs\\v02_dataset\\plan.yaml（B 生成在 experiments\\v02）"),
                      ("stage2", f"v0.2：B 生成 {rd}"), ("stage3", "v0.2：A＋B 的選圖見 eval\\assemble.json")):
        mark_done(lrd, stg, {"note": note, "at": now_iso()})
    mark_done(lrd, "stage4", {"note": "v0.2 assemble（標註 = plan.yaml caption）", "n": n, "assemble": str(lrd / "eval" / "assemble.json")})
    print(json.dumps({k: summary[k] for k in ("n", "by_source", "by_angle_v02", "by_expression", "copies", "excluded_reasons",
                                              "est_age")}, ensure_ascii=False, indent=1))
    print(f"資料集：{lrd / 'dataset'}（{n} 張）")


# ---------------- 評估 ----------------

def eval_items(cfg):
    """依 evaluation 的規則選 20 題，與 expected 比對。回傳 [(group, pid, k)]。"""
    ev = cfg["evaluation"]
    d = yaml.safe_load((APP_DIR / "configs" / "pipeline" / "test_prompts.yaml").read_text(encoding="utf-8"))
    items = [p for k in ev["prompts"] for p in d[k]
             if p["expression"] not in ev["exclude_expressions"] and p["angle"] not in ev["exclude_angles"]]
    rng = random.Random(ev["select_seed"])
    out = []
    for g in ev["groups"]:
        cands = [(p["id"], s) for p in items if p["angle"] == g for s in (1, 2)]
        rng.shuffle(cands)
        cnt = {p["id"]: 0 for p in items if p["angle"] == g}
        sel = []
        while len(sel) < ev["per_group"]:
            m = min(cnt.values())
            c = next(c for c in cands if c not in sel and cnt[c[0]] == m)
            sel.append(c)
            cnt[c[0]] += 1
        if [f"{a}_s{b}" for a, b in sel] != ev["expected"][g]:
            sys.exit(f"評估選題 {g}：{sel} 與 expected {ev['expected'][g]} 不同；停止")
        out += [(g, a, b) for a, b in sel]
    return out


def gen_for(char, cfg, kind):
    g = {**char["models"]["generation"], **char["generation"]}
    return {**g, **cfg["evaluation"]["base_generation"]} if kind == "B" else g


def ck_file(stage5, step):
    for c in stage5["checkpoints"]:
        if (c["step"] if c["step"] is not None else stage5["steps_target"]) == step:
            return c["file"]
    sys.exit(f"沒有步數 {step} 的 checkpoint")


def eval_od(cfg):
    return v02_dir(cfg) / "eval" / cfg["evaluation"]["out"]


def do_eval_prepare(cfg, rd, args):
    from eval_lora import test_prompts, want_settings, setting_diff
    char, pipe = load("luna")
    ev = cfg["evaluation"]
    lrd, v01 = v02_dir(cfg), v01_dir(cfg)
    od = eval_od(cfg)
    od.mkdir(parents=True, exist_ok=True)
    sel = eval_items(cfg)
    tp, _ = test_prompts(char, pipe, {"prompts": ev["prompts"]})
    tps = {p["id"]: p for p in tp}
    s5_02, s5_01 = read_json(lrd / "eval" / "stage5.json", None), read_json(v01 / "eval" / "stage5.json", None)
    if not s5_02:
        sys.exit("v0.2 尚未訓練（缺 stage5.json）")
    loras = {"v02": ck_file(s5_02, ev["checkpoint"]), "v01": ck_file(s5_01, ev["checkpoint"])}
    lsha = {k: sha256(v) for k, v in loras.items()}
    items, reuse_log = [], []
    for g, pid, k in sel:
        p = tps[pid]
        seed = ev["seeds"][k - 1]
        for ver in ("v02", "v01"):
            for kind in ("D", "B"):
                cond = f"{ver}_{kind}"
                it = {"cond": cond, "version": ver, "generator": kind, "group": g, "pid": pid, "k": k, "seed": seed,
                      "text": p["text"], "angle_group": p["group"], "expression_prompt": p["expression"],
                      "image_id": f"{cond}_{pid}_s{k}", "lora": loras[ver], "lora_sha256": lsha[ver],
                      "lora_strength": ev["lora_strength"]}
                it["file"] = str(od / "img" / f"{it['image_id']}.png")
                it["source"] = "generate"
                ru = ev["reuse"].get(cond)
                if ru:
                    rid = ru["id_format"].format(pid=pid, k=k)
                    sd = v01 / "eval" / ru["dir"]
                    rec = {r["image_id"]: r for r in read_jsonl(sd / "generation.jsonl") if r["status"] == "ok"}.get(rid)
                    if rec:
                        gen = gen_for(char, cfg, kind)
                        diff = setting_diff(rec, want_settings(p["text"], seed, gen))
                        copies = read_json(sd / "checkpoint_copies.json", {})
                        cc = copies.get(f"ck{ev['checkpoint']}") or {}
                        lora_ok = (cc.get("sha256") == lsha["v01"] and cc.get("match") is True
                                   and rec.get("lora") == cc.get("lora_name") and rec.get("lora_strength") == ev["lora_strength"])
                        fok = Path(rec["file"]).exists()
                        ok = not diff and lora_ok and fok
                        reuse_log.append({"cond": cond, "image_id": it["image_id"], "reuse_of": rec["file"], "ok": ok,
                                          "setting_diff": diff, "lora_ok": lora_ok, "file_exists": fok})
                        if ok:
                            it.update({"source": "reuse", "file": rec["file"], "reuse_record": rec})
                    else:
                        reuse_log.append({"cond": cond, "image_id": it["image_id"], "reuse_of": None, "ok": False})
                items.append(it)
    cnt = Counter((i["cond"], i["source"]) for i in items)
    out = {"prepared_at": now_iso(), "selection": [f"{g}:{p}_s{k}" for g, p, k in sel], "loras": loras, "lora_sha256": lsha,
           "counts": {f"{a}/{b}": v for (a, b), v in sorted(cnt.items())}, "reuse_log": reuse_log, "items": items}
    write_json(od / "plan.json", out)
    print(json.dumps(out["counts"], ensure_ascii=False))
    want = {"v01_D/reuse": 20, "v01_B/reuse": 8}
    for k, v in want.items():
        if out["counts"].get(k) != v:
            print(f"注意：{k} = {out['counts'].get(k)}（計畫 {v}；不符的會重新生成）")


def do_eval_generate(cfg, rd, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler, ram_used_mib
    from eval_lora import GRAPH_NODES, check_unet, copy_lora
    from s6_eval import t2i_graph
    char, pipe = load("luna")
    ev = cfg["evaluation"]
    od = eval_od(cfg)
    plan = read_json(od / "plan.json", None)
    if not plan:
        sys.exit("缺少 plan.json（先 eval-prepare）")
    (od / "img").mkdir(parents=True, exist_ok=True)
    log_path = od / "generation.jsonl"
    done = {r["image_id"] for r in read_jsonl(log_path) if r["status"] == "ok"}
    items = [i for i in plan["items"] if i["source"] == "generate"]
    if args.scale == "smoke":
        sm = set(ev["smoke"])
        items = [i for i in items if f"{i['cond']}:{i['pid']}_s{i['k']}" in sm]
    order = {"v02_D": 0, "v02_B": 1, "v01_B": 2, "v01_D": 3}
    items.sort(key=lambda i: (order[i["cond"]], i["image_id"]))
    todo = [i for i in items if i["image_id"] not in done and not Path(i["file"]).exists()]
    print(f"評估生成（{args.scale}）：{len(items)} 張，待做 {len(todo)}", flush=True)
    if not todo:
        return
    preflight_retry(pipe["preflight"]["min_free_vram_mib"], pipe["preflight"]["min_free_ram_mib"], cfg["preflight_retry"])
    ec = pipe["evaluation"]
    copies = {}
    for ver in ("v02", "v01"):
        c = copy_lora(ec, plan["loras"][ver])
        if not c["match"] or c["sha256"] != plan["lora_sha256"][ver]:
            sys.exit(f"{ver} LoRA 複本 SHA-256 不符：{c}")
        copies[ver] = c
    write_json(od / "checkpoint_copies.json", copies)
    if any(i["generator"] == "B" for i in todo):
        uc = check_unet(cfg["models"]["flux3base"]["unet_check"])
        write_json(od / "unet_check.json", uc)
        if not uc["ok"]:
            sys.exit(f"unet 檢查未通過：{uc}")
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    base = read_json(v02_dir(cfg) / "logs" / "c_drive_baseline.json", None)
    before_c = set(images_on_c_drive())
    ram0 = ram_used_mib()
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed, prev_kind = [], None
    for n, it in enumerate(todo, 1):
        if prev_kind and prev_kind != it["generator"]:
            comfy.free()
        prev_kind = it["generator"]
        gen = gen_for(char, cfg, it["generator"])
        t0 = time.perf_counter()
        prefix = pipe["comfy"]["output_prefix"].format(character="luna", run=cfg["v02_run"]) + f"/{ev['out']}/{it['image_id']}"
        graph = t2i_graph(gen, it["text"], it["seed"], prefix, copies[it["version"]]["lora_name"], it["lora_strength"])
        if gen.get("negative") == "empty_prompt":
            graph["5"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}}
        nodes = sorted({v["class_type"] for v in graph.values()})
        if not set(nodes) <= GRAPH_NODES:
            sys.exit(f"{it['image_id']}：圖形含未預期的節點；停止")
        isamp = VramSampler(pipe["comfy"]["poll_interval"])
        isamp.start()
        rec = {"image_id": it["image_id"], "cond": it["cond"], "prompt_id": it["pid"], "seed": it["seed"], "seed_index": it["k"],
               "prompt": it["text"], "lora": copies[it["version"]]["lora_name"], "lora_sha256": it["lora_sha256"],
               "lora_strength": it["lora_strength"], "unet": gen["unet"], "steps": gen["steps"], "cfg": gen["cfg"],
               "sampler": gen["sampler"], "scheduler": gen["scheduler"], "negative": gen.get("negative", "zero_out"),
               "graph_nodes": nodes, "file": it["file"]}
        try:
            entry = comfy.run(graph, pipe["timeouts"]["generate"] if it["generator"] == "D" else cfg["timeouts"]["generate"])
            images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
            comfy.fetch_image(images[0], it["file"])
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(it["image_id"])
        finally:
            isamp.stop()
        rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "vram_peak_mib": isamp.peak,
                    "ram_peak_mib": isamp.ram_peak, "created_at": now_iso()})
        append_jsonl(log_path, rec)
        print(f"[{n}/{len(todo)}] {it['image_id']} {rec['status']} {rec['wall_seconds']}s VRAM {isamp.peak} RAM {isamp.ram_peak}",
              flush=True)
        if failed:
            break
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    summ = read_json(od / "generate_summary.json", [])
    summ.append({"scale": args.scale, "images": len(todo), "failed": failed, "seconds": round(time.perf_counter() - t_all, 1),
                 "vram_peak_mib": peak, "ram_peak_mib": sampler.ram_peak, "ram_baseline_mib": ram0,
                 "c_drive_new_images": new_c, "finished_at": now_iso()})
    write_json(od / "generate_summary.json", summ)
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"評估生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


def do_eval_smoke_check(cfg, rd, args):
    from PIL import Image
    od = eval_od(cfg)
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl")}
    plan = read_json(od / "plan.json", None)
    sm = set(cfg["evaluation"]["smoke"])
    problems = []
    for i in plan["items"]:
        if f"{i['cond']}:{i['pid']}_s{i['k']}" in sm:
            r = recs.get(i["image_id"])
            if not r or r["status"] != "ok" or not Path(i["file"]).exists():
                problems.append(f"{i['image_id']}：沒有成功的紀錄或檔案")
                continue
            with Image.open(i["file"]) as im:
                if im.format != "PNG" or im.size != (832, 1216):
                    problems.append(f"{i['image_id']}：{im.format} {im.size}")
    summ = read_json(od / "generate_summary.json", [])
    ram = max((x["ram_peak_mib"] or 0 for x in summ), default=None)
    if ram is None or ram > cfg["evaluation"]["smoke_gate"]["max_ram_peak_mib"]:
        problems.append(f"RAM 峰值 {ram}")
    comfy_new, files_new = c_new(read_json(v02_dir(cfg) / "logs" / "c_drive_baseline.json", None))
    if comfy_new or files_new:
        problems.append(f"C 槽新圖片／新檔：{comfy_new + files_new}")
    out = {"checked_at": now_iso(), "problems": problems, "ram_peak_mib": ram,
           "seconds": {k: r["wall_seconds"] for k, r in recs.items()}}
    write_json(od / "smoke_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if problems:
        sys.exit(f"評估冒煙未通過：{problems}")


def do_eval_score(cfg, rd, args):
    from scoring import FaceScorer
    char, pipe = load("luna")
    od = eval_od(cfg)
    lrd = v02_dir(cfg)
    plan = read_json(od / "plan.json", None)
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    problems = []
    for i in plan["items"]:
        if i["source"] == "generate" and i["image_id"] not in recs:
            problems.append(f"{i['image_id']}：沒有生成")
        if not Path(i["file"]).exists():
            problems.append(f"{i['image_id']}：檔案不存在")
    for p in (lrd / "logs").glob("comfy_v02eval*.log"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "lora key not loaded" in line.lower() or "error loading lora" in line.lower():
                problems.append(f"LoRA 載入警告：{line.strip()[:200]}")
    if problems:
        sys.exit("評估圖有問題：\n  " + "\n  ".join(problems[:20]))
    shas = {i["image_id"]: sha256(i["file"]) for i in plan["items"]}
    dup = [k for k, v in Counter(shas.values()).items() if v > 1]
    if dup:
        sys.exit(f"有不同條件的圖檔完全相同：{[k for k, v in shas.items() if v in dup]}")
    primary = char["references"]["primary_reference"]
    scorer = FaceScorer(char, pipe)
    rows = {}
    for i in plan["items"]:
        sc = scorer.score(i["file"])
        m = sc["face"] or {}
        rows[i["image_id"]] = {**{k: i[k] for k in ("image_id", "cond", "version", "generator", "group", "pid", "k", "seed",
                                                    "angle_group", "expression_prompt", "file", "source")},
                               "file_sha256": shas[i["image_id"]], "bbox": m.get("bbox"), "sim_ref1": (sc.get("sim") or {}).get(primary),
                               "est_age": m.get("age"), "head_yaw": m.get("yaw"), "head_pitch": m.get("pitch"),
                               "n_faces": sc["n_faces"]}
        print(f"{i['image_id']}: Ref1 {rows[i['image_id']]['sim_ref1']} 年齡 {m.get('age')}", flush=True)
    out = {"scored_at": now_iso(), "images": rows,
           "by_cond": {c: {"n": len(rs), "faces": sum(bool(r["bbox"]) for r in rs), "sim_ref1_mean": mean(r["sim_ref1"] for r in rs),
                           "est_age_mean": mean(r["est_age"] for r in rs)}
                       for c in ("v02_D", "v02_B", "v01_D", "v01_B") for rs in [[r for r in rows.values() if r["cond"] == c]]}}
    write_json(od / "scores.json", out)
    print(json.dumps(out["by_cond"], ensure_ascii=False, indent=1))
    if len(rows) != 80:
        sys.exit(f"評估圖 {len(rows)} 張 ≠ 80")


def b2_dirs(cfg):
    od = eval_od(cfg)
    return od / "blind", od / "blind_key.json"


def do_blind2_build(cfg, rd, args):
    sc = read_json(eval_od(cfg) / "scores.json", None)
    if not sc or len(sc["images"]) != 80:
        sys.exit("評估評分不齊（需 80 張）")
    rows = [dict(r, _id=r["image_id"]) for r in sc["images"].values()]
    bd, kp = b2_dirs(cfg)
    build_blind(rows, bd, kp, cfg["blind2"]["shuffle_seed"], f"v02_eval_{cfg['v02_run']}", cfg["blind2"]["note_placeholder"],
                ("image_id", "cond", "version", "generator", "group", "pid", "k", "angle_group", "expression_prompt", "file",
                 "file_sha256", "source", "sim_ref1", "est_age"))


def do_blind2_serve(cfg, rd, args):
    bd, _ = b2_dirs(cfg)
    serve(cfg["blind2"]["port"], v02_dir(cfg), bd)


def do_blind2_merge(cfg, rd, args):
    bd, kp = b2_dirs(cfg)
    key, rows, unl = merged(bd, kp)
    conds = ("v02_D", "v02_B", "v01_D", "v01_B")
    out = {"merged_at": now_iso(), "unlabeled": unl, "note_rule": key["note_rule"],
           "by_cond": {c: {**brate([r for r in rows if r["cond"] == c]),
                           "by_group": {g: brate([r for r in rows if r["cond"] == c and r["group"] == g])
                                        for g in cfg["evaluation"]["groups"]}} for c in conds},
           "by_version": {v: brate([r for r in rows if r["version"] == v]) for v in ("v02", "v01")},
           "images": {r["blind_id"]: {k: r[k] for k in ("image_id", "cond", "version", "generator", "group", "pid", "k", "label",
                                                        "note", "old", "lines", "same", "too_young", "reasons_ticked", "ms",
                                                        "sim_ref1", "est_age")} for r in rows}}
    write_json(eval_od(cfg) / "blind_summary.json", out)
    print(json.dumps({"by_version": out["by_version"],
                      "by_cond": {c: {k: v for k, v in d.items() if k != "by_group"} for c, d in out["by_cond"].items()}},
                     ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


# ---------------- 成對比較（只記錄） ----------------

def pw_dirs(cfg):
    base = eval_od(cfg) / "pairwise"
    return base, base / "page", base / "key.json"


def do_pw_build(cfg, rd, args):
    from judge_pairwise import PAGE_HTML
    from m6_base import pw_k, pw_sequence
    pc = cfg["pairwise"]
    base, page, key_path = pw_dirs(cfg)
    if key_path.exists() or page.exists():
        sys.exit(f"STOP：{base} 已有 key.json 或 page\\（不覆蓋）")
    b = read_json(eval_od(cfg) / "blind_summary.json", None)
    if not b or b.get("unlabeled"):
        sys.exit("缺少 blind_summary.json，或還有沒標記的圖")
    yes = sorted(([bid, v] for bid, v in b["images"].items() if v["label"] == "yes"), key=lambda x: x[1]["image_id"])
    cnt_v = Counter(v["version"] for _, v in yes)
    cnt_c = Counter(v["cond"] for _, v in yes)
    if min(cnt_v.get("v01", 0), cnt_v.get("v02", 0)) < pc["min_yes_each"]:
        base.mkdir(parents=True, exist_ok=True)
        write_json(base / "skipped.json", {"at": now_iso(), "yes_by_version": dict(cnt_v), "yes_by_cond": dict(cnt_c),
                                           "rule": f"v0.1 或 v0.2 合計「是」< {pc['min_yes_each']} → 不做"})
        print(f"「是」{dict(cnt_v)}：有一版 < {pc['min_yes_each']} → 不做成對比較")
        return
    n = len(yes)
    k = pw_k(n, pc["k_max"])
    items, chk = pw_sequence(n, k, pc)
    rr = random.Random(pc["seed"] + 1)
    ids = []
    while len(ids) < n:
        x = f"{rr.getrandbits(32):08x}"
        if x not in ids:
            ids.append(x)
    bd, _ = b2_dirs(cfg)
    (page / "img").mkdir(parents=True, exist_ok=True)
    imgs = []
    for i, (bid, v) in enumerate(yes):
        srcp, dst = bd / "img" / f"{bid}.png", page / "img" / f"{ids[i]}.png"
        shutil.copyfile(srcp, dst)
        imgs.append({"idx": i, "page_id": ids[i], "blind_id": bid, "image_id": v["image_id"], "cond": v["cond"],
                     "version": v["version"], "generator": v["generator"], "group": v["group"], "old": v["old"],
                     "crop_sha256": sha256(srcp), "copy_sha256": sha256(dst)})
    if any(x["crop_sha256"] != x["copy_sha256"] for x in imgs):
        sys.exit("STOP：裁切複本 SHA-256 不符")
    shutil.copyfile(bd / "ref1.png", page / "ref1.png")
    seq = [{"n": j + 1, **x, "l_id": ids[x["l"]], "r_id": ids[x["r"]]} for j, x in enumerate(items)]
    write_json(page / "pairs.json", [{"n": s["n"], "l": f"img/{s['l_id']}.png", "r": f"img/{s['r_id']}.png"} for s in seq])
    (page / "index.html").write_text(PAGE_HTML, encoding="utf-8")
    write_json(key_path, {"built_at": now_iso(), "config": pc, "yes_by_version": dict(cnt_v), "yes_by_cond": dict(cnt_c),
                          "checks": chk, "images": imgs, "sequence": seq})
    print(json.dumps(chk, ensure_ascii=False))
    print(f"成對比較頁：{page}（{n} 張 {dict(cnt_c)}；{len(seq)} 對）")


def do_pw_serve(cfg, rd, args):
    import http.server
    base, page, _ = pw_dirs(cfg)
    res = page / "results.json"

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(page), **k)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_POST(self):
            if self.path.rstrip("/") != "/save":
                self.send_error(404)
                return
            write_json(res, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, fmt, *a):
            if "POST" in (a[0] if a else ""):
                print(f"{now_iso()} {fmt % a}", flush=True)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", cfg["pairwise"]["port"]), H)
    print(f"{now_iso()} http://127.0.0.1:{cfg['pairwise']['port']}/ （{page}）", flush=True)
    srv.serve_forever()


def do_pw_analyze(cfg, rd, args):
    import numpy as np
    from judge_pairwise import bt_fit
    pc = cfg["pairwise"]
    base, page, key_path = pw_dirs(cfg)
    key = read_json(key_path, None)
    res = read_json(page / "results.json", {"answers": {}})
    A = res.get("answers", {})
    seq, imgs = key["sequence"], key["images"]
    n = len(imgs)
    miss = [s["n"] for s in seq if str(s["n"]) not in A]
    if miss:
        sys.exit(f"STOP：還有 {len(miss)} 對未標記（例：{miss[:5]}）")

    def chosen(s):
        c = A[str(s["n"])]["choice"]
        return s["l"] if c == "left" else s["r"] if c == "right" else None
    orig = [s for s in seq if s["kind"] == "orig"]
    rep = [s for s in seq if s["kind"] == "repeat"]
    by_pair = {s["pair"]: s for s in orig}
    cons = [(chosen(by_pair[s["pair"]]), chosen(s)) for s in rep]
    ex = [c for c in cons if None not in c]
    wins = [(chosen(s), s["r"] if chosen(s) == s["l"] else s["l"]) for s in orig if chosen(s) is not None]
    sd = pc["bt"]["prior_sd"]
    th = bt_fit(n, wins, sd)
    bs = pc["bt"]["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    Bm = np.array([bt_fit(n, [wins[i] for i in rng.integers(0, len(wins), len(wins))], sd) for _ in range(bs["n"])])
    ver = np.array([im["version"] for im in imgs])
    cond = np.array([im["cond"] for im in imgs])
    out = {"analyzed_at": now_iso(), "record_only": True, "n_images": n, "n_pairs": len(seq), "n_orig": len(orig),
           "yes_by_version": key["yes_by_version"], "yes_by_cond": key["yes_by_cond"],
           "tie_rate_originals": round(sum(A[str(s["n"])]["choice"] == "tie" for s in orig) / len(orig), 4),
           "repeat_consistency_exclude_tie": {"n": len(ex), "agree": round(sum(a == b for a, b in ex) / len(ex), 4) if ex else None},
           "mean_bt_main": {v: round(float(th[ver == v].mean()), 4) for v in ("v01", "v02") if (ver == v).any()},
           "mean_bt_by_cond": {c: round(float(th[cond == c].mean()), 4) for c in sorted(set(cond))},
           "note": "BT 分數高 = 看起來比較老；主分數 originals_no_tie"}
    if (ver == "v01").any() and (ver == "v02").any():
        dd = Bm[:, ver == "v02"].mean(1) - Bm[:, ver == "v01"].mean(1)
        out["v02_minus_v01_bootstrap"] = {"ci95": [round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)],
                                          "frac_below_0": round(float((dd < 0).mean()), 4)}
    out["ranking"] = sorted(({"image_id": im["image_id"], "cond": im["cond"], "score": round(float(th[im["idx"]]), 4),
                              "old_note": im["old"]} for im in imgs), key=lambda x: -x["score"])
    out["median_sec_per_pair"] = round(float(np.median([A[str(s["n"])]["ms"] for s in seq])) / 1000, 2)
    write_json(base / "analysis.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "ranking"}, ensure_ascii=False, indent=1))


# ---------------- 判定 ----------------

def do_decide(cfg, rd, args):
    dc = yaml.safe_load(DECISION.read_text(encoding="utf-8"))
    b = read_json(eval_od(cfg) / "blind_summary.json", None)
    if not b or b.get("unlabeled"):
        sys.exit("缺少第 2 場 blind_summary.json 或還有沒標記的圖")
    imgs = list(b["images"].values())

    def stats(sel):
        rs = [r for r in imgs if sel(r)]
        n = len(rs)
        return {"n": n, "yes": sum(r["label"] == "yes" for r in rs), "old": sum(bool(r["old"]) for r in rs)}

    def criteria(gen_sel):
        v2, v1 = stats(lambda r: r["version"] == "v02" and gen_sel(r)), stats(lambda r: r["version"] == "v01" and gen_sel(r))
        old2, old1 = Fraction(v2["old"], v2["n"]), Fraction(v1["old"], v1["n"])
        yes2, yes1 = Fraction(v2["yes"], v2["n"]), Fraction(v1["yes"], v1["n"])
        c1 = old2 <= old1 + Fraction(dc["criteria"]["old_rate_max_vs_v01"]).limit_denominator(1000)
        c2 = yes2 >= yes1 + Fraction(dc["criteria"]["yes_rate_min_vs_v01"]).limit_denominator(1000)
        return {"v02": {**v2, "old_rate": round(float(old2), 4), "yes_rate": round(float(yes2), 4)},
                "v01": {**v1, "old_rate": round(float(old1), 4), "yes_rate": round(float(yes1), 4)},
                "1_old_rate_v02_le_v01_minus_20pp": bool(c1), "2_yes_rate_v02_ge_v01": bool(c2),
                "1_possible": old1 >= Fraction(1, 5), "valid": bool(c1 and c2)}
    comb = criteria(lambda r: True)
    d_only = criteria(lambda r: r["generator"] == "D")
    b_only = criteria(lambda r: r["generator"] == "B")
    pw = read_json(pw_dirs(cfg)[0] / "analysis.json", None)
    pws = read_json(pw_dirs(cfg)[0] / "skipped.json", None)
    out = {"decided_at": now_iso(), "rule": dc, "official": "combined", "combined": comb,
           "v02_valid": comb["valid"], "verdict": "v0.2 有效" if comb["valid"] else "v0.2 無效",
           "record_only": {"distilled_only": d_only, "base_only": b_only,
                           "directions_differ": d_only["valid"] != b_only["valid"],
                           "by_cond": {c: {k: v for k, v in d.items() if k != "by_group"} for c, d in b["by_cond"].items()},
                           "by_cond_group": {c: d["by_group"] for c, d in b["by_cond"].items()},
                           "pairwise": ({k: pw[k] for k in ("mean_bt_main", "mean_bt_by_cond", "v02_minus_v01_bootstrap",
                                                            "yes_by_version", "tie_rate_originals", "repeat_consistency_exclude_tie")
                                         if k in pw} if pw else ({"skipped": pws} if pws else None))}}
    write_json(eval_od(cfg) / "decision.json", out)
    print(json.dumps({k: out[k] for k in ("combined", "v02_valid", "verdict")}, ensure_ascii=False, indent=1))


def do_c_check(cfg, rd, args):
    p = (v02_dir(cfg) / "logs" / "c_drive_baseline.json") if args.where == "v02" else rd / "logs" / "c_drive_baseline.json"
    base = read_json(p, None)
    if not base:
        sys.exit(f"沒有 C 槽基準 {p}")
    comfy_new, files_new = c_new(base)
    out = {"checked_at": now_iso(), "tag": args.tag, "since": base["recorded_at"], "comfy_new_images": comfy_new,
           "new_image_or_model_files": files_new}
    write_json(p.parent / f"c_check_{args.tag}.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if comfy_new or files_new:
        sys.exit(2)


def do_v02_baseline(cfg, rd, args):
    """v0.2 run 的 C 槽基準（訓練、評估前；不覆蓋既有）。"""
    p = v02_dir(cfg) / "logs" / "c_drive_baseline.json"
    if not p.exists():
        write_json(p, {"images": images_on_c_drive(), "recorded_at": now_iso(), "epoch": time.time()})
    print(p)


def main():
    ap = argparse.ArgumentParser()
    modes = {"prepare": do_prepare, "preflight": do_preflight, "dry-run": do_dry_run, "score": do_score,
             "check-smoke": do_check_smoke, "blind1-build": do_blind1_build, "blind1-serve": do_blind1_serve,
             "blind1-merge": do_blind1_merge, "expr-sheet": do_expr_sheet, "assemble": do_assemble,
             "v02-baseline": do_v02_baseline, "eval-prepare": do_eval_prepare, "eval-generate": do_eval_generate,
             "eval-smoke-check": do_eval_smoke_check, "eval-score": do_eval_score, "blind2-build": do_blind2_build,
             "blind2-serve": do_blind2_serve, "blind2-merge": do_blind2_merge, "pw-build": do_pw_build,
             "pw-serve": do_pw_serve, "pw-analyze": do_pw_analyze, "decide": do_decide, "c-check": do_c_check}
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--scale", default="full")
    ap.add_argument("--tag", default="manual")
    ap.add_argument("--where", choices=["b", "v02"], default="b")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = exp_run_dir(cfg, cfg["run"])
    modes[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
