"""多 checkpoint 的 LoRA 評估（M5 起；docs/m5-plan.md）。設定：pipeline.yaml 的 evaluation（sets、scoring、blind、decision），
固定測試 prompt：configs\\pipeline\\test_prompts.yaml（唯讀）。階段 6 的 s6_eval.py 不變。

模式：
    generate     （comfy 環境；ComfyUI 需已啟動，由 scripts\\run_eval_lora.ps1 執行）
                 各 checkpoint 複製到 ComfyUI 的 loras\\lumen\\ 並比對 SHA-256（lora\\ 原檔不移動）→
                 依條件分批生成：每個 checkpoint 與「不掛 LoRA」各 prompt × seed 張（文字生圖，不掛參考圖、不經 upsampler）
    score        （qc 環境，CPU）逐張：品質關卡同一套檢查（s3_gate.evaluate）＋方向、死背、與訓練圖照抄、服裝；
                 各條件、各角度的總表與自動排名 → eval\\<out>\\summary.json、report.html
                 問題（任一就停止）：圖不齊、LoRA 載入警告、圖形含參考圖節點、同 prompt 同 seed 的條件之間圖片完全相同、
                 checkpoint 複本 SHA-256 不符、C 槽有新圖片
    blind-build  （qc）自動排名前 n 名 checkpoint ＋ 不掛 LoRA 的臉部裁切、洗牌 → eval\\<out>\\blind\\；
                 每張有 too young 勾選、備註提示（evaluation.blind.note_placeholder）。
                 --exploratory ck2000 …：另加探索性條件（一起打亂、隱藏；對照表標記 exploratory，判定時排除）
    blind-serve  （qc）本機伺服器，標記自動儲存到 eval\\<out>\\blind\\results.json
    blind-merge  （qc）→ eval\\<out>\\blind_summary.json（各條件另列 old（common.note_flags：備註含 old）、紋路、same、
                 too young 的張數與比例）
    decide       （qc）套用判定規則 a、b（evaluation.decision，事先定好）→ eval\\<out>\\decision.json
    smoke-check  （qc）冒煙組的通過條件（評估組的 smoke_gate）→ eval\\<out>\\smoke_check.json；不通過 exit 1

評估組選項（M5 量測基礎設施，docs/m5-infra-plan.md）：
    prompts      test_prompts.yaml 的 key，或 key 的清單（依序合併，例如 [v0_eval, v1_eval]）
    checkpoints  步數清單，或 all（stage5.json 的全部 checkpoint，依步數）
    shared_base  true：不掛 LoRA 的對照存在 run 的 eval\\<out>_base\\，每個評估組只生成一次，
                 之後（含試點）沿用；生成設定（prompt、seed、unet、步數、cfg 等）不同就停止
score 另輸出每個 checkpoint 的曲線 curve.json、curve.html（evaluation.curve.metrics）。

--pilot <佇列>/<試點>：評估試點（scripts\\lumen\\pilot_queue.py）。LoRA 與 stage5.json 讀
runs\\<run>\\pilots\\<佇列>\\<試點>\\，輸出到該處的 eval\\<out>\\；資料集、stage0 與 shared_base 沿用 run。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\eval_lora.py score --run 20261021_v0full001 --set v0_eval
"""
import argparse
import hashlib
import html
import json
import os
import random
import re
import shutil
import statistics as st
import sys
import time
from functools import cmp_to_key
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, SCRIPTS_DIR, add_common_args, append_jsonl, images_on_c_drive, load, note_flags,  # noqa: E402
                    now_iso, preflight, read_json, read_jsonl, ref_path, run_dir, sha256, templates, write_json)
from captions import check_caption, describe  # noqa: E402
import curve_report  # noqa: E402

GRAPH_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "ConditioningZeroOut",
               "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "SaveImage", "LoraLoaderModelOnly"}
BASE = "base"


# ---- 設定與測試 prompt ----

def eval_set(pipe, name):
    sets = pipe["evaluation"]["sets"]
    if name not in sets:
        sys.exit(f"evaluation.sets 沒有 {name}（有：{list(sets)}）")
    return sets[name]


def angle_group(p):
    """角度組（報告與規則 b 用）：側臉依方向分 profile-left／profile-right。"""
    if p["angle"] == "profile":
        return "profile-left" if p["facing"] == "frame-left" else "profile-right"
    return p["angle"]


def test_prompts(char, pipe, es):
    """讀固定測試 prompt、產生文字；服裝用到 outfit_rules.forbidden 或標註檢查不通過就停止。"""
    data = yaml.safe_load((APP_DIR / pipe["test_prompts_file"]).read_text(encoding="utf-8"))
    keys = es["prompts"] if isinstance(es["prompts"], list) else [es["prompts"]]
    items = [dict(p) for k in keys for p in data[k]]
    dup = sorted({p["id"] for p in items if sum(q["id"] == p["id"] for q in items) > 1})
    if dup:
        sys.exit(f"測試 prompt 的 id 重複：{dup}")
    if es.get("prompt_ids"):
        items = [p for p in items if p["id"] in es["prompt_ids"]]
    scenes = data.get("test_scenes", {})
    tpl = templates(pipe)
    forbidden = char["outfit_rules"]["forbidden"]
    problems = []
    for p in items:
        hit = [w for w in forbidden if re.search(rf"\b{re.escape(w)}", p["outfit"], re.I)]
        if hit:
            problems.append(f"{p['id']}：服裝「{p['outfit']}」用到 forbidden {hit}")
        p["scene_text"] = scenes[p["scene"]]["caption"] if p["scene"] in scenes else None
        if p["scene"] not in scenes and p["scene"] not in char["scene_prompts"]:
            problems.append(f"{p['id']}：場景 {p['scene']} 不在 scene_prompts 或 test_scenes")
        p["text"] = describe(char, tpl, p["angle_class"], p["facing"], p["framing"], p["outfit"], p["expression"],
                             p["makeup"], p["scene"], p["lighting"], pose=p.get("pose"), scene_text=p["scene_text"])
        if p.get("makeup_text"):  # 妝容整段改寫（例如 winged eyeliner，模板的「{makeup} makeup」寫不出來）
            old = f", {p['makeup']} makeup,"
            if p["text"].count(old) != 1:
                problems.append(f"{p['id']}：makeup_text 找不到唯一的「{old}」")
            p["text"] = p["text"].replace(old, f", {p['makeup_text']},")
        p["group"] = angle_group(p)
        problems += [f"{p['id']}：{x}" for x in check_caption(p["text"], char)]
    if problems:
        sys.exit("測試 prompt 檢查未通過：\n  " + "\n  ".join(problems))
    return items, scenes


def check_seen(items, rd, tpl, mode="error"):
    """seen：服裝與場景文字都出現在 dataset\\ 的標註；unseen：都沒出現。回傳 (標註, {不符的題: 說明})。
    mode = error（預設）：不符就停止。warn（--seen-check warn，Jacky 2026-10-31，v0.1 合併資料集）：只記錄警告，
    題目與標籤不改；score 的 seen／unseen 分組排除不符的題，另列含這些題的數字作對照。"""
    caps = [p.read_text(encoding="utf-8") for p in (rd / "dataset").glob("*.txt")]
    if not caps:
        sys.exit("dataset\\ 沒有標註")
    cp = tpl["caption_phrases"]
    problems = {}
    for p in items:
        scene = p["scene_text"] or cp["scene"][p["scene"]]
        has_outfit = any(f"wearing {p['outfit']}," in c for c in caps)
        has_scene = any(f", {scene}," in c for c in caps)
        if p["seen"] and not (has_outfit and has_scene):
            problems[p["id"]] = f"標為 seen，但標註中服裝 {has_outfit}、場景 {has_scene}"
        if not p["seen"] and (has_outfit or has_scene):
            problems[p["id"]] = f"標為 unseen，但標註中服裝 {has_outfit}、場景 {has_scene}"
    if problems:
        lines = "\n  ".join(f"{k} {v}" for k, v in problems.items())
        if mode != "warn":
            sys.exit("seen／unseen 檢查未通過：\n  " + lines)
        print("警告（--seen-check warn）：seen／unseen 標籤與 dataset\\ 的標註不符（題目與標籤不改；"
              "分組統計排除這些題）：\n  " + lines, flush=True)
    return caps, problems


def conditions(es, s5):
    """條件：不掛 LoRA ＋ 各 checkpoint（步數 → stage5.json 的檔案；最後一次存檔的 step 為 None = 訓練總步數）。"""
    by_step = {(c["step"] if c["step"] is not None else s5["steps_target"]): c["file"] for c in s5["checkpoints"]}
    out = [{"cond": BASE, "step": None, "file": None}] if es.get("include_base", True) else []
    for step in sorted(by_step) if es["checkpoints"] == "all" else es["checkpoints"]:
        if step not in by_step:
            sys.exit(f"沒有步數 {step} 的 checkpoint（有：{sorted(by_step)}）")
        out.append({"cond": f"ck{step}", "step": step, "file": by_step[step]})
    verify = [{"cond": f"ck{s}", "step": s, "file": by_step[s]} for s in es.get("verify_checkpoints", [])
              if s in by_step]
    return out, verify


def plan_items(prompts, conds, seeds):
    """依條件分批（同一個 LoRA 連續生成），條件內依 prompt、seed。"""
    return [{**p, "cond": c["cond"], "step": c["step"], "seed": s, "seed_index": i,
             "image_id": f"{p['id']}_s{i}_{c['cond']}"}
            for c in conds for p in prompts for i, s in enumerate(seeds, 1)]


def eval_root(rd, args):
    """評估的根資料夾：一般為 run；--pilot 時為 runs\\<run>\\pilots\\<佇列>\\<試點>\\（lora\\、eval\\stage5.json）。"""
    return rd / "pilots" / Path(args.pilot) if getattr(args, "pilot", None) else rd


def logs_dir(rd, args):
    """ComfyUI log 的位置（run_eval_lora.ps1、pilot_queue.py 寫入）：試點為 pilots\\<佇列>\\logs\\。"""
    return eval_root(rd, args).parent / "logs" if getattr(args, "pilot", None) else rd / "logs"


def log_tag(args):
    return f"{Path(args.pilot).name}_{args.set}" if getattr(args, "pilot", None) else args.set


def out_dir(root, es):
    return root / "eval" / es["out"]


def base_dir(rd, es):
    """shared_base：不掛 LoRA 的對照存在 run 的 eval\\<out>_base\\（試點共用）；否則與 LoRA 圖同一資料夾（None）。"""
    return rd / "eval" / f"{es['out']}_base" if es.get("shared_base") else None


SETTING_KEYS = ("prompt", "seed", "unet", "steps", "cfg", "sampler", "scheduler", "negative")


def gen_settings(char, pipe, es):
    ec = pipe["evaluation"]
    return {**char["models"]["generation"], **char["generation"], **es.get("generation", {})}, \
        es.get("lora_strength", ec["lora_strength"])


def want_settings(text, seed, gen):
    return {"prompt": text, "seed": seed, "unet": gen["unet"], "steps": gen["steps"], "cfg": gen["cfg"],
            "sampler": gen["sampler"], "scheduler": gen["scheduler"], "negative": gen.get("negative", "zero_out")}


def setting_diff(rec, want):
    """沿用的對照圖與目前設定不同的欄位。"""
    return {k: (rec.get(k), want[k]) for k in SETTING_KEYS if rec.get(k) != want[k]}


# ---- generate ----

def copy_lora(ec, src):
    """複製到 ComfyUI 的 loras\\<subdir>\\（不覆蓋內容不同的既有檔）並比對 SHA-256。"""
    src = Path(src)
    dst = Path(ec["comfy_loras_dir"]) / ec["lora_subdir"] / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = sha256(src)
    if not dst.exists():
        shutil.copyfile(src, dst)
    hd = sha256(dst)
    return {"source": str(src), "comfy_copy": str(dst), "sha256": h, "copy_sha256": hd, "match": h == hd,
            "lora_name": str(Path(ec["lora_subdir"]) / src.name)}


def sha256_file(path):
    """大檔（模型權重）分段計算，不整個讀進記憶體。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_unet(uc):
    """評估組的 unet_check：比對 SHA-256，並由 safetensors 標頭確認是非蒸餾版（沒有 ref_time_in = Base，不是 flow map）。"""
    import struct
    p = Path(uc["file"])
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    got = sha256_file(p)
    flow_map = any(k.startswith("ref_time_in.") for k in keys)
    return {"file": str(p), "sha256": got, "expected": uc["sha256"], "sha_ok": got == uc["sha256"],
            "flow_map_keys": flow_map, "non_distilled": not flow_map,
            "ok": got == uc["sha256"] and not flow_map, "checked_at": now_iso()}


def do_generate(char, pipe, rd, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler
    from s6_eval import t2i_graph
    ec = pipe["evaluation"]
    es = eval_set(pipe, args.set)
    root = eval_root(rd, args)
    s5 = read_json(root / "eval" / "stage5.json", None)
    if not s5:
        sys.exit(f"缺少 {root / 'eval' / 'stage5.json'}")
    prompts, _ = test_prompts(char, pipe, es)
    check_seen(prompts, rd, templates(pipe), getattr(args, "seen_check", "error"))
    conds, verify = conditions(es, s5)
    od = out_dir(root, es)
    od.mkdir(parents=True, exist_ok=True)
    bd = base_dir(rd, es)
    if bd:
        bd.mkdir(parents=True, exist_ok=True)
    copies = {}
    for c in conds + verify:
        if c["cond"] != BASE and c["cond"] not in copies:
            copies[c["cond"]] = {"step": c["step"], **copy_lora(ec, c["file"])}
    write_json(od / "checkpoint_copies.json", copies)
    bad = [k for k, v in copies.items() if not v["match"]]
    if bad:
        sys.exit(f"checkpoint 複本 SHA-256 不符：{bad}（ComfyUI loras 裡有同名但內容不同的檔，不覆蓋；停止）")
    gen, strength = gen_settings(char, pipe, es)

    def target(cond):  # (圖片資料夾, generation.jsonl)
        d = bd if (bd and cond == BASE) else od
        return d, d / "generation.jsonl"
    done = {}
    for d in {od, bd} - {None}:
        done.update({r["image_id"]: r for r in read_jsonl(d / "generation.jsonl") if r["status"] == "ok"})
    items = plan_items(prompts, conds, es["seeds"])
    todo, mismatch = [], []
    for i in items:
        r = done.get(i["image_id"])
        if r is None:
            todo.append(i)
        elif i["cond"] == BASE and bd:
            diff = setting_diff(r, want_settings(i["text"], i["seed"], gen))
            if diff:
                mismatch.append(f"{i['image_id']}：{diff}")
    if mismatch:
        sys.exit(f"沿用的不掛 LoRA 對照（{bd}）與目前設定不同，停止：\n  " + "\n  ".join(mismatch[:5]))
    print(f"評估圖：共 {len(items)} 張（{len(prompts)} 題 × {len(es['seeds'])} seed × {len(conds)} 條件），待做 {len(todo)}"
          + (f"；不掛 LoRA 的對照沿用 {bd}" if bd else ""))
    if not todo:
        return
    preflight(pipe)
    if es.get("unet_check"):
        uc = check_unet(es["unet_check"])
        write_json(od / "unet_check.json", uc)
        print(f"unet 檢查：SHA-256 {'相符' if uc['sha_ok'] else '不符'}，非蒸餾版 {uc['non_distilled']}")
        if not uc["ok"]:
            sys.exit(f"unet 檢查未通過：{uc}；停止")
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    print(f"生成設定：unet {gen['unet']}、{gen['steps']} 步、cfg {gen['cfg']}、{gen['sampler']}/{gen['scheduler']}；"
          f"LoRA 強度 {strength}")
    before_c = set(images_on_c_drive())
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed = []
    for n, it in enumerate(todo, 1):
        t0 = time.perf_counter()
        lora = copies[it["cond"]]["lora_name"] if it["cond"] != BASE else None
        prefix = pipe["comfy"]["output_prefix"].format(character=args.character, run=rd.name) + \
            f"/{es['out']}/{it['image_id']}"
        graph = t2i_graph(gen, it["text"], it["seed"], prefix, lora, strength)
        if gen.get("negative") == "empty_prompt":  # 非蒸餾版（Base）用真正的 CFG：negative 為空 prompt 的編碼（官方 Base 模板）
            graph["5"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}}
        nodes = sorted({v["class_type"] for v in graph.values()})
        rec = {"image_id": it["image_id"], "prompt_id": it["id"], "cond": it["cond"], "step": it["step"],
               "seed": it["seed"], "seed_index": it["seed_index"], "prompt": it["text"], "lora": lora,
               "lora_strength": strength if lora else None, "unet": gen["unet"], "steps": gen["steps"],
               "cfg": gen["cfg"], "sampler": gen["sampler"], "scheduler": gen["scheduler"],
               "negative": gen.get("negative", "zero_out"), "graph_nodes": nodes,
               "graph_ok": set(nodes) <= GRAPH_NODES, "file": str(target(it["cond"])[0] / f"{it['image_id']}.png")}
        if not rec["graph_ok"]:
            sys.exit(f"{it['image_id']}：圖形含未預期的節點 {sorted(set(nodes) - GRAPH_NODES)}（不得掛參考圖）；停止")
        try:
            entry = comfy.run(graph, pipe["timeouts"]["generate"])
            images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
            comfy.fetch_image(images[0], rec["file"])
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(it["image_id"])
        rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "created_at": now_iso()})
        append_jsonl(target(it["cond"])[1], rec)
        print(f"[{n}/{len(todo)}] {it['image_id']} {rec['status']} {rec['wall_seconds']}s", flush=True)
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    write_json(od / "generate_summary.json", {
        "set": args.set, "images": len(todo), "failed": failed, "seconds": round(time.perf_counter() - t_all, 1),
        "vram_peak_mib": peak, "ram_peak_mib": sampler.ram_peak, "c_drive_new_images": new_c,
        "finished_at": now_iso()})
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"評估圖生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


# ---- score ----

def lora_load_problems(logs, tag):
    """ComfyUI log（run_eval_lora.ps1／pilot_queue.py 寫到 logs\\comfy_eval_<標記>.*.log）中的 LoRA 載入警告。"""
    hits = []
    for p in logs.glob(f"comfy_eval_{tag}.*.log"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "lora key not loaded" in line.lower() or "error loading lora" in line.lower():
                hits.append(line.strip())
    return hits


def clip_texts(clip, texts, model_dir):
    import open_clip
    tok = open_clip.get_tokenizer(f"local-dir:{model_dir}")
    with clip.torch.no_grad():
        t = clip.model.encode_text(tok(texts).to(clip.device))
        t = t / t.norm(dim=-1, keepdim=True)
    return t.float().cpu().numpy()


def outfits_in(caps):
    return sorted({m.group(1) for c in caps for m in re.finditer(r"wearing (.+?), ", c)})


def rate(rows, key):
    return round(sum(bool(r.get(key)) for r in rows) / len(rows), 4) if rows else None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), 4) if vals else None


def agg(rows, ref_age, flag_years):
    ages = [r["est_age"] for r in rows if r["est_age"] is not None]
    a = {"n": len(rows), "faces": sum(r["face"] for r in rows),
         "gate_pass_rate": rate(rows, "gate_pass"), "angle_dir_ok_rate": rate(rows, "angle_dir_ok"),
         "identity_pass_rate": rate(rows, "identity_pass"), "memorized_rate": rate(rows, "memorized"),
         "ref2_lean_rate": rate(rows, "ref2_lean"), "scene_ok_rate": rate(rows, "scene_ok"),
         "outfit_ok_rate": rate(rows, "outfit_ok"),
         "pose_copy": sum(bool(r.get("pose_copy_train")) for r in rows),
         "composition_copy": sum(bool(r.get("composition_copy")) for r in rows),
         "sim_mean": mean(r["similarity"] for r in rows),
         "sim_median": round(st.median(sims), 4) if (sims := [r["similarity"] for r in rows
                                                              if r["similarity"] is not None]) else None,
         "anchor_mean": mean(r["anchor_similarity"] for r in rows),
         "ref2_lean_d_mean": mean(r.get("ref2_lean_d") for r in rows)}
    if ages:
        m = round(st.mean(ages), 1)
        a["age"] = {"mean": m, "min": min(ages), "max": max(ages), "overage_flag": m - ref_age >= flag_years}
    return a


def compare(a, b, rule, key):
    """a、b 為條件摘要；回傳 <0 表示 a 較好。平手看相似度，再平手選步數較少的。"""
    d = round(a[key] - b[key], 4)
    tie = (abs(d) <= rule["tie_if_diff_at_most"]) if "tie_if_diff_at_most" in rule else (abs(d) < rule["tie_if_diff_below"])
    if not tie:
        return -1 if d > 0 else 1
    ds = round((a["sim_mean"] or 0) - (b["sim_mean"] or 0), 4)
    if abs(ds) >= rule["sim_tie_below"]:
        return -1 if ds > 0 else 1
    return -1 if a["step"] < b["step"] else 1


def rank(summ, rule, key):
    cands = [c for c in summ if c["cond"] != BASE]
    excluded = [c["cond"] for c in cands if c["memorized_rate"] > rule["exclude_memorized_rate_above"]]
    ok = sorted([c for c in cands if c["cond"] not in excluded], key=cmp_to_key(lambda a, b: compare(a, b, rule, key)))
    return {"order": [c["cond"] for c in ok], "excluded_memorized": excluded}


def do_score(char, pipe, rd, args):
    import numpy as np
    from scoring import ClipImageScorer, FaceScorer
    from s3_gate import evaluate
    ec = pipe["evaluation"]
    es = eval_set(pipe, args.set)
    sc_cfg = ec["scoring"]
    root = eval_root(rd, args)
    od = out_dir(root, es)
    bd = base_dir(rd, es)
    prompts, scenes = test_prompts(char, pipe, es)
    caps, mismatch = check_seen(prompts, rd, templates(pipe), getattr(args, "seen_check", "error"))
    pmap = {p["id"]: p for p in prompts}
    s5 = read_json(root / "eval" / "stage5.json", {})
    conds, _ = conditions(es, s5)
    plan = plan_items(prompts, conds, es["seeds"])
    expected = {i["image_id"] for i in plan}
    recs = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
    problems = []
    if bd:
        gen, _ = gen_settings(char, pipe, es)
        recs.update({r["image_id"]: r for r in read_jsonl(bd / "generation.jsonl")
                     if r["status"] == "ok" and r["cond"] == BASE})
        for i in plan:
            if i["cond"] == BASE and i["image_id"] in recs:
                diff = setting_diff(recs[i["image_id"]], want_settings(i["text"], i["seed"], gen))
                if diff:
                    problems.append(f"沿用的對照 {i['image_id']} 與目前設定不同：{diff}")
    recs = {k: v for k, v in recs.items() if k in expected}
    if set(recs) != expected:
        problems.append(f"評估圖不齊：缺 {sorted(expected - set(recs))}")
    if any(not r["graph_ok"] for r in recs.values()):
        problems.append("有圖形含參考圖或未預期的節點")
    warn = lora_load_problems(logs_dir(rd, args), log_tag(args))
    if warn:
        problems.append(f"LoRA 載入警告 {len(warn)} 行，例如：{warn[0][:200]}")
    copies = read_json(od / "checkpoint_copies.json", {})
    if any(not v["match"] for v in copies.values()):
        problems.append("checkpoint 複本 SHA-256 不符")
    if es.get("unet_check") and not read_json(od / "unet_check.json", {}).get("ok"):
        problems.append("unet 檢查（SHA-256、非蒸餾版）未通過或沒有紀錄")
    gs = read_json(od / "generate_summary.json", {})
    if gs.get("c_drive_new_images"):
        problems.append(f"C 槽有新圖片：{gs['c_drive_new_images']}")
    hashes = {k: sha256(r["file"]) for k, r in recs.items()}
    for p in prompts:
        for i in range(1, len(es["seeds"]) + 1):
            ids = [f"{p['id']}_s{i}_{c['cond']}" for c in conds if f"{p['id']}_s{i}_{c['cond']}" in hashes]
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if hashes[ids[a]] == hashes[ids[b]]:
                        problems.append(f"{ids[a]} 與 {ids[b]} 完全相同（LoRA 可能沒有作用）")

    stage0 = read_json(rd / "eval" / "stage0.json", {})
    min_age = stage0["age_min"]["measured"]
    primary = char["references"]["primary_reference"]
    ref_age = stage0["references"][primary]["est_age"]
    flag_years = char["thresholds"]["age"]["overage_flag_years"]
    scorer = FaceScorer(char, pipe)
    scene_prompts = {**char["scene_prompts"], **{k: v["clip"] for k, v in scenes.items()}}
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": scene_prompts})
    train = {}
    for img in sorted((rd / "dataset").glob("*.png")):
        s = scorer.score(img)
        _, ce = clip.score(str(img), next(iter(scene_prompts)))
        train[img.stem] = {"emb": s["embedding"], "face": s["face"], "clip": ce}
    outfit_list = sorted(set(outfits_in(caps)) | {p["outfit"] for p in prompts})
    outfit_t = clip_texts(clip, [sc_cfg["outfit_clip_template"].format(outfit=o) for o in outfit_list],
                          pipe["scoring"]["clip"]["model_dir"])
    pc = sc_cfg["pose_copy"]
    rows = {}
    for iid, r in sorted(recs.items()):
        p = pmap[r["prompt_id"]]
        g = {"angle": p["angle"], "facing": p["facing"], "scene": p["scene"], "reference": "", "references": []}
        sc = scorer.score(r["file"])
        scene, ce = clip.score(r["file"], p["scene"])
        ev = evaluate(g, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        row = {"image_id": iid, "prompt_id": p["id"], "cond": r["cond"], "step": r["step"], "seed": r["seed"],
               "group": p["group"], "seen": p["seen"], "file": r["file"], "face": bool(m), "bbox": m.get("bbox"),
               "n_faces": sc["n_faces"], "similarity": sc.get("sim", {}).get(primary), "sims": sc.get("sim"),
               "anchor_similarity": sc.get("anchor_similarity"), "head_yaw": m.get("yaw"),
               "head_pitch": m.get("pitch"), "est_age": m.get("age"), "reasons": ev["reasons"],
               "threshold_class": ev.get("threshold_class"), "measured_class": ev.get("measured_class"),
               "measured_facing": ev.get("measured_facing"), "angle_ok": ev.get("angle_ok"),
               "direction_ok": ev.get("direction_ok"), "ref2_lean_d": ev.get("ref2_lean_d"),
               "ref2_lean": "ref2_lean" in ev["reasons"], "scene_check": scene,
               "scene_ok": "scene_mismatch" not in ev["reasons"]}
        row["angle_dir_ok"] = bool(ev.get("angle_ok")) and (p["facing"] is None or ev.get("direction_ok") is True)
        row["identity_pass"] = bool(m) and "low_similarity" not in ev["reasons"]
        if sc["embedding"] is not None:
            sims = {k: float(sc["embedding"] @ v["emb"]) for k, v in train.items() if v["emb"] is not None}
            near = max(sims, key=sims.get)
            row["nearest_train"], row["max_train_similarity"] = near, round(sims[near], 4)
            row["memorized"] = sims[near] >= sc_cfg["memorized_sim"]
            row["pose_copy_train"] = sorted(
                k for k, s in sims.items() if s >= pc["sim_min"]
                and abs(m["yaw"] - train[k]["face"]["yaw"]) < pc["yaw_delta_max"]
                and abs(m["pitch"] - train[k]["face"]["pitch"]) < pc["pitch_delta_max"])
        csims = {k: float(ce @ v["clip"]) for k, v in train.items()}
        cnear = max(csims, key=csims.get)
        row["nearest_train_clip"], row["max_train_clip"] = cnear, round(csims[cnear], 4)
        row["composition_copy"] = csims[cnear] >= sc_cfg["composition_clip_sim"]
        order = np.argsort(-(outfit_t @ ce))
        row["outfit_rank"] = int(list(order).index(outfit_list.index(p["outfit"]))) + 1
        row["outfit_ok"] = row["outfit_rank"] <= sc_cfg["outfit_top_k"]
        row["gate_pass"] = bool(m) and not ev["reasons"] and row["angle_dir_ok"] and not row.get("memorized")
        rows[iid] = row
        print(f"{iid}: sim={row['similarity']} yaw={row['head_yaw']} pitch={row['head_pitch']} "
              f"角度={row['measured_class']}/{row['measured_facing']} ok={row['angle_dir_ok']} 年齡={row['est_age']} "
              f"d={row['ref2_lean_d']} 訓練圖最高={row.get('max_train_similarity')} 通過={row['gate_pass']} "
              f"{row['reasons']}", flush=True)

    groups = list(dict.fromkeys(p["group"] for p in prompts))
    summ = []
    for c in conds:
        rs = [r for r in rows.values() if r["cond"] == c["cond"]]
        summ.append({"cond": c["cond"], "step": c["step"], **agg(rs, ref_age, flag_years),
                     "by_group": {g: agg([r for r in rs if r["group"] == g], ref_age, flag_years) for g in groups},
                     # seen／unseen：排除標籤與 dataset\\ 不符的題（--seen-check warn 才會有）；含這些題的數字另列
                     "seen": agg([r for r in rs if r["seen"] and r["prompt_id"] not in mismatch], ref_age, flag_years),
                     "unseen": agg([r for r in rs if not r["seen"] and r["prompt_id"] not in mismatch], ref_age,
                                   flag_years),
                     **({"seen_incl_mismatch": agg([r for r in rs if r["seen"]], ref_age, flag_years),
                         "unseen_incl_mismatch": agg([r for r in rs if not r["seen"]], ref_age, flag_years)}
                        if mismatch else {})})
    ranking = rank(summ, ec["decision"]["auto_rank"], "gate_pass_rate")
    n = ec["blind"]["blind_top_n"]
    ranking["blind_conditions"] = ranking["order"][:n] + [BASE]
    out = {"scored_at": now_iso(), "set": args.set, "run": rd.name, "pilot": getattr(args, "pilot", None),
           "conditions": summ, "ranking": ranking,
           "seen_check": args.seen_check, "seen_mismatch": mismatch,
           "images": rows, "prompts": {p["id"]: {k: p[k] for k in ("text", "group", "seen")} for p in prompts},
           "ref1_age": ref_age, "min_age": min_age, "checkpoint_copies": copies, "generate_summary": gs,
           "lora_load_warnings": warn, "problems": problems, "decision_rules": ec["decision"]}
    write_json(od / "summary.json", out)
    write_report(od, out, groups)
    curve = build_curve(out, s5, groups, ec["curve"])
    write_json(od / "curve.json", curve)
    curve_report.write_curve_page(od / "curve.html", curve)
    if problems:
        sys.exit("評估有問題，停止：\n  " + "\n  ".join(problems))
    print(f"自動排名：{ranking['order']}（死背排除 {ranking['excluded_memorized']}）；盲測條件 {ranking['blind_conditions']}")
    print(f"報告：{od / 'report.html'}；曲線：{od / 'curve.html'}")


def loss_near(s5, step, window):
    """訓練 loss（stage5.json 的 loss_by_step）在 (step - window, step] 的平均；單步 loss 雜訊大，只作參考。"""
    vals = [v for k, v in (s5.get("loss_by_step") or {}).items() if step - window < int(k) <= step]
    return round(st.mean(vals), 4) if vals else None


def flat(a):
    """曲線用的指標：agg() 的結果加上 age_mean。"""
    return {**{k: v for k, v in a.items() if not isinstance(v, dict)}, "age_mean": (a.get("age") or {}).get("mean")}


def build_curve(out, s5, groups, cc):
    """每個 checkpoint（依步數）的整體與各角度指標 → curve.json；不掛 LoRA 為水平參考線。"""
    base = next((c for c in out["conditions"] if c["cond"] == BASE), None)
    cks = sorted((c for c in out["conditions"] if c["cond"] != BASE), key=lambda c: c["step"])
    return {
        "built_at": now_iso(), "run": out["run"], "pilot": out["pilot"], "set": out["set"], "metrics": cc["metrics"],
        "groups": ["overall", *groups], "loss_window": cc["loss_window"],
        "base": {"overall": flat(base), **{g: flat(base["by_group"][g]) for g in groups}} if base else None,
        "checkpoints": [{"cond": c["cond"], "step": c["step"], "loss": loss_near(s5, c["step"], cc["loss_window"]),
                         "overall": flat(c), **{g: flat(c["by_group"][g]) for g in groups}} for c in cks],
        "problems": out["problems"]}


def fmt(v, pct=False):
    if v is None:
        return "—"
    return f"{v * 100:.0f}%" if pct else str(v)


def write_report(od, out, groups):
    e = html.escape
    conds = [c["cond"] for c in out["conditions"]]
    cols = [("gate_pass_rate", "品質關卡通過", True), ("angle_dir_ok_rate", "角度方向正確", True),
            ("identity_pass_rate", "相似度達門檻", True), ("sim_mean", "Ref1 相似度", False),
            ("anchor_mean", "錨點相似度", False), ("ref2_lean_rate", "偏 Ref2", True),
            ("memorized_rate", "死背", True), ("scene_ok_rate", "場景符合", True), ("outfit_ok_rate", "服裝符合（只記錄）", True)]

    def table(rowsrc):
        head = "".join(f"<th>{e(t)}</th>" for _, t, _ in cols)
        body = ""
        for name, a in rowsrc:
            age = a.get("age")
            body += (f"<tr><td>{e(name)}</td><td>{a['n']}／{a['faces']}</td>"
                     + "".join(f"<td>{fmt(a[k], p)}</td>" for k, _, p in cols)
                     + f"<td>{a['pose_copy']}／{a['composition_copy']}</td>"
                     + (f"<td>{age['mean']}（{age['min']}–{age['max']}）{'　年齡偏大' if age['overage_flag'] else ''}</td>"
                        if age else "<td>—</td>") + "</tr>")
        return (f"<table class='b'><tr><th></th><th>張數／偵測到臉</th>{head}<th>姿勢照抄／構圖照抄</th>"
                f"<th>估計年齡</th></tr>{body}</table>")
    parts = [f"<h2>各條件</h2>{table([(c['cond'], c) for c in out['conditions']])}"]
    for g in groups:
        parts.append(f"<h3>{e(g)}</h3>{table([(c['cond'], c['by_group'][g]) for c in out['conditions']])}")
    mm = out.get("seen_mismatch") or {}
    note = ("" if not mm else "<p>注意：" + e("、".join(f"{k}（{v}）" for k, v in mm.items()))
            + " 的 seen／unseen 標籤與本次資料集不符（--seen-check warn；題目與標籤未改）。下表排除這些題；含這些題的數字列在下一個表。</p>")
    parts.append("<h2>看過／沒看過的場景與服裝</h2>" + note + table(
        [(f"{c['cond']} 看過", c["seen"]) for c in out["conditions"]] +
        [(f"{c['cond']} 沒看過", c["unseen"]) for c in out["conditions"]]))
    if mm:
        parts.append("<h3>對照：含標籤不符的題</h3>" + table(
            [(f"{c['cond']} 看過", c["seen_incl_mismatch"]) for c in out["conditions"]] +
            [(f"{c['cond']} 沒看過", c["unseen_incl_mismatch"]) for c in out["conditions"]]))
    rk = out["ranking"]
    parts.append(f"<h2>自動排名</h2><p>{e(' > '.join(rk['order']))}（死背排除：{e(str(rk['excluded_memorized']))}）；"
                 f"盲測條件：{e(', '.join(rk['blind_conditions']))}</p>")
    grid = []
    for pid, p in out["prompts"].items():
        for s in sorted({r["seed"] for r in out["images"].values()}):
            cells = []
            for c in conds:
                r = next((x for x in out["images"].values() if x["prompt_id"] == pid and x["cond"] == c
                          and x["seed"] == s), None)
                if not r:
                    cells.append("<td>（無）</td>")
                    continue
                rel = Path(os.path.relpath(r["file"], od)).as_posix()   # shared_base 的對照在 eval\<out>_base\
                cells.append(
                    f"<td class='{'ok' if r['gate_pass'] else 'ng'}'><img src='{e(rel)}' width='200'><br>"
                    f"<b>{e(c)}</b> {'通過' if r['gate_pass'] else e(','.join(r['reasons']) or '方向')}<br>"
                    f"Ref1 {r['similarity']}｜d {r['ref2_lean_d']}｜年齡 {r['est_age']}<br>"
                    f"yaw {r['head_yaw']} pitch {r['head_pitch']}（{r['measured_class']}/{r['measured_facing']}）<br>"
                    f"訓練圖最高 {r.get('max_train_similarity')}（{e(str(r.get('nearest_train')))}）"
                    f"{'　死背' if r.get('memorized') else ''}{'　姿勢照抄' if r.get('pose_copy_train') else ''}"
                    f"<br>服裝排名 {r['outfit_rank']}</td>")
            grid.append(f"<h3>{e(pid)}（{e(p['group'])}，{'看過' if p['seen'] else '沒看過'}）seed {s}</h3>"
                        f"<p><code>{e(p['text'])}</code></p><table><tr>{''.join(cells)}</tr></table>")
    page = f"""<!doctype html><meta charset="utf-8"><title>{e(out['run'])} {e(out['set'])}</title>
<style>body{{font-family:sans-serif;margin:16px}}td{{vertical-align:top;padding:6px}}table{{border-collapse:collapse}}
.b td,.b th{{border:1px solid #ccc;padding:4px 8px}}.ok{{background:#eef7ee}}.ng{{background:#fbeeee}}</style>
<h1>{e(out['run'])} LoRA 評估（{e(out['set'])}）</h1>
<p>產生於 {e(out['scored_at'])}；Ref1 估計年齡 {out['ref1_age']}；年齡下限 {out['min_age']}；
問題：{e(str(out['problems']) or '無')}</p>
{''.join(parts)}<h2>縮圖（每列同 prompt 同 seed）</h2>{''.join(grid)}"""
    (od / "report.html").write_text(page, encoding="utf-8")


# ---- 盲測 ----

def blind_dirs(root, es):
    od = out_dir(root, es)
    return od, od / "blind", od / "blind_key.json"


def do_blind_build(char, pipe, rd, args):
    sys.path.insert(0, str(SCRIPTS_DIR))
    import m1_blind_page as m1b
    import v01_frontfix as ff   # 盲測頁＋too young 勾選
    es = eval_set(pipe, args.set)
    od, bd, key_path = blind_dirs(eval_root(rd, args), es)
    summ = read_json(od / "summary.json", None)
    if not summ or summ["problems"]:
        sys.exit("缺少 summary.json 或評估有問題")
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，請先確認後再處理")
    conds = summ["ranking"]["blind_conditions"]
    expl = list(dict.fromkeys(args.exploratory or []))
    known = {r["cond"] for r in summ["images"].values()}
    bad = [c for c in expl if c not in known or c in conds]
    if bad:
        sys.exit(f"--exploratory 的條件不在評估結果中，或已是正式盲測條件：{bad}")
    rows = sorted((r for r in summ["images"].values() if r["cond"] in conds + expl), key=lambda r: r["image_id"])
    (bd / "img").mkdir(parents=True, exist_ok=True)
    seed = es["seeds"][0]
    rng = random.Random(seed)
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        if r["face"]:  # 臉框沿用評分時的主臉（同資料集盲測的裁切方式）
            m1b.face_crop(r["file"], r["bbox"], fc["expand"], fc["size"], bd / "img" / f"{bid}.png")
        key[bid] = {k: r[k] for k in ("image_id", "cond", "step", "prompt_id", "group", "seen", "seed", "file",
                                      "similarity")}
        key[bid]["face_detected"] = r["face"]
        key[bid]["exploratory"] = r["cond"] in expl
        items.append({"id": bid, "face": r["face"]})
    s0 = read_json(rd / "eval" / "stage0.json", {})
    primary = char["references"]["primary_reference"]
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"],
                  bd / "ref1.png")
    page = ff.blind_page(m1b, items, f"{rd.name}_{es['out']}")
    old_ph, ph = 'placeholder="備註（可選）"', pipe["evaluation"]["blind"]["note_placeholder"]
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入備註提示")
    page = page.replace(old_ph, f'placeholder="{html.escape(ph)}"')
    write_json(key_path, {"shuffle_seed": seed, "built_at": now_iso(), "conditions": conds, "exploratory": expl,
                          "note_rule": "old = 備註含 old（common.note_flags）", "order": list(key), "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張，條件 {conds}，探索性 {expl}；"
          f"偵測不到臉 {sum(not i['face'] for i in items)} 張；含 too young 勾選）")


def do_blind_serve(char, pipe, rd, args):
    sys.path.insert(0, str(SCRIPTS_DIR))
    import m1_blind_page as m1b
    es = eval_set(pipe, args.set)
    _, bd, _ = blind_dirs(eval_root(rd, args), es)
    m1b.serve({"blind": {"server_port": pipe["evaluation"]["blind"]["port"]}}, rd, open_browser=not args.no_browser,
              folder=bd)


def blind_rate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    decided = c["yes"] + c["no"]
    return {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows),
            "unlabeled": n - sum(c.values()) - sum(not r["face_detected"] for r in rows),
            "yes_rate": round(c["yes"] / n, 4) if n else None,                       # 不確定、偵測不到臉都算「非是」
            "yes_rate_excl_unsure": round(c["yes"] / decided, 4) if decided else None,
            # 備註旗標（old = 備註含 old）與 too young：只記錄；舊的結果沒有這些欄位時為 0
            **{k: sum(bool(r.get(k)) for r in rows) for k in ("old", "lines", "same", "too_young")},
            **{f"{k}_rate": round(sum(bool(r.get(k)) for r in rows) / n, 4) if n else None
               for k in ("old", "lines", "same", "too_young")}}


def do_blind_merge(char, pipe, rd, args):
    es = eval_set(pipe, args.set)
    od, bd, key_path = blind_dirs(eval_root(rd, args), es)
    key = read_json(key_path, None)
    res = read_json(bd / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
                     "note": got.get("note", ""), **note_flags(got.get("note")), "too_young": bool(got.get("too_young"))})
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    groups = list(dict.fromkeys(r["group"] for r in sorted(rows, key=lambda r: r["prompt_id"])))
    expl = key.get("exploratory", [])
    out = {"merged_at": now_iso(), "unlabeled": unl, "exploratory": expl, "note_rule": "old = 備註含 old",
           "by_cond": {c: {"exploratory": c in expl, **blind_rate([r for r in rows if r["cond"] == c]),
                           "by_group": {g: blind_rate([r for r in rows if r["cond"] == c and r["group"] == g])
                                        for g in groups},
                           "seen": blind_rate([r for r in rows if r["cond"] == c and r["seen"]]),
                           "unseen": blind_rate([r for r in rows if r["cond"] == c and not r["seen"]])}
                       for c in key["conditions"] + expl},
           "images": {r["image_id"]: {k: r[k] for k in ("blind_id", "label", "note", "old", "lines", "same",
                                                        "too_young", "cond", "group")} for r in rows}}
    write_json(od / "blind_summary.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if k != "by_group"} for c, d in out["by_cond"].items()},
                     ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_decide(char, pipe, rd, args):
    """規則 a（選 checkpoint）→ 規則 b（能否開始自舉）。規則在 evaluation.decision，跑完不改。"""
    es = eval_set(pipe, args.set)
    od = out_dir(eval_root(rd, args), es)
    summ, blind = read_json(od / "summary.json", None), read_json(od / "blind_summary.json", None)
    if not summ or not blind or blind["unlabeled"]:
        sys.exit("缺少 summary.json／blind_summary.json，或盲測未標完")
    dec = pipe["evaluation"]["decision"]
    ra, rb = dec["rule_a"], dec["rule_b"]
    auto = {c["cond"]: c for c in summ["conditions"]}
    expl = blind.get("exploratory", [])   # 探索性條件只記錄，判定時排除
    cands = [{**auto[c], "blind_yes_rate": blind["by_cond"][c]["yes_rate"]} for c in blind["by_cond"]
             if c != BASE and c not in expl]
    rk = rank(cands, ra, "blind_yes_rate")
    out = {"decided_at": now_iso(), "rules": dec, "excluded_exploratory": expl, "rule_a": {"order": rk["order"],
                                                              "excluded_memorized": rk["excluded_memorized"]}}
    if not rk["order"]:
        out["rule_a"]["result"] = "no_candidate"
        write_json(od / "decision.json", out)
        sys.exit("規則 a：沒有可選的 checkpoint（全部死背率過高）；暫停")
    best = rk["order"][0]
    base_yes = blind["by_cond"][BASE]["yes_rate"]
    gain = round(blind["by_cond"][best]["yes_rate"] - base_yes, 4)
    out["rule_a"].update({"selected": best, "yes_rate": blind["by_cond"][best]["yes_rate"], "base_yes_rate": base_yes,
                          "gain_over_base": gain, "gain_ok": gain >= ra["min_gain_over_base"]})
    a = auto[best]
    front_yes = blind["by_cond"][best]["by_group"]["front"]["yes_rate"]
    trained = [r for r in summ["images"].values() if r["cond"] == best and r["group"] in rb["trained_angles"]]
    checks = {
        "front_blind_yes": {"value": front_yes, "min": rb["front_blind_yes_min"]},
        "front_angle_ok": {"value": a["by_group"]["front"]["angle_dir_ok_rate"], "min": rb["front_angle_ok_min"]},
        "trained_angle_ok": {"value": rate(trained, "angle_dir_ok"), "min": rb["trained_angle_ok_min"],
                             "n": len(trained)},
        "memorized_rate": {"value": a["memorized_rate"], "max": rb["memorized_rate_max"]}}
    for k, c in checks.items():
        c["ok"] = c["value"] >= c["min"] if "min" in c else c["value"] <= c["max"]
        c["gap"] = round(c["value"] - (c["min"] if "min" in c else c["max"]), 4)
    out["rule_b"] = {"checks": checks, "record_only": {g: a["by_group"].get(g) for g in rb["record_only_angles"]},
                     "start_bootstrap": out["rule_a"]["gain_ok"] and all(c["ok"] for c in checks.values())}
    write_json(od / "decision.json", out)
    print(json.dumps({"rule_a": out["rule_a"], "rule_b": {k: v for k, v in out["rule_b"].items()
                                                         if k != "record_only"}}, ensure_ascii=False, indent=1))


def do_smoke_check(char, pipe, rd, args):
    """冒煙組的通過條件（評估組的 smoke_gate）：評分沒有問題（圖片不同、LoRA 無警告、圖形無參考圖節點、unet 檢查、
    C 槽無新圖片）＋每張生成時間與 RAM 峰值不超過上限（exclude_first_image：第一張含一次性模型載入，不計入）。
    不通過就 exit 1。"""
    es = eval_set(pipe, args.set)
    od = out_dir(eval_root(rd, args), es)
    lim = es["smoke_gate"]
    summ = read_json(od / "summary.json", None)
    gs = read_json(od / "generate_summary.json", {})
    recs = [r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"]
    timed = recs[1:] if lim.get("exclude_first_image") else recs   # 第一張含一次性模型載入（Jacky 2026-10-23 澄清不計入）
    secs = {r["image_id"]: r["wall_seconds"] for r in timed}
    checks = {"score_problems": {"value": summ["problems"] if summ else "沒有 summary.json",
                                 "ok": bool(summ) and not summ["problems"]},
              "max_image_seconds": {"value": max(secs.values(), default=None), "per_image": secs,
                                    "max": lim["max_image_seconds"],
                                    "ok": bool(secs) and max(secs.values()) <= lim["max_image_seconds"]},
              "ram_peak_mib": {"value": gs.get("ram_peak_mib"), "max": lim["max_ram_peak_mib"],
                               "ok": gs.get("ram_peak_mib") is not None and gs["ram_peak_mib"] <= lim["max_ram_peak_mib"]},
              "vram_peak_mib": {"value": gs.get("vram_peak_mib"), "ok": True},   # 只記錄
              "unet_check": {"value": read_json(od / "unet_check.json", {}), "ok": True}}  # 已含在 score_problems
    out = {"set": args.set, "checked_at": now_iso(), "checks": checks, "ok": all(c["ok"] for c in checks.values())}
    write_json(od / "smoke_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["ok"]:
        sys.exit("冒煙未通過；停止")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["generate", "score", "blind-build", "blind-serve", "blind-merge", "decide",
                                     "smoke-check"])
    add_common_args(ap)
    ap.add_argument("--set", required=True, help="evaluation.sets 的名稱，例如 v0_smoke、v0_eval")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--seen-check", choices=["error", "warn"], default="error",
                    help="seen／unseen 標籤與 dataset\\ 標註不符時：error 停止（預設）；warn 只記錄警告（明確指定才用）")
    ap.add_argument("--exploratory", nargs="+", metavar="COND",
                    help="blind-build：另加的探索性條件（例如 ck2000）；一起打亂、隱藏，判定（decide）時排除")
    ap.add_argument("--pilot", help="<佇列>/<試點>：評估 runs\\<run>\\pilots\\<佇列>\\<試點>\\ 的 LoRA（pilot_queue.py）")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    {"generate": do_generate, "score": do_score, "blind-build": do_blind_build, "blind-serve": do_blind_serve,
     "blind-merge": do_blind_merge, "decide": do_decide, "smoke-check": do_smoke_check}[args.mode](char, pipe, rd, args)


if __name__ == "__main__":
    main()
