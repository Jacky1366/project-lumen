"""m6_base：M6 方向 A「Base 生成資料集」試點（configs\\m6_base\\pilot.yaml；Jacky 2026-11-05）。結果不進資料集。

D ＝ 現行資料集生成流程（v0.1 正式生成的設定），B ＝ 完全相同、只把生成模型換成 Klein Base（同 D2 的 Base 生成方式）。
生成用 scripts\\m1_generate.py（--config configs\\m6_base\\pilot.yaml；model_order flux3 → flux3base）；本腳本負責其他步驟：
    prepare      從 v0.1 正式 run 複製 24 題的擴寫文字（逐字比對指令原文、參考圖）→ plan\\upsampled.json；
                 記錄來源檔與參考圖的 SHA-256、C 槽基準（ComfyUI 圖片、開始時間）
    preflight    生成前 VRAM／RAM（不足就等 5 分鐘再查，最多重試 3 次，仍不足就停止）
    dry-run      不送出：每張工作的參考圖接線、擴寫文字、seed、解析度、negative 節點；D 對 luna.yaml、B 對 pipeline.yaml
                 的 klein_base 逐項比對；有 B 的工作時另做 unet 檢查（全檔 SHA-256、非蒸餾版）→ logs\\dry_run_<scale>.json
    score        （qc）品質關卡（s3_gate.evaluate 逐張＋ s3_gate.decide 每個條件整批）＋記錄用的量測 → eval\\scores.json
    check-smoke  冒煙通過條件：無錯誤、3 張檔案與格式正確、dry-run 無問題、C 槽無新圖、RAM 峰值 ≤ 30,720 MiB
    wrinkle-list 偵測到臉的圖 → <run>\\eval\\wrinkle_data\\images.csv、shas.txt（皺紋分割用，LUMEN_WRINKLE_DATA）
    summary      （qc）各條件、各角度的只記錄數字（含嘴角外側皺紋）＋基準對照（v0.1 正式、D2 Base）→ eval\\summary.json、report.md
    blind-build  臉部裁切盲測頁（48 張打亂、隱藏條件、Ref1 在上、too young）→ eval\\blind\\
    blind-serve  本機伺服器（blind.port）
    blind-merge  → eval\\blind_summary.json
    c-check      C 槽新圖片／新模型檔（ComfyUI 資料夾對基準；C:\\Lumen 等處開始時間之後的圖片與權重副檔名）

用法（一般由 scripts\\run_m6_base.ps1 以獨立程序依序執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\m6_base.py score
"""
import argparse
import csv
import hashlib
import html
import json
import random
import statistics as st
import struct
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCRIPTS_DIR, load, note_flags, now_iso, ref_path, sha256  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import (images_on_c_drive, jobs, load_config, read_json, read_jsonl, ref_items,  # noqa: E402
                       run_dir, upsample_key, write_json)

DEFAULT_CONFIG = "configs/m6_base/pilot.yaml"
COND_OF_MODEL = {"flux3": "D", "flux3base": "B"}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), 4) if vals else None


def rate(rows, pred):
    return round(sum(bool(pred(r)) for r in rows) / len(rows), 4) if rows else None


def ref_file(cfg, code):
    return cfg["references"][code]


def slot_refs(cfg, ins_id, k=0):
    """該題實際的參考圖代號（ref_rotation 換掉 r1）。"""
    rot = cfg["ref_rotation"]
    return [rot[r][f"{ins_id}_s{k}"] if r in rot else r for r in cfg["conditions"]["D"]["refs"]]


def source(cfg):
    src = Path(cfg["source_run"])
    shots = {s["shot_item"]: s for s in read_json(src / "plan" / "shot_list.json", [])}
    up = read_json(src / "plan" / "upsampled.json", {})
    return src, shots, up


# ---- prepare、preflight、dry-run ----

def do_prepare(cfg, rd, args):
    src, shots, up_src = source(cfg)
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    problems, out = [], {}
    for ins in cfg["instructions"]:
        i = ins["id"]
        s, u = shots.get(i), up_src.get(i)
        if not s or not u:
            problems.append(f"{i}：v0.1 拍攝清單或擴寫結果沒有這題")
            continue
        same = {"text": s["instruction"] == ins["text"] == u["instruction"], "round0": s["round"] == 0,
                **{k: s[k] == ins[k] for k in ("group", "angle", "facing", "scene", "lighting", "framing", "expression",
                                               "makeup", "outfit")},
                "source_seed": s["seed"] == ins["source_seed"]}
        refs = [ref_file(cfg, r) for r in slot_refs(cfg, i)]
        same["refs"] = refs == s["references"] == u["references"]
        if not all(same.values()):
            problems.append(f"{i}：與 v0.1 拍攝清單不同 {[k for k, v in same.items() if not v]}")
            continue
        for j in (x for x in jobs(cfg, "full") if x["instruction_id"] == i):
            key = upsample_key(j)
            out[key] = {"instruction_id": i, "refs": j["upsample_refs"], "instruction": ins["text"],
                        "upsampled": u["upsampled"], "words": len(u["upsampled"].split()),
                        "source": str(src / "plan" / "upsampled.json"), "source_shot_item": i,
                        "source_prompt_id": u.get("prompt_id"), "copied_at": now_iso()}
            if key in done and done[key]["upsampled"] != u["upsampled"]:
                problems.append(f"{key}：已存在的擴寫文字與 v0.1 不同，不覆蓋")
    if problems:
        sys.exit("prepare 未通過：\n  " + "\n  ".join(problems))
    for k, v in out.items():
        done.setdefault(k, v)
    write_json(out_path, done)
    if not (rd / "logs" / "c_drive_baseline.json").exists():
        write_json(rd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso(),
                                                            "epoch": time.time()})
    src_path = rd / "plan" / "source.json"
    prev = read_json(src_path, {})
    ref_sha = {r: sha256(p) for r, (p, _) in ref_items(cfg).items()}
    files = {n: sha256(src / sub) for n, sub in (("shot_list", "plan/shot_list.json"), ("upsampled", "plan/upsampled.json"),
                                                  ("stage0", "eval/stage0.json"))}
    if prev.get("reference_sha256") and (prev["reference_sha256"] != ref_sha or prev["source_sha256"] != files):
        sys.exit("參考圖或來源檔的 SHA-256 與上次 prepare 不同；停止")
    write_json(src_path, {"source_run": str(src), "source_sha256": files, "reference_sha256": ref_sha,
                          "prepared_at": prev.get("prepared_at", now_iso())})
    print(f"擴寫文字已從 v0.1 複製：{len(out)} 項（D、B 共用）→ {out_path}；參考圖與來源 SHA-256 已記錄")


def do_preflight(cfg, rd, args):
    import psutil
    from check_vram import query_vram
    pr = cfg["preflight_retry"]
    for attempt in range(pr["retries"] + 1):
        v = query_vram()["free"]
        ram = round(psutil.virtual_memory().available / 2**20)
        ok = v >= cfg["min_free_vram_mib"] and ram >= cfg["min_free_ram_mib"]
        print(f"[{now_iso()}] 第 {attempt + 1} 次檢查：可用 VRAM {v} MiB（需要 ≥ {cfg['min_free_vram_mib']}）、"
              f"可用 RAM {ram} MiB（需要 ≥ {cfg['min_free_ram_mib']}）→ {'通過' if ok else '不足'}", flush=True)
        if ok:
            return
        if attempt < pr["retries"]:
            time.sleep(pr["wait_seconds"])
    sys.exit("VRAM／RAM 重試後仍不足；停止（不降低門檻、不關閉程式）")


def check_unet(uc):
    """全檔 SHA-256（分段讀）＋ safetensors 標頭沒有 ref_time_in（= 非蒸餾版 Base，不是 flow map）。同 eval_lora.check_unet。"""
    p = Path(uc["file"])
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    got = h.hexdigest()
    flow_map = any(k.startswith("ref_time_in.") for k in keys)
    return {"file": str(p), "sha256": got, "expected": uc["sha256"], "sha_ok": got == uc["sha256"],
            "flow_map_keys": flow_map, "non_distilled": not flow_map, "ok": got == uc["sha256"] and not flow_map,
            "checked_at": now_iso()}


def do_dry_run(cfg, rd, args):
    from m1_generate import GRAPH, prompt_for
    char, pipe = load("luna")
    upsampled = read_json(rd / "plan" / "upsampled.json", {})
    _, _, up_src = source(cfg)
    names = cfg["references"]["upload_names"]
    problems = []
    lm, lg = char["models"]["generation"], char["generation"]
    kb = pipe["evaluation"]["sets"]["v0_diag_d2"]
    d, b = cfg["models"]["flux3"], cfg["models"]["flux3base"]
    model_check = {
        "D": {**{k: d[k] == lm[k] for k in ("unet", "text_encoder", "vae", "clip_type")},
              **{k: d[k] == lg[k] for k in ("steps", "cfg", "sampler", "scheduler")}, "negative": "negative" not in d},
        "B": {**{k: b[k] == lm[k] for k in ("text_encoder", "vae", "clip_type")},
              **{k: b[k] == kb["generation"][k] for k in ("unet", "steps", "cfg", "sampler", "scheduler", "negative")},
              "unet_check": b["unet_check"] == kb["unet_check"]},
        "size": cfg["width"] == lg["width"] and cfg["height"] == lg["height"]}
    for c, v in model_check.items():
        if (isinstance(v, dict) and not all(v.values())) or v is False:
            problems.append(f"模型／取樣設定不符（{c}）：{[k for k, x in v.items() if not x] if isinstance(v, dict) else v}")
    rec = read_json(rd / "plan" / "source.json", {}).get("reference_sha256", {})
    if not rec or rec != {r: sha256(p) for r, (p, _) in ref_items(cfg).items()}:
        problems.append("參考圖 SHA-256 與 prepare 記錄不同（或尚未 prepare）")
    seeds = {i["id"]: i["seeds"] for i in cfg["instructions"]}
    by_slot = {}
    js = jobs(cfg, args.scale)
    for j in js:
        prompt = prompt_for(j, upsampled)
        g = GRAPH[j["model"]](cfg, prompt, [names[r] for r in j["refs"]], j["seed"], f"dry/{j['image_id']}")
        wired = [g[v[0]]["inputs"]["image"] for k, v in sorted(g["7"]["inputs"].items()) if k.startswith("images.image")]
        want = slot_refs(cfg, j["instruction_id"], j["seed_index"])
        m = cfg["models"][j["model"]]
        neg_ok = (g["5"]["class_type"] == "CLIPTextEncode" and g["5"]["inputs"]["text"] == "") if m.get("negative") == "empty_prompt" \
            else g["5"]["class_type"] == "ConditioningZeroOut"
        ks = g["9"]["inputs"]
        ok = {"refs": j["refs"] == want and wired == [names[r] for r in want],
              "prompt": prompt == up_src[j["instruction_id"]]["upsampled"] and g["4"]["inputs"]["text"] == prompt,
              "seed": j["seed"] == seeds[j["instruction_id"]][j["seed_index"]] == ks["seed"],
              "size": g["8"]["inputs"]["width"] == lg["width"] and g["8"]["inputs"]["height"] == lg["height"],
              "model": g["1"]["inputs"]["unet_name"] == m["unet"] and ks["steps"] == m["steps"] and ks["cfg"] == m["cfg"]
              and ks["sampler_name"] == m["sampler"] and ks["scheduler"] == m["scheduler"],
              "negative": neg_ok, "condition": COND_OF_MODEL[j["model"]] == j["condition"],
              "no_lora": not any(v["class_type"].startswith("Lora") for v in g.values())}
        by_slot.setdefault(f"{j['instruction_id']}_s{j['seed_index']}", {})[j["condition"]] = (prompt, j["seed"], tuple(j["refs"]))
        print(f"{j['image_id']}：{g['1']['inputs']['unet_name']}、{ks['steps']} 步、cfg {ks['cfg']}、negative {g['5']['class_type']}；"
              f"ReferenceMultiLatent ← {wired}；seed {j['seed']} → {'正確' if all(ok.values()) else '不符 ' + str([k for k, v in ok.items() if not v])}")
        if not all(ok.values()):
            problems.append(j["image_id"])
    for slot, dd in by_slot.items():
        if len(set(dd.values())) > 1:
            problems.append(f"{slot}：D、B 的 prompt、seed 或參考圖不同")
    unet = None
    if any(j["model"] == "flux3base" for j in js):
        print("unet 檢查（全檔 SHA-256，約 1～2 分鐘）…", flush=True)
        unet = check_unet(b["unet_check"])
        write_json(rd / "logs" / "unet_check.json", unet)
        print(f"unet 檢查：SHA-256 {'相符' if unet['sha_ok'] else '不符'}，非蒸餾版 {unet['non_distilled']}")
        if not unet["ok"]:
            problems.append(f"unet 檢查未通過：{unet}")
    write_json(rd / "logs" / f"dry_run_{args.scale}.json", {"scale": args.scale, "jobs": len(js), "problems": problems,
                                                            "model_check": model_check, "unet_check": unet,
                                                            "checked_at": now_iso()})
    if problems:
        sys.exit(f"dry-run 不符：{problems}；停止")
    print(f"dry-run {args.scale}：{len(js)} 張全部正確")


# ---- score ----

def gen_records(rd):
    gen = {}
    for g in read_jsonl(rd / "plan" / "generation.jsonl"):
        gen[g["image_id"]] = g
    return gen


def do_score(cfg, rd, args):
    import s3_gate
    from scoring import ClipImageScorer, FaceScorer
    char, pipe = load("luna")
    gen = gen_records(rd)
    if not gen:
        sys.exit("plan\\generation.jsonl 沒有紀錄")
    stage0 = read_json(Path(cfg["source_run"]) / "eval" / "stage0.json", None)
    min_age = stage0["age_min"]["measured"]
    primary = char["references"]["primary_reference"]
    rl = char["thresholds"]["ref2_lean"]
    ins = {i["id"]: i for i in cfg["instructions"]}
    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": char["scene_prompts"]})
    rows, clip_embs = {}, {}
    for iid, g in sorted(gen.items()):
        it = ins[g["instruction_id"]]
        gg = {"angle": it["angle"], "facing": it["facing"], "scene": it["scene"],
              "references": [ref_file(cfg, r) for r in g["refs"]]}
        sc = scorer.score(g["file"])
        scene, ce = clip.score(g["file"], it["scene"])
        ev = s3_gate.evaluate(gg, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        sims = sc.get("sim", {})
        rows[iid] = {**ev, "image_id": iid, "condition": g["condition"], "model": g["model"], "unet": g.get("unet"),
                     "instruction_id": g["instruction_id"], "group": it["group"], "angle": it["angle"],
                     "facing": it["facing"], "framing": it["framing"], "expression": it["expression"], "scene": it["scene"],
                     "seed": g["seed"], "refs": g["refs"], "file": g["file"], "file_sha256": sha256(g["file"]),
                     "face": sc["face"], "bbox": m.get("bbox"), "n_faces": sc["n_faces"], "sim_ref1": sims.get(primary),
                     "sim_ref2": sims.get(rl["ref"]), "anchor_similarity": sc.get("anchor_similarity"),
                     "head_yaw": m.get("yaw"), "head_pitch": m.get("pitch"), "est_age": m.get("age"), "blur": m.get("blur"),
                     "face_size": m.get("face_size"), "scene_check": scene,
                     "wall_seconds": g.get("wall_seconds"), "exec_seconds": g.get("exec_seconds"),
                     "vram_peak_mib": g.get("vram_peak_mib"), "ram_peak_mib": g.get("ram_peak_mib")}
        clip_embs[iid] = ce
        print(f"{iid}: Ref1 {rows[iid]['sim_ref1']} yaw {rows[iid]['head_yaw']} pitch {rows[iid]['head_pitch']} "
              f"年齡 {rows[iid]['est_age']} → {ev['reasons'] or ('姿勢照抄 ' + str(ev['pose_copy']) if ev['pose_copy'] else '逐張通過')}",
              flush=True)
    # 整批（每個條件分開）：copy_quota、重複；沒有入選目標
    cq = char["thresholds"]["copy_flag"]["copy_quota"]
    quota_logs = {}
    for c in cfg["conditions"]:
        store = {iid: r for iid, r in rows.items() if r["condition"] == c}
        if not store:
            continue
        for r in store.values():
            r["status"] = None
        targets = {"by_angle": False, "targets": {},
                   "copy_quota": {"angles": cq["angles"], "max_ratio": cq["max_ratio"],
                                  "dataset_target": cfg["gate"]["per_condition_images"], "slots": cfg["gate"]["copy_quota_slots"]}}
        quota_logs[c] = {**targets["copy_quota"], **s3_gate.decide(store, clip_embs, targets, pipe)}
    for r in rows.values():
        r["gate_pass"] = r["status"] == "selected"
    out = {"scored_at": now_iso(), "min_age": min_age, "ref1_age": stage0["references"][primary]["est_age"],
           "copy_quota": quota_logs, "images": rows, "c_drive_new_images": c_drive_new(rd)}
    write_json(rd / "eval" / "scores.json", out)
    for c in cfg["conditions"]:
        rs = [r for r in rows.values() if r["condition"] == c]
        if rs:
            print(f"{c}：{len(rs)} 張，品質關卡通過 {sum(r['gate_pass'] for r in rs)}；"
                  f"淘汰原因 {dict(Counter(x for r in rs for x in r['reasons']))}")
    if out["c_drive_new_images"]:
        sys.exit(f"C 槽有新圖片：{out['c_drive_new_images']}")


def c_drive_new(rd):
    base = set(read_json(rd / "logs" / "c_drive_baseline.json", {}).get("images", []))
    return sorted(set(images_on_c_drive()) - base)


def do_check_smoke(cfg, rd, args):
    from PIL import Image
    gen = gen_records(rd)
    problems = []
    js = jobs(cfg, "smoke")
    for j in js:
        g = gen.get(j["image_id"])
        f = rd / "candidates" / j["condition"] / f"{j['image_id']}.png"
        if not g or not f.exists():
            problems.append(f"{j['image_id']}：沒有生成紀錄或檔案")
            continue
        with Image.open(f) as im:
            if im.format != "PNG" or im.size != (cfg["width"], cfg["height"]):
                problems.append(f"{j['image_id']}：格式 {im.format} {im.size}")
    dr = read_json(rd / "logs" / "dry_run_smoke.json", {})
    if dr.get("problems") or not dr:
        problems.append(f"dry-run（冒煙）有問題或沒有紀錄：{dr.get('problems')}")
    up_dir = Path(cfg["references"]["comfy_input_dir"])
    for r, (p, n) in ref_items(cfg).items():
        if not (up_dir / n).exists() or sha256(up_dir / n) != sha256(p):
            problems.append(f"ComfyUI input 的 {n} 與 {p} 不同")
    summ = read_json(rd / "logs" / "generate_summary.json", [])
    ram_peak = max((x["ram_peak_mib"] or 0 for x in summ), default=None)
    if ram_peak is None or ram_peak > 30720:
        problems.append(f"RAM 峰值 {ram_peak} MiB（需 ≤ 30720）")
    c_new = c_drive_new(rd)
    if c_new:
        problems.append(f"C 槽新圖片：{c_new}")
    sc = read_json(rd / "eval" / "scores.json", {}).get("images", {})
    secs = {iid: gen[iid].get("wall_seconds") for iid in gen}
    out = {"checked_at": now_iso(), "problems": problems, "images": {iid: {
        "seconds": secs[iid], "vram_peak_mib": gen[iid].get("vram_peak_mib"), "ram_peak_mib": gen[iid].get("ram_peak_mib"),
        "face": bool((sc.get(iid) or {}).get("face")), "reasons": (sc.get(iid) or {}).get("reasons")} for iid in gen},
        "generate_summary": summ}
    write_json(rd / "logs" / "check_smoke.json", out)
    print(json.dumps(out["images"], ensure_ascii=False, indent=1))
    if problems:
        sys.exit(f"冒煙未通過：{problems}")
    print("冒煙通過")


# ---- 皺紋、彙整 ----

def wrinkle_dir(cfg, rd):
    return rd / cfg["wrinkle"]["data_subdir"]


def do_wrinkle_list(cfg, rd, args):
    sc = read_json(rd / "eval" / "scores.json", None)
    wd = wrinkle_dir(cfg, rd)
    wd.mkdir(parents=True, exist_ok=True)
    rows = [r for r in sorted(sc["images"].values(), key=lambda r: r["image_id"]) if r["face"]]
    shas = [r["file_sha256"] for r in rows]
    if len(set(shas)) != len(shas):
        sys.exit("有兩張圖的檔案 SHA-256 相同；停止")
    with open(wd / "images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sha256", "path", "image_id"])
        w.writeheader()
        w.writerows({"sha256": r["file_sha256"], "path": r["file"], "image_id": r["image_id"]} for r in rows)
    (wd / "shas.txt").write_text("\n".join(shas) + "\n", encoding="utf-8")
    print(f"皺紋分割清單：{len(rows)} 張（偵測不到臉 {len(sc['images']) - len(rows)} 張不列入）→ {wd}")


def agg(rows):
    det = [r for r in rows if r["face"]]
    ages = [r["est_age"] for r in det]
    mc = [r.get("wrinkle_mouthcorner_frac") for r in det]
    secs = [r["wall_seconds"] for r in rows if r.get("wall_seconds") is not None]
    face_dir = [r for r in rows if r["facing"]]
    return {"n": len(rows), "faces": len(det), "gate_pass": sum(r["gate_pass"] for r in rows),
            "gate_yield": rate(rows, lambda r: r["gate_pass"]),
            "reasons": dict(Counter(x for r in rows for x in r["reasons"])),
            "sim_ref1_mean": mean(r["sim_ref1"] for r in det), "sim_ref2_mean": mean(r["sim_ref2"] for r in det),
            "anchor_mean": mean(r["anchor_similarity"] for r in det),
            "ref2_lean_d_mean": mean(r.get("ref2_lean_d") for r in det),
            "ref2_lean_rate": rate(rows, lambda r: "ref2_lean" in r["reasons"]),
            "angle_ok_rate": rate(rows, lambda r: r.get("angle_ok")),
            "direction_ok_rate": rate(face_dir, lambda r: r.get("direction_ok")) if face_dir else None,
            "est_age": {"mean": round(st.mean(ages), 1), "min": min(ages), "max": max(ages)} if ages else None,
            "wrinkle_mouthcorner_frac_mean": mean(mc), "wrinkle_mouthcorner_n": sum(v is not None for v in mc),
            "seconds_per_image": {"mean": round(st.mean(secs), 1), "median": round(st.median(secs), 1),
                                  "min": min(secs), "max": max(secs)} if secs else None}


def baselines(cfg):
    """v0.1 正式生成各角度的產出率與「是」、D2 Base 的數字（唯讀讀取既有摘要）。"""
    src = Path(cfg["source_run"])
    s3 = read_json(src / "eval" / "stage3.json", {})
    bs = read_json(src / "eval" / "blind_summary.json", {})
    out = {"v01_full": {"stage3_by_angle": s3.get("by_angle"), "source": str(src / "eval")}}
    for k in ("by_angle", "by_group", "by_status", "all"):
        if k in bs:
            out["v01_full"][f"blind_{k}"] = bs[k]
    v0 = src.parent / "20261021_v0full001" / "eval"
    d2 = {}
    for name in ("v0diag_d2", "pilot_eval"):
        s = read_json(v0 / name / "summary.json", None)
        if s:
            d2[name] = {k: s[k] for k in s if k not in ("images", "rows")}
    out["d2_base"] = {"source": str(v0), **d2}
    return out


def do_summary(cfg, rd, args):
    sc = read_json(rd / "eval" / "scores.json", None)
    rows = sc["images"]
    wd = wrinkle_dir(cfg, rd)
    wpath = wd / "wrinkle.csv"
    wr = {}
    if wpath.exists():
        ids = {r["sha256"]: r["image_id"] for r in csv.DictReader(open(wd / "images.csv", encoding="utf-8"))}
        for r in csv.DictReader(open(wpath, encoding="utf-8")):
            v = r["wrinkle_mouthcorner_frac"]
            wr[ids[r["sha256"]]] = float(v) if v != "" else None
    for iid, r in rows.items():
        r["wrinkle_mouthcorner_frac"] = wr.get(iid)
    conds = [c for c in cfg["conditions"] if any(r["condition"] == c for r in rows.values())]
    angles = list(dict.fromkeys(i["angle"] for i in cfg["instructions"]))
    out = {"summarized_at": now_iso(), "wrinkle_file": str(wpath) if wpath.exists() else None,
           "by_condition": {c: {**agg([r for r in rows.values() if r["condition"] == c]),
                                "by_angle": {a: agg([r for r in rows.values() if r["condition"] == c and r["angle"] == a])
                                             for a in angles}} for c in conds},
           "copy_quota": sc["copy_quota"], "generate_summary": read_json(rd / "logs" / "generate_summary.json", []),
           "baselines": baselines(cfg)}
    write_json(rd / "eval" / "summary.json", out)
    L = [f"# m6_base 試點：D（Distilled）vs B（Base）— 自動產生，只記錄、不做結論", "", f"彙整：{out['summarized_at']}", ""]
    hdr = "| 條件 | 角度 | n | 臉 | 關卡通過 | 產出率 | 對 Ref1 | ref2_lean d | ref2_lean 淘汰 | 估計年齡 | 角度正確 | 方向正確 | 嘴角外側皺紋 | 每張秒數（中位） |"
    L += [hdr, "|" + "---|" * 14]
    for c in conds:
        for a, v in [("全部", out["by_condition"][c])] + list(out["by_condition"][c]["by_angle"].items()):
            L.append(f"| {c} | {a} | {v['n']} | {v['faces']} | {v['gate_pass']} | {v['gate_yield']} | {v['sim_ref1_mean']} | "
                     f"{v['ref2_lean_d_mean']} | {v['ref2_lean_rate']} | {(v['est_age'] or {}).get('mean')} | {v['angle_ok_rate']} | "
                     f"{v['direction_ok_rate']} | {v['wrinkle_mouthcorner_frac_mean']} | {(v['seconds_per_image'] or {}).get('median')} |")
    L += ["", "淘汰原因：", ""] + [f"- {c}：{out['by_condition'][c]['reasons']}" for c in conds]
    (rd / "eval" / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---- 盲測 ----

def blind_dirs(rd):
    return rd / "eval" / "blind", rd / "eval" / "blind_key.json"


def do_blind_build(cfg, rd, args):
    import m1_blind_page as m1b
    import v01_frontfix as ff
    char, pipe = load("luna")
    sc = read_json(rd / "eval" / "scores.json", None)
    bd, key_path = blind_dirs(rd)
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(sc["images"].values(), key=lambda r: r["image_id"])
    n_want = 2 * len(cfg["instructions"])
    if len(rows) != n_want:
        sys.exit(f"評分 {len(rows)} 張 ≠ {n_want}；停止")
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
        key[bid] = {k: r[k] for k in ("image_id", "condition", "instruction_id", "angle", "facing", "expression", "seed",
                                      "file", "file_sha256", "sim_ref1", "est_age", "gate_pass", "reasons")}
        key[bid]["face_detected"] = bool(r["face"])
        items.append({"id": bid, "face": bool(r["face"])})
    s0 = read_json(Path(cfg["source_run"]) / "eval" / "stage0.json", {})
    primary = char["references"]["primary_reference"]
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    page = ff.blind_page(m1b, items, f"m6_base_{rd.name}")
    old_ph = 'placeholder="備註（可選）"'
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入備註提示")
    page = page.replace(old_ph, f'placeholder="{html.escape(cfg["blind"]["note_placeholder"])}"')
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(),
                          "conditions": list(cfg["conditions"]), "note_rule": "old = 備註含 old（common.note_flags）",
                          "prefill": False, "order": list(key), "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張；"
          f"含 too young 勾選；不預先勾選）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    bd, _ = blind_dirs(rd)
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=False, folder=bd)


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


def merged_rows(rd):
    bd, key_path = blind_dirs(rd)
    key, res = read_json(key_path, None), read_json(bd / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
                     "note": got.get("note", ""), **note_flags(got.get("note")), "too_young": bool(got.get("too_young"))})
    return key, rows


def do_blind_merge(cfg, rd, args):
    key, rows = merged_rows(rd)
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    angles = list(dict.fromkeys(i["angle"] for i in cfg["instructions"]))
    out = {"merged_at": now_iso(), "unlabeled": unl, "note_rule": key["note_rule"],
           "by_cond": {c: {**brate([r for r in rows if r["condition"] == c]),
                           "by_angle": {a: brate([r for r in rows if r["condition"] == c and r["angle"] == a]) for a in angles},
                           "gate_pass": brate([r for r in rows if r["condition"] == c and r["gate_pass"]]),
                           "gate_fail": brate([r for r in rows if r["condition"] == c and not r["gate_pass"]])}
                       for c in key["conditions"]},
           "images": {r["blind_id"]: {k: r[k] for k in ("image_id", "condition", "angle", "label", "note", "old", "lines",
                                                        "same", "too_young", "gate_pass")} for r in rows}}
    write_json(rd / "eval" / "blind_summary.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if not k.startswith(("by_", "gate_"))} for c, d in out["by_cond"].items()},
                     ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


# ---- 成對比較（第 3 步；沿用 judge_pairwise 的頁面與 Bradley-Terry） ----

def pw_dirs(rd):
    base = rd / "eval" / "pairwise"
    return base, base / "page", base / "key.json"


def pw_k(n, k_max):
    """k = k_max（n ≥ k_max + 1），否則不超過 n − 1 的最大偶數（左右剛好各半）。"""
    return k_max if n >= k_max + 1 else (n - 1) - ((n - 1) % 2)


def pw_sequence(n, k, pc):
    """pairwise_age 的配對步驟（環狀 → 雙邊交換 → 尤拉定方向 → 相鄰不共圖 → 左右對調重複），參數依張數縮放。"""
    from judge_pairwise import connected
    rng = random.Random(pc["seed"])
    perm = list(range(n))
    rng.shuffle(perm)
    E = {tuple(sorted((perm[i], perm[(i + d) % n]))) for i in range(n) for d in range(1, k // 2 + 1)}
    if len(E) != n * k // 2:
        sys.exit(f"STOP：環狀圖邊數 {len(E)} ≠ {n * k // 2}")
    accepted = 0
    for _ in range(pc["swaps"]):
        (a, b), (c, d) = rng.sample(sorted(E), 2)
        if rng.random() < 0.5:
            c, d = d, c
        n1, n2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if len({a, b, c, d}) < 4 or n1 in E or n2 in E:
            continue
        E2 = (E - {(a, b), tuple(sorted((c, d)))}) | {n1, n2}
        if connected(E2, n):
            E = E2
            accepted += 1
    E = sorted(E)
    inc = defaultdict_list()
    for idx, (a, b) in enumerate(E):
        inc[a].append(idx)
        inc[b].append(idx)
    for v in sorted(inc):
        rng.shuffle(inc[v])
    used, pairs, stack = set(), [None] * len(E), [0]
    while stack:
        v = stack[-1]
        while inc[v] and inc[v][-1] in used:
            inc[v].pop()
        if inc[v]:
            idx = inc[v].pop()
            used.add(idx)
            a, b = E[idx]
            w = b if a == v else a
            pairs[idx] = (v, w)
            stack.append(w)
        else:
            stack.pop()
    # 順序（相鄰不共圖）＋重複對的位置；任一步卡住就從排序重來（同設定檔「卡住就重來」；張數少時重複對可能沒有位置）
    P = len(pairs)
    rp = pc["repeats"]
    n_rep, from_first, gap = round(rp["frac"] * P), round(P * rp["from_first_ratio"]), round(P * rp["min_gap_ratio"])
    base_pairs, restarts, rep_restarts = list(pairs), 0, 0
    src = sorted(rng.sample(range(from_first), n_rep))
    while True:
        if restarts + rep_restarts > 100000:
            sys.exit("STOP：找不到符合條件的順序與重複對位置")
        rem, seq = list(base_pairs), []
        while rem:
            c = [p for p in rem if not seq or not set(p) & set(seq[-1])]
            if not c:
                break
            p = rng.choice(c)
            seq.append(p)
            rem.remove(p)
        if rem:
            restarts += 1
            continue
        pairs = seq
        items = [{"pair": i, "kind": "orig", "l": p[0], "r": p[1]} for i, p in enumerate(pairs)]
        ok = True
        for s_ in src:
            pos = next(j for j, x in enumerate(items) if x["kind"] == "orig" and x["pair"] == s_)
            S = set(pairs[s_])
            cands = [j for j in range(pos + gap + 1, len(items) + 1)
                     if not S & {items[j - 1]["l"], items[j - 1]["r"]} and (j == len(items) or not S & {items[j]["l"], items[j]["r"]})]
            if not cands:
                ok = False
                break
            items.insert(rng.choice(cands), {"pair": s_, "kind": "repeat", "l": pairs[s_][1], "r": pairs[s_][0]})
        if ok:
            break
        rep_restarts += 1
    app = Counter(v for p in pairs for v in p)
    L, R = Counter(p[0] for p in pairs), Counter(p[1] for p in pairs)
    adj_ok = all(not ({items[i]["l"], items[i]["r"]} & {items[i + 1]["l"], items[i + 1]["r"]}) for i in range(len(items) - 1))
    chk = {"n_images": n, "k": k, "swaps_accepted": accepted, "order_restarts": restarts, "repeat_restarts": rep_restarts,
           "unique_pairs": P, "repeats": n_rep,
           "from_first": from_first, "min_gap": gap, "total": len(items),
           "each_appears_k": sorted(set(app.values())) == [k] and len(app) == n,
           "left_per_image": sorted(set(L.values())), "right_per_image": sorted(set(R.values())),
           "no_adjacent_shared": adj_ok,
           "repeat_gaps": [next(j for j, x in enumerate(items) if x["kind"] == "repeat" and x["pair"] == s)
                           - next(j for j, x in enumerate(items) if x["kind"] == "orig" and x["pair"] == s) for s in src]}
    if not (chk["each_appears_k"] and chk["left_per_image"] == [k // 2] and chk["right_per_image"] == [k // 2] and adj_ok):
        sys.exit(f"STOP：配對檢查不符 {chk}")
    return items, chk


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


def yes_images(cfg, rd):
    b = read_json(rd / "eval" / "blind_summary.json", None)
    if not b or b.get("unlabeled"):
        sys.exit("缺少 blind_summary.json，或還有沒標記的圖（先 blind-merge）")
    return sorted(([bid, v] for bid, v in b["images"].items() if v["label"] == "yes"), key=lambda x: x[1]["image_id"])


def do_pw_build(cfg, rd, args):
    import shutil
    from judge_pairwise import PAGE_HTML
    pc = cfg["pairwise"]
    base, page, key_path = pw_dirs(rd)
    if key_path.exists() or page.exists():
        sys.exit(f"STOP：{base} 已有 key.json 或 page\\（不覆蓋）")
    yes = yes_images(cfg, rd)
    cnt = Counter(v["condition"] for _, v in yes)
    if min(cnt.get("D", 0), cnt.get("B", 0)) < pc["min_yes_each"]:
        write_json(base / "skipped.json", {"at": now_iso(), "yes": dict(cnt), "rule": f"D 或 B 的「是」< {pc['min_yes_each']}",
                                           "verdict_3": "樣本不足"})
        print(f"「是」D {cnt.get('D', 0)}、B {cnt.get('B', 0)}：有一方 < {pc['min_yes_each']} → 跳過成對比較，(3) 樣本不足")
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
    bd, _ = blind_dirs(rd)
    (page / "img").mkdir(parents=True, exist_ok=True)
    imgs = []
    for i, (bid, v) in enumerate(yes):
        srcp, dst = bd / "img" / f"{bid}.png", page / "img" / f"{ids[i]}.png"
        shutil.copyfile(srcp, dst)
        imgs.append({"idx": i, "page_id": ids[i], "blind_id": bid, "image_id": v["image_id"], "condition": v["condition"],
                     "angle": v["angle"], "old": v["old"], "crop_sha256": sha256(srcp), "copy_sha256": sha256(dst)})
    if any(x["crop_sha256"] != x["copy_sha256"] for x in imgs):
        sys.exit("STOP：裁切複本 SHA-256 不符")
    shutil.copyfile(bd / "ref1.png", page / "ref1.png")
    seq = [{"n": j + 1, **x, "l_id": ids[x["l"]], "r_id": ids[x["r"]]} for j, x in enumerate(items)]
    write_json(page / "pairs.json", [{"n": s["n"], "l": f"img/{s['l_id']}.png", "r": f"img/{s['r_id']}.png"} for s in seq])
    (page / "index.html").write_text(PAGE_HTML, encoding="utf-8")
    write_json(key_path, {"built_at": now_iso(), "config": pc, "yes_counts": dict(cnt), "checks": chk, "images": imgs, "sequence": seq})
    print(json.dumps(chk, ensure_ascii=False))
    print(f"成對比較頁：{page}（{n} 張：D {cnt['D']}、B {cnt['B']}；{len(seq)} 對）")


def do_pw_serve(cfg, rd, args):
    import http.server
    base, page, _ = pw_dirs(rd)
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
    from datetime import datetime
    from judge_pairwise import PC as AGE_PC, bt_fit, ranks_desc
    pc = cfg["pairwise"]
    base, page, key_path = pw_dirs(rd)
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
    out = {"analyzed_at": now_iso(), "n_images": n, "n_pairs": len(seq), "n_orig": len(orig), "n_repeat": len(rep),
           "yes_counts": key["yes_counts"], "results_saved_at": res.get("saved_at")}
    tie_all = sum(A[str(s["n"])]["choice"] == "tie" for s in seq)
    tie_o = sum(A[str(s["n"])]["choice"] == "tie" for s in orig)
    nt_o = [s for s in orig if A[str(s["n"])]["choice"] != "tie"]
    out["tie_rate"] = {"all": round(tie_all / len(seq), 4), "all_n": tie_all, "originals": round(tie_o / len(orig), 4), "originals_n": tie_o}
    out["left_rate_originals_no_tie"] = {"rate": round(sum(A[str(s["n"])]["choice"] == "left" for s in nt_o) / max(1, len(nt_o)), 4),
                                         "n": len(nt_o)}
    by_pair = {s["pair"]: s for s in orig}
    cons = [{"orig_n": by_pair[s["pair"]]["n"], "repeat_n": s["n"], "orig": chosen(by_pair[s["pair"]]), "repeat": chosen(s),
             "orig_choice": A[str(by_pair[s["pair"]]["n"])]["choice"], "repeat_choice": A[str(s["n"])]["choice"]} for s in rep]
    ex = [c for c in cons if c["orig"] is not None and c["repeat"] is not None]
    out["consistency"] = {"exclude_tie": {"n": len(ex), "agree": round(sum(c["orig"] == c["repeat"] for c in ex) / len(ex), 4) if ex else None},
                          "include_tie": {"n": len(cons), "agree": round(sum(c["orig"] == c["repeat"] for c in cons) / len(cons), 4) if cons else None},
                          "pairs": cons}
    u = AGE_PC["usable"]   # 只記錄：pairwise_age 的「可用」標準套在這一場
    ce = out["consistency"]["exclude_tie"]
    out["usable_rule_of_pairwise_age"] = {"rule": u, "verdict": "樣本不足" if ce["n"] < u["min_repeat_n"] else
                                          ("可用" if ce["agree"] >= u["min_repeat_agree"] and out["tie_rate"]["originals"] <= u["max_tie_rate_originals"] else "不可用")}
    sd = pc["bt"]["prior_sd"]

    def wins_of(items):
        return [(chosen(s), s["r"] if chosen(s) == s["l"] else s["l"]) for s in items if chosen(s) is not None]
    main_w = wins_of(orig)
    th = bt_fit(n, main_w, sd)
    th_all = bt_fit(n, wins_of(seq), sd)
    half, hw = [], []
    for s in orig:
        c = chosen(s)
        if c is None:
            half += [(s["l"], s["r"]), (s["r"], s["l"])]
            hw += [0.5, 0.5]
        else:
            half.append((c, s["r"] if c == s["l"] else s["l"]))
            hw.append(1.0)
    th_half = bt_fit(n, half, sd, hw)
    bs = pc["bt"]["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    Bm = np.array([bt_fit(n, [main_w[i] for i in rng.integers(0, len(main_w), len(main_w))], sd) for _ in range(bs["n"])])
    cond = np.array([im["condition"] for im in imgs])
    dmask, bmask = cond == "D", cond == "B"

    def cmeans(t):
        return {"D": round(float(t[dmask].mean()), 4), "B": round(float(t[bmask].mean()), 4),
                "B_minus_D": round(float(t[bmask].mean() - t[dmask].mean()), 4)}
    diffs = Bm[:, bmask].mean(1) - Bm[:, dmask].mean(1)
    out["condition_mean_bt"] = {"main": cmeans(th), "all_no_tie": cmeans(th_all), "tie_as_half": cmeans(th_half),
                                "main_diff_bootstrap_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
                                "main_diff_bootstrap_frac_below_0": round(float((diffs < 0).mean()), 4)}
    rk, BR = ranks_desc(th), np.array([ranks_desc(b) for b in Bm])
    wins_c, games_c = Counter(), Counter()
    for s in orig:
        games_c[s["l"]] += 1
        games_c[s["r"]] += 1
        if chosen(s) is not None:
            wins_c[chosen(s)] += 1
    sc = read_json(rd / "eval" / "scores.json", {})["images"]
    summ = read_json(rd / "eval" / "summary.json", {})
    table = []
    for im in imgs:
        i = im["idx"]
        r = sc[im["image_id"]]
        table.append({"rank": int(rk[i]), "score": round(float(th[i]), 4),
                      "ci95": [round(float(np.percentile(Bm[:, i], 2.5)), 3), round(float(np.percentile(Bm[:, i], 97.5)), 3)],
                      "rank_ci95": [int(np.percentile(BR[:, i], 2.5)), int(np.percentile(BR[:, i], 97.5))],
                      "score_all_no_tie": round(float(th_all[i]), 4), "score_tie_as_half": round(float(th_half[i]), 4),
                      "older_wins": wins_c[i], "games": games_c[i], "image_id": im["image_id"], "condition": im["condition"],
                      "angle": im["angle"], "old_note": im["old"], "est_age": r["est_age"], "sim_ref1": r["sim_ref1"]})
    table.sort(key=lambda x: (x["rank"], x["image_id"]))
    out["bt"] = {"prior_sd": sd, "main_judgments": len(main_w), "ranking": table}
    t_first = [min([A[str(s["n"])]["answered_at"]] + [h["answered_at"] for h in A[str(s["n"])].get("history", [])]) for s in seq]
    pt = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))  # noqa: E731
    out["timing"] = {"median_sec_per_pair": round(float(np.median([A[str(s["n"])]["ms"] for s in seq])) / 1000, 2),
                     "total_min": round((max(pt(A[str(s["n"])]["answered_at"]) for s in seq) - min(map(pt, t_first))).total_seconds() / 60, 1),
                     "changed_answers": sum(1 for s in seq if A[str(s["n"])].get("history"))}
    write_json(base / "analysis.json", out)
    print(json.dumps({k: out[k] for k in ("tie_rate", "left_rate_originals_no_tie", "condition_mean_bt", "usable_rule_of_pairwise_age",
                                          "timing")}, ensure_ascii=False, indent=1))


# ---- 判定（第 4 步；設定檔 decision，只套用） ----

def do_decide(cfg, rd, args):
    from fractions import Fraction
    dc = cfg["decision"]
    n = cfg["gate"]["per_condition_images"]
    sc = read_json(rd / "eval" / "scores.json", None)["images"]
    b = read_json(rd / "eval" / "blind_summary.json", None)
    if not b or b.get("unlabeled"):
        sys.exit("缺少 blind_summary.json 或還有沒標記的圖")
    gp = {c: sum(r["gate_pass"] for r in sc.values() if r["condition"] == c) for c in ("D", "B")}
    yes = {c: b["by_cond"][c]["yes"] for c in ("D", "B")}
    c1 = Fraction(gp["B"], n) >= Fraction(dc["min_gate_yield_B"]).limit_denominator(1000)
    c2 = Fraction(yes["B"], n) >= Fraction(yes["D"], n) - Fraction(dc["max_yes_drop_vs_D"]).limit_denominator(1000)
    base, _, _ = pw_dirs(rd)
    if min(yes.values()) < dc["min_yes_each_for_3"]:
        c3, c3_note = None, "樣本不足"
    else:
        a = read_json(base / "analysis.json", None)
        if not a:
            sys.exit("缺少成對比較分析（先 pairwise-analyze）")
        m = a["condition_mean_bt"]["main"]
        c3, c3_note = m["B"] < m["D"], f"B 平均 {m['B']} vs D 平均 {m['D']}"
    valid = bool(c1 and c2 and c3)
    out = {"decided_at": now_iso(), "rule": dc, "gate_pass": gp, "gate_yield": {c: round(v / n, 4) for c, v in gp.items()},
           "yes": yes, "yes_rate": {c: round(v / n, 4) for c, v in yes.items()},
           "criteria": {"1_B_gate_yield_ge_0.20": bool(c1), "2_B_yes_ge_D_minus_10pp": bool(c2),
                        "3_B_younger_pairwise": c3, "3_note": c3_note},
           "B_valid": valid, "verdict": "B 有效" if valid else ("B 無效（(3) 樣本不足）" if c3 is None else "B 無效")}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


# ---- C 槽 ----

def do_c_check(cfg, rd, args):
    import judge_wrinkle as jw
    base = read_json(rd / "logs" / "c_drive_baseline.json", None)
    if not base:
        sys.exit("沒有 C 槽基準（先 prepare）")
    out = {"checked_at": now_iso(), "tag": args.tag, "since": base["recorded_at"], "comfy_new_images": c_drive_new(rd),
           "new_image_or_model_files": jw.c_drive_new_files(base["epoch"])}
    write_json(rd / "logs" / f"c_check_{args.tag}.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if out["comfy_new_images"] or out["new_image_or_model_files"]:
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "preflight", "dry-run", "score", "check-smoke", "wrinkle-list", "summary",
                                     "blind-build", "blind-serve", "blind-merge", "pairwise-build", "pairwise-serve",
                                     "pairwise-analyze", "decide", "c-check"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--run")
    ap.add_argument("--scale", default="full")
    ap.add_argument("--tag", default="manual")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run or cfg["run"])
    {"prepare": do_prepare, "preflight": do_preflight, "dry-run": do_dry_run, "score": do_score,
     "check-smoke": do_check_smoke, "wrinkle-list": do_wrinkle_list, "summary": do_summary,
     "blind-build": do_blind_build, "blind-serve": do_blind_serve, "blind-merge": do_blind_merge,
     "pairwise-build": do_pw_build, "pairwise-serve": do_pw_serve, "pairwise-analyze": do_pw_analyze, "decide": do_decide,
     "c-check": do_c_check}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
