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
COND_OF_MODEL = {"flux3": "D", "flux3base": "B", "flux3base_posref": "Bp"}   # Bp ＝ run002 的 B'


def blind_conds(cfg):
    """進盲測的條件（run002 的 Drepro、Brepro 不進）。"""
    return [c for c, v in cfg["conditions"].items() if v.get("blind", True)]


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
              "unet_check": b["unet_check"] == kb["unet_check"], "ref_in_negative_default": "ref_in_negative" not in b},
        "size": cfg["width"] == lg["width"] and cfg["height"] == lg["height"]}
    if "flux3base_posref" in cfg["models"]:   # run002 的 B'：和 B 只差 ref_in_negative: false
        bp = cfg["models"]["flux3base_posref"]
        model_check["Bp"] = {"same_as_B_except_ref_in_negative": {k: v for k, v in bp.items() if k != "ref_in_negative"} == b,
                             "ref_in_negative_false": bp.get("ref_in_negative") is False}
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
        if m.get("ref_in_negative", True) is False:   # B'：negative 不加參考圖
            neg_ok = neg_ok and ks["negative"] == ["5", 0] and "negative" not in g["7"]["inputs"]
        else:
            neg_ok = neg_ok and ks["negative"] == ["7", 1] and g["7"]["inputs"].get("negative") == ["5", 0]
        ok = {"refs": j["refs"] == want and wired == [names[r] for r in want],
              "prompt": prompt == up_src[j["instruction_id"]]["upsampled"] and g["4"]["inputs"]["text"] == prompt,
              "seed": j["seed"] == seeds[j["instruction_id"]][j["seed_index"]] == ks["seed"],
              "size": g["8"]["inputs"]["width"] == lg["width"] and g["8"]["inputs"]["height"] == lg["height"],
              "model": g["1"]["inputs"]["unet_name"] == m["unet"] and ks["steps"] == m["steps"] and ks["cfg"] == m["cfg"]
              and ks["sampler_name"] == m["sampler"] and ks["scheduler"] == m["scheduler"],
              "negative": neg_ok,
              "condition": COND_OF_MODEL[j["model"]] == cfg["conditions"][j["condition"]].get("repro_of", j["condition"]),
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
    base_jobs = [j for j in js if "unet_check" in cfg["models"][j["model"]]]
    if base_jobs:
        print("unet 檢查（全檔 SHA-256，約 1～2 分鐘）…", flush=True)
        unet = check_unet(cfg["models"][base_jobs[0]["model"]]["unet_check"])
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
    # run002：只評分 gate.score_conditions（B'）；重現性檢查的圖不評分；source: run001 的條件沿用 run001 的評分列（未設定 = 全部評分，同 run001）
    score_conds = cfg["gate"].get("score_conditions") or list(cfg["conditions"])
    gen = {iid: g for iid, g in gen.items() if g["condition"] in score_conds}
    imported, imported_quota = import_run001(cfg)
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
    quota_logs = dict(imported_quota)
    for c in score_conds:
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
    rows.update(imported)
    out = {"scored_at": now_iso(), "min_age": min_age, "ref1_age": stage0["references"][primary]["est_age"],
           "copy_quota": quota_logs, "images": rows, "c_drive_new_images": c_drive_new(rd)}
    if imported:
        out["imported"] = {"from": str(Path(cfg["experiment_root"]) / cfg["run001"] / "eval" / "scores.json"),
                           "conditions": sorted({r["condition"] for r in imported.values()}), "images": len(imported),
                           "note": "評分列與關卡結果原樣沿用 run001；每張圖檔 SHA-256 與 run001 記錄相同"}
    write_json(rd / "eval" / "scores.json", out)
    for c in cfg["conditions"]:
        rs = [r for r in rows.values() if r["condition"] == c]
        if rs:
            print(f"{c}：{len(rs)} 張，品質關卡通過 {sum(r['gate_pass'] for r in rs)}；"
                  f"淘汰原因 {dict(Counter(x for r in rs for x in r['reasons']))}")
    if out["c_drive_new_images"]:
        sys.exit(f"C 槽有新圖片：{out['c_drive_new_images']}")


def import_run001(cfg):
    """source: run001 的條件：讀 run001 scores.json 的評分列（含關卡結果），每張圖檔 SHA-256 必須與記錄相同（否則停止）。"""
    conds = [c for c, v in cfg["conditions"].items() if v.get("source") == "run001"]
    if not conds:
        return {}, {}
    p = Path(cfg["experiment_root"]) / cfg["run001"] / "eval" / "scores.json"
    s = read_json(p, None)
    if not s:
        sys.exit(f"讀不到 {p}")
    rows = {iid: dict(r, imported_from=str(p)) for iid, r in s["images"].items() if r["condition"] in conds}
    n_want = len(conds) * len(cfg["instructions"])
    if len(rows) != n_want:
        sys.exit(f"run001 的 {conds} 評分列 {len(rows)} 張 ≠ {n_want}；停止")
    bad = [iid for iid, r in rows.items() if sha256(r["file"]) != r["file_sha256"]]
    if bad:
        sys.exit(f"run001 圖檔與評分時的 SHA-256 不同：{bad}；停止")
    return rows, {c: s["copy_quota"][c] for c in conds}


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
    dn = cfg.get("display_names", {})
    title = "D（Distilled）vs B（Base）" if conds == ["D", "B"] else " vs ".join(dn.get(c, c) for c in conds)
    L = [f"# m6_base {rd.name}：{title} — 自動產生，只記錄、不做結論", "", f"彙整：{out['summarized_at']}", ""]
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
    bconds = blind_conds(cfg)
    rows = sorted((r for r in sc["images"].values() if r["condition"] in bconds), key=lambda r: r["image_id"])
    n_want = len(bconds) * len(cfg["instructions"])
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
                          "conditions": bconds, "note_rule": "old = 備註含 old（common.note_flags）",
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
    bconds = blind_conds(cfg)
    if min(cnt.get(c, 0) for c in bconds) < pc["min_yes_each"]:
        item = "(3)" if bconds == ["D", "B"] else "(2)"
        write_json(base / "skipped.json", {"at": now_iso(), "yes": {c: cnt.get(c, 0) for c in bconds},
                                           "rule": f"{'、'.join(bconds)} 任一組的「是」< {pc['min_yes_each']}",
                                           f"verdict_{item[1]}": "樣本不足"})
        print(f"「是」{ {c: cnt.get(c, 0) for c in bconds} }：有一組 < {pc['min_yes_each']} → 跳過成對比較，{item} 樣本不足")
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
    print(f"成對比較頁：{page}（{n} 張：{'、'.join(f'{c} {cnt[c]}' for c in bconds)}；{len(seq)} 對）")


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
    conds = [c for c in blind_conds(cfg) if (cond == c).any()]
    masks = {c: cond == c for c in conds}

    def cmeans(t):
        o = {c: round(float(t[m].mean()), 4) for c, m in masks.items()}
        o.update({f"{c}_minus_D": round(float(t[m].mean() - t[masks["D"]].mean()), 4) for c, m in masks.items() if c != "D"})
        return o
    boot = {}
    for c, m in masks.items():
        if c != "D":
            dd = Bm[:, m].mean(1) - Bm[:, masks["D"]].mean(1)
            boot[c] = {"ci95": [round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)],
                       "frac_below_0": round(float((dd < 0).mean()), 4)}
    out["condition_mean_bt"] = {"main": cmeans(th), "all_no_tie": cmeans(th_all), "tie_as_half": cmeans(th_half)}
    if conds == ["D", "B"]:   # run001 的欄位名稱
        out["condition_mean_bt"].update({"main_diff_bootstrap_ci95": boot["B"]["ci95"],
                                         "main_diff_bootstrap_frac_below_0": boot["B"]["frac_below_0"]})
    else:
        out["condition_mean_bt"]["main_minus_D_bootstrap"] = boot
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
    if dc.get("kind") == "run002_bprime":
        return do_decide_run002(cfg, rd, args)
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


# ---- run002：重現性檢查、判定 ----

def do_repro_check(cfg, rd, args):
    """Drepro／Brepro 與 run001 同題同 seed 的圖解碼後逐像素比較（RGB 完全相同才通過；不同就停止）。"""
    import numpy as np
    from PIL import Image
    old = read_json(Path(cfg["experiment_root"]) / cfg["run001"] / "eval" / "scores.json", None)["images"]
    gen = gen_records(rd)
    out, ok_all = {"checked_at": now_iso(), "rule": "RGB 陣列完全相同", "pairs": {}}, True
    for new_id, old_id in cfg["repro"]["pairs"].items():
        g = gen.get(new_id)
        if not g or not Path(g["file"]).exists():
            sys.exit(f"STOP：重現圖 {new_id} 不存在")
        pn, po = Path(g["file"]), Path(old[old_id]["file"])
        with Image.open(pn) as a_, Image.open(po) as b_:
            a, b = np.asarray(a_.convert("RGB")), np.asarray(b_.convert("RGB"))
        same_shape = a.shape == b.shape
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)) if same_shape else None
        rec = {"run002": str(pn), "run001": str(po), "shape": [list(a.shape), list(b.shape)],
               "pixel_identical": bool(same_shape and not diff.any()),
               "max_abs_diff": int(diff.max()) if same_shape else None,
               "n_diff_pixels": int(diff.any(axis=2).sum()) if same_shape else None,
               "file_sha256": {"run002": sha256(pn), "run001": sha256(po)},
               "seed": [g["seed"], old[old_id]["seed"]], "wall_seconds_run002": g.get("wall_seconds")}
        out["pairs"][new_id] = rec
        ok_all &= rec["pixel_identical"]
        print(f"{new_id} vs run001 {old_id}：{'像素完全相同' if rec['pixel_identical'] else '不同'}"
              f"（最大差 {rec['max_abs_diff']}、不同像素 {rec['n_diff_pixels']}）")
    out["ok"] = bool(ok_all)
    write_json(rd / "logs" / "repro_check.json", out)
    if not ok_all:
        sys.exit("STOP：重現性檢查不通過（與 run001 像素不同）")


def blind_labels_run001(cfg):
    b = read_json(Path(cfg["experiment_root"]) / cfg["run001"] / "eval" / "blind_summary.json", None)
    return {v["image_id"]: v for v in b["images"].values()}


def do_decide_run002(cfg, rd, args):
    dc = cfg["decision"]
    dn = cfg.get("display_names", {})
    conds = blind_conds(cfg)
    b = read_json(rd / "eval" / "blind_summary.json", None)
    if not b or b.get("unlabeled"):
        sys.exit("缺少 blind_summary.json 或還有沒標記的圖")
    summ = read_json(rd / "eval" / "summary.json", None)
    yes = {c: b["by_cond"][c]["yes"] for c in conds}
    c1 = yes["Bp"] >= yes["B"] + dc["min_yes_gain_vs_B"]
    base, _, _ = pw_dirs(rd)
    a, skipped = None, False
    skip_note = getattr(args, "skip_pairwise_note", None)
    if skip_note and c1:
        sys.exit("STOP：(1) 成立時不得略過 (2)")
    if min(yes.values()) < dc["min_yes_each_for_2"]:
        c2, c2_note = None, f"樣本不足（「是」{yes}；任一組 < {dc['min_yes_each_for_2']}）"
    elif skip_note:   # 只在 (1) 不成立時允許；判定邏輯不變（valid = c1 and c2）
        c2, c2_note, skipped = None, skip_note, True
    else:
        a = read_json(base / "analysis.json", None)
        if not a:
            sys.exit("缺少成對比較分析（先 pairwise-analyze）")
        m = a["condition_mean_bt"]["main"]
        c2, c2_note = m["Bp"] < m["D"], f"B' 平均 {m['Bp']} vs D 平均 {m['D']}"
    valid = bool(c1 and c2)
    # 只記錄
    rec = {}
    for c in conds:
        s, bb = summ["by_condition"][c], b["by_cond"][c]
        rec[dn.get(c, c)] = {"yes": bb["yes"], "yes_rate": bb["yes_rate"], "unsure": bb["unsure"], "no": bb["no"],
                             "old": bb["old"], "old_rate": bb["old_rate"], "too_young": bb["too_young"],
                             "sim_ref1_mean": s["sim_ref1_mean"], "ref2_lean_d_mean": s["ref2_lean_d_mean"],
                             "ref2_lean_reject_rate": s["ref2_lean_rate"], "est_age": s["est_age"],
                             "angle_ok_rate": s["angle_ok_rate"], "direction_ok_rate": s["direction_ok_rate"],
                             "wrinkle_mouthcorner_frac_mean": s["wrinkle_mouthcorner_frac_mean"],
                             "gate_pass": s["gate_pass"], "gate_yield": s["gate_yield"], "gate_reasons": s["reasons"],
                             "seconds_per_image": s["seconds_per_image"],
                             "pairwise_mean_bt": (a["condition_mean_bt"]["main"].get(c) if a else None)}
    old = blind_labels_run001(cfg)
    new = {v["image_id"]: v for v in b["images"].values()}
    agree = {}
    for c in ("D", "B"):
        ids = sorted(i for i, v in new.items() if v["condition"] == c)
        both = [i for i in ids if old[i]["label"] is not None and new[i]["label"] is not None]
        conf = Counter(f"{old[i]['label']}→{new[i]['label']}" for i in both)
        agree[c] = {"n": len(both), "label_agree": round(sum(old[i]["label"] == new[i]["label"] for i in both) / len(both), 4),
                    "yes_vs_not_agree": round(sum((old[i]["label"] == "yes") == (new[i]["label"] == "yes") for i in both) / len(both), 4),
                    "run001_to_run002": dict(sorted(conf.items())),
                    "yes_run001": sum(old[i]["label"] == "yes" for i in ids), "yes_run002": sum(new[i]["label"] == "yes" for i in ids)}
    age3 = {i: {"run001": {k: old[i][k] for k in ("label", "note", "old", "too_young")},
                "run002": {k: new[i][k] for k in ("label", "note", "old", "too_young")}} for i in dc["run001_age_below_min_B"]}
    out = {"decided_at": now_iso(), "rule": dc, "yes": {dn.get(c, c): v for c, v in yes.items()},
           "criteria": {"1_Bp_yes_ge_B_yes_plus_3": bool(c1), "1_note": f"B' {yes['Bp']} vs B {yes['B']} + {dc['min_yes_gain_vs_B']}",
                        "2_Bp_younger_than_D_pairwise": c2, "2_note": c2_note, "2_skipped": skipped},
           "Bp_valid": valid,
           "verdict": "B' 有效" if valid else ("B' 無效（依 (1)；(2) 未評估）" if skipped
                      else ("B' 無效（(2) 樣本不足）" if c2 is None else "B' 無效")),
           "record_only": {"by_condition": rec, "blind_agreement_run001_run002": agree, "run001_age_below_min_B": age3,
                           "pairwise_analysis": str(base / "analysis.json") if a else None}}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


# ---- 第 5 步（run002）：整晚生成訓練試點用的 Base 候選圖（新的 luna run） ----

def _norm_text(p):
    return Path(p).read_text(encoding="utf-8").replace("\r\n", "\n")


def full_ctx(cfg, rd):
    import common as cm
    fr = read_json(rd / "eval" / "full_run.json", None)
    if not fr:
        sys.exit("沒有 eval\\full_run.json（先 full-prepare）")
    char, pipe = load("luna")
    return fr, char, pipe, cm.run_dir(pipe, "luna", fr["run"])


def full_shots(cfg, lrd, scale):
    shots = sorted(read_json(lrd / "plan" / "shot_list.json", []), key=lambda s: s["shot_item"])
    if scale == "smoke":
        shots = [next(s for s in shots if s["angle"] == a) for a in cfg["full_run"]["smoke_angles"]]
    return shots


def full_seconds(cfg, rd, key):
    """選定設定的每張秒數（B'：本 run002 的 Bp；B：run001 的 B）。"""
    if key == "flux3base_posref":
        return [g["wall_seconds"] for g in gen_records(rd).values() if g["condition"] == "Bp"], "run002 Bp"
    r1 = Path(cfg["experiment_root"]) / cfg["run001"]
    return [g["wall_seconds"] for g in gen_records(r1).values() if g["condition"] == "B"], "run001 B"


def do_full_prepare(cfg, rd, args):
    import shutil
    from datetime import datetime
    import common as cm
    fc = cfg["full_run"]
    dec = read_json(rd / "eval" / "decision.json", None)
    if not dec or "Bp_valid" not in dec:
        sys.exit("缺少 run002 的 decision.json（先 decide）")
    key = fc["model_if_valid"] if dec["Bp_valid"] else fc["model_if_invalid"]
    secs, secs_src = full_seconds(cfg, rd, key)
    med = st.median(secs)
    est_h = round(fc["expected_items"] * med / 3600 + fc["overhead_hours"], 2)
    print(f"設定：{key}（{dec['verdict']}）；每張秒數中位數 {med}（{secs_src}，{len(secs)} 張）→ 預估 {est_h} 小時"
          f"（上限 {fc['max_estimated_hours']}）")
    fr_path = rd / "eval" / "full_run.json"
    fr = read_json(fr_path, None)
    char, pipe = load("luna")
    runs_dir = Path(pipe["paths"]["characters_dir"]) / "luna" / "runs"
    if fr:
        if fr["model_key"] != key:
            sys.exit(f"full_run.json 的設定 {fr['model_key']} 與判定 {key} 不同；停止")
        name = fr["run"]
    else:
        name = fc["run_name"].format(date=datetime.now().strftime("%Y%m%d"))
        if (runs_dir / name).exists():
            sys.exit(f"{runs_dir / name} 已存在；不混用，停止")
    estimate = {"seconds_median": med, "source": secs_src, "n": len(secs), "items": fc["expected_items"],
                "overhead_hours": fc["overhead_hours"], "estimated_hours": est_h, "max_hours": fc["max_estimated_hours"]}
    if est_h > fc["max_estimated_hours"]:
        write_json(rd / "eval" / "full_run_estimate_stop.json", {"at": now_iso(), "model_key": key, **estimate})
        print(f"STOP：預估 {est_h} 小時 > {fc['max_estimated_hours']}；不開跑", file=sys.stderr)
        sys.exit(5)
    lrd = cm.run_dir(pipe, "luna", name)
    src = Path(fc["source_run"])
    cm.snapshot(lrd, "luna", seed=fc["snapshot_seed"])
    if _norm_text(lrd / "luna.yaml") != _norm_text(src / "luna.yaml"):
        sys.exit("luna.yaml 快照與 v0.1 的快照不同；停止")
    shots = [s for s in read_json(src / "plan" / "shot_list.json", [])
             if s["round"] == fc["round"] and s["angle"] not in fc["exclude_angles"]]
    by_angle = dict(Counter(s["angle"] for s in shots))
    if len(shots) != fc["expected_items"] or by_angle != fc["expected_by_angle"]:
        sys.exit(f"v0.1 第 0 輪非正面 {len(shots)} 項 {by_angle} ≠ 設定 {fc['expected_by_angle']}；停止")
    up_src = read_json(src / "plan" / "upsampled.json", {})
    bad = [s["shot_item"] for s in shots if s["shot_item"] not in up_src
           or up_src[s["shot_item"]]["references"] != s["references"] or up_src[s["shot_item"]]["instruction"] != s["instruction"]]
    if bad:
        sys.exit(f"v0.1 擴寫結果與拍攝清單不符：{bad}；停止")
    files = {"plan/shot_list.json": shots, "plan/upsampled.json": {s["shot_item"]: up_src[s["shot_item"]] for s in shots}}
    for rel, obj in files.items():
        p = lrd / rel
        if p.exists():
            if read_json(p, None) != obj:
                sys.exit(f"{p} 已存在且內容不同；停止")
        else:
            write_json(p, obj)
    for rel in ("plan/targets.json", "eval/stage0.json"):   # 原樣複製（位元組相同）
        p = lrd / rel
        if p.exists():
            if sha256(p) != sha256(src / rel):
                sys.exit(f"{p} 已存在且與 v0.1 不同；停止")
        else:
            shutil.copyfile(src / rel, p)
    state = read_json(lrd / "state.json", {})
    for stg in ("stage0", "stage1"):
        state.setdefault(stg, {"done_at": now_iso(), "note": f"m6_base run002 第 5 步：從 {src.name} 複製（第 0 輪非正面 "
                                                             f"{len(shots)} 項；不重新抽樣、不重新擴寫）"})
    write_json(lrd / "state.json", state)
    if not (lrd / "logs" / "c_drive_baseline.json").exists():
        write_json(lrd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso(),
                                                             "epoch": time.time()})
    info = {"run": name, "path": str(lrd), "model_key": key, "model": cfg["models"][key], "decision": dec["verdict"],
            "decision_file": str(rd / "eval" / "decision.json"), "config": "configs/m6_base/run002.yaml",
            "source_run": str(src), "shots": len(shots), "by_angle": by_angle, "estimate": estimate,
            "source_sha256": {rel: sha256(src / rel) for rel in ("plan/shot_list.json", "plan/upsampled.json",
                                                                 "plan/targets.json", "eval/stage0.json", "luna.yaml")},
            "prepared_at": (fr or {}).get("prepared_at", now_iso())}
    write_json(fr_path, info)
    write_json(lrd / "plan" / "m6_base_full_run.json", info)
    print(f"新 run：{lrd}（{len(shots)} 項 {by_angle}；設定快照與 v0.1 相同；targets、stage0 原樣複製）")


def do_full_dry_run(cfg, rd, args):
    import common as cm
    from m1_generate import flux3_graph
    from s2_generate import shot_refs
    fr, char, pipe, lrd = full_ctx(cfg, rd)
    key = fr["model_key"]
    m = cfg["models"][key]
    gcfg = {"models": {key: m}, "width": cfg["width"], "height": cfg["height"]}
    up = read_json(lrd / "plan" / "upsampled.json", {})
    up_src = read_json(Path(cfg["full_run"]["source_run"]) / "plan" / "upsampled.json", {})
    problems = []
    shots = full_shots(cfg, lrd, "full")
    for s in shots:
        refs = shot_refs(char, s)
        names = [cm.upload_name(pipe, "luna", r) for r in refs]
        g = flux3_graph(gcfg, up[s["shot_item"]]["upsampled"], names, s["seed"], f"dry/{s['shot_item']}", model_key=key)
        wired = [g[v[0]]["inputs"]["image"] for k, v in sorted(g["7"]["inputs"].items()) if k.startswith("images.image")]
        ks = g["9"]["inputs"]
        neg = g["5"]["class_type"] == "CLIPTextEncode" and g["5"]["inputs"]["text"] == ""
        if m.get("ref_in_negative", True) is False:
            neg = neg and ks["negative"] == ["5", 0] and "negative" not in g["7"]["inputs"]
        else:
            neg = neg and ks["negative"] == ["7", 1] and g["7"]["inputs"].get("negative") == ["5", 0]
        ok = {"refs": wired == names and refs == s["references"]
              and refs == (["ref1_flip.png", "ref2.png"] if s["facing"] == "frame-right" else ["ref1.png", "ref2.png"]),
              "prompt": g["4"]["inputs"]["text"] == up_src[s["shot_item"]]["upsampled"],
              "seed": ks["seed"] == s["seed"],
              "size": g["8"]["inputs"]["width"] == 832 and g["8"]["inputs"]["height"] == 1216,
              "model": g["1"]["inputs"]["unet_name"] == m["unet"] and ks["steps"] == m["steps"] and ks["cfg"] == m["cfg"]
              and ks["sampler_name"] == m["sampler"] and ks["scheduler"] == m["scheduler"],
              "negative": neg, "no_lora": not any(v["class_type"].startswith("Lora") for v in g.values())}
        if not all(ok.values()):
            problems.append(f"{s['shot_item']}：{[k for k, v in ok.items() if not v]}")
    print(f"{len(shots)} 項：{key}、{m['steps']} 步、cfg {m['cfg']}、ref_in_negative {m.get('ref_in_negative', True)}；"
          f"問題 {len(problems)}")
    print("unet 檢查（全檔 SHA-256，約 1～2 分鐘）…", flush=True)
    unet = check_unet(m["unet_check"])
    write_json(lrd / "logs" / "unet_check.json", unet)
    if not unet["ok"]:
        problems.append(f"unet 檢查未通過：{unet}")
    write_json(lrd / "logs" / "dry_run_full.json", {"jobs": len(shots), "model_key": key, "problems": problems,
                                                    "unet_check": unet, "checked_at": now_iso()})
    if problems:
        sys.exit(f"dry-run 不符：{problems[:10]}；停止")
    print(f"dry-run：{len(shots)} 項全部正確；unet SHA-256 相符、非蒸餾版")


def do_full_generate(cfg, rd, args):
    """s2_generate.do_generate 的流程與紀錄欄位，只把生成模型換成選定的 Base 設定（generation.jsonl 同格式，供 s3_gate）。"""
    from comfy_api import ComfyError, StageTimeout, VramSampler, exec_seconds, ram_used_mib
    from m1_common import preflight as m1_preflight
    from m1_generate import flux3_graph
    from s2_generate import comfy_session, shot_refs
    from common import append_jsonl
    fr, char, pipe, lrd = full_ctx(cfg, rd)
    dr = read_json(lrd / "logs" / "dry_run_full.json", {})
    if not dr or dr.get("problems"):
        sys.exit("dry-run（第 5 步）沒有紀錄或有問題；停止")
    key = fr["model_key"]
    m = cfg["models"][key]
    gcfg = {"models": {key: m}, "width": cfg["width"], "height": cfg["height"]}
    up = read_json(lrd / "plan" / "upsampled.json", {})
    shots = full_shots(cfg, lrd, args.scale)
    for s in shots:
        s["file"] = str(lrd / "candidates" / s["group"] / f"{s['shot_item']}.png")
    log_path = lrd / "plan" / "generation.jsonl"
    done = {g["shot_item"] for g in read_jsonl(log_path) if g["status"] == "ok"}
    todo = [s for s in shots if s["shot_item"] not in done and not Path(s["file"]).exists()
            and not (lrd / "rejected" / s["group"] / f"{s['shot_item']}.png").exists()]
    print(f"生成（{args.scale}）：共 {len(shots)} 張，已完成 {len(shots) - len(todo)}，待做 {len(todo)}", flush=True)
    if not todo:
        return
    m1_preflight(cfg)
    comfy, names = comfy_session(char, pipe, "luna", todo)
    model_name = f"flux-3-image-klein-base/{m['unet']}"
    before_c = set(images_on_c_drive())
    baseline = comfy.free()
    ram_baseline = ram_used_mib()
    sampler = VramSampler(cfg["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed = []
    try:
        for n, s in enumerate(todo, 1):
            t0 = time.perf_counter()
            prefix = pipe["comfy"]["output_prefix"].format(character="luna", run=lrd.name) + f"/{s['shot_item']}"
            rec = {k: s[k] for k in ("shot_item", "group", "round", "angle", "facing", "framing", "expression",
                                     "makeup", "scene", "lighting", "outfit", "seed", "instruction", "file")}
            refs = shot_refs(char, s)
            if up[s["shot_item"]]["references"] != refs:
                sys.exit(f"{s['shot_item']} 擴寫用的參考圖與拍攝清單不同，停止")
            rec.update({"image_id": s["shot_item"], "model": model_name, "model_key": key, "references": refs,
                        "reference": "+".join(refs), "prompt": up[s["shot_item"]]["upsampled"]})
            img_sampler = VramSampler(cfg["poll_interval"])
            img_sampler.start()
            try:
                entry = comfy.run(flux3_graph(gcfg, rec["prompt"], [names[r] for r in refs], s["seed"], prefix, model_key=key),
                                  cfg["timeouts"]["generate"])
                images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
                comfy.fetch_image(images[0], s["file"])
                rec.update({"status": "ok", "comfy_output": f"{images[0].get('subfolder', '')}/{images[0]['filename']}",
                            "exec_seconds": exec_seconds(entry), "prompt_id": entry["prompt_id"]})
            except ComfyError as e:
                rec.update({"status": "failed", "error": str(e)[:2000]})
                failed.append(s["shot_item"])
            finally:
                img_sampler.stop()
            rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "vram_peak_mib": img_sampler.peak,
                        "ram_peak_mib": img_sampler.ram_peak, "created_at": now_iso()})
            append_jsonl(log_path, rec)
            print(f"[{n}/{len(todo)}] {s['shot_item']}  {rec['status']}  {rec['wall_seconds']}s  "
                  f"VRAM 峰值 {img_sampler.peak} MiB  RAM 峰值 {img_sampler.ram_peak} MiB", flush=True)
    except StageTimeout as e:
        sampler.stop()
        comfy.free()
        sys.exit(f"[generate] {e}；已完成的圖片已存檔。")
    peak = sampler.stop()
    after = comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    summary = read_json(lrd / "logs" / "generate_summary.json", [])
    summary.append({"scale": args.scale, "model_key": key, "images": len(todo), "failed": failed,
                    "seconds": round(time.perf_counter() - t_all, 1), "vram_baseline_mib": baseline, "vram_peak_mib": peak,
                    "vram_after_free_mib": after, "ram_baseline_mib": ram_baseline, "ram_peak_mib": sampler.ram_peak,
                    "c_drive_new_images": new_c, "finished_at": now_iso()})
    write_json(lrd / "logs" / "generate_summary.json", summary)
    print(f"生成完成：{len(todo)} 張，失敗 {len(failed)}，{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，"
          f"RAM 峰值 {sampler.ram_peak} MiB；C 槽 ComfyUI 新圖片：{new_c or '無'}")
    if new_c:
        sys.exit(2)
    if failed:
        sys.exit(f"有 {len(failed)} 張生成失敗：{failed}")


def full_c_new(lrd):
    import judge_wrinkle as jw
    base = read_json(lrd / "logs" / "c_drive_baseline.json", None)
    return sorted(set(images_on_c_drive()) - set(base["images"])), jw.c_drive_new_files(base["epoch"]), base


def do_full_smoke_check(cfg, rd, args):
    from PIL import Image
    fr, char, pipe, lrd = full_ctx(cfg, rd)
    fc = cfg["full_run"]
    gen = {g["shot_item"]: g for g in read_jsonl(lrd / "plan" / "generation.jsonl")}
    problems = []
    smoke = full_shots(cfg, lrd, "smoke")
    for s in smoke:
        g = gen.get(s["shot_item"])
        if not g or g["status"] != "ok" or not Path(g["file"]).exists():
            problems.append(f"{s['shot_item']}：沒有成功的生成紀錄或檔案")
            continue
        with Image.open(g["file"]) as im:
            if im.format != "PNG" or im.size != (cfg["width"], cfg["height"]):
                problems.append(f"{s['shot_item']}：格式 {im.format} {im.size}")
    ram = max((gen[s["shot_item"]].get("ram_peak_mib") or 0 for s in smoke if s["shot_item"] in gen), default=None)
    summ_ram = max((x["ram_peak_mib"] or 0 for x in read_json(lrd / "logs" / "generate_summary.json", [])), default=None)
    ram_peak = max(v for v in (ram, summ_ram) if v is not None) if (ram or summ_ram) else None
    if ram_peak is None or ram_peak > fc["max_ram_peak_mib"]:
        problems.append(f"RAM 峰值 {ram_peak} MiB（需 ≤ {fc['max_ram_peak_mib']}）")
    comfy_new, c_new, _ = full_c_new(lrd)
    if comfy_new or c_new:
        problems.append(f"C 槽新圖片／新模型檔：{comfy_new + c_new}")
    secs = [gen[s["shot_item"]]["wall_seconds"] for s in smoke if s["shot_item"] in gen]
    order = sorted((gen[s["shot_item"]]["created_at"], gen[s["shot_item"]]["wall_seconds"]) for s in smoke if s["shot_item"] in gen)
    later = [w for _, w in order[1:]]
    med = st.median(later) if later else None
    est_h = round(fc["expected_items"] * med / 3600 + fc["overhead_hours"], 2) if med else None
    if est_h is None or est_h > fc["max_estimated_hours"]:
        problems.append(f"冒煙實測再估 {est_h} 小時（> {fc['max_estimated_hours']} 或無法估計）")
    out = {"checked_at": now_iso(), "problems": problems, "smoke": [s["shot_item"] for s in smoke], "seconds": secs,
           "seconds_median_excl_first": med, "re_estimated_hours": est_h, "ram_peak_mib": ram_peak}
    write_json(lrd / "logs" / "check_smoke.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if problems:
        sys.exit(f"冒煙未通過：{problems}")
    print("冒煙通過")


def do_full_stage2(cfg, rd, args):
    """全部 126 張成功 → eval\\stage2.json＋state.json（s3_gate.py 需要 stage2 完成）。"""
    from common import mark_done
    fr, char, pipe, lrd = full_ctx(cfg, rd)
    fc = cfg["full_run"]
    shots = full_shots(cfg, lrd, "full")
    gen = {}
    for g in read_jsonl(lrd / "plan" / "generation.jsonl"):
        gen[g["shot_item"]] = g
    ok = [g for g in gen.values() if g["status"] == "ok" and Path(g["file"]).exists()]
    missing = sorted({s["shot_item"] for s in shots} - {g["shot_item"] for g in ok})
    gens = read_json(lrd / "logs" / "generate_summary.json", [])
    comfy_new, c_new, _ = full_c_new(lrd)
    out = {"shots": len(shots), "generated": len(ok), "missing_or_failed": missing, "model_key": fr["model_key"],
           "model": cfg["models"][fr["model_key"]], "upsample": "沿用 v0.1 的擴寫文字（不重新擴寫）",
           "generate": {"seconds": sum(x["seconds"] for x in gens),
                        "seconds_per_image": {"median": st.median([g["wall_seconds"] for g in ok]),
                                              "mean": round(st.mean([g["wall_seconds"] for g in ok]), 1)} if ok else None,
                        "vram_peak_mib": max((x["vram_peak_mib"] for x in gens), default=None),
                        "ram_peak_mib": max((x["ram_peak_mib"] for x in gens), default=None)},
           "by_angle": dict(Counter(g["angle"] for g in ok)), "by_group": dict(Counter(g["group"] for g in ok)),
           "c_drive_new_images": comfy_new, "c_drive_new_files": c_new}
    if len(ok) != fc["expected_items"] or missing or comfy_new or c_new:
        write_json(lrd / "eval" / "stage2.json", out)
        sys.exit(f"STOP：張數 {len(ok)} ≠ {fc['expected_items']}，缺 {missing}，C 槽 {comfy_new + c_new}")
    mark_done(lrd, "stage2", out)
    print(f"階段 2 完成：{len(ok)} 張 {out['by_angle']}；每張中位 {out['generate']['seconds_per_image']['median']} 秒")


def do_full_c_check(cfg, rd, args):
    fr, char, pipe, lrd = full_ctx(cfg, rd)
    comfy_new, c_new, base = full_c_new(lrd)
    out = {"checked_at": now_iso(), "tag": args.tag, "since": base["recorded_at"], "comfy_new_images": comfy_new,
           "new_image_or_model_files": c_new}
    write_json(lrd / "logs" / f"c_check_{args.tag}.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if comfy_new or c_new:
        sys.exit(2)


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
    modes = {"prepare": do_prepare, "preflight": do_preflight, "dry-run": do_dry_run, "score": do_score,
             "check-smoke": do_check_smoke, "wrinkle-list": do_wrinkle_list, "summary": do_summary,
             "blind-build": do_blind_build, "blind-serve": do_blind_serve, "blind-merge": do_blind_merge,
             "pairwise-build": do_pw_build, "pairwise-serve": do_pw_serve, "pairwise-analyze": do_pw_analyze, "decide": do_decide,
             "c-check": do_c_check, "repro-check": do_repro_check,
             "full-prepare": do_full_prepare, "full-dry-run": do_full_dry_run, "full-generate": do_full_generate,
             "full-smoke-check": do_full_smoke_check, "full-stage2": do_full_stage2, "full-c-check": do_full_c_check}
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--run")
    ap.add_argument("--scale", default="full")
    ap.add_argument("--tag", default="manual")
    ap.add_argument("--skip-pairwise-note", help="decide（run002）：只在 (1) 不成立時略過 (2)；文字寫入 decision.json 的 2_note")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run or cfg["run"])
    modes[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
