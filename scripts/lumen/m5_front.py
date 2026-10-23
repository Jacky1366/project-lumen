"""m5_front：正面題的參考圖實驗（configs\\m5_front\\experiment.yaml；Jacky 2026-10-23）。結果不進資料集。

生成用 scripts\\m1_generate.py（--config configs\\m5_front\\experiment.yaml）；本腳本負責其他步驟：
    preflight    生成前檢查 VRAM／RAM，不足就等 preflight_retry.wait_seconds 秒再查，最多重試 retries 次
    prepare      從 v0 run 複製 8 題的擴寫文字（v0 正式流程：Ref1＋Ref2）→ plan\\upsampled.json（三個條件共用）
    dry-run      不送出：為每張工作組出生成 graph，檢查 LoadImage → ReferenceMultiLatent 接的參考圖與順序、
                 擴寫文字是否為共用的那一份；不符就 exit 1
    score        （qc）逐張：品質關卡同一套檢查（s3_gate.evaluate）＋對 canonical 的相似度、canonical_lean、
                 |yaw| < 10°；各條件彙整 → eval\\scores.json、eval\\report.html
    check-smoke  冒煙通過條件：無錯誤、參考圖正確（生成紀錄＋ComfyUI input 的 SHA-256）、3 張都偵測得到臉、C 槽無新圖
    compare      同題同 seed 的 CUR｜R1｜RC 並排圖 → eval\\compare\\（L:，不進 repo）
    blind-build  臉部裁切盲測頁（全部 48 張打亂、隱藏條件、只放 Ref1）→ eval\\blind\\
    blind-serve  本機伺服器（port 見 blind.port），標記自動儲存到 eval\\blind\\results.json
    blind-merge  → eval\\blind_summary.json
    decide       套用 decision（事先定好，跑完不改）→ eval\\decision.json；只套用、不做選擇

用法（一般由 scripts\\run_m5_front.ps1 以獨立程序依序執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\m5_front.py score --run 20261023_run001
"""
import argparse
import html
import json
import random
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCRIPTS_DIR, load, now_iso, sha256  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import (images_on_c_drive, jobs, load_config, read_json, read_jsonl, ref_items,  # noqa: E402
                       refset_key, run_dir, write_json)

DEFAULT_CONFIG = "configs/m5_front/experiment.yaml"


def ref_file(cfg, r):
    """設定檔的參考圖代號（ref1、ref2、canonical）→ luna.yaml 用的檔名（ref1.png…）。"""
    return cfg["references"][r]


def c_drive_new(rd):
    """C 槽 ComfyUI 資料夾裡、prepare 時還沒有的圖片（ComfyUI 自帶的 input\\example.png 等不算）。"""
    base = set(read_json(rd / "logs" / "c_drive_baseline.json", {}).get("images", []))
    return sorted(set(images_on_c_drive()) - base)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), 4) if vals else None


def rate(rows, pred):
    return round(sum(bool(pred(r)) for r in rows) / len(rows), 4) if rows else None


# ---- preflight、prepare、dry-run ----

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
    sys.exit("VRAM／RAM 重試後仍不足；停止")


def do_prepare(cfg, rd, args):
    src = Path(cfg["source_run"])
    shots = {s["shot_item"]: s for s in read_json(src / "plan" / "shot_list.json", [])}
    up_src = read_json(src / "plan" / "upsampled.json", {})
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    problems = []
    out = {}
    for ins in cfg["instructions"]:
        i = ins["id"]
        s, u = shots.get(i), up_src.get(i)
        if not s or not u:
            problems.append(f"{i}：v0 拍攝清單或擴寫結果沒有這題")
            continue
        if s["angle"] != "front" or s["instruction"] != ins["text"] or u["instruction"] != ins["text"]:
            problems.append(f"{i}：不是正面題，或指令原文與 v0 不同")
        if u["references"] != [ref_file(cfg, "ref1"), ref_file(cfg, "ref2")]:
            problems.append(f"{i}：v0 擴寫用的參考圖不是 Ref1＋Ref2（{u['references']}）")
        key = f"{i}|{refset_key(['ref1', 'ref2'])}"
        out[key] = {"instruction_id": i, "refs": ["ref1", "ref2"], "instruction": ins["text"],
                    "upsampled": u["upsampled"], "words": len(u["upsampled"].split()),
                    "source": str(src / "plan" / "upsampled.json"), "source_shot_item": i,
                    "source_prompt_id": u.get("prompt_id"), "copied_at": now_iso()}
        if key in done and done[key]["upsampled"] != u["upsampled"]:
            problems.append(f"{key}：已存在的擴寫文字與 v0 不同，不覆蓋")
    if problems:
        sys.exit("prepare 未通過：\n  " + "\n  ".join(problems))
    for k, v in out.items():
        done.setdefault(k, v)
    write_json(out_path, done)
    if not (rd / "logs" / "c_drive_baseline.json").exists():
        write_json(rd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso()})
    write_json(rd / "plan" / "source.json", {"source_run": str(src), "upsampled_sha256": sha256(src / "plan" / "upsampled.json"),
                                             "shot_list_sha256": sha256(src / "plan" / "shot_list.json"),
                                             "prepared_at": now_iso()})
    print(f"擴寫文字已從 v0 複製：{len(out)} 題（三個條件共用）→ {out_path}")


def do_dry_run(cfg, rd, args):
    from m1_generate import GRAPH, prompt_for
    upsampled = read_json(rd / "plan" / "upsampled.json", {})
    names = cfg["references"]["upload_names"]
    problems = []
    for j in jobs(cfg, args.scale):
        prompt = prompt_for(j, upsampled)
        g = GRAPH[j["model"]](cfg, prompt, [names[r] for r in j["refs"]], j["seed"], f"dry/{j['image_id']}")
        wired = []
        for k, v in sorted(g["7"]["inputs"].items()):
            if k.startswith("images.image"):
                wired.append(g[v[0]]["inputs"]["image"])
        want = [names[r] for r in cfg["conditions"][j["condition"]]["refs"]]
        shared = upsampled[f"{j['instruction_id']}|{refset_key(['ref1', 'ref2'])}"]["upsampled"]
        ok = wired == want and prompt == shared and g["4"]["inputs"]["text"] == shared
        print(f"{j['image_id']}：ReferenceMultiLatent ← {wired}（預期 {want}）；擴寫文字共用 {prompt == shared}；"
              f"seed {j['seed']} → {'正確' if ok else '不符'}")
        if not ok:
            problems.append(j["image_id"])
    write_json(rd / "logs" / f"dry_run_{args.scale}.json", {"scale": args.scale, "problems": problems,
                                                            "checked_at": now_iso()})
    if problems:
        sys.exit(f"dry-run：參考圖或擴寫文字不符 {problems}；停止")


# ---- score ----

def do_score(cfg, rd, args):
    from scoring import ClipImageScorer, FaceScorer
    from s3_gate import evaluate
    char, pipe = load("luna")
    sc_cfg = cfg["scoring"]
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    if not gen:
        sys.exit("plan\\generation.jsonl 沒有紀錄")
    stage0 = read_json(Path(cfg["source_run"]) / "eval" / "stage0.json", None)
    min_age = stage0["age_min"]["measured"]
    primary = char["references"]["primary_reference"]
    canon = char["references"]["canonical"]
    ref_age = stage0["references"][primary]["est_age"]
    flag_years = char["thresholds"]["age"]["overage_flag_years"]
    rl = char["thresholds"]["ref2_lean"]
    ins = {i["id"]: i for i in cfg["instructions"]}
    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"],
                            "scene_prompts": char["scene_prompts"]})
    cc = sc_cfg["canonical_copy_flag"]
    rows = {}
    for iid, g in sorted(gen.items()):
        it = ins[g["instruction_id"]]
        gg = {"angle": "front", "facing": None, "scene": it["scene"],
              "references": [ref_file(cfg, r) for r in g["refs"]]}
        sc = scorer.score(g["file"])
        scene, _ = clip.score(g["file"], it["scene"])
        ev = evaluate(gg, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        sims = sc.get("sim", {})
        row = {"image_id": iid, "condition": g["condition"], "refs": g["refs"], "instruction_id": g["instruction_id"],
               "seed_index": g["seed_index"], "seed": g["seed"], "file": g["file"], "face": bool(m),
               "bbox": m.get("bbox"), "n_faces": sc["n_faces"], "sim_ref1": sims.get(primary),
               "sim_ref2": sims.get(rl["ref"]), "sim_canonical": sims.get(canon),
               "anchor_similarity": sc.get("anchor_similarity"), "head_yaw": m.get("yaw"),
               "head_pitch": m.get("pitch"), "est_age": m.get("age"), "blur": m.get("blur"),
               "reasons": ev["reasons"], "angle_ok": ev.get("angle_ok"), "measured_class": ev.get("measured_class"),
               "ref2_lean_d": ev.get("ref2_lean_d"), "ref2_lean": "ref2_lean" in ev["reasons"],
               "copy_flags": ev.get("copy_flags"), "pose_copy": ev.get("pose_copy"),
               "scene_check": scene, "scene_ok": "scene_mismatch" not in ev["reasons"]}
        if m:
            row["canonical_lean_d"] = round(sims[canon] - sims[primary], 4)   # 只記錄
            row["canonical_lean"] = row["canonical_lean_d"] > rl["max_d"]      # 與 ref2_lean 同一個門檻（只記錄）
            row["yaw_abs_below"] = abs(m["yaw"]) < sc_cfg["yaw_abs_below"]
            d = round(m["yaw"] - scorer.refs[canon]["metrics"]["yaw"], 1)
            row["canonical_copy_flag"] = {"sim": sims[canon], "d_yaw": d,
                                          "flag": bool(sims[canon] > cc["sim_min"] and abs(d) < cc["yaw_delta_max"])}
        row["gate_pass"] = bool(m) and not ev["reasons"]
        rows[iid] = row
        print(f"{iid}: Ref1 {row['sim_ref1']} Ref2 {row['sim_ref2']} canonical {row['sim_canonical']} "
              f"yaw {row['head_yaw']} 年齡 {row['est_age']} 通過 {row['gate_pass']} {row['reasons']}", flush=True)

    def agg(rs):
        det = [r for r in rs if r["face"]]
        ages = [r["est_age"] for r in det]
        return {"n": len(rs), "faces": len(det),
                "sim_ref1_mean": mean(r["sim_ref1"] for r in det), "sim_ref2_mean": mean(r["sim_ref2"] for r in det),
                "sim_canonical_mean": mean(r["sim_canonical"] for r in det),
                "anchor_mean": mean(r["anchor_similarity"] for r in det),
                "ref2_lean_rate": rate(rs, lambda r: r["ref2_lean"]),
                "ref2_lean_d_mean": mean(r["ref2_lean_d"] for r in det),
                "canonical_lean_rate": rate(rs, lambda r: r.get("canonical_lean")),
                "canonical_lean_d_mean": mean(r.get("canonical_lean_d") for r in det),
                "canonical_lean_positive_rate": rate(rs, lambda r: r.get("canonical_lean_d") is not None and r["canonical_lean_d"] > 0),
                "yaw_abs_below_rate": rate(rs, lambda r: r.get("yaw_abs_below")),
                "yaw_abs_mean": mean(abs(r["head_yaw"]) for r in det),
                "angle_ok_rate": rate(rs, lambda r: r["angle_ok"]),
                "gate_pass_rate": rate(rs, lambda r: r["gate_pass"]),
                "identity_pass_rate": rate(rs, lambda r: r["face"] and "low_similarity" not in r["reasons"]),
                "scene_ok_rate": rate(rs, lambda r: r["scene_ok"]),
                "age": {"mean": round(st.mean(ages), 1), "min": min(ages), "max": max(ages),
                        "below_24": sum(a < 24 for a in ages),
                        "overage_flag": st.mean(ages) - ref_age >= flag_years} if ages else None,
                "canonical_copy_flags": sum(bool((r.get("canonical_copy_flag") or {}).get("flag")) for r in rs),
                "reasons": dict(Counter(x for r in rs for x in r["reasons"]))}
    conds = list(dict.fromkeys(g["condition"] for g in gen.values()))
    summary = {c: {**agg([r for r in rows.values() if r["condition"] == c]),
                   "by_instruction": {i: agg([r for r in rows.values() if r["condition"] == c and r["instruction_id"] == i])
                                      for i in ins if any(r["instruction_id"] == i and r["condition"] == c
                                                          for r in rows.values())}}
               for c in cfg["conditions"] if c in conds}
    c_new = c_drive_new(rd)
    gsum = read_json(rd / "logs" / "generate_summary.json", [])
    out = {"scored_at": now_iso(), "ref1_age": ref_age, "min_age": min_age, "summary": summary, "images": rows,
           "ref1_bbox": scorer.refs[primary]["metrics"]["bbox"], "generate_summary": gsum,
           "c_drive_new_images": c_new}
    write_json(rd / "eval" / "scores.json", out)
    write_report(rd, out, cfg)
    print(json.dumps({c: {k: v for k, v in s.items() if k != "by_instruction"} for c, s in summary.items()},
                     ensure_ascii=False, indent=1))
    if c_new:
        sys.exit(f"C 槽有新圖片：{c_new}")


def write_report(rd, out, cfg):
    e = html.escape
    cols = [("sim_ref1_mean", "Ref1"), ("sim_ref2_mean", "Ref2"), ("sim_canonical_mean", "canonical"),
            ("ref2_lean_rate", "ref2_lean"), ("canonical_lean_rate", "canonical_lean"),
            ("yaw_abs_below_rate", "|yaw|<10°"), ("angle_ok_rate", "角度正確"), ("gate_pass_rate", "品質關卡通過")]
    body = ""
    for c, s in out["summary"].items():
        a = s["age"] or {}
        body += (f"<tr><td>{e(c)}</td><td>{s['n']}／{s['faces']}</td>" + "".join(f"<td>{s[k]}</td>" for k, _ in cols)
                 + f"<td>{a.get('mean')}（{a.get('min')}–{a.get('max')}）</td></tr>")
    grid = ""
    for ins in cfg["instructions"]:
        for k in (0, 1):
            cells = ""
            for c in cfg["conditions"]:
                r = out["images"].get(f"{c}_{ins['id']}_s{k}")
                if not r:
                    continue
                cells += (f"<td><img src='{e(Path(r['file']).as_uri())}' width='220'><br><b>{e(c)}</b> Ref1 {r['sim_ref1']}｜"
                          f"canonical {r['sim_canonical']}｜yaw {r['head_yaw']}｜年齡 {r['est_age']}<br>"
                          f"{'通過' if r['gate_pass'] else e(','.join(r['reasons']))}</td>")
            if cells:
                grid += f"<h3>{e(ins['id'])} seed {ins['seeds'][k]}（{e(ins['scene'])}、{e(ins['lighting'])}、{e(ins['expression'])}）</h3><table><tr>{cells}</tr></table>"
    page = f"""<!doctype html><meta charset="utf-8"><title>m5_front {e(rd.name)}</title>
<style>body{{font-family:sans-serif;margin:16px}}td{{vertical-align:top;padding:6px}}.b td,.b th{{border:1px solid #ccc;padding:4px 8px}}</style>
<h1>m5_front {e(rd.name)}</h1><p>{e(out['scored_at'])}；Ref1 估計年齡 {out['ref1_age']}</p>
<table class='b' style='border-collapse:collapse'><tr><th></th><th>張數／臉</th>{''.join(f'<th>{e(t)}</th>' for _, t in cols)}<th>年齡</th></tr>{body}</table>
{grid}"""
    (rd / "eval" / "report.html").write_text(page, encoding="utf-8")


# ---- 冒煙檢查 ----

def do_check_smoke(cfg, rd, args):
    scores = read_json(rd / "eval" / "scores.json", None)
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    smoke = jobs(cfg, "smoke")
    checks = {}
    checks["no_errors"] = {"ok": all(j["image_id"] in gen and Path(gen[j["image_id"]]["file"]).exists() for j in smoke),
                           "images": [j["image_id"] for j in smoke]}
    dr = read_json(rd / "logs" / "dry_run_smoke.json", None)
    names = cfg["references"]["upload_names"]
    rec_ok = {j["image_id"]: (gen.get(j["image_id"], {}).get("refs") == cfg["conditions"][j["condition"]]["refs"]
                              and gen.get(j["image_id"], {}).get("upsample_refs") == ["ref1", "ref2"])
              for j in smoke}
    up_dir = Path(cfg["references"]["comfy_input_dir"])
    sha = {r: {"source": sha256(p), "uploaded": sha256(up_dir / n) if (up_dir / n).exists() else None}
           for r, (p, n) in ref_items(cfg).items()}
    checks["references_ok"] = {"ok": bool(dr) and not dr["problems"] and all(rec_ok.values())
                               and all(v["source"] == v["uploaded"] for v in sha.values()),
                               "dry_run_problems": dr and dr["problems"], "generation_records": rec_ok,
                               "upload_sha256": sha, "upload_names": names}
    faces = {j["image_id"]: bool(scores and scores["images"].get(j["image_id"], {}).get("face")) for j in smoke}
    checks["faces_detected"] = {"ok": all(faces.values()), "images": faces}
    new_c = c_drive_new(rd)
    checks["c_drive"] = {"ok": (rd / "logs" / "c_drive_baseline.json").exists() and not new_c, "new_images": new_c}
    out = {"checked_at": now_iso(), "checks": checks, "ok": all(c["ok"] for c in checks.values())}
    write_json(rd / "eval" / "smoke_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["ok"]:
        sys.exit("冒煙未通過；停止（不修改、不重跑）")


# ---- 並排圖 ----

def do_compare(cfg, rd, args):
    from PIL import Image
    od = rd / "eval" / "compare"
    od.mkdir(parents=True, exist_ok=True)
    conds = list(cfg["conditions"])
    n = 0
    for ins in cfg["instructions"]:
        for k in (0, 1):
            files = [rd / "candidates" / c / f"{c}_{ins['id']}_s{k}.png" for c in conds]
            if not all(f.exists() for f in files):
                continue
            ims = []
            for f in files:
                with open(f, "rb") as fh:
                    im = Image.open(fh).convert("RGB")
                    ims.append(im.resize((int(im.width * 608 / im.height), 608)))
            canvas = Image.new("RGB", (sum(i.width for i in ims) + 8 * (len(ims) - 1), 608), "white")
            x = 0
            for im in ims:
                canvas.paste(im, (x, 0))
                x += im.width + 8
            canvas.save(od / f"{ins['id']}_s{k}_{'_'.join(conds)}.png")
            n += 1
    print(f"並排圖 {n} 張 → {od}（左到右：{'｜'.join(conds)}）")


# ---- 盲測 ----

def do_blind_build(cfg, rd, args):
    import m1_blind_page as m1b
    _, pipe = load("luna")
    scores = read_json(rd / "eval" / "scores.json", None)
    bd, key_path = rd / "eval" / "blind", rd / "eval" / "blind_key.json"
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(scores["images"].values(), key=lambda r: r["image_id"])
    if len(rows) != len(jobs(cfg, "full")):
        sys.exit(f"評分張數 {len(rows)} 與正式工作 {len(jobs(cfg, 'full'))} 不同")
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
        key[bid] = {k: r[k] for k in ("image_id", "condition", "instruction_id", "seed", "file", "sim_ref1")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    m1b.face_crop(ref_items(cfg)["ref1"][0], scores["ref1_bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "order": list(key),
                          "key": key})
    page = m1b.PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", f"m5_front_{rd.name}")
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=not args.no_browser,
              folder=rd / "eval" / "blind")


def blind_rate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    decided = c["yes"] + c["no"]
    return {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows),
            "unlabeled": n - sum(c.values()) - sum(not r["face_detected"] for r in rows),
            "yes_rate": round(c["yes"] / n, 4) if n else None,                       # 不確定、偵測不到臉都算「非是」
            "yes_rate_excl_unsure": round(c["yes"] / decided, 4) if decided else None,   # 不確定不計入分母
            "old_notes": sum((r.get("note") or "").strip().lower() in ("old", "a bit old") for r in rows)}


def do_blind_merge(cfg, rd, args):
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
                     "note": got.get("note", "")})
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    out = {"merged_at": now_iso(), "unlabeled": unl,
           "by_condition": {c: {**blind_rate([r for r in rows if r["condition"] == c]),
                                "by_instruction": {i["id"]: blind_rate([r for r in rows if r["condition"] == c
                                                                        and r["instruction_id"] == i["id"]])
                                                   for i in cfg["instructions"]}}
                            for c in cfg["conditions"]},
           "images": {r["image_id"]: {k: r[k] for k in ("blind_id", "label", "note", "condition")} for r in rows}}
    write_json(rd / "eval" / "blind_summary.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if k != "by_instruction"} for c, d in out["by_condition"].items()},
                     ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_decide(cfg, rd, args):
    dec = cfg["decision"]
    scores = read_json(rd / "eval" / "scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not scores or not blind or blind["unlabeled"]:
        sys.exit("缺少 scores.json／blind_summary.json，或盲測未標完")
    base = dec["baseline"]
    by = blind["by_condition"]
    sm = scores["summary"]
    res = {}
    for c in dec["candidates"]:
        gain = round(by[c]["yes_rate"] - by[base]["yes_rate"], 4)
        a, b = sm[c]["age"], sm[base]["age"]
        checks = {"blind_yes_gain": {"value": gain, "min": dec["min_blind_yes_gain_pp"],
                                     "ok": gain >= dec["min_blind_yes_gain_pp"]},
                  "yaw_abs_below_rate": {"value": sm[c]["yaw_abs_below_rate"], "min": dec["min_yaw_abs_below_rate"],
                                         "ok": sm[c]["yaw_abs_below_rate"] >= dec["min_yaw_abs_below_rate"]},
                  "age_mean_not_above_baseline": {"value": a["mean"], "baseline": b["mean"], "ok": a["mean"] <= b["mean"]},
                  "no_age_below_floor": {"value": a["min"], "floor": dec["min_age_floor"],
                                         "ok": a["min"] >= dec["min_age_floor"]}}
        res[c] = {"checks": checks, "ok": all(x["ok"] for x in checks.values()), "blind_yes_rate": by[c]["yes_rate"]}
    passing = [c for c in dec["candidates"] if res[c]["ok"]]
    if not passing:
        choice, why = base, "R1、RC 都不成立 → 維持 CUR（正面改由多角度工具實驗處理）"
    elif len(passing) == 1:
        choice, why = passing[0], f"只有 {passing[0]} 成立"
    else:
        d = abs(res[passing[0]]["blind_yes_rate"] - res[passing[1]]["blind_yes_rate"])
        if d < dec["tie_below_pp"]:
            choice, why = dec["tie_prefer"], f"兩者都成立，盲測「是」差 {d:.4f} < {dec['tie_below_pp']} → {dec['tie_prefer']}"
        else:
            choice = max(passing, key=lambda c: res[c]["blind_yes_rate"])
            why = f"兩者都成立，選盲測「是」較高者"
    out = {"decided_at": now_iso(), "rules": dec, "baseline_blind_yes_rate": by[base]["yes_rate"],
           "candidates": res, "result": choice, "reason": why}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preflight", "prepare", "dry-run", "score", "check-smoke", "compare",
                                     "blind-build", "blind-serve", "blind-merge", "decide"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run)
    {"preflight": do_preflight, "prepare": do_prepare, "dry-run": do_dry_run, "score": do_score,
     "check-smoke": do_check_smoke, "compare": do_compare, "blind-build": do_blind_build,
     "blind-serve": do_blind_serve, "blind-merge": do_blind_merge, "decide": do_decide}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
