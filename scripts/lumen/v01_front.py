"""v01_front：v0.1 正面題的參考圖／prompt 試點（configs\\v01_front\\experiment.yaml；Jacky 2026-10-25）。結果不進資料集。

條件：CUR（Ref1＋Ref2）、RA（Ref1＋正面參考圖，依 ref_rotation 輪流）、RAJ（同 RA，指令加 jaw_text 後重新擴寫）。
生成用 scripts\\m1_generate.py（--config configs\\v01_front\\experiment.yaml）；本腳本負責其他步驟：
    preflight    生成前檢查 VRAM／RAM（同 m5_front：不足就等 5 分鐘再查，最多重試 3 次）
    prepare      從 v0 run 複製 8 題的擴寫文字（CUR、RA 共用）→ plan\\upsampled.json；
                 記錄正面參考圖的 SHA-256（之後 dry-run、check-smoke 比對沒變）與 C 槽基準
    upsample     （comfy，ComfyUI 已啟動）只擴寫 RAJ（指令＋jaw_text；luna.yaml 的 upsampler 設定，Ref1＋Ref2）
    dry-run      不送出：檢查每張工作的參考圖接線、輪流表（RA、RAJ 同題同 seed 同一張）、擴寫文字、seed、
                 模型與解析度（對 luna.yaml）；不符就 exit 1
    score        （qc）品質關卡同一套檢查＋|yaw| < 10°＋臉型指標＋對每張正面參考圖的相似度與照抄旗標
                 → eval\\scores.json、eval\\report.html
    check-smoke  冒煙通過條件：無錯誤、參考圖正確、3 張都偵測得到臉、C 槽無新圖
    compare      同題同 seed 的 CUR｜RA｜RAJ 並排圖 → eval\\compare\\
    blind-build  臉部裁切盲測頁（48 張打亂、隱藏條件、只放 Ref1）→ eval\\blind\\
    blind-serve  本機伺服器（blind.port）
    blind-merge  → eval\\blind_summary.json（含 RA、RAJ 依正面參考圖分組）
    decide       套用 decision（事先定好，跑完不改）→ eval\\decision.json；只套用、不做選擇

用法（一般由 scripts\\run_v01_front.ps1 以獨立程序依序執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v01_front.py score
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
from m5_front import blind_rate, c_drive_new, do_blind_serve, do_preflight, mean, rate  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import (images_on_c_drive, jobs, load_config, read_json, read_jsonl, ref_items,  # noqa: E402
                       refset_key, run_dir, upsample_key, upsample_keys, write_json)

DEFAULT_CONFIG = "configs/v01_front/experiment.yaml"


def shared_key(ins_id):
    return f"{ins_id}|{refset_key(['ref1', 'ref2'])}"


def front_of(j, cfg):
    """這張工作用的正面參考圖代號（CUR 沒有）。"""
    fr = [r for r in j["refs"] if r in cfg["references"]["front_refs"]]
    return fr[0] if fr else None


# ---- prepare、upsample、dry-run ----

def do_prepare(cfg, rd, args):
    src = Path(cfg["source_run"])
    shots = {s["shot_item"]: s for s in read_json(src / "plan" / "shot_list.json", [])}
    up_src = read_json(src / "plan" / "upsampled.json", {})
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    problems, out = [], {}
    for ins in cfg["instructions"]:
        i = ins["id"]
        s, u = shots.get(i), up_src.get(i)
        if not s or not u:
            problems.append(f"{i}：v0 拍攝清單或擴寫結果沒有這題")
            continue
        if s["angle"] != "front" or s["instruction"] != ins["text"] or u["instruction"] != ins["text"]:
            problems.append(f"{i}：不是正面題，或指令原文與 v0 不同")
        if u["references"] != [cfg["references"]["ref1"], cfg["references"]["ref2"]]:
            problems.append(f"{i}：v0 擴寫用的參考圖不是 Ref1＋Ref2（{u['references']}）")
        key = shared_key(i)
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
    src_path = rd / "plan" / "source.json"
    prev = read_json(src_path, {})
    fr_sha = {r: sha256(p) for r, (p, _) in ref_items(cfg).items()}
    if prev.get("reference_sha256") and prev["reference_sha256"] != fr_sha:
        sys.exit("參考圖的 SHA-256 與上次 prepare 不同；停止")
    write_json(src_path, {"source_run": str(src), "upsampled_sha256": sha256(src / "plan" / "upsampled.json"),
                          "shot_list_sha256": sha256(src / "plan" / "shot_list.json"),
                          "reference_sha256": fr_sha, "prepared_at": prev.get("prepared_at", now_iso())})
    print(f"擴寫文字已從 v0 複製：{len(out)} 題（CUR、RA 共用）→ {out_path}；參考圖 SHA-256 已記錄")


def do_upsample(cfg, rd, args):
    from comfy_api import Comfy, StageTimeout, VramSampler, exec_seconds
    from m1_upsample import upsample_graph
    char, pipe = load("luna")
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    keys = upsample_keys(cfg, "full")
    todo = {k: j for k, j in keys.items() if k not in done}
    bad = [k for k, j in todo.items() if j.get("upsample_tag") != "jaw"]
    if bad:
        sys.exit(f"缺少 CUR／RA 的擴寫文字（應由 prepare 從 v0 複製，不重新擴寫）：{bad}")
    print(f"RAJ 擴寫：共 {sum(1 for j in keys.values() if j.get('upsample_tag'))} 項，待做 {len(todo)}")
    if not todo:
        return
    ucfg = {"upsampler": char["models"]["upsampler"]}   # v0 同一個 upsampler 設定
    names = cfg["references"]["upload_names"]
    comfy = Comfy(cfg["comfy_url"], cfg["poll_interval"])
    for r in ("ref1", "ref2"):
        p, n = ref_items(cfg)[r]
        comfy.upload_image(p, n)
    baseline = comfy.free()
    sampler = VramSampler(cfg["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    try:
        for n, (key, j) in enumerate(todo.items(), 1):
            t0 = time.perf_counter()
            entry = comfy.run(upsample_graph(ucfg, j["instruction"], [names[r] for r in j["refs"]]),
                              cfg["timeouts"]["upsample"])
            text = entry["outputs"]["7"]["text"][0]
            done[key] = {"instruction_id": j["instruction_id"], "refs": j["refs"], "tag": j["upsample_tag"],
                         "instruction": j["instruction"], "upsampled": text, "words": len(text.split()),
                         "wall_seconds": round(time.perf_counter() - t0, 1), "exec_seconds": exec_seconds(entry),
                         "prompt_id": entry["prompt_id"], "created_at": now_iso()}
            write_json(out_path, done)
            print(f"[{n}/{len(todo)}] {key}  {done[key]['wall_seconds']}s  {done[key]['words']} 字", flush=True)
    except StageTimeout as e:
        sampler.stop()
        comfy.free()
        sys.exit(f"[upsampler] {e}；已完成的擴寫已存檔")
    peak = sampler.stop()
    after = comfy.free()
    summary = read_json(rd / "logs" / "upsample_summary.json", [])
    summary.append({"items": len(todo), "seconds": round(time.perf_counter() - t_all, 1),
                    "vram_baseline_mib": baseline, "vram_peak_mib": peak, "vram_after_free_mib": after,
                    "ram_peak_mib": sampler.ram_peak, "finished_at": now_iso()})
    write_json(rd / "logs" / "upsample_summary.json", summary)
    print(f"RAJ 擴寫完成：{len(todo)} 項，{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB")


def do_dry_run(cfg, rd, args):
    from m1_generate import GRAPH, prompt_for
    char, _ = load("luna")
    upsampled = read_json(rd / "plan" / "upsampled.json", {})
    names = cfg["references"]["upload_names"]
    rot = cfg["ref_rotation"]["front_ref"]
    problems = []
    # 模型、取樣、解析度與 luna.yaml 相同
    lm, lg, m = char["models"]["generation"], char["generation"], cfg["models"]["flux3"]
    same = {"unet": m["unet"] == lm["unet"], "text_encoder": m["text_encoder"] == lm["text_encoder"],
            "vae": m["vae"] == lm["vae"], "clip_type": m["clip_type"] == lm["clip_type"],
            **{k: m[k] == lg[k] for k in ("steps", "cfg", "sampler", "scheduler")},
            "width": cfg["width"] == lg["width"], "height": cfg["height"] == lg["height"]}
    if not all(same.values()):
        problems.append(f"模型／取樣與 luna.yaml 不同：{[k for k, v in same.items() if not v]}")
    if cfg["conditions"]["RAJ"]["instruction_append"] != cfg["jaw_text"]:
        problems.append("RAJ instruction_append 與 jaw_text 不同")
    # 正面參考圖沒有變動
    rec = read_json(rd / "plan" / "source.json", {}).get("reference_sha256", {})
    now = {r: sha256(p) for r, (p, _) in ref_items(cfg).items()}
    if not rec or rec != now:
        problems.append("參考圖 SHA-256 與 prepare 記錄不同（或尚未 prepare）")
    # 輪流表：每個位置都有、每張正面參考圖用的次數
    slots = [f"{i['id']}_s{k}" for i in cfg["instructions"] for k in cfg["scales"]["full"]["seed_index"]]
    if sorted(rot) != sorted(slots) or set(rot.values()) - set(cfg["references"]["front_refs"]):
        problems.append("ref_rotation 與題目／正面參考圖不符")
    by_slot = {}
    for j in jobs(cfg, args.scale):
        prompt = prompt_for(j, upsampled)
        g = GRAPH[j["model"]](cfg, prompt, [names[r] for r in j["refs"]], j["seed"], f"dry/{j['image_id']}")
        wired = [g[v[0]]["inputs"]["image"] for k, v in sorted(g["7"]["inputs"].items()) if k.startswith("images.image")]
        slot = f"{j['instruction_id']}_s{j['seed_index']}"
        want_refs = ["ref1", "ref2"] if j["condition"] == "CUR" else ["ref1", rot[slot]]
        shared = upsampled[shared_key(j["instruction_id"])]["upsampled"]
        ok = {"refs": j["refs"] == want_refs and wired == [names[r] for r in want_refs],
              "seed": j["seed"] == next(i for i in cfg["instructions"] if i["id"] == j["instruction_id"])["seeds"][j["seed_index"]],
              "size": g["8"]["inputs"]["width"] == lg["width"] and g["8"]["inputs"]["height"] == lg["height"],
              "text_node": g["4"]["inputs"]["text"] == prompt}
        if j["condition"] in ("CUR", "RA"):
            ok["prompt"] = prompt == shared
        else:
            u = upsampled.get(upsample_key(j), {})
            ok["prompt"] = (prompt == u.get("upsampled") and prompt != shared
                            and u.get("instruction") == j["instruction"]
                            and j["instruction"].endswith(" " + cfg["jaw_text"])
                            and u.get("refs") == ["ref1", "ref2"])
        by_slot.setdefault(slot, {})[j["condition"]] = (front_of(j, cfg), j["seed"])
        print(f"{j['image_id']}：ReferenceMultiLatent ← {wired}；正面參考圖 {front_of(j, cfg)}；seed {j['seed']}；"
              f"{'共用擴寫' if j['condition'] != 'RAJ' else 'RAJ 擴寫'} → "
              f"{'正確' if all(ok.values()) else '不符 ' + str([k for k, v in ok.items() if not v])}")
        if not all(ok.values()):
            problems.append(j["image_id"])
    for slot, d in by_slot.items():   # RA、RAJ 同題同 seed 用同一張；三個條件同 seed
        if "RA" in d and "RAJ" in d and d["RA"] != d["RAJ"]:
            problems.append(f"{slot}：RA、RAJ 的正面參考圖或 seed 不同")
        if len({v[1] for v in d.values()}) > 1:
            problems.append(f"{slot}：條件之間 seed 不同")
    uses = Counter(rot.values())
    print(f"正面參考圖使用次數（每個條件）：{dict(uses)}")
    write_json(rd / "logs" / f"dry_run_{args.scale}.json", {"scale": args.scale, "problems": problems,
                                                            "model_check": same, "rotation_uses": dict(uses),
                                                            "checked_at": now_iso()})
    if problems:
        sys.exit(f"dry-run 不符：{problems}；停止")


# ---- score ----

def do_score(cfg, rd, args):
    from scoring import ClipImageScorer, FaceScorer
    from s3_gate import evaluate
    import v0_review as vr
    char, pipe = load("luna")
    sc_cfg = cfg["scoring"]
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    if not gen:
        sys.exit("plan\\generation.jsonl 沒有紀錄")
    stage0 = read_json(Path(cfg["source_run"]) / "eval" / "stage0.json", None)
    min_age = stage0["age_min"]["measured"]
    primary = char["references"]["primary_reference"]
    ref_age = stage0["references"][primary]["est_age"]
    flag_years = char["thresholds"]["age"]["overage_flag_years"]
    rl = char["thresholds"]["ref2_lean"]
    ins = {i["id"]: i for i in cfg["instructions"]}
    scorer = FaceScorer(char, pipe)
    clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"],
                            "scene_prompts": char["scene_prompts"]})
    shaper = vr.Shaper(pipe)
    items = ref_items(cfg)
    fronts = cfg["references"]["front_refs"]
    fr = {}
    for r in fronts:
        s = scorer.score(items[r][0])
        fr[r] = {"emb": s["embedding"], "yaw": s["face"]["yaw"], "sim_ref1": s["sim"][primary],
                 "est_age": s["face"]["age"], "shape": shaper.measure(items[r][0])}
    ref_shape = {r: shaper.measure(items[r][0]) for r in ("ref1", "ref2")}
    cc = sc_cfg["front_ref_copy_flag"]
    wm, cm = sc_cfg["shape_width_metric"], sc_cfg["shape_chin_metric"]
    rows = {}
    for iid, g in sorted(gen.items()):
        it = ins[g["instruction_id"]]
        gg = {"angle": "front", "facing": None, "scene": it["scene"],
              "references": [cfg["references"].get(r, r) for r in g["refs"]]}
        sc = scorer.score(g["file"])
        scene, _ = clip.score(g["file"], it["scene"])
        ev = evaluate(gg, sc, scene, char, pipe, scorer, min_age)
        m = sc["face"] or {}
        sims = sc.get("sim", {})
        used = next((r for r in g["refs"] if r in fronts), None)
        row = {"image_id": iid, "condition": g["condition"], "refs": g["refs"], "front_ref": used,
               "instruction_id": g["instruction_id"], "framing": it["framing"],
               "seed_index": g["seed_index"], "seed": g["seed"], "file": g["file"], "face": bool(m),
               "bbox": m.get("bbox"), "n_faces": sc["n_faces"], "sim_ref1": sims.get(primary),
               "sim_ref2": sims.get(rl["ref"]), "anchor_similarity": sc.get("anchor_similarity"),
               "head_yaw": m.get("yaw"), "head_pitch": m.get("pitch"), "est_age": m.get("age"), "blur": m.get("blur"),
               "face_size": m.get("face_size"),
               "reasons": ev["reasons"], "angle_ok": ev.get("angle_ok"), "measured_class": ev.get("measured_class"),
               "ref2_lean_d": ev.get("ref2_lean_d"), "ref2_lean": "ref2_lean" in ev["reasons"],
               "copy_flags": ev.get("copy_flags"), "pose_copy": ev.get("pose_copy"),
               "scene_check": scene, "scene_ok": "scene_mismatch" not in ev["reasons"]}
        if m:
            e = sc["embedding"]
            row["sim_front_refs"] = {r: round(float(e @ fr[r]["emb"]), 4) for r in fronts}
            row["yaw_abs_below"] = abs(m["yaw"]) < sc_cfg["yaw_abs_below"]
            if used:
                d = round(m["yaw"] - fr[used]["yaw"], 1)
                s_used = row["sim_front_refs"][used]
                row["front_ref_copy_flag"] = {"ref": used, "sim": s_used, "d_yaw": d,
                                              "flag": bool(s_used > cc["sim_min"] and abs(d) < cc["yaw_delta_max"])}
            sh = shaper.measure(g["file"])
            row["shape"] = sh["img2d"] if sh else None
        row["gate_pass"] = bool(m) and not ev["reasons"]
        rows[iid] = row
        print(f"{iid}: Ref1 {row['sim_ref1']} 正面參考圖 {used} {(row.get('sim_front_refs') or {}).get(used)} "
              f"yaw {row['head_yaw']} 年齡 {row['est_age']} 臉寬／臉長 {(row.get('shape') or {}).get(wm)} "
              f"通過 {row['gate_pass']} {row['reasons']}", flush=True)

    def agg(rs):
        det = [r for r in rs if r["face"]]
        ages = [r["est_age"] for r in det]
        shp = [r["shape"] for r in det if r.get("shape")]
        return {"n": len(rs), "faces": len(det),
                "sim_ref1_mean": mean(r["sim_ref1"] for r in det), "sim_ref2_mean": mean(r["sim_ref2"] for r in det),
                "anchor_mean": mean(r["anchor_similarity"] for r in det),
                "sim_used_front_ref_mean": mean(r["sim_front_refs"][r["front_ref"]] for r in det if r["front_ref"]),
                "sim_front_refs_mean": {f: mean(r["sim_front_refs"][f] for r in det) for f in fronts},
                "front_ref_copy_flags": sum(bool((r.get("front_ref_copy_flag") or {}).get("flag")) for r in rs),
                "ref2_lean_rate": rate(rs, lambda r: r["ref2_lean"]),
                "ref2_lean_d_mean": mean(r["ref2_lean_d"] for r in det),
                "yaw_abs_below_rate": rate(rs, lambda r: r.get("yaw_abs_below")),
                "yaw_abs_mean": mean(abs(r["head_yaw"]) for r in det),
                "angle_ok_rate": rate(rs, lambda r: r["angle_ok"]),
                "gate_pass_rate": rate(rs, lambda r: r["gate_pass"]),
                "identity_pass_rate": rate(rs, lambda r: r["face"] and "low_similarity" not in r["reasons"]),
                "scene_ok_rate": rate(rs, lambda r: r["scene_ok"]),
                "blur_mean": mean(r["blur"] for r in det),
                "shape_mean": {k: mean(s[k] for s in shp) for k in vr.METRICS} if shp else None,
                "age": {"mean": round(st.mean(ages), 1), "min": min(ages), "max": max(ages),
                        "below_24": sum(a < 24 for a in ages),
                        "overage_flag": st.mean(ages) - ref_age >= flag_years} if ages else None,
                "reasons": dict(Counter(x for r in rs for x in r["reasons"]))}
    conds = list(dict.fromkeys(g["condition"] for g in gen.values()))
    summary = {c: {**agg([r for r in rows.values() if r["condition"] == c]),
                   "by_framing": {f: agg([r for r in rows.values() if r["condition"] == c and r["framing"] == f])
                                  for f in sorted({r["framing"] for r in rows.values() if r["condition"] == c})}}
               for c in cfg["conditions"] if c in conds}
    # RA、RAJ 依使用的正面參考圖分組（只供之後挑參考圖參考，不用於判定）
    by_ref = {c: {f: agg(rs) for f in fronts
                  if (rs := [r for r in rows.values() if r["condition"] == c and r["front_ref"] == f])}
              for c in ("RA", "RAJ") if c in conds}
    c_new = c_drive_new(rd)
    out = {"scored_at": now_iso(), "ref1_age": ref_age, "min_age": min_age, "summary": summary,
           "by_front_ref": by_ref, "images": rows, "ref1_bbox": scorer.refs[primary]["metrics"]["bbox"],
           "front_refs": {r: {k: v for k, v in d.items() if k != "emb"} for r, d in fr.items()},
           "ref_shape": ref_shape, "shape_metrics": {"width": wm, "chin": cm, "space": "img2d"},
           "generate_summary": read_json(rd / "logs" / "generate_summary.json", []), "c_drive_new_images": c_new}
    write_json(rd / "eval" / "scores.json", out)
    write_report(rd, out, cfg)
    print(json.dumps({c: {k: v for k, v in s.items() if k not in ("by_framing", "reasons")} for c, s in summary.items()},
                     ensure_ascii=False, indent=1))
    if c_new:
        sys.exit(f"C 槽有新圖片：{c_new}")


def write_report(rd, out, cfg):
    e = html.escape
    wm, cm = out["shape_metrics"]["width"], out["shape_metrics"]["chin"]
    cols = [("sim_ref1_mean", "Ref1"), ("sim_ref2_mean", "Ref2"), ("sim_used_front_ref_mean", "對使用的正面參考圖"),
            ("front_ref_copy_flags", "照抄旗標"), ("ref2_lean_rate", "ref2_lean"),
            ("yaw_abs_below_rate", "|yaw|<10°"), ("angle_ok_rate", "角度正確"), ("gate_pass_rate", "品質關卡通過")]

    def line(name, s):
        a, sh = s["age"] or {}, s["shape_mean"] or {}
        return (f"<tr><td>{e(name)}</td><td>{s['n']}／{s['faces']}</td>" + "".join(f"<td>{s[k]}</td>" for k, _ in cols)
                + f"<td>{a.get('mean')}（{a.get('min')}–{a.get('max')}）</td><td>{sh.get(wm)}</td><td>{sh.get(cm)}</td></tr>")
    head = (f"<tr><th></th><th>張數／臉</th>{''.join(f'<th>{e(t)}</th>' for _, t in cols)}"
            f"<th>年齡</th><th>臉寬／臉長</th><th>下巴角度</th></tr>")
    body = "".join(line(c, s) for c, s in out["summary"].items())
    byref = "".join(line(f"{c}｜{f}", s) for c, d in out["by_front_ref"].items() for f, s in d.items())
    refs = "".join(f"<tr><td>{e(r)}</td><td>{(m or {}).get('yaw')}</td><td>{(m or {}).get('img2d', {}).get(wm)}</td>"
                   f"<td>{(m or {}).get('img2d', {}).get(cm)}</td></tr>"
                   for r, m in [*out["ref_shape"].items(), *((r, d["shape"]) for r, d in out["front_refs"].items())])
    grid = ""
    for ins in cfg["instructions"]:
        for k in (0, 1):
            cells = ""
            for c in cfg["conditions"]:
                r = out["images"].get(f"{c}_{ins['id']}_s{k}")
                if not r:
                    continue
                cells += (f"<td><img src='{e(Path(r['file']).as_uri())}' width='220'><br><b>{e(c)}</b> "
                          f"{e(r['front_ref'] or '')}<br>Ref1 {r['sim_ref1']}｜yaw {r['head_yaw']}｜年齡 {r['est_age']}｜"
                          f"寬／長 {(r.get('shape') or {}).get(wm)}<br>"
                          f"{'通過' if r['gate_pass'] else e(','.join(r['reasons']))}</td>")
            if cells:
                grid += f"<h3>{e(ins['id'])} seed {ins['seeds'][k]}（{e(ins['framing'])}、{e(ins['scene'])}、{e(ins['expression'])}）</h3><table><tr>{cells}</tr></table>"
    page = f"""<!doctype html><meta charset="utf-8"><title>v01_front {e(rd.name)}</title>
<style>body{{font-family:sans-serif;margin:16px}}td{{vertical-align:top;padding:6px}}.b td,.b th{{border:1px solid #ccc;padding:4px 8px}}</style>
<h1>v01_front {e(rd.name)}</h1><p>{e(out['scored_at'])}；Ref1 估計年齡 {out['ref1_age']}；臉型 = {e(wm)}、{e(cm)}（影像平面）</p>
<table class='b' style='border-collapse:collapse'>{head}{body}</table>
<h2>RA、RAJ 依正面參考圖分組（只供參考，不用於判定）</h2>
<table class='b' style='border-collapse:collapse'>{head}{byref}</table>
<h2>參考圖臉型</h2><table class='b' style='border-collapse:collapse'><tr><th></th><th>yaw</th><th>臉寬／臉長</th><th>下巴角度</th></tr>{refs}</table>
{grid}"""
    (rd / "eval" / "report.html").write_text(page, encoding="utf-8")


# ---- 冒煙檢查 ----

def do_check_smoke(cfg, rd, args):
    scores = read_json(rd / "eval" / "scores.json", None)
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    up = read_json(rd / "plan" / "upsampled.json", {})
    smoke = jobs(cfg, "smoke")
    checks = {"no_errors": {"ok": all(j["image_id"] in gen and Path(gen[j["image_id"]]["file"]).exists() for j in smoke),
                            "images": [j["image_id"] for j in smoke]}}
    dr = read_json(rd / "logs" / "dry_run_smoke.json", None)
    rec_ok = {j["image_id"]: (gen.get(j["image_id"], {}).get("refs") == j["refs"]
                              and gen.get(j["image_id"], {}).get("upsample_refs") == ["ref1", "ref2"]
                              and gen.get(j["image_id"], {}).get("prompt") == up.get(upsample_key(j), {}).get("upsampled"))
              for j in smoke}
    up_dir = Path(cfg["references"]["comfy_input_dir"])
    sha = {r: {"source": sha256(p), "uploaded": sha256(up_dir / n) if (up_dir / n).exists() else None}
           for r, (p, n) in ref_items(cfg).items()}
    checks["references_ok"] = {"ok": bool(dr) and not dr["problems"] and all(rec_ok.values())
                               and all(v["source"] == v["uploaded"] for v in sha.values()),
                               "dry_run_problems": dr and dr["problems"], "generation_records": rec_ok,
                               "upload_sha256": sha}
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
            fref = cfg["ref_rotation"]["front_ref"][f"{ins['id']}_s{k}"]
            canvas.save(od / f"{ins['id']}_s{k}_{'_'.join(conds)}_{fref}.png")
            n += 1
    print(f"並排圖 {n} 張 → {od}（左到右：{'｜'.join(conds)}；檔名最後是 RA、RAJ 用的正面參考圖）")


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
        key[bid] = {k: r[k] for k in ("image_id", "condition", "front_ref", "instruction_id", "seed", "file", "sim_ref1")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    m1b.face_crop(ref_items(cfg)["ref1"][0], scores["ref1_bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "order": list(key),
                          "key": key})
    page = m1b.PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", f"v01_front_{rd.name}")
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張）")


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
           "by_condition": {c: blind_rate([r for r in rows if r["condition"] == c]) for c in cfg["conditions"]},
           "by_front_ref": {c: {f: blind_rate(rs) for f in cfg["references"]["front_refs"]
                                if (rs := [r for r in rows if r["condition"] == c and r["front_ref"] == f])}
                            for c in ("RA", "RAJ")},
           "images": {r["image_id"]: {k: r[k] for k in ("blind_id", "label", "note", "condition", "front_ref")}
                      for r in rows}}
    write_json(rd / "eval" / "blind_summary.json", out)
    print(json.dumps({k: out[k] for k in ("by_condition", "by_front_ref")}, ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_decide(cfg, rd, args):
    dec = cfg["decision"]
    scores = read_json(rd / "eval" / "scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not scores or not blind or blind["unlabeled"]:
        sys.exit("缺少 scores.json／blind_summary.json，或盲測未標完")
    base = dec["baseline"]
    by, sm = blind["by_condition"], scores["summary"]
    wm = cfg["scoring"]["shape_width_metric"]
    res = {}
    for c in dec["candidates"]:
        gain = round(by[c]["yes_rate"] - by[base]["yes_rate"], 4)
        a = sm[c]["age"]
        checks = {"blind_yes_gain": {"value": gain, "min": dec["min_blind_yes_gain_pp"],
                                     "ok": gain >= dec["min_blind_yes_gain_pp"]},
                  "yaw_abs_below_rate": {"value": sm[c]["yaw_abs_below_rate"], "min": dec["min_yaw_abs_below_rate"],
                                         "ok": sm[c]["yaw_abs_below_rate"] >= dec["min_yaw_abs_below_rate"]},
                  "age_mean": {"value": a["mean"], "max": dec["max_age_mean"], "ok": a["mean"] <= dec["max_age_mean"]},
                  "no_age_below_floor": {"value": a["min"], "floor": dec["min_age_floor"],
                                         "ok": a["min"] >= dec["min_age_floor"]}}
        res[c] = {"checks": checks, "ok": all(x["ok"] for x in checks.values()), "blind_yes_rate": by[c]["yes_rate"],
                  "width_mean": sm[c]["shape_mean"][wm], "age_mean": a["mean"]}
    passing = [c for c in dec["candidates"] if res[c]["ok"]]
    if not passing:
        choice, why = base, "RA、RAJ 都不成立 → v0.1 正面題維持 CUR（正面問題留到下一版）"
    elif len(passing) == 1:
        choice, why = passing[0], f"只有 {passing[0]} 成立"
    else:
        x, y = passing
        d = abs(res[x]["blind_yes_rate"] - res[y]["blind_yes_rate"])
        if d >= dec["tie_below_pp"]:
            choice = max(passing, key=lambda c: res[c]["blind_yes_rate"])
            why = f"兩者都成立，盲測「是」差 {d:.4f} ≥ {dec['tie_below_pp']} → 選較高者"
        elif res[x]["width_mean"] == res[y]["width_mean"]:
            hi = [c for c in passing if res[c]["blind_yes_rate"] == max(res[p]["blind_yes_rate"] for p in passing)]
            choice = hi[0] if len(hi) == 1 else "RA"
            why = f"兩者都成立，差 {d:.4f} < {dec['tie_below_pp']}，臉寬／臉長相同 → {choice}"
        else:
            thin, other = sorted(passing, key=lambda c: res[c]["width_mean"])
            if res[thin]["age_mean"] <= res[other]["age_mean"]:
                choice = thin
                why = f"兩者都成立，差 {d:.4f} < {dec['tie_below_pp']} → 臉寬／臉長較小且平均年齡不高於另一者：{thin}"
            else:
                choice = other
                why = f"兩者都成立，差 {d:.4f} < {dec['tie_below_pp']}；較瘦的 {thin} 平均年齡較高 → {other}"
    out = {"decided_at": now_iso(), "rules": dec, "baseline_blind_yes_rate": by[base]["yes_rate"],
           "candidates": res, "result": choice, "reason": why}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def do_blind_tables(cfg, rd, args):
    """判定後的比較表（Jacky 2026-10-26；只記錄，不影響判定）→ eval\\blind_tables.json。
    備註分類同 v0_review.py（old、same、ref2）。"""
    import numpy as np
    import v0_review as vr
    scores = read_json(rd / "eval" / "scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not scores or not blind or blind["unlabeled"]:
        sys.exit("缺少 scores.json／blind_summary.json，或盲測未標完")
    wm, cm = cfg["scoring"]["shape_width_metric"], cfg["scoring"]["shape_chin_metric"]
    rows = []
    for iid, s in scores["images"].items():
        b = blind["images"][iid]
        rows.append({"image_id": iid, "condition": s["condition"], "front_ref": s["front_ref"], "label": b["label"],
                     **vr.note_set(b["note"]), "age": s["est_age"], "sim_ref1": s["sim_ref1"],
                     "width": (s.get("shape") or {}).get(wm), "chin": (s.get("shape") or {}).get(cm)})

    def tab(rs):
        n = len(rs)
        f = lambda k: sum(r["label"] == k for r in rs)  # noqa: E731
        out = {"n": n, "yes": f("yes"), "no": f("no"), "unsure": f("unsure"),
               "same": sum(r["same"] for r in rs), "old": sum(r["old"] for r in rs), "ref2": sum(r["ref2"] for r in rs)}
        for k in ("yes", "no", "unsure", "same", "old", "ref2"):
            out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
        ages = [r["age"] for r in rs]
        out["age_mean"] = round(st.mean(ages), 1) if ages else None
        for grp, sel in (("old", [r for r in rs if r["old"]]), ("not_old", [r for r in rs if not r["old"]])):
            out[f"age_mean_{grp}"] = round(st.mean(r["age"] for r in sel), 1) if sel else None
        for grp, sel in (("yes", [r for r in rs if r["label"] == "yes"]), ("not_yes", [r for r in rs if r["label"] != "yes"])):
            out[f"width_mean_{grp}"] = mean(r["width"] for r in sel)
            out[f"chin_mean_{grp}"] = mean(r["chin"] for r in sel)
        out["width_mean"], out["chin_mean"] = mean(r["width"] for r in rs), mean(r["chin"] for r in rs)
        return out

    def corr(x, y):
        x, y = np.array(x, float), np.array(y, float)
        return round(float(np.corrcoef(x, y)[0, 1]), 3) if len(x) > 2 and x.std() and y.std() else None
    conds = list(cfg["conditions"])
    out = {"made_at": now_iso(), "note_sets": {"old": sorted(vr.OLD), "same": sorted(vr.SAME), "ref2": sorted(vr.REF2)},
           "by_condition": {c: tab([r for r in rows if r["condition"] == c]) for c in conds},
           "by_front_ref": {f: tab([r for r in rows if r["front_ref"] == f]) for f in cfg["references"]["front_refs"]},
           "by_condition_front_ref": {c: {f: tab([r for r in rows if r["condition"] == c and r["front_ref"] == f])
                                          for f in cfg["references"]["front_refs"]} for c in ("RA", "RAJ")},
           # 全部 48 張的相關（點二列）：估計年齡 vs old 備註；臉寬／臉長、下巴角度 vs 盲測「是」
           "corr_all": {"age_vs_old": corr([r["age"] for r in rows], [r["old"] for r in rows]),
                        "width_vs_yes": corr([r["width"] for r in rows], [r["label"] == "yes" for r in rows]),
                        "chin_vs_yes": corr([r["chin"] for r in rows], [r["label"] == "yes" for r in rows]),
                        "sim_ref1_vs_yes": corr([r["sim_ref1"] for r in rows], [r["label"] == "yes" for r in rows])},
           "images": sorted(rows, key=lambda r: r["image_id"])}
    write_json(rd / "eval" / "blind_tables.json", out)
    print(json.dumps({k: out[k] for k in ("by_condition", "by_front_ref", "by_condition_front_ref", "corr_all")},
                     ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preflight", "prepare", "upsample", "dry-run", "score", "check-smoke", "compare",
                                     "blind-build", "blind-serve", "blind-merge", "decide", "blind-tables"])
    ap.add_argument("--run", help="預設為設定檔的 run")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run or cfg["run"])
    {"preflight": do_preflight, "prepare": do_prepare, "upsample": do_upsample, "dry-run": do_dry_run,
     "score": do_score, "check-smoke": do_check_smoke, "compare": do_compare, "blind-build": do_blind_build,
     "blind-serve": do_blind_serve, "blind-merge": do_blind_merge, "decide": do_decide,
     "blind-tables": do_blind_tables}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
