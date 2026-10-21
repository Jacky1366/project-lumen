"""階段 6：評估與報告（固定測試 prompt、不掛參考圖；同時產生不掛 LoRA 的對照）。

- generate（comfy 環境；ComfyUI 需已啟動，由 scripts\\run_stage6.ps1 執行）：
  LoRA 複製到 ComfyUI 的 loras\\lumen\\（不移動 lora\\ 的原檔）→ 每個測試 prompt 各生成「掛 LoRA」與「不掛 LoRA」
  各 1 張（同 seed）→ eval\\lora_test\\
  測試 prompt 不經 upsampler（與標註同格式，固定不變）
- score（qc 環境，CPU）：ArcFace 對 Ref1／錨點相似度、角度、估計年齡、CLIP 場景（訓練場景才比對）、
  死背率（與訓練圖的最高相似度 > copy_flag.sim_min 的比例）→ eval\\stage6.json、eval\\report.html
- LoRA 載入檢查：ComfyUI log 出現「lora key not loaded」或掛／不掛 LoRA 的圖完全相同 → 停止回報

用法：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe -X utf8 scripts\\lumen\\s6_eval.py generate --run 20261020_smoke002
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s6_eval.py score --run 20261020_smoke002
"""
import argparse
import hashlib
import html
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, add_common_args, append_jsonl, images_on_c_drive, load, mark_done, now_iso,  # noqa: E402
                    preflight, read_json, read_jsonl, require_done, run_dir, templates, write_json)
from captions import describe  # noqa: E402


def test_prompts(char, pipe, scale):
    tpl = templates(pipe)
    items = yaml.safe_load((APP_DIR / pipe["test_prompts_file"]).read_text(encoding="utf-8"))[scale]
    for p in items:
        p["text"] = describe(char, tpl, p["angle_class"], p["facing"], p["framing"], p["outfit"], p["expression"],
                             p["makeup"], p.get("scene"), p["lighting"], scene_text=p.get("scene_text"))
    return items


def t2i_graph(gen, prompt, seed, prefix, lora=None, strength=1.0):
    """文字生圖（不掛參考圖）；lora=None 為不掛 LoRA 的對照。其他參數同生成（luna.yaml 的 generation）。"""
    model = ["1", 0]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gen["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": gen["text_encoder"], "type": gen["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gen["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "8": {"class_type": "EmptyFlux2LatentImage",
              "inputs": {"width": gen["width"], "height": gen["height"], "batch_size": 1}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}},
    }
    if lora:
        g["20"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": strength}}
        model = ["20", 0]
    g["9"] = {"class_type": "KSampler",
              "inputs": {"model": model, "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["8", 0],
                         "seed": seed, "steps": gen["steps"], "cfg": gen["cfg"], "sampler_name": gen["sampler"],
                         "scheduler": gen["scheduler"], "denoise": 1.0}}
    return g


def do_generate(char, pipe, rd, args):
    from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler
    require_done(rd, "stage5")
    ec = pipe["evaluation"]
    s5 = read_json(rd / "eval" / "stage5.json", {})
    src = Path(s5["lora_files"][-1])
    lora_rel = str(Path(ec["lora_subdir"]) / src.name)  # ComfyUI 清單用作業系統的路徑分隔符（Windows 為 \）
    dst = Path(ec["comfy_loras_dir"]) / ec["lora_subdir"] / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    out_dir = rd / "eval" / "lora_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "generation.jsonl"
    done = {r["image_id"] for r in read_jsonl(log_path) if r["status"] == "ok"}
    items = []
    for p in test_prompts(char, pipe, args.scale):
        for with_lora in (True, False):
            items.append({**p, "with_lora": with_lora, "image_id": f"{p['id']}_{'lora' if with_lora else 'base'}"})
    todo = [i for i in items if i["image_id"] not in done]
    print(f"評估圖：共 {len(items)} 張，待做 {len(todo)}；LoRA {lora_rel}")
    if not todo:
        return
    preflight(pipe)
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
        prefix = pipe["comfy"]["output_prefix"].format(character=args.character, run=rd.name) + f"/eval/{it['image_id']}"
        graph = t2i_graph(gen, it["text"], ec["seed"], prefix, lora_rel if it["with_lora"] else None,
                          ec["lora_strength"])
        rec = {"image_id": it["image_id"], "prompt_id": it["id"], "with_lora": it["with_lora"], "prompt": it["text"],
               "seed": ec["seed"], "lora": lora_rel if it["with_lora"] else None,
               "lora_strength": ec["lora_strength"] if it["with_lora"] else None,
               "file": str(out_dir / f"{it['image_id']}.png")}
        try:
            entry = comfy.run(graph, pipe["timeouts"]["generate"])
            images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
            comfy.fetch_image(images[0], rec["file"])
            rec["status"] = "ok"
        except (ComfyError, StageTimeout) as e:
            rec.update({"status": "failed", "error": str(e)[:2000]})
            failed.append(it["image_id"])
        rec.update({"wall_seconds": round(time.perf_counter() - t0, 1), "created_at": now_iso()})
        append_jsonl(log_path, rec)
        print(f"[{n}/{len(todo)}] {it['image_id']} {rec['status']} {rec['wall_seconds']}s")
    peak = sampler.stop()
    comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    write_json(out_dir / "generate_summary.json", {
        "images": len(todo), "failed": failed, "seconds": round(time.perf_counter() - t_all, 1),
        "vram_peak_mib": peak, "ram_peak_mib": sampler.ram_peak, "c_drive_new_images": new_c,
        "lora_source": str(src), "lora_comfy_copy": str(dst), "finished_at": now_iso()})
    print(f"VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB；C 槽新圖片：{new_c or '無'}")
    if failed or new_c:
        sys.exit(f"評估圖生成有問題：失敗 {failed}，C 槽新圖片 {new_c}")


def lora_load_problems(rd):
    """ComfyUI log 中的 LoRA 載入警告（start_comfy 的輸出寫在 logs\\comfy_eval.*.log）。"""
    hits = []
    for p in (rd / "logs").glob("comfy_eval.*.log"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "lora key not loaded" in line.lower() or "error loading lora" in line.lower():
                hits.append(line.strip())
    return hits


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def do_score(char, pipe, rd, args):
    import numpy as np
    from scoring import ClipScorer, FaceScorer
    from s3_gate import class_by_yaw
    out_dir = rd / "eval" / "lora_test"
    recs = {r["image_id"]: r for r in read_jsonl(out_dir / "generation.jsonl") if r["status"] == "ok"}
    prompts = {p["id"]: p for p in test_prompts(char, pipe, args.scale)}
    problems = []
    if len(recs) != 2 * len(prompts):
        problems.append(f"評估圖不齊：{sorted(recs)}")
    warn = lora_load_problems(rd)
    if warn:
        problems.append(f"LoRA 載入警告 {len(warn)} 行，例如：{warn[0][:200]}")
    for pid in prompts:
        a, b = recs.get(f"{pid}_lora"), recs.get(f"{pid}_base")
        if a and b and file_hash(a["file"]) == file_hash(b["file"]):
            problems.append(f"{pid}：掛與不掛 LoRA 的圖完全相同（LoRA 可能沒有作用）")
    scorer = FaceScorer(char, pipe)
    clip = ClipScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"], "scene_prompts": char["scene_prompts"]})
    primary = char["references"]["primary_reference"]
    train_embs = {}
    for img in sorted((rd / "dataset").glob("*.png")):
        sc = scorer.score(img)
        if sc["embedding"] is not None:
            train_embs[img.stem] = sc["embedding"]
    sim_min = char["thresholds"]["copy_flag"]["sim_min"]
    rows = {}
    for iid, r in sorted(recs.items()):
        p = prompts[r["prompt_id"]]
        sc = scorer.score(r["file"])
        m = sc["face"] or {}
        row = {"image_id": iid, "prompt_id": r["prompt_id"], "with_lora": r["with_lora"], "prompt": r["prompt"],
               "file": r["file"], "n_faces": sc["n_faces"], "similarity": sc.get("sim", {}).get(primary),
               "anchor_similarity": sc.get("anchor_similarity"), "head_yaw": m.get("yaw"),
               "head_pitch": m.get("pitch"), "est_age": m.get("age"), "angle_target": p["angle_class"]}
        if m:
            row["measured_class"] = class_by_yaw(m["yaw"], pipe["scoring"]["threshold_class_by_yaw"])
            row["measured_facing"] = scorer.facing_of(m["yaw"]) if abs(m["yaw"]) >= 5 else None
            row["angle_ok"] = row["measured_class"] == p["angle_class"] and (
                p["facing"] is None or row["measured_facing"] == p["facing"])
            thr = char["thresholds"]["identity"][p["angle_class"]]
            row["identity_threshold"], row["identity_pass"] = thr, row["similarity"] >= thr
        if p.get("scene"):
            row["scene_check"] = clip(str(r["file"]), p["scene"])
        if sc["embedding"] is not None and train_embs:
            sims = {k: round(float(sc["embedding"] @ v), 4) for k, v in train_embs.items()}
            row["max_train_similarity"] = max(sims.values())
            row["memorized"] = row["max_train_similarity"] > sim_min
        rows[iid] = row
        print(f"{iid}: sim={row['similarity']} anchor={row['anchor_similarity']} yaw={row['head_yaw']} "
              f"角度={row.get('measured_class')}/{row.get('measured_facing')} 年齡={row['est_age']} "
              f"訓練圖最高={row.get('max_train_similarity')}")
    lora_rows = [r for r in rows.values() if r["with_lora"]]
    deltas = {pid: (round(rows[f"{pid}_lora"]["similarity"] - rows[f"{pid}_base"]["similarity"], 4)
                    if rows.get(f"{pid}_lora", {}).get("similarity") is not None
                    and rows.get(f"{pid}_base", {}).get("similarity") is not None else None) for pid in prompts}
    out = {"scored_at": now_iso(), "scale": args.scale, "images": rows, "similarity_delta_lora_minus_base": deltas,
           "leaderboard": sorted(({"image_id": r["image_id"], "similarity": r["similarity"]} for r in rows.values()
                                  if r["similarity"] is not None), key=lambda x: -x["similarity"]),
           "memorization_rate": (round(sum(bool(r.get("memorized")) for r in lora_rows) / len(lora_rows), 4)
                                 if lora_rows else None),
           "memorization_sim_min": sim_min, "lora_load_warnings": warn, "problems": problems,
           "generate_summary": read_json(out_dir / "generate_summary.json", {}),
           "note": "M2 冒煙只驗證管線接通，不判斷 LoRA 品質（1 張訓練圖、20 步）"}
    out["report"] = str(write_report(rd, out, prompts))
    if problems:
        write_json(rd / "eval" / "stage6.json", out)
        sys.exit("階段 6 有問題，停止：\n  " + "\n  ".join(problems))
    mark_done(rd, "stage6", out)
    print(f"階段 6 完成；報告 {out['report']}")


def write_report(rd, out, prompts):
    """eval\\report.html：縮圖總覽（每個 prompt 掛／不掛 LoRA 並排）、分數表、排行榜、死背率。"""
    e = html.escape
    cards = []
    for pid, p in prompts.items():
        cells = []
        for kind in ("lora", "base"):
            r = out["images"].get(f"{pid}_{kind}")
            if not r:
                cells.append("<td>（無）</td>")
                continue
            rel = Path(r["file"]).relative_to(rd / "eval").as_posix()
            cells.append(
                f"<td><img src='{e(rel)}' width='280'><br><b>{'掛 LoRA' if kind == 'lora' else '不掛 LoRA'}</b><br>"
                f"Ref1 相似度 {r['similarity']}｜錨點 {r['anchor_similarity']}<br>"
                f"yaw {r['head_yaw']}（{r.get('measured_class')}/{r.get('measured_facing')}；目標 {p['angle_class']}"
                f"{'/' + p['facing'] if p['facing'] else ''}）<br>估計年齡 {r['est_age']}｜訓練圖最高相似度 "
                f"{r.get('max_train_similarity')}</td>")
        cards.append(f"<h3>{e(pid)}（{e(p.get('note', ''))}）</h3><p><code>{e(p['text'])}</code></p>"
                     f"<table><tr>{''.join(cells)}</tr></table>")
    board = "".join(f"<tr><td>{i}</td><td>{e(x['image_id'])}</td><td>{x['similarity']}</td></tr>"
                    for i, x in enumerate(out["leaderboard"], 1))
    page = f"""<!doctype html><meta charset="utf-8"><title>{e(rd.name)} 評估報告</title>
<style>body{{font-family:sans-serif;margin:16px}}td{{vertical-align:top;padding:6px}}
table{{border-collapse:collapse}}.b td{{border:1px solid #ccc}}</style>
<h1>{e(rd.name)} 評估報告（階段 6）</h1><p>{e(out['note'])}；產生於 {e(out['scored_at'])}</p>
<p>LoRA 相似度變化（掛 − 不掛）：{e(str(out['similarity_delta_lora_minus_base']))}｜
死背率（掛 LoRA 的圖與訓練圖相似度 &gt; {out['memorization_sim_min']}）：{out['memorization_rate']}｜
LoRA 載入警告：{len(out['lora_load_warnings'])} 行</p>
{''.join(cards)}
<h2>排行榜（對 Ref1 相似度）</h2><table class="b"><tr><th>#</th><th>圖</th><th>相似度</th></tr>{board}</table>
"""
    path = rd / "eval" / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["generate", "score"])
    add_common_args(ap)
    ap.add_argument("--scale", default="smoke")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    {"generate": do_generate, "score": do_score}[args.mode](char, pipe, rd, args)


if __name__ == "__main__":
    main()
