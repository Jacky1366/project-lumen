"""階段 2：資料集生成（comfy 環境；ComfyUI 需已用 start_comfy.ps1 -SmartMemory 啟動）。

依規則 5 分兩步，中間由 run_stage2.ps1 重啟 ComfyUI（清掉 upsampler 留在 RAM 的權重，同 M1b）：
    upsample：upsampler 一次擴寫全部拍攝項目（各項目用自己的參考圖：朝右 ref1_flip＋Ref2，其他 Ref1＋Ref2）
              → plan\\upsampled.json
    generate：FLUX 3 Klein 連續生成 → candidates\\<組>\\<shot_item>.png、plan\\generation.jsonl
    summary ：彙整 → eval\\stage2.json（張數、秒數、VRAM／RAM 峰值、C 槽新圖片、依服裝的生成失敗數）

- 每張圖從原始參考圖（或規則 4 例外的衍生檔）出發；上傳後比對 ComfyUI input 的檔案 SHA-256
- 已完成的項目跳過（可中斷續跑）
- 單張失敗（ComfyUI 錯誤）記錄到 generation.jsonl 並繼續，最後以非 0 結束（停下來回報）
- 擴寫結果檢查服裝描述是否保留（outfit_kept），方便找出模型會修改的服裝

用法（一般由 scripts\\run_stage2.ps1 以獨立程序執行）：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe -X utf8 scripts\\lumen\\s2_generate.py upsample --run 20261021_smoke001
"""
import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SCRIPTS_DIR, add_common_args, append_jsonl, images_on_c_drive, load, mark_done,  # noqa: E402
                    now_iso, preflight, read_json, read_jsonl, ref_path, require_done, run_dir, sha256, upload_name,
                    write_json)

sys.path.insert(0, str(SCRIPTS_DIR))
from comfy_api import Comfy, ComfyError, StageTimeout, VramSampler, exec_seconds, ram_used_mib  # noqa: E402

STOPWORDS = {"with", "over", "and", "a", "an", "the", "of"}


def outfit_kept(outfit, text):
    """服裝描述的每個實詞都出現在擴寫結果中（大小寫不分；連字號詞拆開比對）。"""
    words = [w for w in re.split(r"[\s\-]+", outfit.lower()) if w and w not in STOPWORDS]
    t = text.lower()
    missing = [w for w in words if w not in t]
    return not missing, missing


def shot_refs(char, s):
    """該項目擴寫與生成用的參考圖（階段 1 記錄；M2 的拍攝清單沒有此欄 = Ref1＋Ref2）。"""
    return s.get("references") or list(char["references"]["generation_references"])


def comfy_session(char, pipe, character, shots):
    """上傳本批項目用到的參考圖（唯讀讀取原圖／衍生檔），並確認 ComfyUI input 裡的檔案 SHA-256 與來源相同。
    回傳 (comfy, {參考圖檔名: 上傳名稱})。"""
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    needed = list(dict.fromkeys(r for s in shots for r in shot_refs(char, s)))
    names = {r: upload_name(pipe, character, r) for r in needed}
    for r, n in names.items():
        src = ref_path(char, r)
        comfy.upload_image(src, n)
        uploaded = Path(pipe["comfy"]["input_dir"]) / n
        if not uploaded.exists() or sha256(uploaded) != sha256(src):
            sys.exit(f"上傳到 ComfyUI 的 {n} 與 {src} 的 SHA-256 不同，停止")
    print(f"參考圖已上傳並比對 SHA-256：{names}")
    return comfy, names


def do_upsample(char, pipe, rd, args):
    from m1_upsample import upsample_graph
    shots = read_json(rd / "plan" / "shot_list.json", [])
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    todo = [s for s in shots if s["shot_item"] not in done]
    print(f"擴寫：共 {len(shots)} 項，已完成 {len(shots) - len(todo)}，待做 {len(todo)}")
    if not todo:
        return
    preflight(pipe)
    comfy, names = comfy_session(char, pipe, args.character, todo)
    cfg = {"upsampler": char["models"]["upsampler"]}
    baseline = comfy.free()
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    try:
        for n, s in enumerate(todo, 1):
            t0 = time.perf_counter()
            refs = shot_refs(char, s)
            entry = comfy.run(upsample_graph(cfg, s["instruction"], [names[r] for r in refs]),
                              pipe["timeouts"]["upsample"])
            text = entry["outputs"]["7"]["text"][0]
            kept, missing = outfit_kept(s["outfit"], text)
            done[s["shot_item"]] = {"instruction": s["instruction"], "references": refs,
                                    "upsampled": text, "words": len(text.split()),
                                    "outfit": s["outfit"], "outfit_kept": kept, "outfit_missing_words": missing,
                                    "wall_seconds": round(time.perf_counter() - t0, 1),
                                    "exec_seconds": exec_seconds(entry), "prompt_id": entry["prompt_id"],
                                    "created_at": now_iso()}
            write_json(out_path, done)
            print(f"[{n}/{len(todo)}] {s['shot_item']}  {done[s['shot_item']]['wall_seconds']}s  "
                  f"{done[s['shot_item']]['words']} 字  服裝保留={kept}{'' if kept else f' 缺 {missing}'}")
    except StageTimeout as e:
        sampler.stop()
        comfy.free()
        sys.exit(f"[upsampler] {e}；已完成的擴寫已存檔。")
    peak = sampler.stop()
    after = comfy.free()
    summary = read_json(rd / "logs" / "upsample_summary.json", [])
    summary.append({"items": len(todo), "seconds": round(time.perf_counter() - t_all, 1),
                    "vram_baseline_mib": baseline, "vram_peak_mib": peak, "vram_after_free_mib": after,
                    "ram_peak_mib": sampler.ram_peak, "finished_at": now_iso()})
    write_json(rd / "logs" / "upsample_summary.json", summary)
    print(f"擴寫完成：{len(todo)} 項，{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，RAM 峰值 {sampler.ram_peak} MiB")


def do_generate(char, pipe, rd, args):
    from m1_generate import flux3_graph
    shots = read_json(rd / "plan" / "shot_list.json", [])
    up = read_json(rd / "plan" / "upsampled.json", {})
    missing = [s["shot_item"] for s in shots if s["shot_item"] not in up]
    if missing:
        sys.exit(f"缺少擴寫結果：{missing}；請先執行 upsample")
    for s in shots:
        s["file"] = str(rd / "candidates" / s["group"] / f"{s['shot_item']}.png")
    # 已完成 = generation.jsonl 有成功紀錄，或圖在 candidates\／rejected\（品質關卡淘汰後移走的圖不重新生成）
    done = {g["shot_item"] for g in read_jsonl(rd / "plan" / "generation.jsonl") if g["status"] == "ok"}
    todo = [s for s in shots if s["shot_item"] not in done and not Path(s["file"]).exists()
            and not (rd / "rejected" / s["group"] / f"{s['shot_item']}.png").exists()]
    print(f"生成：共 {len(shots)} 張，已完成 {len(shots) - len(todo)}，待做 {len(todo)}")
    if not todo:
        return
    preflight(pipe)
    comfy, names = comfy_session(char, pipe, args.character, todo)
    gen = {**char["models"]["generation"], **char["generation"]}
    cfg = {"models": {"flux3": gen}, "width": gen["width"], "height": gen["height"]}
    model_name = char["models"]["generation"]["unet"]
    before_c = set(images_on_c_drive())
    log_path = rd / "plan" / "generation.jsonl"
    baseline = comfy.free()
    ram_baseline = ram_used_mib()
    sampler = VramSampler(pipe["comfy"]["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    failed = []
    try:
        for n, s in enumerate(todo, 1):
            t0 = time.perf_counter()
            prefix = pipe["comfy"]["output_prefix"].format(character=args.character, run=rd.name) + f"/{s['shot_item']}"
            rec = {k: s[k] for k in ("shot_item", "group", "round", "angle", "facing", "framing", "expression",
                                     "makeup", "scene", "lighting", "outfit", "seed", "instruction", "file")}
            refs = shot_refs(char, s)
            if up[s["shot_item"]].get("references", refs) != refs:
                sys.exit(f"{s['shot_item']} 擴寫用的參考圖 {up[s['shot_item']]['references']} 與拍攝清單 {refs} 不同，停止")
            rec.update({"image_id": s["shot_item"], "model": model_name, "references": refs,
                        "reference": "+".join(refs), "prompt": up[s["shot_item"]]["upsampled"]})
            img_sampler = VramSampler(pipe["comfy"]["poll_interval"])
            img_sampler.start()
            try:
                entry = comfy.run(flux3_graph(cfg, rec["prompt"], [names[r] for r in refs], s["seed"], prefix),
                                  pipe["timeouts"]["generate"])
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
                        "ram_peak_mib": img_sampler.ram_peak,
                        "created_at": now_iso()})
            append_jsonl(log_path, rec)
            print(f"[{n}/{len(todo)}] {s['shot_item']}  {rec['status']}  {rec['wall_seconds']}s  "
                  f"VRAM 峰值 {img_sampler.peak} MiB  RAM 峰值 {img_sampler.ram_peak} MiB")
    except StageTimeout as e:
        sampler.stop()
        comfy.free()
        sys.exit(f"[generate] {e}；已完成的圖片已存檔。")
    peak = sampler.stop()
    after = comfy.free()
    new_c = sorted(set(images_on_c_drive()) - before_c)
    summary = read_json(rd / "logs" / "generate_summary.json", [])
    summary.append({"images": len(todo), "failed": failed, "seconds": round(time.perf_counter() - t_all, 1),
                    "vram_baseline_mib": baseline, "vram_peak_mib": peak, "vram_after_free_mib": after,
                    "ram_baseline_mib": ram_baseline, "ram_peak_mib": sampler.ram_peak, "c_drive_new_images": new_c,
                    "finished_at": now_iso()})
    write_json(rd / "logs" / "generate_summary.json", summary)
    print(f"生成完成：{len(todo)} 張，失敗 {len(failed)}，{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，"
          f"RAM 峰值 {sampler.ram_peak} MiB\nC 槽 ComfyUI 新圖片：{new_c if new_c else '無'}")
    if new_c:
        sys.exit(2)
    if failed:
        sys.exit(f"有 {len(failed)} 張生成失敗：{failed}")


def do_summary(char, pipe, rd, args):
    shots = read_json(rd / "plan" / "shot_list.json", [])
    up = read_json(rd / "plan" / "upsampled.json", {})
    gen = {}
    for g in read_jsonl(rd / "plan" / "generation.jsonl"):
        gen[g["shot_item"]] = g  # 同一項目重試時以最後一筆為準
    ups = read_json(rd / "logs" / "upsample_summary.json", [])
    gens = read_json(rd / "logs" / "generate_summary.json", [])
    by_outfit = {}
    for s in shots:
        o = by_outfit.setdefault(s["outfit"], {"shots": 0, "generated": 0, "failed": 0, "upsample_outfit_changed": 0})
        o["shots"] += 1
        g = gen.get(s["shot_item"])
        if g and g["status"] == "ok":
            o["generated"] += 1
        elif g:
            o["failed"] += 1
        if s["shot_item"] in up and not up[s["shot_item"]]["outfit_kept"]:
            o["upsample_outfit_changed"] += 1
    ok = [g for g in gen.values() if g["status"] == "ok"]
    out = {"shots": len(shots), "upsampled": len(up), "generated": len(ok),
           "failed": [g["shot_item"] for g in gen.values() if g["status"] != "ok"],
           "not_generated": [s["shot_item"] for s in shots if s["shot_item"] not in gen],
           "upsample": {"seconds": sum(x["seconds"] for x in ups),
                        "vram_peak_mib": max((x["vram_peak_mib"] for x in ups), default=None),
                        "ram_peak_mib": max((x["ram_peak_mib"] for x in ups), default=None),
                        "outfit_changed": [k for k, v in up.items() if not v["outfit_kept"]]},
           "generate": {"seconds": sum(x["seconds"] for x in gens),
                        "seconds_per_image": [g["wall_seconds"] for g in ok],
                        "vram_peak_mib": max((x["vram_peak_mib"] for x in gens), default=None),
                        "ram_peak_mib": max((x["ram_peak_mib"] for x in gens), default=None),
                        "c_drive_new_images": sorted({p for x in gens for p in x.get("c_drive_new_images", [])})},
           "by_group": dict(Counter(g["group"] for g in ok)), "by_outfit": by_outfit}
    if out["failed"] or out["not_generated"] or out["generate"]["c_drive_new_images"]:
        write_json(rd / "eval" / "stage2.json", out)
        sys.exit(f"階段 2 未完成：失敗 {out['failed']}、未生成 {out['not_generated']}、"
                 f"C 槽新圖片 {out['generate']['c_drive_new_images']}")
    mark_done(rd, "stage2", out)
    print(f"階段 2 完成：生成 {len(ok)} 張；擴寫改動服裝 {out['upsample']['outfit_changed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["upsample", "generate", "summary"])
    add_common_args(ap)
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    require_done(rd, "stage1")
    {"upsample": do_upsample, "generate": do_generate, "summary": do_summary}[args.action](char, pipe, rd, args)


if __name__ == "__main__":
    main()
