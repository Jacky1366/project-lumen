"""M1 階段 2：依條件生成圖片。同一模型的工作連續生成，換模型前 /free（依 model_order）。

- 擴寫結果只讀 plan\\upsampled.json（先跑 m1_upsample.py）；E 組用原始指令
- 每張圖從原始參考圖出發，存到 candidates\\<條件>\\<image_id>.png；已存在者跳過（可中斷續跑）
- 每張紀錄寫入 plan\\generation.jsonl；各模型階段的 VRAM 峰值寫入 logs\\generate_summary.json

用法（comfy 環境，ComfyUI 需已用 start_comfy.ps1 啟動）：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe scripts\\m1_generate.py --scale smoke --run 20261019_smoke001
    加 --dry-run 只印出各模型的 graph，不送出
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_api import Comfy, StageTimeout, VramSampler, exec_seconds, ram_used_mib  # noqa: E402
from m1_common import (add_config_arg, append_jsonl, images_on_c_drive, jobs, load_config, preflight,  # noqa: E402
                       read_json, ref_items, run_dir, upsample_key, write_json)


def flux3_graph(cfg, prompt, ref_names, seed, prefix, model_key="flux3"):
    """FLUX 3 Klein 參考圖編輯。model_key 選 cfg["models"] 的哪一組（m6_base 的 B = flux3base）；
    該組 negative: empty_prompt（非蒸餾的 Base，同 D2）時 negative 改為空 prompt 的編碼，其他照舊（ConditioningZeroOut）。"""
    m = cfg["models"][model_key]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": m["text_encoder"], "type": m["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        # 參考圖同時加入 positive 與 negative；維持原尺寸（832×1216）
        "7": {"class_type": "ReferenceMultiLatent",
              "inputs": {"positive": ["4", 0], "negative": ["5", 0], "vae": ["3", 0],
                         "resolution": "keep resolution"}},
        "8": {"class_type": "EmptyFlux2LatentImage",
              "inputs": {"width": cfg["width"], "height": cfg["height"], "batch_size": 1}},
        "9": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["7", 1],
                         "latent_image": ["8", 0], "seed": seed, "steps": m["steps"], "cfg": m["cfg"],
                         "sampler_name": m["sampler"], "scheduler": m["scheduler"], "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}},
    }
    if m.get("negative") == "empty_prompt":
        g["5"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}}
    elif m.get("negative", "zero_out") != "zero_out":
        raise SystemExit(f"未知的 negative 設定：{m.get('negative')}")
    for i, name in enumerate(ref_names):
        g[f"6{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g["7"]["inputs"][f"images.image{i}"] = [f"6{i}", 0]
    # m6_base run002 的 B'：ref_in_negative: false → 參考圖只加入 positive；negative 不經 ReferenceMultiLatent，
    # KSampler 直接用節點 5（未設定 = 預設 true，graph 與以前完全相同）
    if m.get("ref_in_negative", True) is False:
        del g["7"]["inputs"]["negative"]
        g["9"]["inputs"]["negative"] = ["5", 0]
    return g


def flux3base_graph(cfg, prompt, ref_names, seed, prefix):
    return flux3_graph(cfg, prompt, ref_names, seed, prefix, model_key="flux3base")


def flux3base_posref_graph(cfg, prompt, ref_names, seed, prefix):
    return flux3_graph(cfg, prompt, ref_names, seed, prefix, model_key="flux3base_posref")


def flux2_graph(cfg, prompt, ref_names, seed, prefix):
    m = cfg["models"]["flux2"]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": m["text_encoder"], "type": m["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "8": {"class_type": "EmptyFlux2LatentImage",
              "inputs": {"width": cfg["width"], "height": cfg["height"], "batch_size": 1}},
        "9": {"class_type": "Flux2Scheduler",
              "inputs": {"steps": m["steps"], "width": cfg["width"], "height": cfg["height"]}},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": m["sampler"]}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}},
    }
    # 官方範本：每張參考圖 VAEEncode 後，以 ReferenceLatent 依序串接到 positive 與 negative（不縮放）
    pos, neg = ["4", 0], ["5", 0]
    for i, name in enumerate(ref_names):
        g[f"6{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[f"7{i}"] = {"class_type": "VAEEncode", "inputs": {"pixels": [f"6{i}", 0], "vae": ["3", 0]}}
        g[f"20{i}"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": [f"7{i}", 0]}}
        g[f"21{i}"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg, "latent": [f"7{i}", 0]}}
        pos, neg = [f"20{i}", 0], [f"21{i}", 0]
    g["12"] = {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": pos, "negative": neg,
                                                     "cfg": m["cfg"]}}
    g["13"] = {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["11", 0], "guider": ["12", 0], "sampler": ["10", 0],
                          "sigmas": ["9", 0], "latent_image": ["8", 0]}}
    return g


GRAPH = {"flux3": flux3_graph, "flux3base": flux3base_graph, "flux3base_posref": flux3base_posref_graph, "flux2": flux2_graph}


def prompt_for(job, upsampled):
    if job["prompt_kind"] == "raw":
        return job["instruction"]
    key = upsample_key(job)
    if key not in upsampled:
        raise SystemExit(f"缺少擴寫結果 {key}；請先執行 m1_upsample.py")
    return upsampled[key]["upsampled"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True, help="configs\\m1\\experiment.yaml 的 scales 之一")
    ap.add_argument("--run", help="run 資料夾名稱，預設 <YYYYMMDD>_run001")
    ap.add_argument("--dry-run", action="store_true")
    add_config_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.scale not in cfg["scales"]:
        sys.exit(f"未知的 scale：{args.scale}（可用：{', '.join(cfg['scales'])}）")
    rd = run_dir(cfg, args.run)
    upsampled = read_json(rd / "plan" / "upsampled.json", {})
    names = cfg["references"]["upload_names"]
    all_jobs = jobs(cfg, args.scale)
    for j in all_jobs:
        j["prompt"] = prompt_for(j, upsampled)
        j["file"] = str(rd / "candidates" / j["condition"] / f"{j['image_id']}.png")
    todo = [j for j in all_jobs if not Path(j["file"]).exists()]
    print(f"run：{rd}\n共 {len(all_jobs)} 張，已完成 {len(all_jobs) - len(todo)}，待做 {len(todo)}")
    if not todo:
        return

    def graph_for(j):
        prefix = f"{cfg.get('comfy_prefix', 'm1')}/{rd.name}/{j['image_id']}"
        return GRAPH[j["model"]](cfg, j["prompt"], [names[r] for r in j["refs"]], j["seed"], prefix)

    if args.dry_run:
        for model in cfg["model_order"]:
            j = next((x for x in todo if x["model"] == model), None)
            if j:
                print(f"=== {model}（{j['image_id']}）\n{json.dumps(graph_for(j), ensure_ascii=False, indent=1)[:4000]}")
        return

    preflight(cfg)

    comfy = Comfy(cfg["comfy_url"], cfg["poll_interval"])
    for r, (path, name) in ref_items(cfg).items():  # 設定檔列出的參考圖（M1：ref1、ref2；M1b 另有 canonical）
        comfy.upload_image(path, name)
    before_c = set(images_on_c_drive())
    log_path = rd / "plan" / "generation.jsonl"
    summary = read_json(rd / "logs" / "generate_summary.json", [])

    for model in cfg["model_order"]:
        batch = [j for j in todo if j["model"] == model]
        if not batch:
            continue
        baseline = comfy.free()
        ram_baseline = ram_used_mib()
        sampler = VramSampler(cfg["poll_interval"])
        sampler.start()
        t_model = time.perf_counter()
        print(f"--- {model}：{len(batch)} 張（基準 VRAM {baseline} MiB）")
        try:
            for n, j in enumerate(batch, 1):
                t0 = time.perf_counter()
                img_sampler = VramSampler(cfg["poll_interval"])
                img_sampler.start()
                try:
                    entry = comfy.run(graph_for(j), cfg["timeouts"]["generate"])
                finally:
                    img_sampler.stop()
                images = next(iter(o["images"] for o in entry["outputs"].values() if "images" in o))
                comfy.fetch_image(images[0], j["file"])
                rec = {k: j[k] for k in ("image_id", "condition", "model", "refs", "upsample_refs", "upsample_tag", "prompt_kind",
                                         "instruction_id", "group", "scene", "seed_index", "seed",
                                         "instruction", "prompt", "file", "blind")}
                rec.update({"unet": cfg["models"][j["model"]]["unet"],
                            "comfy_output": f"{images[0].get('subfolder', '')}/{images[0]['filename']}",
                            "wall_seconds": round(time.perf_counter() - t0, 1),
                            "exec_seconds": exec_seconds(entry), "prompt_id": entry["prompt_id"],
                            "vram_peak_mib": img_sampler.peak, "ram_peak_mib": img_sampler.ram_peak,
                            "created_at": datetime.now().isoformat(timespec="seconds")})
                append_jsonl(log_path, rec)
                print(f"[{model} {n}/{len(batch)}] {j['image_id']}  {rec['wall_seconds']}s  "
                      f"VRAM 峰值 {img_sampler.peak} MiB  RAM 峰值 {img_sampler.ram_peak} MiB")
        except StageTimeout as e:
            peak = sampler.stop()
            comfy.free()
            sys.exit(f"[{model}] {e}（VRAM 峰值 {peak} MiB）；已完成的圖片已存檔。")
        peak = sampler.stop()
        after = comfy.free()
        summary.append({"scale": args.scale, "model": model, "images": len(batch),
                        "seconds": round(time.perf_counter() - t_model, 1),
                        "vram_baseline_mib": baseline, "vram_peak_mib": peak, "vram_after_free_mib": after,
                        "ram_baseline_mib": ram_baseline, "ram_peak_mib": sampler.ram_peak,
                        "ram_after_free_mib": ram_used_mib(),
                        "finished_at": datetime.now().isoformat(timespec="seconds")})
        write_json(rd / "logs" / "generate_summary.json", summary)
        print(f"--- {model} 完成：{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，卸載後 {after} MiB；"
              f"RAM 峰值 {sampler.ram_peak} MiB（開始時 {ram_baseline} MiB）")

    new_c = sorted(set(images_on_c_drive()) - before_c)
    print(f"C 槽 ComfyUI 新圖片：{new_c if new_c else '無'}")
    if new_c:
        sys.exit(2)


if __name__ == "__main__":
    main()
