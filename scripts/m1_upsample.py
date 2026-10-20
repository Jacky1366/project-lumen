"""M1 階段 1：用 FLUX 3 Klein 的編輯用 upsampler（會看參考圖）一次擴寫所有需要的指令，存檔後卸載。

每道指令依參考圖組合（ref1／ref1+ref2）各擴寫一次，A/C、B/D 共用；E 組用原始指令，不擴寫。
已擴寫的項目會跳過（可中斷續跑）。單次超過 timeouts.upsample 秒即中斷並停止。

用法（comfy 環境，ComfyUI 需已用 start_comfy.ps1 啟動）：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe scripts\\m1_upsample.py --scale smoke --run 20261019_smoke001
    加 --dry-run 只印出 graph，不送出
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_api import Comfy, StageTimeout, VramSampler, exec_seconds  # noqa: E402
from m1_common import (APP_DIR, add_config_arg, load_config, preflight, read_json, refset_key, run_dir,  # noqa: E402
                       upsample_keys, write_json)


def upsample_graph(cfg, instruction, ref_names):
    u = cfg["upsampler"]
    system_prompt = (APP_DIR / u["system_prompt_file"]).read_text(encoding="utf-8")
    g = {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": u["model"], "type": u["clip_type"], "device": "default"}},
        "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": system_prompt}},
        "4": {"class_type": "BatchImagesNode", "inputs": {}},
        "5": {"class_type": "TextGenerate",
              "inputs": {"clip": ["1", 0], "image": ["4", 0], "prompt": instruction,
                         "max_length": u["max_length"], "sampling_mode": "on",
                         "sampling_mode.temperature": u["temperature"],
                         "sampling_mode.top_k": u["top_k"],
                         "sampling_mode.top_p": u["top_p"],
                         "sampling_mode.min_p": u["min_p"],
                         "sampling_mode.repetition_penalty": u["repetition_penalty"],
                         "sampling_mode.seed": u["seed"],
                         "sampling_mode.presence_penalty": u["presence_penalty"],
                         "thinking": u["thinking"], "use_default_template": True,
                         "mtp": u["mtp"], "system_prompt": ["2", 0]}},
        "6": {"class_type": "StringTrim", "inputs": {"string": ["5", 0], "mode": "Both"}},
        "7": {"class_type": "PreviewAny", "inputs": {"source": ["6", 0]}},
    }
    for i, name in enumerate(ref_names):
        nid = f"3{i}"
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g["4"]["inputs"][f"images.image{i}"] = [nid, 0]
    return g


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
    out_path = rd / "plan" / "upsampled.json"
    done = read_json(out_path, {})
    todo = {k: v for k, v in upsample_keys(cfg, args.scale).items() if k not in done}
    print(f"run：{rd}\n需要擴寫 {len(todo) + len(done)} 項，已完成 {len(done)}，待做 {len(todo)}")
    if not todo:
        return

    names = cfg["references"]["upload_names"]
    if args.dry_run:
        k, j = next(iter(todo.items()))
        print(json.dumps(upsample_graph(cfg, j["instruction"], [names[r] for r in j["refs"]]), indent=2)[:3000])
        return

    preflight(cfg)

    comfy = Comfy(cfg["comfy_url"], cfg["poll_interval"])
    ref_dir = Path(cfg["references"]["dir"])
    for r in names:  # 設定檔列出的參考圖（M1：ref1、ref2；M1b 另有 canonical）
        comfy.upload_image(ref_dir / cfg["references"][r], names[r])

    baseline = comfy.free()
    sampler = VramSampler(cfg["poll_interval"])
    sampler.start()
    t_all = time.perf_counter()
    try:
        for n, (key, j) in enumerate(todo.items(), 1):
            t0 = time.perf_counter()
            entry = comfy.run(upsample_graph(cfg, j["instruction"], [names[r] for r in j["refs"]]),
                              cfg["timeouts"]["upsample"])
            text = entry["outputs"]["7"]["text"][0]
            done[key] = {
                "instruction_id": j["instruction_id"], "refs": j["refs"],
                "instruction": j["instruction"], "upsampled": text,
                "words": len(text.split()),
                "has_angle_tokens": bool(re.search(r"<[^>]+>", text)),
                "wall_seconds": round(time.perf_counter() - t0, 1),
                "exec_seconds": exec_seconds(entry), "prompt_id": entry["prompt_id"],
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            write_json(out_path, done)
            print(f"[{n}/{len(todo)}] {key}  {done[key]['wall_seconds']}s  {done[key]['words']} 字")
    except StageTimeout as e:
        peak = sampler.stop()
        comfy.free()
        sys.exit(f"[upsampler] {e}（VRAM 峰值 {peak} MiB）；已完成的擴寫已存檔。請回報 Jacky。")
    peak = sampler.stop()
    after = comfy.free()

    summary = read_json(rd / "logs" / "upsample_summary.json", [])
    summary.append({"scale": args.scale, "items": len(todo), "seconds": round(time.perf_counter() - t_all, 1),
                    "vram_baseline_mib": baseline, "vram_peak_mib": peak, "vram_after_free_mib": after,
                    "ram_peak_mib": sampler.ram_peak,
                    "finished_at": datetime.now().isoformat(timespec="seconds")})
    write_json(rd / "logs" / "upsample_summary.json", summary)
    print(f"完成：{len(todo)} 項，{summary[-1]['seconds']}s，VRAM 峰值 {peak} MiB，卸載後 {after} MiB；"
          f"RAM 峰值 {sampler.ram_peak} MiB")


if __name__ == "__main__":
    main()
