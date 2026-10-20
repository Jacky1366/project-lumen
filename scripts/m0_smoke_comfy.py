"""M0 冒煙測試：透過 ComfyUI API 用 FLUX 3 Klein 生成 1 張圖。

Prompt upsampler 與圖片模型分兩次 API 呼叫，中間呼叫 /free 卸載，確保不同時佔用 VRAM。
ComfyUI 需先以 scripts\\start_comfy.ps1 啟動。

用法（comfy 環境）：
    C:\\Lumen\\envs\\comfy\\Scripts\\python.exe scripts\\m0_smoke_comfy.py [--check-only]
"""
import argparse
import json
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_vram import query_vram  # noqa: E402

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG = APP_DIR / "configs" / "m0" / "smoke.yaml"
C_DRIVE_COMFY = Path(r"C:\Lumen\ComfyUI")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class VramSampler(threading.Thread):
    """背景輪詢 nvidia-smi，記錄整張 GPU 的已用顯存峰值。"""

    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, query_vram()["used"])
            time.sleep(self.interval)

    def stop(self):
        self._halt.set()
        self.join()
        self.peak = max(self.peak, query_vram()["used"])
        return self.peak


def upsampler_graph(cfg, prompt):
    u = cfg["upsampler"]
    system_prompt = (APP_DIR / u["system_prompt_file"]).read_text(encoding="utf-8")
    return {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": u["model"], "type": u["clip_type"], "device": "default"}},
        "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": system_prompt}},
        "3": {"class_type": "TextGenerate",
              "inputs": {"clip": ["1", 0], "prompt": prompt, "max_length": u["max_length"],
                         "sampling_mode": "on",
                         "sampling_mode.temperature": u["temperature"],
                         "sampling_mode.top_k": u["top_k"],
                         "sampling_mode.top_p": u["top_p"],
                         "sampling_mode.min_p": u["min_p"],
                         "sampling_mode.repetition_penalty": u["repetition_penalty"],
                         "sampling_mode.seed": u["seed"],
                         "sampling_mode.presence_penalty": u["presence_penalty"],
                         "thinking": u["thinking"], "use_default_template": True,
                         "mtp": u["mtp"], "system_prompt": ["2", 0]}},
        "4": {"class_type": "StringTrim", "inputs": {"string": ["3", 0], "mode": "Both"}},
        "5": {"class_type": "PreviewAny", "inputs": {"source": ["4", 0]}},
    }


def diffusion_graph(cfg, caption):
    import math
    d = cfg["diffusion"]
    shift = math.log(d["alpha"])
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": d["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": d["text_encoder"], "type": d["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": d["vae"]}},
        "4": {"class_type": "ModelSamplingFlux",
              "inputs": {"model": ["1", 0], "max_shift": shift, "base_shift": shift,
                         "width": d["width"], "height": d["height"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": caption}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "7": {"class_type": "EmptyFlux2LatentImage",
              "inputs": {"width": d["width"], "height": d["height"], "batch_size": 1}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "seed": d["seed"], "steps": d["steps"],
                         "cfg": d["cfg"], "sampler_name": d["sampler"],
                         "scheduler": d["scheduler"], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage",
               "inputs": {"images": ["9", 0], "filename_prefix": cfg["filename_prefix"]}},
    }


def run_stage(cfg, name, graph):
    """送出一段 prompt，等待完成；回傳 (history_entry, 秒數, 本段 VRAM 峰值)。"""
    url = cfg["comfy_url"]
    sampler = VramSampler(cfg["poll_interval"])
    sampler.start()
    t0 = time.perf_counter()
    r = requests.post(f"{url}/prompt", json={"prompt": graph, "client_id": str(uuid.uuid4())})
    if r.status_code != 200:
        sampler.stop()
        raise RuntimeError(f"[{name}] 送出失敗 HTTP {r.status_code}: {r.text}")
    pid = r.json()["prompt_id"]

    while True:
        h = requests.get(f"{url}/history/{pid}").json()
        if pid in h and h[pid].get("status", {}).get("completed") is not None:
            entry = h[pid]
            if entry["status"].get("status_str") != "success" or not entry["status"]["completed"]:
                sampler.stop()
                raise RuntimeError(f"[{name}] 執行失敗：{json.dumps(entry['status'], ensure_ascii=False)}")
            break
        limit = cfg["stage_timeout"][name]
        if time.perf_counter() - t0 > limit:
            requests.post(f"{url}/interrupt")
            requests.post(f"{url}/queue", json={"clear": True})
            peak = sampler.stop()
            raise TimeoutError(f"[{name}] 超過 {limit} 秒未完成，已中斷（VRAM 峰值 {peak} MiB）")
        time.sleep(cfg["poll_interval"])

    elapsed = time.perf_counter() - t0
    peak = sampler.stop()
    print(f"[{name}] 完成 {elapsed:.1f}s，VRAM 峰值（整張 GPU）{peak} MiB")
    return entry, elapsed, peak


def free_vram(cfg):
    requests.post(f"{cfg['comfy_url']}/free", json={"unload_models": True, "free_memory": True})
    time.sleep(3)
    return query_vram()["used"]


def images_on_c_drive():
    found = []
    for sub in ("output", "input", "temp"):
        d = C_DRIVE_COMFY / sub
        if d.exists():
            found += [str(p) for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="只做 VRAM 檢查，不生成")
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    v = query_vram()
    print(f"VRAM 檢查：可用 {v['free']} MiB / 總量 {v['total']} MiB（需要 ≥ {cfg['min_free_vram_mib']} MiB）")
    if v["free"] < cfg["min_free_vram_mib"]:
        print("[不足] 請關閉佔用顯存的程式後再執行。")
        sys.exit(1)
    if args.check_only:
        return

    before_c = images_on_c_drive()
    baseline = free_vram(cfg)
    print(f"基準已用 VRAM（ComfyUI 已啟動、無模型）：{baseline} MiB")
    t_all = time.perf_counter()

    # 第 1 段：prompt upsampler
    entry_a, sec_a, peak_a = run_stage(cfg, "upsampler", upsampler_graph(cfg, cfg["prompt"]))
    caption = entry_a["outputs"]["5"]["text"][0]
    print(f"[upsampler] caption（{len(caption.split())} 字）：\n{caption}\n")

    used_after_free = free_vram(cfg)
    print(f"[free] 卸載 upsampler 後已用 VRAM：{used_after_free} MiB")

    # 第 2 段：圖片生成
    entry_b, sec_b, peak_b = run_stage(cfg, "diffusion", diffusion_graph(cfg, caption))
    free_vram(cfg)
    total = time.perf_counter() - t_all

    out_root = Path(r"L:\LumenData\comfy\output")
    images = [out_root / i["subfolder"] / i["filename"] for i in entry_b["outputs"]["10"]["images"]]
    new_c = sorted(set(images_on_c_drive()) - set(before_c))

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prompt": cfg["prompt"],
        "caption": caption,
        "images": [str(p) for p in images],
        "image_exists": [p.exists() for p in images],
        "image_bytes": [p.stat().st_size if p.exists() else None for p in images],
        "seconds": {"upsampler": round(sec_a, 1), "diffusion": round(sec_b, 1), "total": round(total, 1)},
        "vram_mib": {"total": v["total"], "baseline_used": baseline,
                     "peak_used_upsampler": peak_a, "after_free": used_after_free,
                     "peak_used_diffusion": peak_b},
        "new_images_on_c_drive": new_c,
        "config": cfg,
    }
    out_dir = Path(cfg["summary_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"summary_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("images", "image_exists", "seconds", "vram_mib",
                                              "new_images_on_c_drive")}, ensure_ascii=False, indent=2))
    print(f"摘要：{summary_path}")
    if new_c or not all(summary["image_exists"]):
        sys.exit(2)


if __name__ == "__main__":
    main()
