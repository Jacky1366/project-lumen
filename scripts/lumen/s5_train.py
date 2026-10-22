"""階段 5：訓練 Identity LoRA（AI Toolkit，Klein Base，原生 Windows）。

由 scripts\\run_stage5.ps1 以獨立程序執行（先跑 check_text_cond.py 的比對，不通過就不訓練）：
- prepare（任一環境）：依 pipeline.yaml 的 training 產生 AI Toolkit 設定 → lora\\train_config.yaml，
  並在 lora\\train_meta.json 記錄 Git commit 與實際使用的訓練設定（smoke002 等舊 run 的快照沒有訓練設定，
  不改原快照，另存在這裡）
- train（train 環境）：確認 ComfyUI 已關閉、檢查 VRAM／RAM（training.preflight，暫定）→ 以 aitk_launch.py 啟動 AI Toolkit（log 寫到
  lora\\train.log）→ 從 log 確認實際載入的 DiT 是 training.model_file（不是就停止）→ 步數、秒數、loss、
  VRAM／RAM 峰值 → eval\\stage5.json
- 權重檔路徑全部直接指定（model_kwargs 的 model_path、config_path、ae_path），HF 離線，不會另外下載

用法：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\s5_train.py prepare --run 20261020_smoke002
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\s5_train.py train --run 20261020_smoke002
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (_preflight, add_common_args, git_info, load, mark_done, now_iso,  # noqa: E402
                    read_json, require_done, run_dir, write_json)

LAUNCHER = Path(__file__).resolve().parent / "aitk_launch.py"


def lora_name(tc, character, run):
    return tc["lora_name_template"].format(character=character, run=run)


def build_config(tc, scale, rd, name):
    s = tc[scale]
    return {"job": "extension", "config": {"name": name, "process": [{
        "type": "sd_trainer",
        "training_folder": str(rd / "lora"),
        "device": "cuda:0",
        "network": {"type": "lora", "linear": s["rank"], "linear_alpha": s["alpha"]},
        "save": {"dtype": s["save_dtype"], "save_every": s["save_every"],
                 "max_step_saves_to_keep": s["max_step_saves_to_keep"]},
        "datasets": [{"folder_path": str(rd / "dataset"), "caption_ext": "txt",
                      "caption_dropout_rate": s["caption_dropout_rate"], "shuffle_tokens": False,
                      "cache_latents_to_disk": s["cache_latents_to_disk"], "resolution": [s["resolution"]],
                      "num_workers": 0}],
        "train": {"batch_size": s["batch_size"], "steps": s["steps"], "gradient_accumulation": 1,
                  "train_unet": True, "train_text_encoder": False,
                  "gradient_checkpointing": s["gradient_checkpointing"], "noise_scheduler": "flowmatch",
                  "optimizer": s["optimizer"], "lr": s["lr"], "dtype": "bf16",
                  "cache_text_embeddings": s["cache_text_embeddings"], "disable_sampling": True},
        "model": {"name_or_path": tc["base_repo"], "arch": "flux3", "quantize": True, "qtype": s["qtype"],
                  "quantize_te": False, "low_vram": s["low_vram"],
                  "model_kwargs": {"model_path": tc["model_file"], "config_path": tc["config_file"],
                                   "ae_path": tc["vae_file"]}},
    }]}, "meta": {"name": "[name]", "version": "1.0"}}


def do_prepare(char, pipe, rd, args):
    require_done(rd, "stage4")
    tc = pipe["training"]
    for k in ("model_file", "config_file", "vae_file"):
        if not Path(tc[k]).exists():
            sys.exit(f"找不到 {k}：{tc[k]}")
    if not list((rd / "dataset").glob("*.txt")):
        sys.exit("dataset\\ 沒有標註檔")
    name = lora_name(tc, args.character, rd.name)
    cfg = build_config(tc, args.scale, rd, name)
    (rd / "lora" / "train_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                                    encoding="utf-8")
    info = git_info()
    write_json(rd / "lora" / "train_meta.json", {
        "prepared_at": now_iso(), "scale": args.scale, "lora_name": name, "git_commit": info["commit"],
        "uncommitted_changes": info["dirty_files"], "training_settings": tc,
        "note": "run 快照（luna.yaml、pipeline.yaml）建立時若沒有訓練設定，以此檔為準"})
    print(f"訓練設定：{rd / 'lora' / 'train_config.yaml'}（commit {info['commit'][:7]}，"
          f"未 commit 的修改 {len(info['dirty_files'])}）")


def checkpoints(folder, name):
    """AI Toolkit 的 LoRA 檔：中途存檔 <name>_<步數 9 位>.safetensors、最後一次 <name>.safetensors。
    依步數排序，最後一次放最後（階段 6 用 lora_files[-1]）。"""
    out = []
    for p in folder.glob("*.safetensors") if folder.exists() else []:
        tail = p.stem[len(name):].lstrip("_")
        out.append({"file": str(p), "step": int(tail) if tail.isdigit() else None,
                    "mib": round(p.stat().st_size / 2**20, 1)})
    return sorted(out, key=lambda c: (c["step"] is None, c["step"] or 0))


def comfy_running(pipe):
    import requests
    try:
        requests.get(pipe["comfy"]["url"] + "/system_stats", timeout=2)
        return True
    except requests.RequestException:
        return False


def parse_log(text, tc, steps_target):
    """log 的進度列（tqdm，以 \r 分隔）：「N/總步數 [...loss: x]」；同一步會重複出現，取每步最後一次的 loss。"""
    opened = sorted(set(re.findall(r"\[lumen\] safetensors: (.+)", text)))
    by_step = {}
    for step, loss in re.findall(rf"(\d+)/{steps_target} \[[^\]]*?loss: ([0-9.]+(?:e[-+]?\d+)?)\]", text):
        by_step[int(step)] = float(loss)
    losses = [by_step[k] for k in sorted(by_step) if k > 0]
    steps = sorted(by_step)
    model = os.path.normcase(os.path.abspath(tc["model_file"]))
    dit_files = [p for p in opened if "diffusion_models" in p.lower()]
    return {"opened_weights": opened, "dit_files": dit_files,
            "base_loaded": any(os.path.normcase(os.path.abspath(p.strip())) == model for p in dit_files),
            "other_dit_loaded": [p for p in dit_files if os.path.normcase(os.path.abspath(p.strip())) != model],
            "losses": losses, "loss_by_step": {k: by_step[k] for k in sorted(by_step) if k > 0},
            "last_step_seen": max(steps) if steps else None}


def do_train(char, pipe, rd, args):
    from comfy_api import VramSampler, ram_used_mib
    tc = pipe["training"]
    meta = read_json(rd / "lora" / "train_meta.json", None)
    if not meta:
        sys.exit("缺少 lora\\train_meta.json；請先執行 prepare")
    if comfy_running(pipe):
        sys.exit("ComfyUI 仍在執行；訓練前必須關閉（規則 5）")
    compare = read_json(rd / "eval" / "text_cond" / "compare_after.json", None)
    if not compare or not compare.get("passed"):
        sys.exit("文字條件比對未通過或未執行；不訓練")
    _preflight(tc["preflight"])  # 訓練專用門檻（暫定）；不足就停止，不訓練
    env = {**os.environ, "MODELS_PATH": tc["models_path"], "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
           "PYTHONIOENCODING": "utf-8"}
    log_path = rd / "lora" / "train.log"
    cmd = [tc["python"], "-X", "utf8", str(LAUNCHER), str(rd / "lora" / "train_config.yaml"),
           *tc["forbidden_weight_dirs"]]
    sampler = VramSampler(tc["monitor_interval"])
    ram_baseline = ram_used_mib()
    sampler.start()
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=tc["aitk_dir"], env=env, stdout=fh, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=tc["timeout"])
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = "timeout"
    seconds = round(time.perf_counter() - t0, 1)
    sampler.stop()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    s = tc[meta["scale"]]
    parsed = parse_log(text, tc, s["steps"])
    name = meta["lora_name"]
    loras = checkpoints(rd / "lora" / name, name)
    out = {"finished_at": now_iso(), "return_code": rc, "seconds": seconds, "steps_target": s["steps"],
           "last_step_seen": parsed["last_step_seen"], "loss_first": parsed["losses"][0] if parsed["losses"] else None,
           "loss_last": parsed["losses"][-1] if parsed["losses"] else None,
           "loss_min": min(parsed["losses"]) if parsed["losses"] else None, "loss_count": len(parsed["losses"]),
           "loss_by_step": parsed["loss_by_step"],
           "seconds_per_step": round(seconds / parsed["last_step_seen"], 1) if parsed["last_step_seen"] else None,
           "vram_peak_mib": sampler.peak, "ram_peak_mib": sampler.ram_peak, "ram_baseline_mib": ram_baseline,
           "base_loaded": parsed["base_loaded"], "dit_files_opened": parsed["dit_files"],
           "weights_opened": parsed["opened_weights"], "lora_files": [c["file"] for c in loras],
           "checkpoints": loras, "log": str(log_path),
           "git_commit": meta["git_commit"], "train_config": str(rd / "lora" / "train_config.yaml"),
           "dataset_images": len(list((rd / "dataset").glob("*.png"))),
           "text_cond_check": str(rd / "eval" / "text_cond" / "compare_after.json")}
    problems = []
    if parsed["last_step_seen"] != s["steps"]:
        problems.append(f"完成步數 {parsed['last_step_seen']}，目標 {s['steps']}")
    if rc != 0:
        problems.append(f"AI Toolkit 結束代碼 {rc}")
    if not parsed["base_loaded"] or parsed["other_dit_loaded"]:
        problems.append(f"載入的 DiT 不是 Base：{parsed['dit_files']}")
    if not loras:
        problems.append("沒有產生 LoRA 檔")
    elif len(loras) != s["steps"] // s["save_every"]:
        problems.append(f"LoRA 檔 {len(loras)} 個，應有 {s['steps'] // s['save_every']} 個（每 {s['save_every']} 步）")
    out["problems"] = problems
    print(f"訓練 {seconds}s，結束代碼 {rc}，最後步數 {parsed['last_step_seen']}，loss {out['loss_first']} → "
          f"{out['loss_last']}，VRAM 峰值 {sampler.peak} MiB，RAM 峰值 {sampler.ram_peak} MiB")
    print(f"DiT：{parsed['dit_files']}\nLoRA：{loras}")
    if problems:
        write_json(rd / "eval" / "stage5.json", out)
        sys.exit("階段 5 有問題，停止：\n  " + "\n  ".join(problems))
    mark_done(rd, "stage5", out)
    print("階段 5 完成")


def do_reparse(char, pipe, rd, args):
    """只重新解析 lora\train.log（不重新訓練），更新 stage5.json 的步數與 loss 欄位。"""
    tc = pipe["training"]
    meta = read_json(rd / "lora" / "train_meta.json", None)
    out = read_json(rd / "eval" / "stage5.json", None)
    s = tc[meta["scale"]]
    parsed = parse_log((rd / "lora" / "train.log").read_text(encoding="utf-8", errors="replace"), tc, s["steps"])
    out.update({"last_step_seen": parsed["last_step_seen"], "loss_first": parsed["losses"][0],
                "loss_last": parsed["losses"][-1], "loss_min": min(parsed["losses"]),
                "loss_count": len(parsed["losses"]), "loss_by_step": parsed["loss_by_step"],
                "seconds_per_step": round(out["seconds"] / parsed["last_step_seen"], 1),
                "reparsed_at": now_iso()})
    if parsed["last_step_seen"] != s["steps"]:
        sys.exit(f"完成步數 {parsed['last_step_seen']}，目標 {s['steps']}")
    mark_done(rd, "stage5", out)
    print(f"步數 {out['last_step_seen']}，loss {out['loss_first']} → {out['loss_last']}（最低 {out['loss_min']}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train", "reparse"])
    add_common_args(ap)
    ap.add_argument("--scale", default="smoke")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    {"prepare": do_prepare, "train": do_train, "reparse": do_reparse}[args.mode](char, pipe, rd, args)


if __name__ == "__main__":
    main()
