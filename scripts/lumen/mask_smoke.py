"""遮罩訓練的 20 步冒煙（configs\\mask_smoke.yaml；Jacky 2026-10-26，可選部分的小測試）。不接進正式流程。

    prepare （qc 環境）複製 v0 資料集（圖片＋標註）到 out_dir\\dataset\\；InsightFace 106 點 landmark 產生臉＋頭髮遮罩
             → out_dir\\masks\\（與圖片同檔名，灰階 PNG）、遮罩疊圖 out_dir\\overlay\\；AI Toolkit 設定 → out_dir\\lora\\train_config.yaml
    train   （train 環境）VRAM／RAM 檢查（training.preflight）→ aitk_launch.py 啟動 AI Toolkit（log → lora\\train.log）
             → 檢查：完成步數、Base 載入、LoRA 檔、計時報告出現 get_mask_multiplier（遮罩 loss 路徑有執行）、沒有遮罩讀取錯誤
             → out_dir\\result.json

由 scripts\\run_mask_smoke.ps1 以獨立程序執行。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, _preflight, load, now_iso, read_json, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "mask_smoke.yaml"


def make_mask(app, path, mc):
    import cv2
    import numpy as np
    from m1_score import main_face, read_image
    img = read_image(path)
    f = main_face(app.get(img))
    if f is None:
        return None, None
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    pts = f.landmark_2d_106.astype(np.int32)
    cv2.fillConvexPoly(m, cv2.convexHull(pts), 255)
    x1, y1, x2, y2 = f.bbox
    fw, fh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - mc["hair_center_up"] * fh
    ax = (int(mc["hair_axes"][0] * fw), int(mc["hair_axes"][1] * fh))
    cv2.ellipse(m, (int(cx), int(cy)), ax, 0, 0, 360, 255, -1)
    k = max(3, int(mc["feather"] * fw) | 1)
    m = cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0)
    return m, img


def do_prepare(cfg, args):
    import cv2
    import numpy as np
    from insightface.app import FaceAnalysis
    from s5_train import build_config
    _, pipe = load("luna")
    tc = pipe["training"]
    out = Path(cfg["out_dir"])
    src = Path(cfg["source_dataset"])
    ds, md, ov, lora = out / "dataset", out / "masks", out / "overlay", out / "lora"
    for d in (ds, md, ov, lora):
        d.mkdir(parents=True, exist_ok=True)
    if list(lora.rglob("*.safetensors")):
        sys.exit(f"{lora} 已有 LoRA 檔；不覆蓋")
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    stems, no_face, cover = [], [], {}
    for p in sorted(src.glob("*.png")):
        for ext in (".png", ".txt"):
            s, d = src / f"{p.stem}{ext}", ds / f"{p.stem}{ext}"
            if d.exists() and d.read_bytes() != s.read_bytes():
                sys.exit(f"{d} 已存在且與來源不同；停止")
            if not d.exists():
                d.write_bytes(s.read_bytes())
        m, img = make_mask(app, p, cfg["mask"])
        stems.append(p.stem)
        if m is None:
            no_face.append(p.stem)   # 偵測不到臉：不產生遮罩（AI Toolkit 該圖不套遮罩）
            continue
        cv2.imwrite(str(md / f"{p.stem}.png"), m)
        cover[p.stem] = round(float((m > 127).mean()), 4)
        tint = img.copy()
        tint[..., 2] = np.maximum(tint[..., 2], (m * 0.6).astype(np.uint8))
        cv2.imwrite(str(ov / f"{p.stem}.jpg"), cv2.resize(tint, (tint.shape[1] // 3, tint.shape[0] // 3)))
    s = {**tc[cfg["base"]], **cfg["overrides"]}
    name = f"lumen_luna_mask_smoke_{out.name}"
    c = build_config(tc, s, ds, name, lora)
    proc = c["config"]["process"][0]
    proc["datasets"][0].update({"mask_path": str(md), "mask_min_value": cfg["mask_min_value"]})
    proc["performance_log_every"] = cfg["performance_log_every"]
    (lora / "train_config.yaml").write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_json(out / "prepare.json", {"prepared_at": now_iso(), "images": len(stems), "masks": len(cover),
                                      "no_face": no_face, "mask_cover_frac": cover, "settings": s, "lora_name": name,
                                      "mask_min_value": cfg["mask_min_value"]})
    print(f"資料集 {len(stems)} 張、遮罩 {len(cover)} 張（偵測不到臉 {no_face}）；"
          f"遮罩面積比例 {min(cover.values()):.3f}～{max(cover.values()):.3f}；設定 {lora / 'train_config.yaml'}")


def do_train(cfg, args):
    from comfy_api import VramSampler
    from s5_train import checkpoints, comfy_running, parse_log
    _, pipe = load("luna")
    tc = pipe["training"]
    out = Path(cfg["out_dir"])
    prep = read_json(out / "prepare.json", None)
    if not prep:
        sys.exit("缺少 prepare.json")
    if comfy_running(pipe):
        sys.exit("ComfyUI 仍在執行；訓練前必須關閉（規則 5）")
    retry = tc["pilot_queue"]["preflight_retry"]   # 不足就等 5 分鐘再查，最多 3 次（同試點佇列）
    for attempt in range(retry["retries"] + 1):
        try:
            _preflight(tc["preflight"])
            break
        except SystemExit as e:
            print(f"[{now_iso()}] 第 {attempt + 1} 次檢查不足：{e}", flush=True)
            if attempt == retry["retries"]:
                sys.exit("VRAM／RAM 重試後仍不足；停止（不訓練）")
            time.sleep(retry["wait_seconds"])
    env ={**os.environ, "MODELS_PATH": tc["models_path"], "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
           "PYTHONIOENCODING": "utf-8"}
    log_path = out / "lora" / "train.log"
    cmd = [tc["python"], "-X", "utf8", str(Path(__file__).resolve().parent / "aitk_launch.py"),
           str(out / "lora" / "train_config.yaml"), *tc["forbidden_weight_dirs"]]
    sampler = VramSampler(tc["monitor_interval"])
    sampler.start()
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=tc["aitk_dir"], env=env, stdout=fh, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=cfg.get("timeout", 1800))
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = "timeout"
    seconds = round(time.perf_counter() - t0, 1)
    sampler.stop()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    s = prep["settings"]
    parsed = parse_log(text, tc, s["steps"])
    loras = checkpoints(out / "lora" / prep["lora_name"], prep["lora_name"])
    mask_timer = len(re.findall(r"get_mask_multiplier", text))
    mask_errors = re.findall(r"Error loading image: .*masks.*", text)
    checks = {"return_code_0": rc == 0, "steps_done": parsed["last_step_seen"] == s["steps"],
              "base_loaded": bool(parsed["base_loaded"]) and not parsed["other_dit_loaded"],
              "lora_file": bool(loras), "mask_loss_path_ran": mask_timer > 0, "no_mask_load_errors": not mask_errors,
              "loss_finite": bool(parsed["losses"]) and all(l == l and abs(l) < 1e6 for l in parsed["losses"])}
    res = {"finished_at": now_iso(), "return_code": rc, "seconds": seconds, "last_step_seen": parsed["last_step_seen"],
           "losses": parsed["loss_by_step"], "vram_peak_mib": sampler.peak, "ram_peak_mib": sampler.ram_peak,
           "dit_files": parsed["dit_files"], "lora_files": [c["file"] for c in loras],
           "get_mask_multiplier_lines": mask_timer, "mask_load_errors": mask_errors[:5],
           "checks": checks, "ok": all(checks.values()), "log": str(log_path)}
    write_json(out / "result.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "losses"}, ensure_ascii=False, indent=1))
    if not res["ok"]:
        sys.exit("遮罩冒煙未通過")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train"])
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    {"prepare": do_prepare, "train": do_train}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
