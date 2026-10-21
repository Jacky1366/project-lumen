"""下載訓練用模型（M2 階段 5；Jacky 2026-10-21 確認清單與路徑），下載後比對大小與 SHA-256。

- Klein Base（black-forest-labs/flux-3-image-klein-base）：model.safetensors、config.json
  → L:\\LumenData\\models\\aitk\\diffusion_models\\（訓練專用 MODELS_PATH = models\\aitk，避免 AI Toolkit 誤用
  生成用的 Distilled 檔，規則 13）
- 文字編碼器（Comfy-Org/Qwen3-VL）：text_encoders/qwen3vl_4b_bf16.safetensors → models\\aitk\\text_encoders\\
- tokenizer、config 等小檔（Qwen/Qwen3-VL-4B-Instruct）→ HF 快取（HF_HOME）
- VAE 不下載：本機 flux2-vae.safetensors 與 Base 的 ae.safetensors 相同
- 權杖從環境變數 HF_TOKEN 讀取（由 load_env.ps1 載入 .env），不印出
- 結果寫到 L:\\LumenData\\logs\\download_train_models.json

用法（以獨立程序執行，見 scripts\\run_download_train.ps1）：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\download_train_models.py
"""
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

AITK = Path(r"L:\LumenData\models\aitk")
LOG = Path(r"L:\LumenData\logs\download_train_models.json")
BIG = [
    ("black-forest-labs/flux-3-image-klein-base", "model.safetensors", AITK / "diffusion_models"),
    ("black-forest-labs/flux-3-image-klein-base", "config.json", AITK / "diffusion_models"),
    ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors", AITK),
]
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "chat_template.json", "preprocessor_config.json", "video_preprocessor_config.json",
              "generation_config.json"]
NEED_FREE_GB = 25


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_meta(api, repo, filenames):
    info = api.model_info(repo, files_metadata=True)
    out = {}
    for s in info.siblings:
        if s.rfilename in filenames:
            lfs = s.lfs if isinstance(s.lfs, dict) else (vars(s.lfs) if s.lfs else {})
            out[s.rfilename] = {"size": s.size, "sha256": lfs.get("sha256")}
    return out


def main():
    if not str(os.environ.get("HF_HOME", "")).upper().startswith("L:"):
        sys.exit("HF_HOME 未指向 L:（請先載入 .env）")
    free_gb = shutil.disk_usage("L:\\").free / 1e9
    print(f"L: 剩餘 {free_gb:.1f} GB")
    if free_gb < NEED_FREE_GB:
        sys.exit(f"L: 剩餘空間不足 {NEED_FREE_GB} GB")
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    results = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"), "free_gb_before": round(free_gb, 1),
               "files": []}
    jobs = [(r, f, d) for r, f, d in BIG] + [(QWEN_REPO, f, None) for f in QWEN_FILES]
    metas = {}
    for repo in {r for r, _, _ in jobs}:
        metas[repo] = remote_meta(api, repo, {f for r, f, _ in jobs if r == repo})
    ok = True
    for repo, fname, local_dir in jobs:
        t0 = time.perf_counter()
        print(f"下載 {repo}/{fname} …", flush=True)
        kw = {"local_dir": str(local_dir)} if local_dir else {}
        path = hf_hub_download(repo_id=repo, filename=fname, token=token, **kw)
        size = os.path.getsize(path)
        digest = sha256(path)
        m = metas[repo].get(fname, {})
        expected = m.get("sha256")
        match = (size == m.get("size")) and (expected is None or digest == expected)
        ok &= match
        rec = {"repo": repo, "file": fname, "path": path, "size": size, "expected_size": m.get("size"),
               "sha256": digest, "expected_sha256": expected, "match": match,
               "seconds": round(time.perf_counter() - t0, 1)}
        results["files"].append(rec)
        LOG.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {size} B  sha256={digest[:16]}…  {'符合' if match else '不符'}  {rec['seconds']}s", flush=True)
    results["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    results["all_match"] = ok
    LOG.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("全部符合" if ok else "有檔案不符，請檢查")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
