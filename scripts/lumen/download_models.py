"""依設定檔下載模型（M5 m5_angle 起；設定檔例：configs\\m5_angle\\downloads.yaml）。

- 先下載到 staging（L:，hf_hub_download 的 local_dir），比對大小與 SHA-256（來源 LFS 雜湊；來源沒有就只比大小），
  符合才移到 dest\\<檔名>；不符就留在 staging、不移動，記錄後繼續下一個，最後退出碼 1
- dest 已有同名檔且大小、SHA-256 符合 → 跳過（可續跑）；已有但不符 → 不覆蓋，停止（退出碼 1）
- 權杖從環境變數 HF_TOKEN 讀取（load_env.ps1 載入 .env），不印出；HF_HOME、staging、dest 都必須在 L:
- 結果寫到設定檔的 log（每個檔案完成就更新）

用法（以獨立程序執行，見 scripts\\run_download.ps1）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\download_models.py --config configs\\m5_angle\\downloads.yaml [--only vae]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

APP_DIR = Path(__file__).resolve().parents[2]


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def on_l(p):
    return str(p).upper().startswith("L:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", help="只下載這些 name")
    args = ap.parse_args()
    cp = Path(args.config)
    cfg = yaml.safe_load((cp if cp.is_absolute() else APP_DIR / cp).read_text(encoding="utf-8"))
    files = [f for f in cfg["files"] if not args.only or f["name"] in args.only]
    staging, log = Path(cfg["staging"]), Path(cfg["log"])
    bad = [str(p) for p in [os.environ.get("HF_HOME", ""), staging, log, *(f["dest"] for f in files)] if not on_l(p)]
    if bad:
        sys.exit(f"路徑不在 L:（HF_HOME 請先載入 .env）：{bad}")
    free_gb = shutil.disk_usage("L:\\").free / 1e9
    print(f"L: 剩餘 {free_gb:.1f} GB", flush=True)
    if free_gb < cfg["need_free_gb"]:
        sys.exit(f"L: 剩餘空間不足 {cfg['need_free_gb']} GB")

    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    res = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
    res.setdefault("files", {})
    res.update({"config": str(cp), "started_at": now_iso(), "free_gb_before": round(free_gb, 1), "finished_at": None})
    metas = {}
    for repo in sorted({f["repo"] for f in files}):
        info = api.model_info(repo, files_metadata=True)
        metas[repo] = {s.rfilename: {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None} for s in info.siblings}

    def save():
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    for f in files:
        m = metas[f["repo"]].get(f["file"])
        rec = {"repo": f["repo"], "file": f["file"], "expected_size": m and m["size"],
               "expected_sha256": m and m["sha256"]}
        target = Path(f["dest"]) / Path(f["file"]).name
        rec["path"] = str(target)
        if not m:
            rec.update({"status": "來源沒有此檔", "match": False})
            res["files"][f["name"]] = rec
            save()
            print(f"{f['name']}：來源沒有 {f['file']}", flush=True)
            continue

        def check(p):
            size = p.stat().st_size
            digest = sha256(p)
            ok = size == m["size"] and (m["sha256"] is None or digest == m["sha256"])
            return size, digest, ok

        t0 = time.perf_counter()
        if target.exists():
            size, digest, ok = check(target)
            rec.update({"size": size, "sha256": digest, "match": ok,
                        "status": "已存在，符合，跳過" if ok else "已存在但不符（不覆蓋）"})
            if not ok:   # Jacky 2026-10-24：停下來回報，不要覆蓋
                rec["at"] = now_iso()
                res["files"][f["name"]] = rec
                res.update({"finished_at": now_iso(), "all_match": False, "stopped": f"{target} 已存在但不符"})
                save()
                sys.exit(f"{target} 已存在但大小或 SHA-256 不符（{size} B，應為 {m['size']}）；不覆蓋，停止")
        else:
            print(f"下載 {f['repo']}/{f['file']}（{m['size'] / 1e9:.2f} GB）…", flush=True)
            sd = staging / f["repo"].replace("/", "__")
            p = Path(hf_hub_download(repo_id=f["repo"], filename=f["file"], token=token, local_dir=str(sd)))
            size, digest, ok = check(p)
            rec.update({"size": size, "sha256": digest, "match": ok, "seconds": round(time.perf_counter() - t0, 1)})
            if ok:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(p, target)
                rec["status"] = "下載完成，符合，已移到 dest"
            else:
                rec.update({"status": "下載完成但不符（留在 staging，不移動）", "staging_path": str(p)})
        rec["at"] = now_iso()
        res["files"][f["name"]] = rec
        save()
        print(f"  {f['name']}：{rec['status']}；{rec['size']} B（應為 {m['size']}）sha256 {rec['sha256'][:16]}…；"
              f"{rec.get('seconds', 0)} s", flush=True)
    res["finished_at"] = now_iso()
    res["all_match"] = all(r.get("match") for r in res["files"].values())
    save()
    print("全部符合" if res["all_match"] else "有檔案不符，請檢查", flush=True)
    sys.exit(0 if res["all_match"] else 1)


if __name__ == "__main__":
    main()
