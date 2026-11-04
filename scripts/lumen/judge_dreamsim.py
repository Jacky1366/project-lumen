"""DreamSim 特徵（dreamsim 環境：C:\\Lumen\\envs\\dreamsim；configs\\judge\\judge.yaml 的 dreamsim、docs/judge-featsel-plan.md 第 11 節）。

特徵（每張有臉的圖 2 個；DreamSim 距離，越小越像）：
- dreamsim_tight_ref1：臉部緊密裁切（features.crop_tight_expand，同盲測頁）vs Ref1 的同樣裁切
- dreamsim_full_ref1：整張圖 vs Ref1 整張圖
臉框取自 <資料夾>\\features.csv 的 bbox（InsightFace，qc 環境已算好）；Ref1 的臉框取自 <out_dir>\\ref1_bbox.json。

安全與位置（Jacky 2026-11-04）：
- 所有快取與權重在 dreamsim.root（L:\\LumenData\\models\\dreamsim\\）：TORCH_HOME、HF_HOME、XDG_CACHE_HOME、checkpoint。
- DINO 的 torch.hub 程式碼固定在 dino_commit：自行下載該 commit 的 zip（記錄 SHA-256）並解壓，以 source='local' 載入，
  不讓 dreamsim 去抓 main。
- torch.load 一律 weights_only=True（包成強制版本；torch.hub.load_state_dict_from_url 也經過它）。
- 下載的每個檔案記錄 SHA-256 → <root>\\weights.json（fetch）；載入後列出 root 底下所有檔案的 SHA-256 → files.json（確認沒有多下載）。

模式：
    fetch    下載 ensemble checkpoint zip、DINO 的 commit zip、DINO ViT-B/16 權重 → 解壓 → weights.json
    smoke    1 張（--sha 或資料表第一張）：GPU 載入時間、VRAM 峰值、每張秒數（暖機後 3 次）；另以 CPU 量 1 次（只記錄）
             → <資料夾>\\dreamsim_smoke.json；結束時檢查 C 槽新檔
    features 全部有臉的圖 → <資料夾>\\dreamsim.csv（可續跑：dreamsim_partial.jsonl）
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

APP = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
DC = CFG["dreamsim"]
ROOT = Path(DC["root"])
CKPT = ROOT / "ckpt"            # dreamsim 的 cache_dir（也是它 torch.hub.set_dir 的位置）
HUB = ROOT / "hub"
for k, sub in (("TORCH_HOME", "torch"), ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "cache")):
    os.environ[k] = str(ROOT / sub)
STAGE = os.environ.get("LUMEN_JUDGE_STAGE", "stage3_v3")
DATA = Path(CFG["out_dir"]) / CFG[STAGE].get("data_subdir", "")
REF1 = Path(r"L:\LumenData\characters\luna\reference\ref1.png")
T0 = time.time()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def write_json(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- fetch ----------
def download(url, dst):
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, context=ctx, timeout=120) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh, 1 << 20)
    tmp.replace(dst)
    return {"url": url, "file": str(dst), "bytes": dst.stat().st_size, "sha256": sha256(dst), "downloaded_at": now()}


def dino_dir():
    return HUB / f"dino_{DC['dino_commit']}"


def do_fetch(args):
    for d in (CKPT, HUB, CKPT / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)
    rec = {"type": DC["type"], "files": []}
    # 1. DreamSim ensemble checkpoint（dreamsim 自己的 download_weights 也是下載到 cache_dir\pretrained.zip 再解壓）
    z = CKPT / "pretrained.zip"
    if not z.exists():
        print(f"{now()} 下載 {DC['ckpt_url']}", flush=True)
        rec["files"].append(download(DC["ckpt_url"], z))
    else:
        rec["files"].append({"url": DC["ckpt_url"], "file": str(z), "bytes": z.stat().st_size, "sha256": sha256(z),
                             "note": "已存在，未重新下載"})
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        for n in names:   # 防止路徑穿越
            if n.startswith(("/", "\\")) or ".." in Path(n).parts:
                sys.exit(f"zip 內有不安全的路徑：{n}")
        zf.extractall(CKPT)
    rec["ckpt_zip_entries"] = len(names)
    # 2. DINO 程式碼（固定 commit）
    dz = HUB / f"dino_{DC['dino_commit']}.zip"
    url = f"https://github.com/{DC['dino_repo']}/archive/{DC['dino_commit']}.zip"
    if not dz.exists():
        print(f"{now()} 下載 {url}", flush=True)
        rec["files"].append(dict(download(url, dz), commit=DC["dino_commit"]))
    else:
        rec["files"].append({"url": url, "file": str(dz), "sha256": sha256(dz), "commit": DC["dino_commit"], "note": "已存在"})
    if not dino_dir().exists():
        with zipfile.ZipFile(dz) as zf:
            top = {n.split("/")[0] for n in zf.namelist()}
            if len(top) != 1:
                sys.exit(f"DINO zip 結構不符：{top}")
            zf.extractall(HUB)
        (HUB / top.pop()).rename(dino_dir())
    # 3. DINO ViT-B/16 預訓練權重（hubconf 的 pretrained=True 會從 dl.fbaipublicfiles 下載到 <hub dir>\checkpoints\）
    wf = CKPT / "checkpoints" / Path(DC["dino_weights_url"]).name
    if not wf.exists():
        print(f"{now()} 下載 {DC['dino_weights_url']}", flush=True)
        rec["files"].append(download(DC["dino_weights_url"], wf))
    else:
        rec["files"].append({"url": DC["dino_weights_url"], "file": str(wf), "sha256": sha256(wf), "note": "已存在"})
    rec["extracted"] = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(CKPT.rglob("*"))
                        if p.is_file() and p.suffix in (".pth", ".tar", ".safetensors", ".bin", ".json")
                        and p.name != "pretrained.zip"}
    rec["finished_at"] = now()
    write_json(ROOT / "weights.json", rec)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


# ---------- 模型 ----------
def load_model(device):
    import torch
    _load = torch.load

    def safe_load(*a, **k):   # 一律 weights_only=True（Jacky 2026-11-04 決定 3 的原則同樣套用在 DreamSim）
        k["weights_only"] = True
        return _load(*a, **k)
    torch.load = safe_load
    _hub_load = torch.hub.load
    want = f"{DC['dino_repo']}:main"

    def pinned_hub_load(repo, model, *a, **k):
        if repo != want:
            raise RuntimeError(f"未預期的 torch.hub.load：{repo}（只允許 {want} → 固定 commit）")
        if not dino_dir().exists():
            raise RuntimeError(f"缺少 {dino_dir()}（先跑 fetch）")
        return _hub_load(str(dino_dir()), model, *a, source="local", **k)
    torch.hub.load = pinned_hub_load

    def no_download(url, *a, **k):   # 權重只由 fetch 下載（記錄 SHA-256）；載入時不允許任何下載
        raise RuntimeError(f"載入時不允許下載：{url}（先跑 fetch）")
    torch.hub.download_url_to_file = no_download
    from dreamsim import dreamsim
    model, preprocess = dreamsim(pretrained=True, device=device, cache_dir=str(CKPT), dreamsim_type=DC["type"])
    torch.hub.load = _hub_load
    return model, preprocess


def crop_box(bbox, expand, w, h):   # 同 judge_dataset.crop_box（盲測頁的臉部裁切）
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + expand) / 2
    return tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))


class Feat:
    def __init__(self, device):
        import torch
        from PIL import Image
        self.torch, self.Image, self.device = torch, Image, device
        t = time.time()
        self.model, self.pre = load_model(device)
        self.load_sec = round(time.time() - t, 1)
        self.expand = CFG["features"]["crop_tight_expand"]
        ref_bbox = json.loads((Path(CFG["out_dir"]) / "ref1_bbox.json").read_text(encoding="utf-8"))["bbox"]
        r = Image.open(REF1).convert("RGB")
        with torch.no_grad():
            self.ref = {"tight": self.embed(r.crop(crop_box(ref_bbox, self.expand, *r.size))), "full": self.embed(r)}

    def embed(self, im):
        return self.model.embed(self.pre(im).to(self.device))

    def __call__(self, path, bbox):
        torch = self.torch
        im = self.Image.open(path).convert("RGB")
        with torch.no_grad():
            e_t = self.embed(im.crop(crop_box(bbox, self.expand, *im.size)))
            e_f = self.embed(im)
            cos = torch.nn.functional.cosine_similarity
            return {"dreamsim_tight_ref1": round(float(1 - cos(e_t, self.ref["tight"], dim=-1)), 5),
                    "dreamsim_full_ref1": round(float(1 - cos(e_f, self.ref["full"], dim=-1)), 5)}


def rows_with_face():
    feats = {r["sha256"]: r for r in csv.DictReader(open(DATA / "features.csv", encoding="utf-8"))}
    imgs = list(csv.DictReader(open(DATA / "images.csv", encoding="utf-8")))
    return [(r, json.loads(feats[r["sha256"]]["bbox"])) for r in imgs if feats[r["sha256"]]["face"] in ("1", "True")]


# ---------- C 槽檢查 ----------
WATCH_EXT = {".png", ".jpg", ".jpeg", ".webp", ".pth", ".pt", ".bin", ".safetensors", ".ckpt", ".onnx", ".zip", ".tar"}


def c_drive_new_files(since):
    roots = [Path(r"C:\Lumen"), Path.home() / ".cache", Path.home() / "AppData" / "Local" / "torch"]
    skip = {Path(r"C:\Lumen\envs").resolve()}
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            if Path(dp).resolve() in skip:
                dns[:] = []
                continue
            for fn in fns:
                p = Path(dp) / fn
                try:
                    if p.suffix.lower() in WATCH_EXT and p.stat().st_mtime >= since:
                        hits.append(str(p))
                except OSError:
                    pass
    return hits


def root_manifest():
    return {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(ROOT.rglob("*")) if p.is_file() and p.suffix.lower() in WATCH_EXT | {".json", ".py"}
            and "hub" not in p.relative_to(ROOT).parts[:1]} | \
           {f"hub/{dino_dir().name}.zip": {"sha256": sha256(HUB / f'{dino_dir().name}.zip')}}


def vram_sampler(stop, out):
    while not stop.is_set():
        try:
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()[0])
            out.append(used)
        except (OSError, ValueError, IndexError):
            pass
        stop.wait(0.5)


def do_smoke(args):
    import torch
    since = time.time()
    rows = rows_with_face()
    r, bbox = next(((r, b) for r, b in rows if r["sha256"] == args.sha), rows[0]) if args.sha else rows[0]
    base = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])
    samples, stop = [], threading.Event()
    th = threading.Thread(target=vram_sampler, args=(stop, samples), daemon=True)
    th.start()
    res = {"image": r["path"], "sha256": r["sha256"], "bbox": bbox, "started_at": now(), "gpu_used_before_mib": base}
    f = Feat(DC["device"])
    res["gpu"] = {"load_sec": f.load_sec}
    out = f(r["path"], bbox)          # 暖機
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t = time.time()
        out2 = f(r["path"], bbox)
        torch.cuda.synchronize()
        ts.append(round(time.time() - t, 3))
    stop.set()
    th.join()
    res["gpu"].update({"features": out, "repeat_same": out2 == out, "sec_per_image": ts,
                       "torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                       "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                       "nvidia_smi_peak_used_mib": max(samples) if samples else None,
                       "nvidia_smi_peak_minus_before_mib": (max(samples) - base) if samples else None})
    del f
    torch.cuda.empty_cache()
    # CPU（只記錄；限制：每張 > 5 秒就停下回報）
    fc = Feat("cpu")
    t = time.time()
    oc = fc(r["path"], bbox)
    res["cpu"] = {"load_sec": fc.load_sec, "sec_per_image": round(time.time() - t, 2), "features": oc,
                  "over_limit": (time.time() - t) > DC["cpu_max_sec_per_image"]}
    res["root_files"] = root_manifest()
    res["c_drive_new_files"] = c_drive_new_files(since)
    res["finished_at"] = now()
    write_json(DATA / "dreamsim_smoke.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def do_features(args):
    rows = rows_with_face()
    part = DATA / "dreamsim_partial.jsonl"
    done = {}
    if part.exists():
        done = {d["sha256"]: d for d in map(json.loads, filter(str.strip, open(part, encoding="utf-8")))}
    todo = [(r, b) for r, b in rows if r["sha256"] not in done]
    exp = yaml.safe_load((APP / "configs" / "judge" / "featsel.yaml").read_text(encoding="utf-8"))["candidates"]["dreamsim"]["expected_images"]
    if len(rows) != exp:
        sys.exit(f"張數不符：有臉的圖 {len(rows)}，featsel.yaml expected_images {exp}")
    since = time.time()
    # 峰值記錄：本程序 RAM（psutil，每 0.5 秒）、nvidia-smi 整張卡使用量（每 0.5 秒）、torch 配置量
    import psutil
    import torch
    proc = psutil.Process()
    ram, smi, stop = [], [], threading.Event()
    base = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])

    def ram_sampler():
        while not stop.is_set():
            try:
                ram.append(proc.memory_info().rss)
            except psutil.Error:
                pass
            stop.wait(0.5)
    ths = [threading.Thread(target=ram_sampler, daemon=True), threading.Thread(target=vram_sampler, args=(stop, smi), daemon=True)]
    for t in ths:
        t.start()
    f = Feat(DC["device"])
    print(f"{now()} DreamSim 載入 {f.load_sec} 秒；{len(rows)} 張，已完成 {len(done)}，待算 {len(todo)}", flush=True)
    with open(part, "a", encoding="utf-8") as fp:
        for n, (r, b) in enumerate(todo, 1):
            d = {"sha256": r["sha256"], **f(r["path"], b)}
            fp.write(json.dumps(d) + "\n")
            fp.flush()
            done[r["sha256"]] = d
            if n % 100 == 0 or n == len(todo):
                print(f"{now()} {n}/{len(todo)}", flush=True)
    stop.set()
    for t in ths:
        t.join()
    peaks = {"process_rss_peak_mib": round(max(ram) / 2**20) if ram else None,
             "gpu_used_before_mib": base, "nvidia_smi_peak_used_mib": max(smi) if smi else None,
             "nvidia_smi_peak_minus_before_mib": (max(smi) - base) if smi else None,
             "torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
             "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
             "seconds": round(time.time() - since, 1), "computed": len(todo), "load_sec": f.load_sec}
    missing = [r["sha256"] for r, _ in rows if r["sha256"] not in done
               or any(done[r["sha256"]].get(k) is None for k in ("dreamsim_tight_ref1", "dreamsim_full_ref1"))]
    if missing:
        sys.exit(f"缺值 {len(missing)} 張")
    cols = ["sha256", "dreamsim_tight_ref1", "dreamsim_full_ref1"]
    with open(DATA / "dreamsim.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r, _ in rows:
            w.writerow({k: done[r["sha256"]][k] for k in cols})
    s = {"finished_at": now(), "images": len(rows), "peaks": peaks, "root_files": root_manifest(), "file": str(DATA / "dreamsim.csv"), "sha256": sha256(DATA / "dreamsim.csv"),
         "c_drive_new_files": c_drive_new_files(since)}
    write_json(DATA / "dreamsim_summary.json", s)
    print(json.dumps(s, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fetch", "smoke", "features"])
    ap.add_argument("--sha", help="smoke：指定圖片（sha256）")
    args = ap.parse_args()
    {"fetch": do_fetch, "smoke": do_smoke, "features": do_features}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
