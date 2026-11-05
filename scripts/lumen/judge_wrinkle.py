"""皺紋分割（wrinkle 環境：C:\\Lumen\\envs\\wrinkle；configs\\judge\\judge.yaml 的 wrinkle、docs/judge-featsel-plan.md 10.3）。
FFHQ-Wrinkle stage2 U-Net（labhai/ffhq-wrinkle-dataset，固定 commit）＋ BiSeNet 臉部分割（zllrunning/face-parsing.PyTorch，固定 commit）。
只在本機做個人非商業研究；權重不進 Git、不散布（Jacky 2026-11-04 決定 2）。

流程（每張圖）：
1. FFHQ 式對齊：NVlabs ffhq-dataset 的 recreate_aligned_images 做法（68 點：眼、嘴角）→ 1024²；68 點取自 InsightFace
   landmark_3d_68 的 x、y（qc 環境 judge_wrinkle_lmk.py 先算好，<資料夾>\\wrinkle\\landmarks.jsonl）。
2. BiSeNet：對齊圖以 PIL BILINEAR 縮到 512²、ImageNet 正規化 → argmax → 最近鄰放大到 1024²（同 scipy zoom order 0）；
   保留類別 1（皮膚）、10（鼻子），其他遮成 0（face_masking.py）。
3. texture map：論文式 (1) T = (1 − I／(1 + I_G)) × 255，σ 5、21×21；灰階、範圍、clip 依 texcheck 選出的變體；遮罩外 = 0。
4. U-Net：RGB（遮罩外 = 0）＋ texture，各 /255 × 2 − 1，4 通道 1024² → argmax（同 inference.py）。
輸出（只在 L:）：<資料夾>\\wrinkle\\masks\\<sha>.png（皺紋 0／255）、<sha>_skin.png（類別 1、10）、<sha>.json（對齊的仿射矩陣）。
分區與面積比例在 qc 環境算（judge_wrinkle_lmk.py regions；沿用 skin_retouch 的區域定義）。

安全（Jacky 2026-11-04 決定 3）：
- torch.load 一律 weights_only=True；不加任何白名單（若需要才列出並停下回報），不做完整 unpickle。
- 載入時禁止任何下載（BiSeNet 的 Resnet18.init_weight 會去抓 ImageNet resnet18 → 改成不動作；之後整個 state_dict 由 79999_iter.pth 覆蓋）。
- TORCH_HOME、HF_HOME、XDG_CACHE_HOME 指到 wrinkle.root 底下。

模式：
    fetch     下載 4 個檔案（zip 內的檔案以 HTTP Range 只取該檔，CRC 檢查）→ <root>\\weights.json（SHA-256）
    texcheck  FFHQ 00001：自行產生 texture map 的各變體 vs 官方弱標記 → <資料夾>\\wrinkle\\texcheck.json（判定規則在 judge.yaml）
    smoke     1 張（--sha）：VRAM／RAM 峰值、每張秒數；遮罩存檔；結束時檢查 C 槽新檔 → <資料夾>\\wrinkle\\smoke.json
    infer     --shas 檔案（每行一個 sha256）的圖 → masks\\（可續跑）
"""
import argparse
import csv
import hashlib
import io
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
import zlib
from pathlib import Path

import yaml

APP = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
WC = CFG["wrinkle"]
ROOT = Path(WC["root"])
for _k, _sub in (("TORCH_HOME", "torch"), ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "cache")):
    os.environ[_k] = str(ROOT / _sub)
STAGE = os.environ.get("LUMEN_JUDGE_STAGE", "stage3_v3")
DATA = Path(CFG["out_dir"]) / CFG[STAGE].get("data_subdir", "")
WDIR = DATA / "wrinkle"
MASKS = WDIR / "masks"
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
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def fpath(key):
    return ROOT / WC["files"][key]["file"]


# ---------- fetch ----------
def drive_url(i):
    return f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t"


class RangeFile(io.RawIOBase):
    """HTTP Range 讀取遠端檔案（只取 zip 的目錄與指定成員，不下載整個 zip）。"""

    def __init__(self, url, ctx):
        self.url, self.ctx, self.pos, self.fetched = url, ctx, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), context=ctx, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, context=self.ctx, timeout=300) as r:
            b = r.read()
        self.pos += len(b)
        self.fetched += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def do_fetch(args):
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    rec = {"code": {"ffhq_wrinkle": WC["code_commit"], "face_parsing": WC["faceparse_commit"]}, "files": []}
    for key, f in WC["files"].items():
        dst = ROOT / f["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = drive_url(f["drive_id"])
        r = {"key": key, "drive_id": f["drive_id"], "member": f.get("member"), "file": str(dst)}
        if dst.exists() and dst.stat().st_size == f["bytes"]:
            r.update(bytes=dst.stat().st_size, sha256=sha256(dst), note="已存在，未重新下載")
            rec["files"].append(r)
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"{now()} 下載 {key}（{f['bytes']} bytes）", flush=True)
        if f.get("member"):
            # zip 目錄只讀結尾（Range）→ 成員的本機標頭 → 壓縮資料一次以 Range 串流下載、自行解壓並檢查 CRC
            # （2026-11-04 第 1 次：經 zipfile 讀成員時每 4 KB 就 seek 一次、緩衝失效，太慢，已中止）
            rf = RangeFile(url, ctx)
            with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20)) as z:
                info = z.getinfo(f["member"])
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                sys.exit(f"{key}：不支援的壓縮方式 {info.compress_type}")
            rf.seek(info.header_offset)
            hdr = rf.read(30)
            if hdr[:4] != b"PK\x03\x04":
                sys.exit(f"{key}：本機標頭不符")
            n_name, n_extra = int.from_bytes(hdr[26:28], "little"), int.from_bytes(hdr[28:30], "little")
            start = info.header_offset + 30 + n_name + n_extra
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + info.compress_size - 1}"})
            dec = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
            crc, got = 0, 0
            with urllib.request.urlopen(req, context=ctx, timeout=300) as src, open(tmp, "wb") as out:
                for b in iter(lambda: src.read(1 << 20), b""):
                    got += len(b)
                    d = dec.decompress(b) if dec else b
                    crc = zlib.crc32(d, crc)
                    out.write(d)
                if dec:
                    d = dec.flush()
                    crc = zlib.crc32(d, crc)
                    out.write(d)
            if got != info.compress_size or crc != info.CRC:
                tmp.unlink()
                sys.exit(f"{key}：下載不完整或 CRC 不符（{got}/{info.compress_size}，crc {crc:08x} ≠ {info.CRC:08x}）")
            r.update(zip_bytes=rf.size, range_bytes_fetched=rf.fetched + got, crc32=f"{info.CRC:08x}")
        else:
            with urllib.request.urlopen(url, context=ctx, timeout=300) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
        if tmp.stat().st_size != f["bytes"]:
            sys.exit(f"{key} 大小不符：{tmp.stat().st_size} ≠ {f['bytes']}")
        tmp.replace(dst)
        r.update(bytes=dst.stat().st_size, sha256=sha256(dst), downloaded_at=now())
        rec["files"].append(r)
    rec["finished_at"] = now()
    write_json(ROOT / "weights.json", rec)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


# ---------- 模型（weights_only=True、禁止下載） ----------
def block_downloads():
    import torch
    import torch.hub
    import torch.utils.model_zoo as mz

    def no_download(url, *a, **k):
        raise RuntimeError(f"載入時不允許下載：{url}")
    torch.hub.download_url_to_file = no_download
    torch.hub.load_state_dict_from_url = no_download
    mz.load_url = no_download


def strict_load(p):
    """weights_only=True；失敗就停（不加白名單、不完整 unpickle）。回傳 (state_dict, 頂層結構說明)。"""
    import torch
    try:
        ck = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"STOP：{p} 無法以 weights_only=True 載入：{type(e).__name__}: {e}")
    desc = {k: type(v).__name__ for k, v in ck.items()} if isinstance(ck, dict) else type(ck).__name__
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}   # 同 inference.load_checkpoint
    nt = sum(1 for v in sd.values() if not hasattr(v, "shape"))
    return sd, {"top_level": desc, "tensors": len(sd) - nt, "non_tensor_entries": nt}


def load_bisenet(device):
    sys.path.insert(0, WC["faceparse_dir"])
    import resnet   # face-parsing 的 resnet.py
    resnet.Resnet18.init_weight = lambda self: None   # 原本會下載 ImageNet resnet18；之後整個 state_dict 由 79999_iter.pth 覆蓋
    from model import BiSeNet
    sys.path.pop(0)
    net = BiSeNet(n_classes=19)
    sd, info = strict_load(fpath("bisenet"))
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval(), info


def load_unet(device):
    sys.path.insert(0, WC["code_dir"])
    from unet.unet_model import UNet
    sys.path.pop(0)
    net = UNet(n_channels=4, n_classes=2, bilinear=True)   # inference.py create_model（UNet、4 通道、2 類）
    sd, info = strict_load(fpath("unet"))
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval(), info


# ---------- 影像處理 ----------
def scipy_zoom_nearest(lab, out):
    """scipy.ndimage.zoom(order=0, grid_mode=False) 的最近鄰對應：輸出 i → 輸入 round(i × (n_in − 1)／(n_out − 1))。"""
    import numpy as np
    n = lab.shape[0]
    idx = np.floor(np.arange(out) * (n - 1) / (out - 1) + 0.5).astype(int)
    return lab[np.ix_(idx, idx)]


def parse_face(net, rgb, device):
    """rgb：1024² uint8 → 類別圖 1024²（BiSeNet 在 512²）。"""
    import numpy as np
    import torch
    from PIL import Image
    im = Image.fromarray(rgb).resize((WC["parse_size"],) * 2, Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
    mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = ((x - mean) / std)[None].to(device)
    with torch.no_grad():
        lab = net(x)[0].argmax(1)[0].cpu().numpy().astype(np.uint8)
    return scipy_zoom_nearest(lab, rgb.shape[0])


def gray(rgb, method):
    import cv2
    import numpy as np
    from PIL import Image
    if method == "pil_L":
        return np.asarray(Image.fromarray(rgb).convert("L"), np.float32)
    if method == "cv2":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return rgb.astype(np.float32).mean(2)


def texture_raw(I):
    import cv2
    t = WC["texture"]
    G = cv2.GaussianBlur(I, (t["ksize"], t["ksize"]), t["sigma"])
    return (1.0 - I / (1.0 + G)) * 255.0


def to_u8(T, how):
    import numpy as np
    if how == "clip_round":
        return np.clip(np.round(T), 0, 255).astype(np.uint8)
    if how == "clip_floor":
        return np.floor(np.clip(T, 0, 255)).astype(np.uint8)
    if how == "wrap":
        return (np.trunc(T).astype(np.int64) & 255).astype(np.uint8)
    return np.clip(np.round(np.abs(T)), 0, 255).astype(np.uint8)   # abs


VARIANTS = [(g, s, c) for g in ("pil_L", "cv2", "mean") for s in ("0_255", "0_1") for c in ("clip_round", "clip_floor", "wrap", "abs")]


def texture(rgb, variant):
    g, s, c = variant
    I = gray(rgb, g)
    if s == "0_1":
        I = I / 255.0
    return to_u8(texture_raw(I), c)


def chosen_variant():
    p = WDIR / "texcheck.json"
    if not p.exists():
        sys.exit("缺少 texcheck.json（先跑 texcheck）")
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d.get("pass"):
        sys.exit("texcheck 未通過，停止")
    return tuple(d["best"]["variant"])


def ffhq_align(img, lm68, out=1024, transform_size=4096):
    """NVlabs ffhq-dataset recreate_aligned_images（enable_padding=True）。回傳 (對齊圖 PIL, 原圖座標 → 對齊座標的 2×3 仿射)。
    差異：padding 區的模糊用 cv2.GaussianBlur（原本 scipy.ndimage.gaussian_filter；只影響補邊，臉部之外）。"""
    import cv2
    import numpy as np
    from PIL import Image
    lm = np.asarray(lm68, np.float64)
    eye_left, eye_right = lm[36:42].mean(0), lm[42:48].mean(0)
    eye_avg, eye_to_eye = (eye_left + eye_right) * 0.5, eye_right - eye_left
    mouth_avg = (lm[48] + lm[54]) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2
    scale, off = 1.0, np.zeros(2)          # 原圖座標 p → 目前影像座標 p × scale + off
    shrink = int(np.floor(qsize / out * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, Image.LANCZOS)
        quad /= shrink
        qsize /= shrink
        scale /= shrink
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0), min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]
        off -= crop[0:2]
    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0), max(pad[2] - img.size[0] + border, 0), max(pad[3] - img.size[1] + border, 0))
    if max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        a = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "reflect")
        h, w, _ = a.shape
        yy, xx, _ = np.ogrid[:h, :w, :1]
        m = np.maximum(1.0 - np.minimum(np.float32(xx) / pad[0], np.float32(w - 1 - xx) / pad[2]),
                       1.0 - np.minimum(np.float32(yy) / pad[1], np.float32(h - 1 - yy) / pad[3]))
        blur = qsize * 0.02
        a += (cv2.GaussianBlur(a, (0, 0), blur) - a) * np.clip(m * 3.0 + 1.0, 0.0, 1.0)
        a += (np.median(a, axis=(0, 1)) - a) * np.clip(m, 0.0, 1.0)
        img = Image.fromarray(np.uint8(np.clip(np.rint(a), 0, 255)), "RGB")
        quad += pad[:2]
        off += pad[:2]
    img = img.transform((transform_size,) * 2, Image.QUAD, (quad + 0.5).flatten(), Image.BILINEAR)
    if out < transform_size:
        img = img.resize((out, out), Image.LANCZOS)
    # quad 為平行四邊形：目前座標 s = q0 + B @ [u, v]／out（u 往右 = q3 − q0、v 往下 = q1 − q0）
    B = np.stack([quad[3] - quad[0], quad[1] - quad[0]], 1)
    Bi = np.linalg.inv(B) * out
    A = np.zeros((2, 3))
    A[:, :2] = Bi * scale
    A[:, 2] = Bi @ (off - quad[0])
    return img, A


class Segmenter:
    def __init__(self, device):
        import torch
        block_downloads()
        self.torch, self.device = torch, device
        t = time.time()
        self.parse_net, self.bisenet_info = load_bisenet(device)
        self.unet, self.unet_info = load_unet(device)
        self.load_sec = round(time.time() - t, 1)
        self.variant = chosen_variant()

    def __call__(self, path, lm68):
        """→ (對齊圖 uint8, 皺紋 0/1, 皮膚遮罩 0/1, 仿射 A)。"""
        import numpy as np
        from PIL import Image
        torch = self.torch
        img = Image.open(path).convert("RGB")
        al, A = ffhq_align(img, lm68, out=WC["img_size"])
        rgb = np.asarray(al, np.uint8)
        lab = parse_face(self.parse_net, rgb, self.device)
        keep = np.isin(lab, WC["keep_classes"])
        tex = texture(rgb, self.variant) * keep
        masked = rgb * keep[..., None]
        x = np.concatenate([masked.transpose(2, 0, 1).astype(np.float32), tex[None].astype(np.float32)], 0) / 255.0 * 2.0 - 1.0
        with torch.inference_mode():
            pred = self.unet(torch.from_numpy(x)[None].to(self.device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return rgb, pred, keep.astype(np.uint8), A


# ---------- texcheck ----------
def do_texcheck(args):
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    block_downloads()
    crit = WC["texcheck_pass"]
    rgb = np.asarray(Image.open(fpath("ffhq_image")).convert("RGB"), np.uint8)
    off_img = Image.open(fpath("weak_mask"))
    official = np.asarray(off_img, np.uint8)
    res = {"started_at": now(), "ffhq_image": str(fpath("ffhq_image")), "weak_mask": str(fpath("weak_mask")),
           "official": {"mode": off_img.mode, "shape": list(official.shape), "min": int(official.min()), "max": int(official.max()),
                        "mean": round(float(official.mean()), 3), "frac_zero": round(float((official == 0).mean()), 4),
                        "frac_255": round(float((official == 255).mean()), 5),
                        "percentiles_nonzero": {p: float(np.percentile(official[official > 0], p)) for p in (1, 50, 90, 99, 99.9)}},
           "criteria": crit}
    if official.ndim != 2 or official.shape != rgb.shape[:2]:
        res["pass"] = False
        res["stop"] = f"官方弱標記不是 {rgb.shape[:2]} 的單通道灰階：{off_img.mode} {official.shape}"
        write_json(WDIR / "texcheck.json", res)
        sys.exit(res["stop"])
    device = WC["device"] if torch.cuda.is_available() else "cpu"
    net, info = load_bisenet(device)
    lab = parse_face(net, rgb, device)
    keep = np.isin(lab, WC["keep_classes"])
    k = crit["erode_px"]
    R = cv2.erode(keep.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    off_nz = official > 0
    res["mask"] = {"bisenet": info, "ours_frac": round(float(keep.mean()), 4), "R_pixels": int(R.sum()),
                   "official_nonzero_frac": round(float(off_nz.mean()), 4),
                   "official_nonzero_outside_ours": int((off_nz & ~keep).sum()),
                   "official_nonzero_outside_ours_frac_of_nonzero": round(float((off_nz & ~keep).sum() / max(1, off_nz.sum())), 5)}
    rows = []
    for v in VARIANTS:
        t = texture(rgb, v) * keep
        d = t.astype(np.float64) - official.astype(np.float64)
        a, b = t[R].astype(np.float64), official[R].astype(np.float64)
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
        rows.append({"variant": list(v), "mae_R": round(float(np.abs(d[R]).mean()), 4), "r_R": None if r is None else round(r, 5),
                     "within1_R": round(float((np.abs(d[R]) <= 1).mean()), 4), "within2_R": round(float((np.abs(d[R]) <= 2).mean()), 4),
                     "exact_R": round(float((d[R] == 0).mean()), 4), "maxabs_R": int(np.abs(d[R]).max()),
                     "mae_all": round(float(np.abs(d).mean()), 4), "exact_all": round(float((d == 0).mean()), 4),
                     "ours_R": {"min": int(t[R].min()), "max": int(t[R].max()), "mean": round(float(t[R].mean()), 3)}})
    rows.sort(key=lambda x: x["mae_R"])
    res["variants"] = rows
    best = rows[0]
    res["best"] = best
    res["pass"] = bool(best["mae_R"] <= crit["max_mae"] and best["r_R"] is not None and best["r_R"] >= crit["min_r"])
    # 目視用（只在 L:）：自己的 texture（最佳變體）、官方、差異
    vis = WDIR / "texcheck"
    vis.mkdir(parents=True, exist_ok=True)
    tb = texture(rgb, tuple(best["variant"])) * keep
    Image.fromarray(tb).save(vis / "ours_00001.png")
    Image.fromarray(np.clip(np.abs(tb.astype(int) - official.astype(int)) * 16, 0, 255).astype(np.uint8)).save(vis / "absdiff_x16_00001.png")
    Image.fromarray((keep * 255).astype(np.uint8)).save(vis / "ours_mask_00001.png")
    res["vis_dir"] = str(vis)
    res["c_drive_new_files"] = c_drive_new_files(T0)
    res["finished_at"] = now()
    write_json(WDIR / "texcheck.json", res)
    print(json.dumps({k: res[k] for k in ("official", "mask", "best", "pass")}, ensure_ascii=False, indent=1))
    print("前 6 個變體：")
    for x in rows[:6]:
        print(json.dumps(x, ensure_ascii=False))
    if not res["pass"]:
        sys.exit("STOP：texture map 對照不通過")


# ---------- C 槽檢查、峰值 ----------
WATCH_EXT = {".png", ".jpg", ".jpeg", ".webp", ".pth", ".pt", ".bin", ".safetensors", ".ckpt", ".onnx", ".zip", ".tar", ".npy"}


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


def smi_used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


class Peaks:
    def __init__(self):
        import psutil
        self.proc, self.ram, self.smi, self.stop = psutil.Process(), [], [], threading.Event()
        self.base = smi_used()
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        while not self.stop.is_set():
            try:
                self.ram.append(self.proc.memory_info().rss)
                self.smi.append(smi_used())
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(0.5)

    def done(self):
        import torch
        self.stop.set()
        self.th.join()
        return {"process_rss_peak_mib": round(max(self.ram) / 2**20) if self.ram else None, "gpu_used_before_mib": self.base,
                "nvidia_smi_peak_used_mib": max(self.smi) if self.smi else None,
                "nvidia_smi_peak_minus_before_mib": (max(self.smi) - self.base) if self.smi else None,
                "torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else None}


def landmarks():
    p = WDIR / "landmarks.jsonl"
    if not p.exists():
        sys.exit(f"缺少 {p}（先在 qc 環境跑 judge_wrinkle_lmk.py landmarks）")
    return {d["sha256"]: d for d in map(json.loads, filter(str.strip, open(p, encoding="utf-8")))}


def save_outputs(sha, rgb, pred, keep, A, extra):
    from PIL import Image
    MASKS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred * 255).save(MASKS / f"{sha}.png")
    Image.fromarray(keep * 255).save(MASKS / f"{sha}_skin.png")
    Image.fromarray(rgb).save(MASKS / f"{sha}_aligned.png")
    write_json(MASKS / f"{sha}.json", {"sha256": sha, "affine_orig_to_aligned": A.tolist(), "size": int(rgb.shape[0]), **extra})


def do_smoke(args):
    import torch
    lms = landmarks()
    d = lms.get(args.sha) if args.sha else next(iter(lms.values()))
    if d is None:
        sys.exit(f"landmarks.jsonl 沒有 {args.sha}")
    pk = Peaks()
    res = {"sha256": d["sha256"], "image": d["path"], "started_at": now()}
    seg = Segmenter(WC["device"])
    res.update(load_sec=seg.load_sec, unet=seg.unet_info, bisenet=seg.bisenet_info, variant=list(seg.variant))
    out = seg(d["path"], d["lm68"])        # 暖機
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t = time.time()
        out2 = seg(d["path"], d["lm68"])
        torch.cuda.synchronize()
        ts.append(round(time.time() - t, 3))
    import numpy as np
    res.update(sec_per_image=ts, repeat_same=bool(np.array_equal(out[1], out2[1])), peaks=pk.done(),
               wrinkle_px=int(out[1].sum()), skin_px=int(out[2].sum()),
               wrinkle_frac_of_skin=round(float(out[1].sum() / max(1, out[2].sum())), 5),
               wrinkle_outside_skin_px=int((out[1] & (1 - out[2])).sum()))
    save_outputs(d["sha256"], *out, {"variant": list(seg.variant)})
    res["outputs"] = str(MASKS)
    res["c_drive_new_files"] = c_drive_new_files(T0)
    res["finished_at"] = now()
    write_json(WDIR / "smoke.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def do_infer(args):
    lms = landmarks()
    shas = [s.strip() for s in open(args.shas, encoding="utf-8") if s.strip()]
    miss = [s for s in shas if s not in lms]
    if miss:
        sys.exit(f"landmarks.jsonl 缺 {len(miss)} 張")
    todo = [s for s in shas if not (MASKS / f"{s}.json").exists()]
    pk = Peaks()
    seg = Segmenter(WC["device"])
    print(f"{now()} 載入 {seg.load_sec} 秒；{len(shas)} 張，待算 {len(todo)}", flush=True)
    t = time.time()
    for n, s in enumerate(todo, 1):
        d = lms[s]
        save_outputs(s, *seg(d["path"], d["lm68"]), {"variant": list(seg.variant)})
        if n % 50 == 0 or n == len(todo):
            print(f"{now()} {n}/{len(todo)}", flush=True)
    res = {"finished_at": now(), "images": len(shas), "computed": len(todo), "seconds": round(time.time() - t, 1),
           "load_sec": seg.load_sec, "peaks": pk.done(), "c_drive_new_files": c_drive_new_files(T0)}
    write_json(WDIR / f"infer_{Path(args.shas).stem}.json", res)
    print(json.dumps(res, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fetch", "texcheck", "smoke", "infer"])
    ap.add_argument("--sha", help="smoke：指定圖片（sha256）")
    ap.add_argument("--shas", help="infer：sha256 清單檔")
    args = ap.parse_args()
    {"fetch": do_fetch, "texcheck": do_texcheck, "smoke": do_smoke, "infer": do_infer}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
