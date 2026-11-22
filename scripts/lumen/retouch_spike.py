"""retouch_spike：生成式局部 inpaint 可行性試驗（Jacky 2026-11-09；spike，非正式流程）。
方法 (e)：FLUX 3 Image Klein Distilled（luna.yaml models.generation，同生成設定），img2img＋SetLatentNoiseMask，
只在「法令紋＋嘴角外側摺痕」遮罩內重畫，再以羽化遮罩貼回原圖（遮罩外像素與原圖逐位元相同）。
不掛參考圖（輸入是生成圖，規則 14a：生成圖不得當參考圖；這裡只是被編輯的圖）、不掛 LoRA、不經 upsampler。
依 Jacky 指示不寫 config：參數寫在本檔 PARAMS，並寫入 run 的 params.json。不改 luna.yaml／pipeline.yaml／流水線程式。
遮罩重用 skin_retouch.region_mask 與 configs/skin_retouch/preview_crease.yaml 的區域定義（唯讀）。

    prepare   （qc）複製 5 張輸入到 input\\（原檔不動，記錄 SHA-256）、算遮罩 → mask\\、C 槽基準、params.json
    generate  （comfy）VRAM／RAM 檢查 → ComfyUI 生成 → raw\\（整張解碼結果，中間檔）
    compose   （qc）羽化遮罩貼回原圖 → retouched\\；驗證遮罩外像素不變；對 Ref1 相似度（只記錄）；
              對照圖 compare\\（全解析度並排、2 倍放大並排、遮罩疊加）→ results.json
    c-check   （qc）C 槽新圖片檢查
--only <id> 只處理一張（冒煙）。由 scripts\\run_retouch_spike.ps1 以獨立程序執行。
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, now_iso, read_json, sha256, write_json  # noqa: E402

sys.path.insert(0, str(SCRIPTS_DIR))

RUN_DIR = Path(r"L:\LumenData\experiments\retouch_spike\20261109_run001")
R2 = Path(r"L:\LumenData\experiments\v01_skinfix\20261031_run002")
A2 = Path(r"L:\LumenData\characters\luna\runs\20261026_v01full001\eval")
PARAMS = {
    # 輸入：Jacky 盲測標「是」且備註含 old（common.note_flags 的規則）
    "inputs": {
        "r2_cu_s5": {"src": str(R2 / "input" / "front_cu_s5.png"), "blind": "v01_skinfix run002 O：是（old 紋路）"},
        "r2_ms_s6": {"src": str(R2 / "input" / "front_ms_s6.png"), "blind": "v01_skinfix run002 O：是（old）"},
        "a2_D_N04orig_s1": {"src": str(A2 / "age2x2_d" / "N04orig_s1_ck1750.png"), "blind": "2×2 D-orig：是（old、紋路）"},
        "a2_B_N02orig_s1": {"src": str(A2 / "age2x2_b" / "N02orig_s1_ck1750.png"), "blind": "2×2 B-orig：是（old、紋路）"},
        "a2_D_E01orig_s1": {"src": str(A2 / "age2x2_d" / "E01orig_s1_ck1750.png"), "blind": "2×2 D-orig：是（old、紋路）"},
    },
    "regions_from": "configs/skin_retouch/preview_crease.yaml",
    # 各自畫遮罩（各自的 protect_margin）後取最大值，同 retouch()。原指示只有前兩區；遮罩預檢（logs\\precheck_*.png）
    # 顯示嘴角下方往下巴的括號摺痕在遮罩外 → Jacky 2026-11-09 同意加入既有的 marionette 區（定義不改）
    "regions": ["nasolabial", "cheek_crease", "marionette"],
    "latent_mask_dilate_px": 16,                  # 送進 SetLatentNoiseMask 的遮罩外擴（給取樣器邊緣空間；貼回仍用原遮罩）
    "prompt": ("a photo of a young woman in her early twenties with a soft smile, smooth youthful cheeks, "
               "natural skin texture with fine pores, soft even lighting"),
    "seed": 20261109,
    "denoise": 0.30,
    "timeout_seconds": 1800,
}


def ensure_dirs():
    for d in ("input", "mask", "raw", "retouched", "compare", "logs", "eval"):
        (RUN_DIR / d).mkdir(parents=True, exist_ok=True)


def ids(args):
    return [args.only] if args.only else list(PARAMS["inputs"])


def face_app(pipe):
    from insightface.app import FaceAnalysis
    sc = pipe["scoring"]["insightface"]
    app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "landmark_2d_106"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    return app


def do_prepare(args):
    import cv2
    import skin_retouch as sr
    from m1_score import main_face, read_image
    ensure_dirs()
    _, pipe = load("luna")
    rcfg = yaml.safe_load((APP_DIR / PARAMS["regions_from"]).read_text(encoding="utf-8"))
    app = face_app(pipe)
    rec = read_json(RUN_DIR / "input" / "inputs.json", {})
    for i in ids(args):
        src, dst = Path(PARAMS["inputs"][i]["src"]), RUN_DIR / "input" / f"{i}.png"
        h = sha256(src)
        if not dst.exists():
            shutil.copyfile(src, dst)
        if sha256(dst) != h:
            sys.exit(f"{dst} 與來源 SHA-256 不同")
        img = read_image(dst)
        f = main_face(app.get(img))
        if f is None:
            sys.exit(f"{i}：偵測不到臉")
        lm = f.landmark_2d_106.astype(float)
        masks = [sr.region_mask(img.shape, lm, rcfg, [n])[0] for n in PARAMS["regions"]]
        mask = np.max(masks, axis=0)
        k = PARAMS["latent_mask_dilate_px"]
        lat = cv2.dilate((mask > 0.02).astype(np.uint8) * 255, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        cv2.imwrite(str(RUN_DIR / "mask" / f"{i}.png"), np.round(mask * 255).astype(np.uint8))
        cv2.imwrite(str(RUN_DIR / "mask" / f"{i}_latent.png"), lat)
        rec[i] = {**PARAMS["inputs"][i], "sha256": h, "size": [img.shape[1], img.shape[0]],
                  "mask_frac": round(float((mask > 0.02).mean()), 4), "bbox": [round(float(v), 1) for v in f.bbox]}
        print(f"{i}：遮罩占 {rec[i]['mask_frac']:.2%}", flush=True)
    write_json(RUN_DIR / "input" / "inputs.json", rec)
    if not (RUN_DIR / "logs" / "c_drive_baseline.json").exists():
        write_json(RUN_DIR / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso()})
    write_json(RUN_DIR / "params.json", {"written_at": now_iso(), "params": PARAMS})


def build_graph(gen, img_name, mask_name, prefix):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gen["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": gen["text_encoder"], "type": gen["clip_type"], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gen["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PARAMS["prompt"]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "7": {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"}},
        "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["8", 0], "mask": ["7", 0]}},
        "10": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["9", 0],
            "seed": PARAMS["seed"], "steps": gen["steps"], "cfg": gen["cfg"], "sampler_name": gen["sampler"],
            "scheduler": gen["scheduler"], "denoise": PARAMS["denoise"]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": prefix}},
    }


def do_generate(args):
    import psutil
    from check_vram import query_vram
    from comfy_api import Comfy, VramSampler, exec_seconds
    char, pipe = load("luna")
    gen = {**char["models"]["generation"], **char["generation"]}
    lim = pipe["preflight"]
    v, ram = query_vram()["free"], round(psutil.virtual_memory().available / 2**20)
    print(f"可用 VRAM {v} MiB（需要 ≥ {lim['min_free_vram_mib']}）、可用 RAM {ram} MiB（需要 ≥ {lim['min_free_ram_mib']}）",
          flush=True)
    if v < lim["min_free_vram_mib"] or ram < lim["min_free_ram_mib"]:
        sys.exit("VRAM／RAM 不足；停止")
    if args.preflight_only:
        return
    comfy = Comfy(pipe["comfy"]["url"], pipe["comfy"]["poll_interval"])
    if not comfy.alive():
        sys.exit("ComfyUI 未啟動")
    log = RUN_DIR / "logs" / "generation.jsonl"
    for i in ids(args):
        dest = RUN_DIR / "raw" / f"{i}.png"
        if dest.exists():
            continue
        src, msk = RUN_DIR / "input" / f"{i}.png", RUN_DIR / "mask" / f"{i}_latent.png"
        up_img = comfy.upload_image(src, f"lumen_rspike_{i}.png")
        up_msk = comfy.upload_image(msk, f"lumen_rspike_{i}_mask.png")
        if sha256(Path(pipe["comfy"]["input_dir"]) / up_img) != sha256(src):
            sys.exit(f"上傳的 {up_img} 與 {src} 的 SHA-256 不同")
        graph = build_graph(gen, up_img, up_msk, f"retouch_spike/{RUN_DIR.name}/{i}")
        s = VramSampler(0.5)
        s.start()
        t0 = time.perf_counter()
        entry = comfy.run(graph, PARAMS["timeout_seconds"])
        secs = round(time.perf_counter() - t0, 1)
        vram = s.stop()
        comfy.fetch_image(entry["outputs"]["12"]["images"][0], dest)
        rec = {"at": now_iso(), "id": i, "input_sha256": sha256(src), "unet": gen["unet"], "steps": gen["steps"],
               "cfg": gen["cfg"], "sampler": gen["sampler"], "scheduler": gen["scheduler"], "denoise": PARAMS["denoise"],
               "seed": PARAMS["seed"], "prompt": PARAMS["prompt"], "file": str(dest), "seconds": secs,
               "exec_seconds": exec_seconds(entry), "vram_peak_mib": vram, "ram_peak_mib": s.ram_peak}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{now_iso()}] {i}：{secs} s，VRAM 峰值 {vram} MiB，RAM 峰值 {s.ram_peak} MiB", flush=True)
    comfy.free()


def label(im, txt):
    import cv2
    cv2.putText(im, txt, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
    cv2.putText(im, txt, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return im


def do_compose(args):
    import cv2
    from m1_score import read_image
    from scoring import FaceScorer
    char, pipe = load("luna")
    scorer = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    res = read_json(RUN_DIR / "eval" / "results.json", {})
    pad = lambda im: np.pad(im, ((4, 4), (4, 4), (0, 0)), constant_values=255)  # noqa: E731
    for i in ids(args):
        src_p, raw_p = RUN_DIR / "input" / f"{i}.png", RUN_DIR / "raw" / f"{i}.png"
        if not raw_p.exists():
            sys.exit(f"缺少 {raw_p}")
        orig, raw = read_image(src_p), read_image(raw_p)
        if raw.shape != orig.shape:
            sys.exit(f"{i}：生成尺寸 {raw.shape} 與原圖 {orig.shape} 不同")
        m = cv2.imread(str(RUN_DIR / "mask" / f"{i}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255
        out = np.clip(np.round(raw.astype(np.float32) * m + orig.astype(np.float32) * (1 - m)), 0, 255).astype(np.uint8)
        dst = RUN_DIR / "retouched" / f"{i}.png"
        cv2.imwrite(str(dst), out)
        outside = m[..., 0] == 0
        changed_outside = int((out[outside] != orig[outside]).any(1).sum())
        a, b = scorer.score(str(src_p)), scorer.score(str(dst))
        sa = a["sim"][primary] if a["face"] else None
        sb = b["sim"][primary] if b["face"] else None
        # 對照圖
        cv2.imwrite(str(RUN_DIR / "compare" / f"{i}_1_side_by_side.png"),
                    np.hstack([pad(label(orig.copy(), "original")), pad(label(out.copy(), "inpaint"))]))
        ys, xs = np.where(m[..., 0] > 0.02)
        mg = int(0.25 * (xs.max() - xs.min()))
        y0, y1 = max(0, ys.min() - mg), min(orig.shape[0], ys.max() + mg)
        x0, x1 = max(0, xs.min() - mg), min(orig.shape[1], xs.max() + mg)
        z = lambda im: cv2.resize(im[y0:y1, x0:x1], ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_CUBIC)  # noqa
        cv2.imwrite(str(RUN_DIR / "compare" / f"{i}_2_zoom2x.png"),
                    np.hstack([pad(label(z(orig), "original 2x")), pad(label(z(out), "inpaint 2x"))]))
        ov = (orig.astype(np.float32) * (1 - 0.5 * m) + np.array([255, 0, 255], np.float32) * 0.5 * m).astype(np.uint8)
        cnt, _ = cv2.findContours((m[..., 0] > 0.02).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnt, -1, (0, 255, 255), 1)
        zo = z(ov)
        zo = cv2.resize(zo, (zo.shape[1] * ov.shape[0] // zo.shape[0], ov.shape[0]), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(RUN_DIR / "compare" / f"{i}_3_mask_overlay.png"),
                    np.hstack([pad(label(ov.copy(), "mask overlay")), pad(label(zo, "mask overlay (zoom)"))]))
        res[i] = {"input": str(src_p), "retouched": str(dst), "sim_ref1_before": sa, "sim_ref1_after": sb,
                  "sim_change": round(sb - sa, 4) if sa is not None and sb is not None else None,
                  "changed_px_outside_mask": changed_outside,
                  "changed_px_frac": round(float((np.abs(out.astype(int) - orig.astype(int)).sum(2) > 6).mean()), 4),
                  "est_age_before": (a["face"] or {}).get("age"), "est_age_after": (b["face"] or {}).get("age"),
                  "made_at": now_iso()}
        print(i, res[i], flush=True)
        if changed_outside:
            sys.exit(f"{i}：遮罩外有 {changed_outside} 個像素改變")
    write_json(RUN_DIR / "eval" / "results.json", res)


def do_c_check(args):
    base = read_json(RUN_DIR / "logs" / "c_drive_baseline.json", None)
    if not base:
        sys.exit("缺少 C 槽基準（先執行 prepare）")
    new = sorted(set(images_on_c_drive()) - set(base["images"]))
    write_json(RUN_DIR / "logs" / "c_drive_check.json", {"checked_at": now_iso(), "new_images": new, "ok": not new})
    print(f"C 槽新圖片：{new or '無'}")
    if new:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "generate", "compose", "c-check"])
    ap.add_argument("--only", choices=list(PARAMS["inputs"]))
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    {"prepare": do_prepare, "generate": do_generate, "compose": do_compose, "c-check": do_c_check}[args.cmd](args)


if __name__ == "__main__":
    main()
