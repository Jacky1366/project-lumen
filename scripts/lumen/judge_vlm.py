"""Lumen Judge 的 VLM 訊號（train 環境；docs/judge-plan.md 第 3.1 節）。
權重：qwen3vl_4b_bf16.safetensors（FLUX 3 / AI Toolkit 的文字編碼器檔，含語言模型 36 層＋視覺塔，輸出層與詞嵌入共用）；
config、tokenizer、processor 從 HF 快取（Qwen/Qwen3-VL-4B-Instruct）離線讀取。不下載、不複製權重檔。

模式：
    smoke     單張冒煙：Ref1 對 Ref2、Ref1 對指定的圖（--image）「是否同一人」＋描述 Ref1 → <out_dir>\\vlm_smoke.json
    features  （階段 2）讀 <out_dir>\\images.csv 的寬裁切，逐張算 VLM 分數 → <out_dir>\\vlm_features.csv（可續跑）

用法：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge_vlm.py smoke --image <png>
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

APP = Path(__file__).resolve().parents[2]
CONFIG = APP / "configs" / "judge" / "judge.yaml"
REF_DIR = Path(r"L:\LumenData\characters\luna\reference")


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class VLM:
    def __init__(self, vc):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
        snap = snapshot_download(vc["hf_repo"], local_files_only=True)
        cfg = AutoConfig.from_pretrained(snap)
        self.proc = AutoProcessor.from_pretrained(snap)
        with torch.device("meta"):
            model = Qwen3VLForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
        sd = load_file(vc["weights"], device="cuda")
        res = model.load_state_dict(sd, strict=False, assign=True)
        self.missing, self.unexpected = list(res.missing_keys), list(res.unexpected_keys)
        if self.unexpected or any(k != "lm_head.weight" for k in self.missing):
            raise SystemExit(f"權重與 Qwen3-VL-4B 結構不符：缺 {self.missing[:5]}、多 {self.unexpected[:5]}")
        model.lm_head.weight = model.model.language_model.embed_tokens.weight   # tie_word_embeddings
        self.model = model.eval()
        self.size = vc["image_size"]
        self.max_new = vc["max_new_tokens"]
        tok = self.proc.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes", " yes", " Yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No", " no", " No")})

    def _inputs(self, images, text):
        content = [{"type": "image", "image": self._img(p)} for p in images] + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        x = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt")
        return {k: v.to("cuda") for k, v in x.items()}

    def _img(self, p):
        im = Image.open(p).convert("RGB") if not isinstance(p, Image.Image) else p
        im.thumbnail((self.size, self.size), Image.LANCZOS)
        return im

    @torch.inference_mode()
    def yes_prob(self, images, question):
        """第一個生成 token 的 yes／no 機率：P(yes) = Σp(yes 寫法) / (Σp(yes) + Σp(no))。"""
        x = self._inputs(images, question)
        logits = self.model(**x).logits[0, -1].float()
        p = torch.softmax(logits, -1)
        py, pn = float(p[self.yes_ids].sum()), float(p[self.no_ids].sum())
        return {"p_yes": round(py / (py + pn), 4) if py + pn > 0 else None, "mass": round(py + pn, 4)}

    @torch.inference_mode()
    def generate(self, images, prompt):
        x = self._inputs(images, prompt)
        out = self.model.generate(**x, max_new_tokens=self.max_new, do_sample=False)
        return self.proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def do_smoke(cfg, args):
    vc = cfg["vlm"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    vlm = VLM(vc)
    load_s = round(time.time() - t0, 1)
    ref1, ref2 = REF_DIR / "ref1.png", REF_DIR / "ref2.png"
    q = vc["questions"]
    res = {"load_seconds": load_s, "missing_keys": vlm.missing, "yes_ids": vlm.yes_ids, "no_ids": vlm.no_ids,
           "image": args.image, "tests": {}}
    t1 = time.time()
    res["tests"]["ref1_vs_ref2_same"] = vlm.yes_prob([ref1, ref2], q["same_person"])
    res["tests"]["ref1_vs_image_same"] = vlm.yes_prob([ref1, args.image], q["same_person"])
    res["tests"]["ref1_older_than_25"] = vlm.yes_prob([ref1], q["looks_older_than_25"])
    res["tests"]["image_older_than_25"] = vlm.yes_prob([args.image], q["looks_older_than_25"])
    res["tests"]["ref1_apparent_age"] = vlm.generate([ref1], vc["apparent_age"])
    res["tests"]["image_apparent_age"] = vlm.generate([args.image], vc["apparent_age"])
    res["tests"]["ref1_describe"] = vlm.generate([ref1], vc["describe"])
    res["tests"]["image_describe"] = vlm.generate([args.image], vc["describe"])
    res["query_seconds"] = round(time.time() - t1, 1)
    res["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "vlm_smoke.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def wide_crop(path, bbox, expand):
    """寬裁切（含頭髮與頭型；同 judge_dataset.crop_box），只在記憶體中裁切，不存檔。"""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + expand) / 2
    with open(path, "rb") as fh:
        return Image.open(fh).convert("RGB").crop(tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half)))


def parse_age(text):
    import re
    m = re.search(r"\d{1,2}", text or "")
    return int(m.group()) if m else None


def do_features(cfg, args):
    """逐張（有臉的圖）：同一人 P（Ref1 寬裁切 vs 圖的寬裁切）、看起來 > 25 歲 P、可見紋路 P、看起來幾歲（生成數字）；
    describe 只對 examples.csv 列出的圖（回報用的範例）。可續跑（vlm_partial.jsonl）。"""
    out = Path(cfg["out_dir"])
    vc = cfg["vlm"]
    exp = cfg["features"]["crop_wide_expand"]
    feats = {r["sha256"]: r for r in csv.DictReader(open(out / "features.csv", encoding="utf-8"))}
    imgs = list(csv.DictReader(open(out / "images.csv", encoding="utf-8")))
    examples = set()
    if (out / "vlm_examples.csv").exists():
        examples = {r["sha256"] for r in csv.DictReader(open(out / "vlm_examples.csv", encoding="utf-8"))}
    part = out / "vlm_partial.jsonl"
    done = set()
    if part.exists():
        done = {json.loads(x)["sha256"] for x in open(part, encoding="utf-8") if x.strip()}
    ref = json.loads((out / "ref1_bbox.json").read_text(encoding="utf-8"))
    ref_img = wide_crop(REF_DIR / "ref1.png", ref["bbox"], exp)
    todo = [r for r in imgs if r["sha256"] not in done and feats[r["sha256"]]["face"] == "1"]
    if args.limit:
        todo = todo[:args.limit]
    t0 = time.time()
    vlm = VLM(vc)
    print(f"VLM 載入 {time.time() - t0:.0f} 秒；待算 {len(todo)} 張", flush=True)
    q = vc["questions"]
    with open(part, "a", encoding="utf-8") as fp:
        for n, r in enumerate(todo, 1):
            im = wide_crop(r["path"], json.loads(feats[r["sha256"]]["bbox"]), exp)
            age_txt = vlm.generate([im], vc["apparent_age"])
            d = {"sha256": r["sha256"],
                 "vlm_same_p": vlm.yes_prob([ref_img, im], q["same_person"])["p_yes"],
                 "vlm_older25_p": vlm.yes_prob([im], q["looks_older_than_25"])["p_yes"],
                 "vlm_lines_p": vlm.yes_prob([im], q["visible_lines"])["p_yes"],
                 "vlm_age": parse_age(age_txt), "vlm_age_text": age_txt}
            if r["sha256"] in examples:
                d["vlm_describe"] = vlm.generate([im], vc["describe"])
            fp.write(json.dumps(d, ensure_ascii=False) + "\n")
            fp.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}（{time.time() - t0:.0f} 秒）", flush=True)
    if args.limit:
        return
    rows = [json.loads(x) for x in open(part, encoding="utf-8") if x.strip()]
    cols = list(dict.fromkeys(k for d in rows for k in d))
    with open(out / "vlm_features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"完成：{len(rows)} 張；VRAM 峰值 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "features"])
    ap.add_argument("--image", help="smoke：與 Ref1 比較的圖")
    ap.add_argument("--limit", type=int, help="features：只算前 n 張（測試用）")
    args = ap.parse_args()
    cfg = load_cfg()
    {"smoke": do_smoke, "features": do_features}[args.mode](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
