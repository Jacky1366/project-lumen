"""訓練與生成的文字條件比對（階段 5 開訓前自動執行；不通過就不訓練）。

比對 ComfyUI（生成，Flux3Tokenizer＋int8 文字編碼器）與 AI Toolkit（訓練，Qwen 處理器＋bf16 文字編碼器）：
- token ID、補齊後長度、attention mask
- 主要檢查：實際送進 Qwen3-VL 語言模型的 position_ids（含補齊 token）完全相同
  （ComfyUI 把補齊 token 的位置固定為 1；AI Toolkit 需套用 patches\\ai-toolkit-flux3-pad-position.patch）
- 次要檢查：兩邊輸出向量逐 token 的 cosine 相似度，分真正文字 token 與補齊 token 平均；
  量化不同不要求相同，補齊 token 平均不得比真正文字 token 平均低超過 pipeline.yaml 的 text_cond.max_pad_gap
- 測試句：該 run 入選圖的標註（dataset\\*.txt）＋固定測試 prompt（configs\\pipeline\\test_prompts.yaml）

模式（各自在對應環境執行，文字編碼器依序載入，不同時佔用 VRAM；載入前檢查 VRAM／RAM）：
    qc     環境：check_text_cond.py prepare --run <run>
    comfy  環境：check_text_cond.py comfy   --run <run>
    train  環境：check_text_cond.py aitk    --run <run> [--tag after]
    qc     環境：check_text_cond.py compare --run <run> [--tag after]
輸出：<run>\\eval\\text_cond\\（texts.json、各邊 .npz／.json、compare_<tag>.json）
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_common_args, load, now_iso, preflight, read_json, run_dir, templates, write_json  # noqa: E402

APP_DIR = Path(__file__).resolve().parent.parent.parent


OUT = None   # --out：輸出資料夾（試點佇列用 pilots\\<佇列>\\text_cond\\，不覆蓋 run 的紀錄）


def out_dir(rd):
    d = Path(OUT) if OUT else rd / "eval" / "text_cond"
    d.mkdir(parents=True, exist_ok=True)
    return d


def do_prepare(char, pipe, rd, args):
    import yaml
    from captions import describe
    tpl = templates(pipe)
    texts = {}
    for txt in sorted((rd / "dataset").glob("*.txt")):
        texts[txt.stem] = txt.read_text(encoding="utf-8").strip()
    for p in yaml.safe_load((APP_DIR / pipe["test_prompts_file"]).read_text(encoding="utf-8"))["smoke"]:
        texts[p["id"]] = describe(char, tpl, p["angle_class"], p["facing"], p["framing"], p["outfit"], p["expression"],
                                  p["makeup"], p.get("scene"), p["lighting"], scene_text=p.get("scene_text"))
    if not texts:
        sys.exit("沒有可比對的文字")
    write_json(out_dir(rd) / "texts.json", texts)
    for k, v in texts.items():
        print(f"{k}: {v}")


def do_comfy(char, pipe, rd, args):
    """ComfyUI 生成時的文字條件（與 CLIPLoader type=flux3 相同的載入方式）。"""
    cfg = pipe["text_cond"]
    sys.argv = sys.argv[:1]  # comfy.cli_args 會解析 argv
    sys.path.insert(0, cfg["comfy_dir"])
    import torch
    import comfy.sd
    import comfy.text_encoders.qwen3vl as q3
    texts = read_json(out_dir(rd) / "texts.json", {})
    preflight(pipe)
    captured = []
    orig = q3.Qwen3VL.forward

    def spy(self, *a, **kw):
        mask = kw.get("attention_mask")
        pos = kw.get("position_ids")
        captured.append({"position_ids": None if pos is None else pos.reshape(-1, pos.shape[-1])[0].tolist(),
                         "attention_mask": None if mask is None else mask[0].tolist()})
        return orig(self, *a, **kw)

    q3.Qwen3VL.forward = spy
    te_path = cfg["comfy_text_encoder"]
    clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.FLUX3)
    vecs, info = {}, {"text_encoder": te_path, "items": {}}
    for k, t in texts.items():
        captured.clear()
        tokens = clip.tokenize(t)
        ids = [int(x[0]) for x in tokens[clip.tokenizer.clip_name][0]]
        cond = clip.encode_from_tokens(tokens)
        vecs[k] = cond[0].float().cpu().numpy()
        info["items"][k] = {"input_ids": ids, **captured[-1], "shape": list(cond.shape)}
        print(f"{k}: tokens={len(ids)} cond={tuple(cond.shape)}")
    np.savez(out_dir(rd) / "comfy.npz", **vecs)
    write_json(out_dir(rd) / "comfy.json", info)
    print(f"VRAM 峰值 {torch.cuda.max_memory_allocated() // 2**20} MiB（torch 配置）")


def do_aitk(char, pipe, rd, args):
    """AI Toolkit 訓練時的文字條件（與 flux3 外掛 _load_text_encoder、encode_flux3_prompt 相同）。"""
    cfg = pipe["text_cond"]
    os.environ["MODELS_PATH"] = cfg["aitk_models_path"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, cfg["aitk_dir"])
    import torch
    from extensions_built_in.diffusion_models.flux3.src.text_encoder import (QWEN3_VL_4B_REPO, Flux3TextEncoder,
                                                                             encode_flux3_prompt)
    texts = read_json(out_dir(rd) / "texts.json", {})
    te_file = Flux3TextEncoder.resolve_comfy_weights(QWEN3_VL_4B_REPO, subfolder=None, qtype=None)
    print(f"AI Toolkit 文字編碼器檔案：{te_file}")
    if not te_file or not Path(te_file).resolve().is_relative_to(Path(cfg["aitk_models_path"]).resolve()):
        sys.exit(f"文字編碼器不在訓練專用 MODELS_PATH（{cfg['aitk_models_path']}）：{te_file}")
    preflight(pipe)
    te = Flux3TextEncoder.load_model(QWEN3_VL_4B_REPO, dtype=torch.bfloat16, subfolder="", quantize_on_load=False)
    proc = Flux3TextEncoder.load_processor(None)
    proc.tokenizer.padding_side = "right"
    te.drop_vision_tower()
    te.eval().requires_grad_(False).to("cuda")
    lm = next(m for m in te.modules() if type(m).__name__ == "Qwen3VLTextModel")
    captured = []

    def hook(module, a, kw):
        ids = kw.get("input_ids") if kw.get("input_ids") is not None else (a[0] if a else None)
        pos = kw.get("position_ids")
        n = (kw.get("inputs_embeds") if ids is None else ids).shape[1]
        captured.append({"position_ids_given": pos is not None,
                         # 未給 position_ids 時，transformers 5.x 純文字輸入用 0..L-1
                         "position_ids": list(range(n)) if pos is None else pos.reshape(-1, pos.shape[-1])[0].tolist(),
                         "attention_mask": None if kw.get("attention_mask") is None else
                         kw["attention_mask"][0].tolist() if kw["attention_mask"].ndim == 2 else None})
    lm.register_forward_pre_hook(hook, with_kwargs=True)
    vecs, info = {}, {"tag": args.tag, "text_encoder": str(te_file), "items": {}}
    for k, t in texts.items():
        captured.clear()
        ctx = encode_flux3_prompt(te, proc, [t])
        text = proc.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
        ids = proc.tokenizer(text)["input_ids"]
        vecs[k] = ctx[0].float().cpu().numpy()
        info["items"][k] = {"input_ids_real": ids, **captured[-1], "shape": list(ctx.shape)}
        print(f"{k}: real={len(ids)} ctx={tuple(ctx.shape)} position_ids 已傳入={captured[-1]['position_ids_given']}")
    np.savez(out_dir(rd) / f"aitk_{args.tag}.npz", **vecs)
    write_json(out_dir(rd) / f"aitk_{args.tag}.json", info)
    print(f"VRAM 峰值 {torch.cuda.max_memory_allocated() // 2**20} MiB（torch 配置）")


def cos_rows(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def do_compare(char, pipe, rd, args):
    d = out_dir(rd)
    c_info, a_info = read_json(d / "comfy.json", None), read_json(d / f"aitk_{args.tag}.json", None)
    c_vec, a_vec = np.load(d / "comfy.npz"), np.load(d / f"aitk_{args.tag}.npz")
    gap_max = pipe["text_cond"]["max_pad_gap"]
    out = {"tag": args.tag, "compared_at": now_iso(), "max_pad_gap": gap_max, "items": {}, "problems": []}
    for k, c in c_info["items"].items():
        a = a_info["items"][k]
        n_real = len(a["input_ids_real"])
        ids_ok = c["input_ids"][:n_real] == a["input_ids_real"] and all(x == 151643 for x in c["input_ids"][n_real:])
        pos_ok = c["position_ids"] == a["position_ids"]
        sims = cos_rows(c_vec[k], a_vec[k]) if c_vec[k].shape == a_vec[k].shape else None
        r = {"tokens": len(c["input_ids"]), "real": n_real, "pad": len(c["input_ids"]) - n_real,
             "input_ids_same": ids_ok, "shape_same": sims is not None, "position_ids_same": pos_ok,
             "comfy_pad_positions": sorted(set(c["position_ids"][n_real:])),
             "aitk_pad_positions_sample": a["position_ids"][n_real:n_real + 5]}
        if sims is not None:
            r["cos_real_mean"] = round(float(sims[:n_real].mean()), 4)
            r["cos_pad_mean"] = round(float(sims[n_real:].mean()), 4) if r["pad"] else None
            r["cos_pad_min"] = round(float(sims[n_real:].min()), 4) if r["pad"] else None
            r["pad_gap"] = round(r["cos_real_mean"] - r["cos_pad_mean"], 4) if r["pad"] else 0.0
        out["items"][k] = r
        for name in ("input_ids_same", "shape_same", "position_ids_same"):
            if not r[name]:
                out["problems"].append(f"{k}: {name} 不符")
        if sims is not None and r["pad_gap"] > gap_max:
            out["problems"].append(f"{k}: 補齊 token 相似度比真正文字低 {r['pad_gap']}（上限 {gap_max}）")
        print(f"{k}: ids={ids_ok} pos={pos_ok} real={n_real} pad={r['pad']} "
              f"cos 文字={r.get('cos_real_mean')} 補齊={r.get('cos_pad_mean')} 差={r.get('pad_gap')}")
    out["passed"] = not out["problems"]
    write_json(d / f"compare_{args.tag}.json", out)
    if out["problems"]:
        sys.exit("文字條件比對未通過：\n  " + "\n  ".join(out["problems"]))
    print("文字條件比對通過")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "comfy", "aitk", "compare"])
    add_common_args(ap)
    ap.add_argument("--tag", default="after", help="aitk／compare 的版本標記（例如 before、after）")
    ap.add_argument("--dir", help="不在 runs\\ 的資料夾（例如 M4 訓練加速測試）：以此資料夾的 dataset\\ 與 eval\\ 取代 run；"
                                  "--run 只作標記")
    ap.add_argument("--out", help="輸出資料夾（預設 <run>\\eval\\text_cond\\；必須在 L:）")
    args = ap.parse_args()
    if args.out:
        if not str(args.out).upper().startswith("L:"):
            sys.exit(f"--out 必須在 L:：{args.out}")
        global OUT
        OUT = args.out
    char, pipe = load(args.character)
    if args.dir:
        rd = Path(args.dir)
        if not str(rd).upper().startswith("L:") or not (rd / "dataset").is_dir():
            sys.exit(f"--dir 必須在 L: 且有 dataset\\：{rd}")
    else:
        rd = run_dir(pipe, args.character, args.run)
    {"prepare": do_prepare, "comfy": do_comfy, "aitk": do_aitk, "compare": do_compare}[args.mode](char, pipe, rd, args)


if __name__ == "__main__":
    main()
