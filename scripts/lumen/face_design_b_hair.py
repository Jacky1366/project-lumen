"""臉部重新設計實驗 階段 B：髮型對照實驗（issue #13；Jacky 2026-11-28；探索實驗，不進正典、不寫規則）。

只有頭髮是變數。--exp 選 b.yaml 的區塊：
    hair     髮型對照：5 種髮型（H0 對照、HA～HD）× 2 個鏡頭（正面 calm、3/4 左淺笑）= 10 張
    hair_ha  HA 細調：3 種及肩髮型（HA1～HA3）× 3 個鏡頭（再加側臉右閉嘴笑）= 9 張
參考圖、工具、預算檢查、額度用完停止、量測都沿用 face_design_b.py（b.yaml 的 hair 區塊；和主 run 共用 $4.5）。
資料：L:\\LumenData\\experiments\\face_design\\<hair.run>\\（plan.json、candidates\\、calls.jsonl、scores.json、
leak_marks.json、compare\\overview.jpg）。

    plan       → plan.json（已存在且內容不同就停止）
    estimate   已花費（階段 B 合計）＋還沒完成的題目 × 每張預估
    generate   每張最多 max_attempts 次；額度用完不重試、直接停止
    score      （CPU）實測角度、估計年齡、Ref1 相似度、對 G3_03 的相似度 → scores.json
    sheet      總覽圖：G3_03 在最左邊，每種髮型一列、每列 2 張，標上代號 → compare\\overview.jpg

用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\face_design_b_hair.py generate --exp hair_ha
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_design_b as fb  # noqa: E402
from common import APP_DIR, now_iso, sha256  # noqa: E402
from m1_common import read_json, read_jsonl, write_json  # noqa: E402

SA = {"front": "F", "three_quarter_left": "TL", "profile_right": "PR"}


def cfg_load(exp):
    cfg = fb.cfg_load()
    h = cfg[exp]
    return dict(cfg, run=h["run"], shared_budget_runs=h["shared_budget_runs"], hair=h)


def read_hair(cfg):
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    blk = {m.group(1): m.group(2).strip()
           for m in re.finditer(r"^### (H 樣板|HA? 髮型)\s*$.*?^```text\n(.*?)^```", text, re.M | re.S)}
    sb = cfg["hair"]["styles_block"]
    if not {"H 樣板", sb} <= set(blk):
        sys.exit(f"prompts.md 解析失敗：找到 {sorted(blk)}")
    styles = dict(ln.split(": ", 1) for ln in blk[sb].splitlines() if ln.strip())
    if set(styles) != set(cfg["hair"]["styles"]):
        sys.exit(f"prompts.md 的髮型代號和 b.yaml 不一致：{sorted(styles)}")
    return blk["H 樣板"], styles


def do_plan(cfg, args):
    tpl, styles = read_hair(cfg)
    _, ang, exp = fb.read_prompts(cfg)
    od = fb.run_dir(cfg)
    items = []
    for s in cfg["hair"]["styles"]:
        for g, e in cfg["hair"]["shots"]:
            text = tpl.replace("{ANGLE}", ang[g]).replace("{EXPRESSION}", exp[e]).replace("{HAIR}", styles[s])
            items.append({"image_id": f"{cfg['hair']['id_prefix']}_{s}_{SA[g]}_{fb.EA[e]}", "tool": cfg["tool"], "scale": "full", "hair": s,
                          "group": g, "expression": e, "reference": None, "reference_id": cfg["reference_id"],
                          "input_file": cfg["reference"], "input_sha256": cfg["reference_sha256"], "text": text})
    out = {"prepared_at": now_iso(), "config": str(fb.CONFIG.relative_to(APP_DIR)), "prompts": cfg["prompts"],
           "prompts_sha256": sha256(APP_DIR / cfg["prompts"]), "experiment": args.exp, "items": items}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["text"], i["input_sha256"])   # noqa: E731
    if old:
        if [key(i) for i in old["items"]] == [key(i) for i in items]:
            print("plan.json 已存在且相同")
            return
        sys.exit(f"既有 {od / 'plan.json'} 內容不同；不覆寫，停止")
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    print(f"plan：{len(items)} 題 → {od / 'plan.json'}")


def do_sheet(cfg, args):
    from PIL import Image, ImageDraw, ImageFont
    od = fb.run_dir(cfg)
    dest = od / "compare" / "overview.jpg"
    if dest.exists():
        sys.exit(f"{dest} 已存在；不覆寫")
    plan = read_json(od / "plan.json", None)["items"]
    ok = {c["image_id"]: c["file"] for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    sc = read_json(od / "scores.json", {"images": {}})["images"]
    styles, shots = cfg["hair"]["styles"], cfg["hair"]["shots"]
    w, h, lab = 400, 600, 44
    canvas = Image.new("RGB", (w * (1 + len(shots)), (h + lab) * len(styles)), "white")
    font = ImageFont.truetype("arial.ttf", 22)
    big = ImageFont.truetype("arial.ttf", 30)
    d = ImageDraw.Draw(canvas)
    canvas.paste(Image.open(cfg["reference"]).convert("RGB").resize((w, h), Image.LANCZOS), (0, 0))
    d.text((8, h + 10), f"{cfg['reference_id']} (reference)", fill="black", font=font)
    by = {(i["hair"], i["group"]): i["image_id"] for i in plan}
    for r, s in enumerate(styles):
        y = (h + lab) * r
        if r:
            d.text((20, y + h // 2 - 15), s, fill="black", font=big)
        for c, (g, _e) in enumerate(shots, start=1):
            i = by[(s, g)]
            if i in ok:
                canvas.paste(Image.open(ok[i]).convert("RGB").resize((w, h), Image.LANCZOS), (w * c, y))
            m = sc.get(i)
            txt = f"{s}  {i}" + (f"  age {m['est_age']}  G3 {m['sim_g3_03']:.2f}" if m else "")
            d.text((w * c + 8, y + h + 10), txt, fill="black", font=font)
    dest.parent.mkdir(exist_ok=True)
    canvas.save(dest, quality=90)
    print(f"總覽圖：{dest}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "estimate": fb.do_estimate, "generate": fb.do_generate, "score": fb.do_score,
             "sheet": do_sheet}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--exp", choices=["hair", "hair_ha"], required=True)
    args = ap.parse_args()
    args.scale = "full"
    modes[args.mode](cfg_load(args.exp), args)


if __name__ == "__main__":
    main()
