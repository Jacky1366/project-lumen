"""臉部重新設計實驗 階段 B：髮型對照實驗（issue #13；Jacky 2026-11-28；探索實驗，不進正典、不寫規則）。

只有頭髮是變數。--exp 選 b.yaml 的區塊：
    hair     髮型對照：5 種髮型（H0 對照、HA～HD）× 2 個鏡頭（正面 calm、3/4 左淺笑）= 10 張
    hair_ha  HA 細調：3 種及肩髮型（HA1～HA3）× 3 個鏡頭（再加側臉右閉嘴笑）= 9 張
    hair_y5  年輕化 Y5：HA1 髮型＋年齡、表情、眉毛與妝、光線一起改，3 個鏡頭（「### Y5 樣板」「### Y5 表情」）；
             總覽圖上排是對照（b.yaml 的 compare：fbha_HA1 的 3 張），下排是 Y5
    ref_young 新參考圖：以 G3_03 編修成年輕版本，正面 5 張只差年輕化強度（「### R 樣板」「### R 強度」「### R 表情」）；
             總覽圖一列（layout: row）：G3_03、對照 fbha_HA1_F_C、5 張候選，標上強度（labels）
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
EA = {**fb.EA, "relaxed": "R", "natural_smile": "N"}


def cfg_load(exp):
    cfg = fb.cfg_load()
    h = cfg[exp]
    return dict(cfg, run=h["run"], shared_budget_runs=h["shared_budget_runs"], hair=h)


def read_hair(cfg):
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    h = cfg["hair"]
    names = [h.get("template_block", "H 樣板"), h["styles_block"]] + ([h["expressions_block"]] if h.get("expressions_block") else [])
    pat = "|".join(re.escape(n) for n in names)
    blk = {m.group(1): m.group(2).strip()
           for m in re.finditer(rf"^### ({pat})\s*$.*?^```text\n(.*?)^```", text, re.M | re.S)}
    if set(blk) != set(names):
        sys.exit(f"prompts.md 解析失敗：要 {names}，找到 {sorted(blk)}")
    lines = lambda s: dict(ln.split(": ", 1) for ln in s.splitlines() if ln.strip())   # noqa: E731
    styles = lines(blk[h["styles_block"]])
    if set(styles) != set(h["styles"]):
        sys.exit(f"prompts.md 的髮型代號和 b.yaml 不一致：{sorted(styles)}")
    exp = lines(blk[h["expressions_block"]]) if h.get("expressions_block") else None
    return blk[names[0]], styles, exp


def do_plan(cfg, args):
    tpl, styles, exp2 = read_hair(cfg)
    _, ang, exp = fb.read_prompts(cfg)
    exp = exp2 or exp
    od = fb.run_dir(cfg)
    items = []
    for s in cfg["hair"]["styles"]:
        for g, e in cfg["hair"]["shots"]:
            text = tpl.replace("{ANGLE}", ang[g]).replace("{EXPRESSION}", exp[e]).replace("{HAIR}", styles[s])
            items.append({"image_id": f"{cfg['hair']['id_prefix']}_{s}_{SA[g]}_{EA[e]}", "tool": cfg["tool"], "scale": "full", "hair": s,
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
    by = {(i["hair"], i["group"]): i["image_id"] for i in plan}
    rows = []   # (列標籤, [(image_id, 檔案, 分數)])
    cmp_ = cfg["hair"].get("compare")
    if cfg["hair"].get("layout") == "row":   # 一列：G3_03、對照、候選（標上強度）
        return sheet_row(cfg, od, dest, plan, ok, sc)
    if cmp_:   # 對照列：其他 run 的圖（同角度順序）
        cd = fb.run_dir(dict(cfg, run=cmp_["run"]))
        cok = {c["image_id"]: c["file"] for c in read_jsonl(cd / "calls.jsonl") if c["status"] == "ok"}
        csc = read_json(cd / "scores.json", {"images": {}})["images"]
        rows.append((cmp_["label"], [(i, cok.get(i), csc.get(i)) for i in cmp_["ids"]]))
    for s in styles:
        rows.append((s, [(by[(s, g)], ok.get(by[(s, g)]), sc.get(by[(s, g)])) for g, _e in shots]))
    w, h, lab = 400, 600, 44
    canvas = Image.new("RGB", (w * (1 + len(shots)), (h + lab) * len(rows)), "white")
    font = ImageFont.truetype("arial.ttf", 22)
    big = ImageFont.truetype("arial.ttf", 30)
    d = ImageDraw.Draw(canvas)
    canvas.paste(Image.open(cfg["reference"]).convert("RGB").resize((w, h), Image.LANCZOS), (0, 0))
    d.text((8, h + 10), f"{cfg['reference_id']} (reference)", fill="black", font=font)
    for r, (s, cells) in enumerate(rows):
        y = (h + lab) * r
        if r:
            d.text((20, y + h // 2 - 15), s, fill="black", font=big)
        for c, (i, f, m) in enumerate(cells, start=1):
            if f:
                canvas.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (w * c, y))
            txt = f"{s}  {i}" + (f"  age {m['est_age']}  G3 {m['sim_g3_03']:.2f}" if m else "")
            d.text((w * c + 8, y + h + 10), txt, fill="black", font=font)
    dest.parent.mkdir(exist_ok=True)
    canvas.save(dest, quality=90)
    print(f"總覽圖：{dest}")


def sheet_row(cfg, od, dest, plan, ok, sc):
    from PIL import Image, ImageDraw, ImageFont
    h_ = cfg["hair"]
    cmp_ = h_["compare"]
    cd = fb.run_dir(dict(cfg, run=cmp_["run"]))
    cok = {c["image_id"]: c["file"] for c in read_jsonl(cd / "calls.jsonl") if c["status"] == "ok"}
    csc = read_json(cd / "scores.json", {"images": {}})["images"]
    cells = [(cfg["reference_id"], "reference", cfg["reference"], None)]
    cells += [(i, f"control {cmp_['label']}", cok.get(i), csc.get(i)) for i in cmp_["ids"]]
    cells += [(i["image_id"], h_["labels"][i["hair"]], ok.get(i["image_id"]), sc.get(i["image_id"])) for i in plan]
    w, h, lab = 400, 600, 70
    canvas = Image.new("RGB", (w * len(cells), h + lab), "white")
    font = ImageFont.truetype("arial.ttf", 20)
    d = ImageDraw.Draw(canvas)
    for c, (i, tag, f, m) in enumerate(cells):
        if f:
            canvas.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (w * c, 0))
        d.text((w * c + 8, h + 8), f"{i}  [{tag}]", fill="black", font=font)
        if m:
            d.text((w * c + 8, h + 36), f"age {m['est_age']}  G3 {m['sim_g3_03']:.2f}", fill="black", font=font)
    dest.parent.mkdir(exist_ok=True)
    canvas.save(dest, quality=90)
    print(f"總覽圖：{dest}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "estimate": fb.do_estimate, "generate": fb.do_generate, "score": fb.do_score,
             "sheet": do_sheet}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--exp", choices=["hair", "hair_ha", "hair_y5", "ref_young"], required=True)
    args = ap.parse_args()
    args.scale = "full"
    modes[args.mode](cfg_load(args.exp), args)


if __name__ == "__main__":
    main()
