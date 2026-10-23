"""妝容評估測試的分組報告（M5，Jacky 2026-10-23；不盲測、不做結論）。

讀 eval_lora.py score 的 eval\\makeup_test\\summary.json（評估組 makeup_test，pipeline.yaml），依妝容分組：
對 Ref1 相似度、平均年齡（最小～最大）、品質關卡通過率、|yaw|；整體與各 checkpoint 分列。
代表圖（規則固定）：每個妝容取 ck2000 中相似度最接近該妝容中位數的 2 張（同分依 image_id），
同題同 seed 同 checkpoint 的三種妝容並排 → eval\\makeup_test\\side_by_side\\。
另外比對 nat（原題）與 pilot 評估集同題同 seed 的圖像素是否完全相同（生成的重現性；檔案本身因內嵌 workflow 含檔名而不同）。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\makeup_report.py --run 20261021_v0full001
"""
import argparse
import html
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, now_iso, read_json, run_dir, sha256, write_json  # noqa: E402

MAKEUPS = {"nat": "natural makeup", "glam": "soft glam makeup", "wing": "winged eyeliner"}
SET_OUT = "makeup_test"
PILOT_OUT = "pilot_eval"
PICK_STEP = 2000
PICKS_PER_MAKEUP = 2


def same_pixels(a, b):
    """像素是否完全相同（PNG 內嵌的 workflow 含檔名，檔案雜湊一定不同）。"""
    import numpy as np
    from PIL import Image
    x, y = (np.asarray(Image.open(p).convert("RGB")) for p in (a, b))
    return x.shape == y.shape and bool((x == y).all())


def split_id(pid):
    for suf in MAKEUPS:
        if pid.endswith(suf):
            return pid[: -len(suf)], suf
    raise ValueError(pid)


def agg(rs):
    f = [r for r in rs if r["face"]]
    sims = [r["similarity"] for r in f]
    ages = [r["est_age"] for r in f]
    yaws = [abs(r["head_yaw"]) for r in f]
    return {"n": len(rs), "faces": len(f),
            "sim_mean": round(st.mean(sims), 4) if sims else None,
            "sim_median": round(st.median(sims), 4) if sims else None,
            "sim_min": min(sims, default=None), "sim_max": max(sims, default=None),
            "age_mean": round(st.mean(ages), 1) if ages else None, "age_min": min(ages, default=None),
            "age_max": max(ages, default=None),
            "gate_pass_rate": round(sum(r["gate_pass"] for r in rs) / len(rs), 3) if rs else None,
            "identity_pass_rate": round(sum(r["identity_pass"] for r in rs) / len(rs), 3) if rs else None,
            "abs_yaw_mean": round(st.mean(yaws), 1) if yaws else None, "abs_yaw_max": max(yaws, default=None)}


def side_by_side(rows, base, seed_i, step, dest):
    from PIL import Image, ImageDraw
    ims = []
    for suf in MAKEUPS:
        r = rows[f"{base}{suf}_s{seed_i}_ck{step}"]
        ims.append((suf, r, Image.open(r["file"]).convert("RGB")))
    w, h = ims[0][2].size
    bar = 64
    out = Image.new("RGB", (w * len(ims), h + bar), "white")
    d = ImageDraw.Draw(out)
    for k, (suf, r, im) in enumerate(ims):
        out.paste(im.resize((w, h)), (k * w, bar))
        d.text((k * w + 8, 6), f"{MAKEUPS[suf]}  ({base} s{seed_i} ck{step})", fill="black")
        d.text((k * w + 8, 26), f"Ref1 {r['similarity']}  age {r['est_age']}  yaw {r['head_yaw']}  "
                                f"gate {'pass' if r['gate_pass'] else 'fail'}", fill="black")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--character", default="luna")
    args = ap.parse_args()
    _, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    od = rd / "eval" / SET_OUT
    sm = read_json(od / "summary.json", None)
    if not sm:
        sys.exit(f"缺少 {od / 'summary.json'}（先執行 eval_lora.py score --set makeup_test）")
    rows = sm["images"]
    for r in rows.values():
        r["base_prompt"], r["makeup"] = split_id(r["prompt_id"])
        r["seed_index"] = int(r["image_id"].split("_s")[-1].split("_")[0])
    steps = sorted({r["step"] for r in rows.values()})
    by_makeup = {suf: agg([r for r in rows.values() if r["makeup"] == suf]) for suf in MAKEUPS}
    by_makeup_step = {f"{suf}@ck{s}": agg([r for r in rows.values() if r["makeup"] == suf and r["step"] == s])
                      for s in steps for suf in MAKEUPS}
    bases = sorted({r["base_prompt"] for r in rows.values()})
    by_prompt = {f"{b}{suf}": agg([r for r in rows.values() if r["base_prompt"] == b and r["makeup"] == suf])
                 for b in bases for suf in MAKEUPS}
    # 代表圖
    picks, files = [], []
    for suf in MAKEUPS:
        rs = sorted((r for r in rows.values() if r["makeup"] == suf and r["step"] == PICK_STEP and r["face"]),
                    key=lambda r: r["image_id"])
        if not rs:
            continue
        med = st.median(r["similarity"] for r in rs)
        for r in sorted(rs, key=lambda r: (abs(r["similarity"] - med), r["image_id"]))[:PICKS_PER_MAKEUP]:
            key = (r["base_prompt"], r["seed_index"])
            dest = od / "side_by_side" / f"{suf}_{r['base_prompt']}_s{r['seed_index']}_ck{PICK_STEP}.png"
            side_by_side(rows, r["base_prompt"], r["seed_index"], PICK_STEP, dest)
            picks.append({"for_makeup": suf, "image_id": r["image_id"], "median": round(med, 4),
                          "prompt": key[0], "seed_index": key[1], "file": str(dest)})
    # nat 與 pilot 評估集同題同 seed 的圖
    repro = []
    for r in sorted(rows.values(), key=lambda r: r["image_id"]):
        if r["makeup"] != "nat":
            continue
        p = rd / "eval" / PILOT_OUT / f"{r['base_prompt']}_s{r['seed_index']}_ck{r['step']}.png"
        repro.append({"image_id": r["image_id"], "pilot_file": str(p), "exists": p.exists(),
                      "file_identical": p.exists() and sha256(p) == sha256(r["file"]),
                      "identical": p.exists() and same_pixels(p, r["file"])})
    out = {"built_at": now_iso(), "run": rd.name, "set": sm["set"], "makeups": MAKEUPS, "steps": steps,
           "by_makeup": by_makeup, "by_makeup_step": by_makeup_step, "by_prompt": by_prompt,
           "representatives": {"rule": f"每個妝容取 ck{PICK_STEP} 中相似度最接近該妝容中位數的 {PICKS_PER_MAKEUP} 張"
                                       "（同分依 image_id），三種妝容同題同 seed 並排", "picks": picks},
           "nat_vs_pilot": {"n": len(repro), "identical": sum(x["identical"] for x in repro), "items": repro},
           "problems": sm.get("problems")}
    write_json(od / "makeup_report.json", out)
    write_page(od / "makeup_report.html", out)
    for k, v in {**by_makeup, **by_makeup_step}.items():
        print(f"{k:12s} n {v['n']} 相似度 {v['sim_mean']}（中位數 {v['sim_median']}）年齡 {v['age_mean']}"
              f"（{v['age_min']}～{v['age_max']}）通過率 {v['gate_pass_rate']} |yaw| {v['abs_yaw_mean']}（最大 {v['abs_yaw_max']}）")
    print(f"nat 與 pilot 評估集像素相同：{out['nat_vs_pilot']['identical']}/{out['nat_vs_pilot']['n']}")
    print(f"報告：{od / 'makeup_report.html'}")


def write_page(path, out):
    e = html.escape

    def table(d):
        head = ("<tr><th>組</th><th>張數</th><th>有臉</th><th>對 Ref1 平均</th><th>中位數</th><th>最小～最大</th>"
                "<th>年齡平均</th><th>年齡最小～最大</th><th>關卡通過率</th><th>身份通過率</th><th>|yaw| 平均</th><th>|yaw| 最大</th></tr>")
        body = "".join(
            f"<tr><td>{e(k)}</td><td>{v['n']}</td><td>{v['faces']}</td><td>{v['sim_mean']}</td><td>{v['sim_median']}</td>"
            f"<td>{v['sim_min']}～{v['sim_max']}</td><td>{v['age_mean']}</td><td>{v['age_min']}～{v['age_max']}</td>"
            f"<td>{v['gate_pass_rate']}</td><td>{v['identity_pass_rate']}</td><td>{v['abs_yaw_mean']}</td>"
            f"<td>{v['abs_yaw_max']}</td></tr>" for k, v in d.items())
        return f"<table>{head}{body}</table>"
    imgs = "".join(f"<p>{e(p['for_makeup'])}：{e(p['image_id'])}（中位數 {p['median']}）<br>"
                   f"<img src='{Path(p['file']).as_uri()}' style='max-width:100%'></p>" for p in out["representatives"]["picks"])
    page = f"""<!doctype html><meta charset="utf-8"><title>妝容評估測試</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse;margin-bottom:16px}}
td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}}td:first-child{{text-align:left}}</style>
<h1>妝容評估測試（{e(out['run'])}）</h1>
<p>{e(out['built_at'])}；妝容：{e('、'.join(f'{k} = {v}' for k, v in out['makeups'].items()))}；不盲測、不做結論。
nat 與 pilot 評估集同題同 seed 的圖像素相同：{out['nat_vs_pilot']['identical']}/{out['nat_vs_pilot']['n']}</p>
<h2>依妝容（ck {', '.join(map(str, out['steps']))} 合計）</h2>{table(out['by_makeup'])}
<h2>依妝容 × checkpoint</h2>{table(out['by_makeup_step'])}
<h2>依題目 × 妝容</h2>{table(out['by_prompt'])}
<h2>代表圖</h2><p>{e(out['representatives']['rule'])}</p>{imgs}"""
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
