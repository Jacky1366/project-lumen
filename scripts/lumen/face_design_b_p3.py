"""臉部重新設計實驗 階段 B：HA1 試點（v3；issue #13；Jacky 2026-11-28）。

年輕化停止、HA1 髮型定案後，用 G3_03＋HA1 重做試點 15 張。設定是 b.yaml 的 pilot_ha1 區塊。
分配（角度、表情、服裝、耳環、光線、場景）取自 source_run（20261128_fdB01）plan.json 的 pilot 題，
只換樣板（prompts.md「### B 樣板 HA1」）；3/4 右改成 3/4 左（remap），3/4 左用「### HA1 試點角度」的句子。
舊試點保留在原 run，不進正典。參考圖、預算（和階段 B 其他 run 共用 $4.5）、額度用完停止、量測、總覽圖、
manifest 都沿用 face_design_b.py。

    plan       → plan.json（已存在且內容不同就停止）
    estimate / generate / score / sheet / manifest   同 face_design_b.py（--scale pilot）
    正式批次（--scale full；Jacky 2026-11-29）：b.yaml pilot_ha1.full，plan 只在後面加題、已有的試點題不變
    import        試點 15 張＋臉部裁切寫進 lumen.db
    build-review  粗篩場（盲測「是不是她」、臉部裁切、10% 重複、不放錨點；只放本 run 的試點，不放舊試點與冒煙）

用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\face_design_b_p3.py generate --scale pilot
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_design_b as fb  # noqa: E402
from common import APP_DIR, now_iso, sha256  # noqa: E402
from m1_common import read_json, write_json  # noqa: E402


def cfg_load():
    cfg = fb.cfg_load()
    p = cfg["pilot_ha1"]
    return dict(cfg, run=p["run"], shared_budget_runs=p["shared_budget_runs"], p3=p, review_run=p["review"])


def read_blocks(cfg, names):
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    pat = "|".join(re.escape(n) for n in names)
    blk = {m.group(1): m.group(2).strip()
           for m in re.finditer(rf"^### ({pat})\s*$.*?^```text\n(.*?)^```", text, re.M | re.S)}
    if set(blk) != set(names):
        sys.exit(f"prompts.md 解析失敗：要 {names}，找到 {sorted(blk)}")
    return blk


def do_plan(cfg, args):
    p = cfg["p3"]
    _, ang, exp = fb.read_prompts(cfg)
    blk = read_blocks(cfg, [p["template_block"], p["angles_block"]])
    ang = dict(ang, **dict(ln.split(": ", 1) for ln in blk[p["angles_block"]].splitlines() if ln.strip()))
    tpl = blk[p["template_block"]]
    src = read_json(fb.run_dir(dict(cfg, run=p["source_run"])) / "plan.json", None)["items"]
    items = []
    for s in [i for i in src if i["scale"] == "pilot"]:
        g = p["remap"].get(s["group"], s["group"])
        e = s["expression"]
        k = 2 if g != s["group"] else 1
        text = (tpl.replace("{ANGLE}", ang[g]).replace("{EXPRESSION}", exp[e]).replace("{OUTFIT}", s["outfit"])
                .replace("{EARRINGS}", s["earrings"]).replace("{LIGHTING}", s["lighting"]).replace("{SCENE}", s["scene"]))
        items.append({"image_id": f"{p['id_prefix']}_{fb.GA[g]}_{fb.EA[e]}_{k:02d}", "tool": cfg["tool"], "scale": "pilot",
                      "group": g, "expression": e, "prompt_version": p["prompt_version"], "hair": "HA1",
                      "source_item": s["image_id"], "source_group": s["group"], "outfit": s["outfit"],
                      "earrings": s["earrings"], "lighting": s["lighting"], "scene": s["scene"], "reference": None,
                      "reference_id": cfg["reference_id"], "input_file": cfg["reference"],
                      "input_sha256": cfg["reference_sha256"], "text": text})
    items += full_items(cfg, p, tpl, ang, exp) if p.get("full") else []
    ids = [i["image_id"] for i in items]
    if len(set(ids)) != len(ids):
        sys.exit(f"image_id 重複：{ids}")
    od = fb.run_dir(cfg)
    out = {"prepared_at": now_iso(), "config": str(fb.CONFIG.relative_to(APP_DIR)), "prompts": cfg["prompts"],
           "prompts_sha256": sha256(APP_DIR / cfg["prompts"]), "source_run": p["source_run"], "items": items}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["text"], i["input_sha256"], i["scale"])   # noqa: E731
    if old:
        ok, new = [key(i) for i in old["items"]], [key(i) for i in items]
        if ok == new:
            print("plan.json 已存在且相同")
            return
        if new[:len(ok)] != ok:
            sys.exit(f"既有 {od / 'plan.json'} 內容不同；不覆寫，停止")
        n = 1   # 只在後面加題（正式批次）：已有的題目完全不變，舊檔存成 plan_v<n>.json
        while (od / f"plan_v{n}.json").exists():
            n += 1
        (od / f"plan_v{n}.json").write_bytes((od / "plan.json").read_bytes())
        out["appended"] = {"previous": f"plan_v{n}.json", "added": len(new) - len(ok)}
        write_json(od / "plan.json", out)
        print(f"plan：舊檔存成 plan_v{n}.json；加 {len(new) - len(ok)} 題（已有的 {len(ok)} 題不變）")
        return
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    print(f"plan：{len(items)} 題 → {od / 'plan.json'}")


def full_items(cfg, p, tpl, ang, exp):
    """正式批次（Jacky 2026-11-29）：b.yaml pilot_ha1.full 的 shots（角度句子代號 × 張數），
    表情、服裝、耳環、光線、場景用固定種子輪替（同試點的 cycler）；角度句子在「### HA1 正式角度」。"""
    import random
    f = p["full"]
    blk = read_blocks(cfg, [f["angles_block"]])[f["angles_block"]]
    fang = dict(ln.split(": ", 1) for ln in blk.splitlines() if ln.strip())
    slots = [(sh["shot"], sh["group"], sh.get("objects")) for sh in f["shots"] for _ in range(sh["n"])]
    rng = random.Random(f["shuffle_seed"])
    n = len(slots)
    outs, ears = fb.cycler(rng, cfg["v2"]["outfits"], n), fb.cycler(rng, cfg["v2"]["earrings"], n)
    lights, scenes = fb.cycler(rng, cfg["lighting"], n), fb.cycler(rng, cfg["scenes"], n)
    exps = {}
    for sh in f["shots"]:
        exps[sh["shot"]] = fb.cycler(rng, cfg["expressions"], sh["n"])
    used, seen, items = {}, {}, []
    for (shot, g, objs), o, ea, li, sc in zip(slots, outs, ears, lights, scenes):
        j = seen.get(shot, 0)
        seen[shot] = j + 1
        e = exps[shot][j]
        obj = objs[j % len(objs)] if objs else None
        a = fang[shot].replace("{OBJECT}", obj or "")
        text = (tpl.replace("{ANGLE}", a).replace("{EXPRESSION}", exp[e]).replace("{OUTFIT}", o)
                .replace("{EARRINGS}", ea).replace("{LIGHTING}", li).replace("{SCENE}", sc))
        k = used[(g, e)] = used.get((g, e), 10) + 1
        items.append({"image_id": f"{p['id_prefix']}_{fb.GA[g]}_{fb.EA[e]}_{k:02d}", "tool": cfg["tool"], "scale": "full",
                      "group": g, "shot": shot, "expression": e, "object": obj, "prompt_version": p["prompt_version"],
                      "hair": "HA1", "outfit": o, "earrings": ea, "lighting": li, "scene": sc, "reference": None,
                      "reference_id": cfg["reference_id"], "input_file": cfg["reference"],
                      "input_sha256": cfg["reference_sha256"], "text": text})
    return items


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "estimate": fb.do_estimate, "generate": fb.do_generate, "score": fb.do_score,
             "sheet": fb.do_sheet, "manifest": fb.do_manifest, "import": fb.do_import, "build-review": fb.do_build_review}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--scale", choices=["pilot", "full"], default="pilot")
    args = ap.parse_args()
    cfg = cfg_load()
    if args.scale == "full":
        cfg["review_run"] = cfg["p3"]["full"]["review"]
    modes[args.mode](cfg, args)


if __name__ == "__main__":
    main()
