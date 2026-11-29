"""臉部重新設計實驗 階段 A2：編輯階段 A 的圖（issue #13；設定 configs\\face_design\\a2.yaml；prompt 全文 experiments\\face_design\\prompts.md）。

prompt 組（--set）：
    Y  年輕化 Y1（輕）／Y2（中）；輸入＝階段 A 審核場標「是」的 gpt-image Prompt A 12 張。冒煙後停用（Jacky 2026-11-28）
    P  只改表情 P1／P2（靈動、調皮，不露齒大笑）；輸入 2 張
    M  妝髮 M1（去妝）／M2（去妝＋隨性髮型）；輸入 2 張；年輕化最後一次嘗試
工具：只用 gpt-image（a.yaml 的 tools.gpt，同一固定版本），edit 模式，輸入圖就是原圖本身（不掛 Ref1）。
資料：L:\\LumenData\\experiments\\face_design\\<run>\\（plan.json、candidates\\、calls.jsonl、scores.json、compare\\）。

    plan       --set：輸入圖 × 該組 prompt → plan.json（已存在且內容不同就停止）
    estimate   --set：已花費（A2 所有組合計）＋該組還沒完成的題目 × 每張預估，對照 A2 上限
    generate   --set --scale smoke（smoke_sources）| full；停用的組不送；每張最多 max_attempts 次；calls.jsonl 只新增
    score      --set（CPU）InsightFace：臉框、yaw／pitch、年齡、Ref1 相似度（只記錄）→ scores.json；
               另做「原圖｜各 prompt」並排比較圖到 compare\\（給 Jacky 看，不進審核）

金鑰只從環境變數讀，不寫檔、不印出。
用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\face_design_a2.py generate --set P --scale smoke
"""
import argparse
import re
import sys
import time
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_design as fd  # noqa: E402
from common import APP_DIR, now_iso, sha256  # noqa: E402
from m1_common import append_jsonl, images_on_c_drive, read_json, read_jsonl, write_json  # noqa: E402
from lumen.db import load_config, pixel_sha  # noqa: E402

CONFIG = APP_DIR / "configs" / "face_design" / "a2.yaml"


def cfg_load():
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["a"] = fd.cfg_load()
    return cfg


def run_dir(cfg, run):
    return Path(load_config()["data_root"]) / cfg["root"] / run


def all_calls(cfg):
    """A2 所有組的 calls.jsonl（預算合計）。"""
    return [c for st in cfg["sets"].values() for c in read_jsonl(run_dir(cfg, st["run"]) / "calls.jsonl")]


def read_prompts(cfg, st):
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    out = {m.group(1): m.group(2).strip()
           for m in re.finditer(r"^### ([YPM]\d)\s*$.*?^```text\n(.*?)^```", text, re.M | re.S)}
    if not set(st["strengths"]) <= set(out):
        sys.exit(f"prompts.md 解析失敗：找到 {sorted(out)}")
    return {k: out[k] for k in st["strengths"]}


def sources(cfg, st):
    """review_yes：階段 A 審核場（正式題、目前標記）標「是」、且是指定工具與 Prompt 的原圖；或直接列出 image_id。"""
    from lumen.db import connect
    s = cfg["source"]
    acfg = dict(cfg["a"], run=s["run"])
    con = connect(load_config()["db_path"])
    rows, _ = fd.review_rows(acfg, con, s["session"])
    if st["sources"] == "review_yes":
        return sorted((r for r in rows if r["label"] == "yes" and r["tool_key"] == s["tool"] and r["variant"][0] == s["prompt_variant"]),
                      key=lambda r: r["image_id"])
    by = {r["image_id"]: r for r in rows}
    miss = [i for i in st["sources"] if i not in by]
    if miss:
        sys.exit(f"輸入圖不在階段 A 審核場：{miss}")
    return [by[i] for i in st["sources"]]


def do_plan(cfg, args):
    st = cfg["sets"][args.set]
    p = read_prompts(cfg, st)
    od = run_dir(cfg, st["run"])
    src = sources(cfg, st)
    if set(st["smoke_sources"]) - {r["image_id"] for r in src}:
        sys.exit(f"smoke_sources {st['smoke_sources']} 不全在輸入圖裡")
    items = []
    for r in src:
        f = Path(r["file"])
        for y in st["strengths"]:
            items.append({"image_id": f"{st['id_prefix']}_{r['image_id'][4:]}_{y}", "tool": cfg["tool"], "set": args.set,
                          "strength": y, "source_image_id": r["image_id"], "source_sha": r["image_sha"], "input_file": str(f),
                          "input_sha256": sha256(f), "reference": None, "text": p[y],
                          "smoke": r["image_id"] in st["smoke_sources"],
                          "source_label": {"label": r["label"], "K": r["K"], "V": r["V"]}})
    out = {"prepared_at": now_iso(), "config": str(CONFIG.relative_to(APP_DIR)), "set": args.set, "prompts": cfg["prompts"],
           "prompts_sha256": sha256(APP_DIR / cfg["prompts"]), "source_session": cfg["source"]["session"],
           "n_sources": len(src), "items": items}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["text"], i["input_sha256"])   # noqa: E731
    if old:
        if [key(i) for i in old["items"]] == [key(i) for i in items]:
            print(f"plan（{args.set}）：plan.json 已存在且相同")
            return
        sys.exit(f"既有 {od / 'plan.json'} 內容不同；不覆寫，停止")
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    print(f"plan（{args.set}）：輸入 {len(src)} 張 × {len(st['strengths'])} 種 = {len(items)} 題 → {od / 'plan.json'}")


def unit_est(cfg, calls):
    return max([c["cost_usd"] for c in calls if c.get("cost_usd")] + [cfg["estimate_usd"]])


def do_estimate(cfg, args):
    od = run_dir(cfg, cfg["sets"][args.set]["run"])
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    calls = all_calls(cfg)
    done = {c["image_id"] for c in calls if c["status"] == "ok"}
    todo = [i for i in plan["items"] if i["image_id"] not in done and (args.scale != "smoke" or i["smoke"])]
    tot, u = fd.spent(calls), unit_est(cfg, calls)
    print(f"已花費（A2 所有組）：${tot:.4f}；{args.set} 剩 {len(todo)} 張 × ${u:.4f}；"
          f"預估總額 ${tot + len(todo) * u:.2f}／上限 ${cfg['budget_usd']}")
    if tot + len(todo) * u > cfg["budget_usd"]:
        sys.exit("超過上限，停止")


def do_generate(cfg, args):
    st = cfg["sets"][args.set]
    if st.get("stopped"):
        sys.exit(f"{args.set} 組已停用（a2.yaml），不送")
    t = cfg["a"]["tools"][cfg["tool"]]
    key = fd.get_key(t["key_env"])
    if not key:
        sys.exit(f"{t['key_env']}：沒有；停止")
    od = run_dir(cfg, st["run"])
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    calls = all_calls(cfg)   # 預算看 A2 所有組；image_id 各組不重複
    items = [i for i in plan["items"] if args.scale == "full" or i["smoke"]]
    before_c = images_on_c_drive()
    for it in items:
        mine = [c for c in calls if c["image_id"] == it["image_id"]]
        if any(c["status"] == "ok" for c in mine):
            continue
        if len(mine) >= cfg["max_attempts"]:
            print(f"{it['image_id']}：已送 {len(mine)} 次都失敗，不再送")
            continue
        unit, tot = unit_est(cfg, calls), fd.spent(calls)
        if tot + unit > cfg["budget_usd"]:
            print(f"預算：已花 ${tot:.4f}＋這張約 ${unit:.3f} > ${cfg['budget_usd']}，停止")
            break
        if sha256(Path(it["input_file"])) != it["input_sha256"]:
            sys.exit(f"{it['input_file']} 內容和 plan 不同；停止")
        t0 = time.perf_counter()
        try:
            rec, img, usd = fd.call_gpt(t, it, key)
        except (requests.RequestException, KeyError, ValueError) as e:
            rec, img, usd = {"status": "error", "error": f"{type(e).__name__}: {e}"}, None, 0.0
        rec = {"image_id": it["image_id"], "tool": cfg["tool"], "model": t["model"], "attempt": len(mine) + 1,
               "started_at": now_iso(), "seconds": round(time.perf_counter() - t0, 1), **rec,
               "input_image": it["source_image_id"], "cost_usd": round(usd, 6)}
        if img:
            dest = od / "candidates" / f"{it['image_id']}.{fd.ext_of(img)}"
            if dest.exists():
                sys.exit(f"{dest} 已存在；不覆寫，停止")
            dest.write_bytes(img)
            psha, w, h = pixel_sha(dest)
            rec.update({"file": str(dest), "width": w, "height": h, "pixel_sha": psha, "file_sha256": sha256(dest)})
        append_jsonl(od / "calls.jsonl", rec)
        calls.append(rec)
        print(f"{it['image_id']}：{rec['status']} {rec['seconds']}s ${usd:.4f}"
              + (f" {rec.get('width')}×{rec.get('height')}" if img else f" {str(rec.get('error'))[:300]}"), flush=True)
    new_c = sorted(set(images_on_c_drive()) - set(before_c))
    print(f"A2 累計花費（所有組）${fd.spent(calls):.4f}／上限 ${cfg['budget_usd']}；C 槽新圖片：{new_c or '無'}")


def do_score(cfg, args):
    from PIL import Image
    run = cfg["sets"][args.set]["run"]
    acfg = dict(cfg["a"], root=cfg["root"], run=run)
    fd.do_score(acfg, argparse.Namespace(run=None))
    od = run_dir(cfg, run)
    plan = read_json(od / "plan.json", None)
    calls = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    out = od / "compare"
    out.mkdir(exist_ok=True)
    by_src = {}
    for it in plan["items"]:
        by_src.setdefault(it["source_image_id"], []).append(it)
    for src, its in by_src.items():
        files = [its[0]["input_file"]] + [calls[i["image_id"]]["file"] for i in its if i["image_id"] in calls]
        dest = out / f"{src}.jpg"
        if len(files) < 1 + len(its) or dest.exists():
            continue
        ims = [Image.open(f).convert("RGB").resize((512, 768), Image.LANCZOS) for f in files]
        canvas = Image.new("RGB", (512 * len(ims), 768), "white")
        for k, im in enumerate(ims):
            canvas.paste(im, (512 * k, 0))
        canvas.save(dest, quality=92)
        print(f"並排比較圖（原圖｜{'｜'.join(i['strength'] for i in its)}）：{dest}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"plan": do_plan, "estimate": do_estimate, "generate": do_generate, "score": do_score}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    ap.add_argument("--set", choices=["Y", "P", "M"], required=True)
    ap.add_argument("--scale", choices=["smoke", "full"])
    args = ap.parse_args()
    if args.mode == "generate" and not args.scale:
        sys.exit("generate 需要 --scale")
    modes[args.mode](cfg_load(), args)


if __name__ == "__main__":
    main()
