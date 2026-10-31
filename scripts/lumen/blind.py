"""run 的人工盲測頁（qc 環境；M3 起：試點、正式、自舉每輪，規則 14c）。頁面與操作同 M1（scripts\\m1_blind_page.py）。

    build ：品質關卡評分過、偵測得到臉的全部候選圖（入選、pending、淘汰）裁臉、洗牌、以隨機 ID 存到
            eval\\blind\\img\\；頁面只放 Ref1。對照表 eval\\blind_key.json 在伺服器提供的資料夾之外
            （淘汰圖也放進來：門檻校正需要兩邊的人工判斷）
    serve ：本機伺服器（127.0.0.1），標記自動儲存到 eval\\blind\\results.json
    merge ：→ eval\\blind_summary.json：入選圖的「是」比例（主要）、各狀態、各角度、各淘汰原因；
            各組另列 old（備註含 old，common.note_flags）、紋路、same、too young 比例與平均估計年齡；入選但判「不是」的圖

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\blind.py build --run 20261021_pilot001
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SCRIPTS_DIR, add_common_args, load, note_flags, now_iso, read_json, ref_path, run_dir,  # noqa: E402
                    run_seed, write_json)

sys.path.insert(0, str(SCRIPTS_DIR))
import m1_blind_page as m1b  # noqa: E402

PORT = 8766


def build(char, pipe, rd, args):
    store = read_json(rd / "eval" / "gate_scores.json", {})
    rows = sorted((r for r in store.values() if r["face"]), key=lambda r: r["image_id"])
    # 規模的 blind_page（v01，Jacky 2026-10-26）：只放指定狀態、排除指定角度；未設定 = 全部候選（同 M3）
    scale = (read_json(rd / "plan" / "targets.json", {}) or {}).get("scale")
    bp = (char["scales"].get(scale) or {}).get("blind_page") if isinstance(char["scales"].get(scale), dict) else None
    if bp:
        rows = [r for r in rows if r.get("status") in bp.get("statuses", [r.get("status")])
                and r.get("angle") not in bp.get("exclude_angles", [])]
        print(f"blind_page {bp}：{len(rows)} 張")
    out, key_path = rd / "eval" / "blind", rd / "eval" / "blind_key.json"
    if key_path.exists():
        sys.exit(f"{out} 已有盲測頁；為避免覆蓋既有結果，請先確認後再處理")
    if not rows:
        sys.exit("沒有可放入盲測的圖片")
    (out / "img").mkdir(parents=True, exist_ok=True)
    seed = run_seed(rd, args.character)
    rng = random.Random(seed)
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        m1b.face_crop(r["file"], r["face"]["bbox"], fc["expand"], fc["size"], out / "img" / f"{bid}.png")
        key[bid] = {k: r.get(k) for k in ("image_id", "group", "angle", "facing", "status", "reasons", "similarity",
                                           "copy_flags", "pose_copy")}
        items.append({"id": bid, "face": True})
    primary = char["references"]["primary_reference"]
    s0 = read_json(rd / "eval" / "stage0.json", {})
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"],
                  out / "ref1.png")
    write_json(key_path, {"shuffle_seed": seed, "built_at": now_iso(), "order": list(key), "key": key})
    html = m1b.PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", rd.name)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"盲測頁：{out / 'index.html'}（{len(key)} 張）")


def rate(rows):
    labels = Counter(r["label"] for r in rows)
    n = len(rows)
    out = {"n": n, "yes": labels["yes"], "unsure": labels["unsure"], "no": labels["no"],
           "unlabeled": n - labels["yes"] - labels["unsure"] - labels["no"],
           "yes_rate": round(labels["yes"] / n, 4) if n else None}
    # 備註（common.note_flags：含 old 即算 old，2026-10-31 起）與 too young（頁面沒有此勾選時為 0）
    for k in ("no", "unsure"):
        out[f"{k}_rate"] = round(labels[k] / n, 4) if n else None
    for k in ("old", "lines", "same", "too_young"):
        out[k] = sum(r[k] for r in rows)
        out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
    ages = [r["age"] for r in rows if r.get("age") is not None]
    out["age_mean"] = round(sum(ages) / len(ages), 1) if ages else None
    return out


def merge(char, pipe, rd, args):
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    store = read_json(rd / "eval" / "gate_scores.json", {})
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        face = (store.get(k["image_id"]) or {}).get("face") or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label"), "note": got.get("note", ""),
                     **note_flags(got.get("note")), "too_young": bool(got.get("too_young")), "age": face.get("age")})
    sel = [r for r in rows if r["status"] == "selected"]
    out = {"merged_at": now_iso(), "note_rule": "old = 備註含 old（common.note_flags，2026-10-31 起）",
           "too_young_on_page": any("too_young" in (v or {}) for v in res["results"].values()),
           "selected": rate(sel), "all": rate(rows),
           "by_status": {s: rate([r for r in rows if r["status"] == s]) for s in ("selected", "pending", "rejected")},
           "selected_by_angle": {a: rate([r for r in sel if r["angle"] == a]) for a in sorted({r["angle"] for r in sel})},
           "by_reason": {x: rate([r for r in rows if x in r["reasons"]])
                         for x in sorted({x for r in rows for x in r["reasons"]})},
           "selected_no": sorted(r["image_id"] for r in sel if r["label"] == "no"),
           "images": {r["image_id"]: {k: r[k] for k in ("blind_id", "label", "note", "old", "lines", "same", "too_young",
                                                         "status", "angle", "similarity", "age")}
                      for r in rows}}
    write_json(rd / "eval" / "blind_summary.json", out)
    print(json.dumps({k: out[k] for k in ("too_young_on_page", "selected", "all", "by_status", "selected_by_angle",
                                          "by_reason", "selected_no")},
                     ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "serve", "merge"])
    add_common_args(ap)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    if args.action == "serve":
        m1b.serve({"blind": {"server_port": PORT}}, rd, open_browser=not args.no_browser)
    else:
        {"build": build, "merge": merge}[args.action](char, pipe, rd, args)


if __name__ == "__main__":
    main()
