"""#8 v1.0 資料集：gpt-image 以正典 v1.0 為參考（同角度優先）生成 60 張（configs\\v10\\dataset.yaml）。

模式：
    plan          依設定與固定種子產生 60 題（plan.json；已存在就停止，不重排）
    estimate      剩餘張數 × 單價 與預算上限
    generate      --scale smoke|pilot|full：逐張送 gpt-image（images/edits，參考正典送出前比對 SHA-256）；
                  超過預算、額度用完就停止（不重試）
    score         （qc）實測角度、估計年齡、對正典（同角度最近、全部平均）、對參考正典（照抄檢查）、對 Ref1（舊標準）；只記錄
    import        （qc）圖、量測、臉部裁切寫進 lumen.db（先備份）
    build-review  （qc）--scale [--tag relabel]：「是不是她（上方為正典）」、臉部裁切、隨機、10% 重複、不放舊錨點題

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v10_dataset.py generate --scale smoke
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, now_iso, sha256  # noqa: E402
import bench  # noqa: E402
import v10_pretest  # noqa: E402

CONFIG = APP_DIR / "configs" / "v10" / "dataset.yaml"
CODE = {"front": "F", "three_quarter_left": "TL", "three_quarter_right": "TR", "profile_left": "PL", "profile_right": "PR",
        "looking_down": "D"}
ECODE = {"calm": "C", "soft_smile": "S", "closed_smile": "M"}
SCALES = {"smoke": ["smoke"], "pilot": ["smoke", "pilot"], "full": ["smoke", "pilot", "full"]}


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def run_dir(cfg):
    d = Path(cfg["experiment_root"]) / cfg["run"]
    if not str(d).upper().startswith("L:"):
        sys.exit("輸出必須在 L:（規則 12）")
    for s in ("candidates", "crops", "logs"):
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


def make_plan(cfg, fixed=None):
    """純函式：同一份設定（與同一組固定題）永遠產生同一份 60 題。
    fixed：已生成的題（v1 的冒煙 3 張），原樣放在該組第 1 張；表情、景框、室內外、光線、參考圖次數都從配額裡扣掉。
    光線依 lighting_quota 分配（室內、戶外各自洗牌）；參考圖依 ref_uses 的次數輪流。"""
    rng = random.Random(cfg["plan_seed"])
    fixed = list(fixed or [])
    outfits = list(cfg["outfits"])
    rng.shuffle(outfits)
    sides = {k: {"scenes": list(cfg[k]["scenes"])} for k in ("indoor", "outdoor")}
    for k, v in sides.items():
        rng.shuffle(v["scenes"])
        q = dict(cfg[k]["lighting_quota"])
        for f in fixed:
            if f["place"] == k:
                q[f["lighting"]] -= 1
        v["lights"] = [l_ for l_, n in q.items() for _ in range(n)]
        rng.shuffle(v["lights"])
    cur = {"outfit": 0, "indoor": 0, "outdoor": 0, "earring": 0, "object": 0}
    used = {(f["outfit"], f["scene"], f["lighting"]) for f in fixed}
    items = []
    for g, gc in cfg["groups"].items():
        fg = [f for f in fixed if f["group"] == g]
        n = gc["n"] - len(fg)
        ex = dict(gc["expressions"])
        refs = dict(gc["ref_uses"])
        nw = gc["waist_up"]
        half = gc["n"] // 2
        pl = {"indoor": gc["n"] - half, "outdoor": half}
        for f in fg:
            ex[f["expression"]] -= 1
            refs[f["ref"]] -= 1
            nw -= f["framing"] == "waist"
            pl[f["place"]] -= 1
        exprs = [e for e, k in ex.items() for _ in range(k)]
        frames = ["waist"] * nw + ["head"] * (n - nw)
        places = ["indoor"] * pl["indoor"] + ["outdoor"] * pl["outdoor"]
        ref_list, left = [], dict(refs)          # 輪流：每輪每張參考正典各用 1 次，用完的跳過
        while any(left.values()):
            for r in refs:
                if left[r] > 0:
                    ref_list.append(r)
                    left[r] -= 1
        modes = ["down_eyes_open"] * gc.get("eyes_open", 0) + ["down_eyes_up"] * gc.get("eyes_up", 0)
        for xs in (exprs, frames, places, modes):
            rng.shuffle(xs)
        if not (len(exprs) == len(frames) == len(places) == len(ref_list) == n) or (modes and len(modes) != gc["n"]):
            raise ValueError(f"{g}：張數不一致")
        if min(list(ex.values()) + list(refs.values()) + list(pl.values()) + [nw]) < 0:
            raise ValueError(f"{g}：固定題超過配額")
        items += fg
        nth = {e: sum(f["expression"] == e for f in fg) for e in ECODE}
        for i in range(n):
            e, place = exprs[i], places[i]
            side = sides[place]
            scene = side["scenes"][cur[place] % len(side["scenes"])]
            cur[place] += 1
            for _ in range(len(outfits)):
                outfit = outfits[cur["outfit"] % len(outfits)]
                cur["outfit"] += 1
                light = next((l_ for l_ in side["lights"] if (outfit, scene, l_) not in used), None)
                if light:
                    break
            else:
                raise ValueError(f"{g}：組合重複")
            side["lights"].remove(light)
            used.add((outfit, scene, light))
            nth[e] += 1
            k = len(fg) + i
            it = {"image_id": f"v1_{CODE[g]}_{ECODE[e]}_{nth[e]:02d}", "group": g, "ref": ref_list[i],
                  "expression": e, "framing": frames[i], "place": place, "outfit": outfit, "scene": scene, "lighting": light,
                  "earrings": cfg["earrings"][cur["earring"] % len(cfg["earrings"])], "order": k}
            cur["earring"] += 1
            angle = cfg["angles"][g] if g != "looking_down" else cfg["angles"][modes[k]]
            if g == "looking_down":
                it["down_mode"] = modes[k]
                if modes[k] == "down_eyes_open":
                    it["object"] = cfg["objects"][cur["object"] % len(cfg["objects"])]
                    cur["object"] += 1
                    angle = angle.replace("{OBJECT}", it["object"])
            it["text"] = (cfg["template"].replace("{ANGLE}", " ".join(angle.split()))
                          .replace("{EXPRESSION}", cfg["expressions"][e]).replace("{OUTFIT}", outfit)
                          .replace("{EARRINGS}", it["earrings"]).replace("{LIGHTING}", light).replace("{SCENE}", scene)
                          .replace("{FRAMING}", cfg["framing"][frames[i]]))
            items.append(it)
    # 規模：固定題（冒煙）= smoke；其後每組 pilot_per_group 張 = pilot；其餘 full
    for g in cfg["groups"]:
        gi = [it for it in items if it["group"] == g]
        rest = [it for it in gi if it.get("scale") != "smoke"]
        if not fixed and g in cfg["smoke"]:
            gi[0]["scale"] = "smoke"
            rest = gi[1:]
        for j, it in enumerate(rest):
            it["scale"] = "pilot" if j < cfg["pilot_per_group"] else "full"
    return items


def do_plan(cfg, args):
    rd = run_dir(cfg)
    p = rd / "plan.json"
    fixed = None
    if p.exists():
        # 重排（v2）：只在只有冒煙送出過時允許；已送出的題原樣保留，舊計畫另存 plan_v1.json（不覆寫）
        old = bench.rj(p)
        sent = {c["image_id"] for c in calls_of(rd)}
        oldi = {i["image_id"]: i for i in old["items"]}
        if not args.replan:
            sys.exit(f"{p} 已存在（要依新設定重排請加 --replan；已送出的題原樣保留）")
        if any(oldi[k]["scale"] != "smoke" for k in sent):
            sys.exit("已有冒煙以外的題送出過；不重排")
        v1 = rd / "plan_v1.json"
        if v1.exists():
            sys.exit(f"{v1} 已存在；不覆寫")
        v1.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        fixed = [{k: v for k, v in oldi[k].items() if k not in ("input_file", "ref_sha256", "ref_flip_of", "reference")}
                 for k in sorted(sent)]
    items = make_plan(cfg, fixed)
    canon = v10_pretest.canon_rows()
    from lumen.db import load_config
    root = Path(load_config()["data_root"])
    for it in items:
        c = canon[it["ref"]]
        it.update({"input_file": str(root / c["path"]), "ref_sha256": c["file_sha256"], "ref_flip_of": c["flip_of"] or None,
                   "reference": it["ref"]})
    bench.wj(p, {"created_at": now_iso(), "config_sha256": sha256(CONFIG), "items": items})
    from collections import Counter
    print(f"{len(items)} 題；規模 {dict(Counter(i['scale'] for i in items))}；表情 {dict(Counter(i['expression'] for i in items))}；"
          f"景框 {dict(Counter(i['framing'] for i in items))}")


def calls_of(rd):
    return bench.read_jsonl(rd / "calls.jsonl")


def unit_est(cfg, calls):
    return max([c["cost_usd"] for c in calls if c.get("cost_usd")] + [cfg["estimate_usd"]])


def do_estimate(cfg, args):
    import face_design as fd
    rd = run_dir(cfg)
    plan = bench.rj(rd / "plan.json") or sys.exit("缺少 plan.json（先 plan）")
    calls = calls_of(rd)
    done = {c["image_id"] for c in calls if c["status"] == "ok"}
    todo = [i for i in plan["items"] if i["scale"] in SCALES[args.scale] and i["image_id"] not in done]
    tot, u = fd.spent(calls), unit_est(cfg, calls)
    print(f"已花費 ${tot:.4f}；到 {args.scale} 為止剩 {len(todo)} 張 × ${u:.4f}；預估 ${tot + len(todo) * u:.2f}／上限 ${cfg['budget_usd']}")


def do_generate(cfg, args):
    import requests
    import face_design as fd
    from common import images_on_c_drive
    from lumen.db import pixel_sha
    t = fd.cfg_load()["tools"][cfg["tool"]]
    key = fd.get_key(t["key_env"])
    if not key:
        sys.exit(f"{t['key_env']}：沒有；停止")
    rd = run_dir(cfg)
    plan = bench.rj(rd / "plan.json") or sys.exit("缺少 plan.json（先 plan）")
    calls = calls_of(rd)
    before_c = images_on_c_drive()
    for it in [i for i in plan["items"] if i["scale"] in SCALES[args.scale]]:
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
        if sha256(Path(it["input_file"])) != it["ref_sha256"]:
            sys.exit(f"參考正典 {it['ref']} 的 SHA-256 與清單不同；停止")
        t0 = time.perf_counter()
        try:
            rec, img, usd = fd.call_gpt(t, it, key)
        except (requests.RequestException, KeyError, ValueError) as e:
            rec, img, usd = {"status": "error", "error": f"{type(e).__name__}: {e}"}, None, 0.0
        rec = {"image_id": it["image_id"], "tool": cfg["tool"], "model": t["model"], "generator": t["generator"],
               "attempt": len(mine) + 1, "started_at": now_iso(), "seconds": round(time.perf_counter() - t0, 1), **rec,
               "input_image": it["ref"], "input_flip_of": it["ref_flip_of"], "input_sha256": it["ref_sha256"],
               "cost_usd": round(usd, 6)}
        if img:
            dest = rd / "candidates" / f"{it['image_id']}.{fd.ext_of(img)}"
            if dest.exists():
                sys.exit(f"{dest} 已存在；不覆寫，停止")
            dest.write_bytes(img)
            psha, w, h = pixel_sha(dest)
            rec.update({"file": str(dest), "width": w, "height": h, "pixel_sha": psha, "file_sha256": sha256(dest)})
        bench.append_jsonl(rd / "calls.jsonl", rec)
        calls.append(rec)
        print(f"{it['image_id']}：{rec['status']} {rec['seconds']}s ${usd:.4f}"
              + (f" {rec.get('width')}×{rec.get('height')}" if img else f" {str(rec.get('error'))[:300]}"), flush=True)
        err = json.dumps(rec.get("error"), ensure_ascii=False) if not img else ""
        if any(s in err for s in cfg["stop_on"]):
            print("OpenAI 額度用完：不重試，停止")
            break
    new_c = sorted(set(images_on_c_drive()) - set(before_c))
    print(f"本 run ${fd.spent(calls):.4f}／上限 ${cfg['budget_usd']}；C 槽新圖片：{new_c or '無'}")


def do_score(cfg, args):
    import numpy as np
    from scoring import FaceScorer
    from common import load
    char, pipe = load("luna")
    bcfg = bench.cfg_load()
    rd = run_dir(cfg)
    plan = {i["image_id"]: i for i in bench.rj(rd / "plan.json")["items"]}
    calls = {c["image_id"]: c for c in calls_of(rd) if c["status"] == "ok"}
    scores = bench.rj(rd / "scores.json", {"images": {}})
    todo = [k for k in sorted(calls) if k not in scores["images"]]
    if not todo:
        print("沒有新圖要量")
        return
    scorer = FaceScorer(char, pipe)
    canon = bench.canon_embeddings(bcfg, scorer)
    emb = {c["image_id"]: c for c in canon}
    for k in todo:
        c, p = calls[k], plan[k]
        sc = scorer.score(c["file"])
        m = sc["face"] or {}
        bb = m.get("bbox")
        ang = bench.angle_of(bcfg, m.get("yaw"), m.get("pitch")) if bb else None
        row = {"image_id": k, "group": p["group"], "ref": p["ref"], "expression": p["expression"], "framing": p["framing"],
               "scale": p["scale"], "file": c["file"], "pixel_sha": c["pixel_sha"], "width": c["width"], "height": c["height"],
               "n_faces": sc["n_faces"], "bbox": bb, "yaw": m.get("yaw"), "pitch": m.get("pitch"), "angle_measured": ang,
               "angle_hit": ang == p["group"], "est_age": m.get("age"), "blur": m.get("blur"),
               "face_box_px": max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None,
               "sim_ref1": (sc.get("sim") or {}).get("ref1.png"), "similarity": None, "anchor_similarity": None,
               "sim_to_ref_canon": None}
        if sc.get("embedding") is not None:
            e = sc["embedding"]
            sims = [(x["image_id"], x["angle"], float(np.dot(e, x["emb"]))) for x in canon]
            same = [s for s in sims if s[1] == ang]
            best = max(same, key=lambda s: s[2]) if same else None
            row.update({"similarity": round(best[2], 4) if best else None, "similarity_canon": best[0] if best else None,
                        "anchor_similarity": round(sum(s[2] for s in sims) / len(sims), 4),
                        "sim_to_ref_canon": round(float(np.dot(e, emb[p["ref"]]["emb"])), 4)})
        scores["images"][k] = row
        print(json.dumps({x: row[x] for x in ("image_id", "group", "angle_measured", "yaw", "pitch", "est_age", "similarity",
                                              "sim_to_ref_canon", "sim_ref1", "n_faces")}, ensure_ascii=False), flush=True)
    scores.update({"canon": bcfg["canon_reference"], "score_tool": bcfg["score_tool"], "scored_at": now_iso()})
    bench.wj(rd / "scores.json", scores)


def do_import(cfg, args):
    import face_design as fd
    from lumen.db import connect, load_config, rel
    bcfg = bench.cfg_load()
    rd = run_dir(cfg)
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    plan = {i["image_id"]: i for i in bench.rj(rd / "plan.json")["items"]}
    calls = {c["image_id"]: c for c in calls_of(rd) if c["status"] == "ok"}
    sc = bench.rj(rd / "scores.json", {"images": {}})["images"]
    miss = [k for k in calls if k not in sc]
    if miss:
        sys.exit(f"{miss} 還沒量測（先 score）")
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    todo = [k for k in sorted(calls) if sc[k]["pixel_sha"] not in have]
    print(f"匯入：{len(calls)} 張，資料庫還沒有 {len(todo)} 張", flush=True)
    if not todo:
        return
    fd.snapshot_db("v10_dataset_import")
    now, src = now_iso(), rel(rd / "scores.json", root)
    for k in todo:
        c, p, s = calls[k], plan[k], sc[k]
        params = {"experiment": "#8 v1.0 資料集", "run": cfg["run"], "image_id": k, "scale": p["scale"], "group": p["group"],
                  "reference": p["ref"], "reference_flip_of": p["ref_flip_of"], "reference_sha256": p["ref_sha256"],
                  "expression": p["expression"], "framing": p["framing"], "outfit": p["outfit"], "earrings": p["earrings"],
                  "scene": p["scene"], "lighting": p["lighting"], "object": p.get("object"), "down_mode": p.get("down_mode"),
                  "tool": "gpt-image", "model": c["model"], "cost_usd": c.get("cost_usd"), "request_id": c.get("request_id")}
        path = rel(c["file"], root)
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL, ?, ?, 0, ?, ?)""",
                    (s["pixel_sha"], s["width"], s["height"], path, c["generator"], p["text"],
                     json.dumps(params, ensure_ascii=False), rel(rd, root), rel(rd / "calls.jsonl", root), now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, s["pixel_sha"], Path(c["file"]).stat().st_size, now))
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("face_bbox_long", None, s["face_box_px"]), ("blur", None, s["blur"]), ("similarity", "ref1.png", s["sim_ref1"]),
              ("similarity", bcfg["canon_reference"], s["similarity"]),
              ("anchor_similarity", bcfg["canon_reference"], s["anchor_similarity"]),
              ("similarity", f"{bcfg['canon_reference']}:{p['ref']}", s["sim_to_ref_canon"])]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (s["pixel_sha"], metric, v, bcfg["score_tool"], ref, src, now, now))
        if s["bbox"]:
            dest = rd / "crops" / f"{k}.png"
            if not dest.exists():
                bench.make_crop(bcfg, c["file"], s["bbox"], dest)
            con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                           VALUES (?, ?, 'crop', ?, 'v10_dataset.py', ?)""", (rel(dest, root), s["pixel_sha"], dest.stat().st_size, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張")


def do_build_review(cfg, args):
    import face_design as fd
    from lumen.db import connect, init_schema, load_config, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    rv = cfg["review"]
    rd = run_dir(cfg)
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    prefix = f"{rv['batch_prefix']}_{args.scale}" + (f"_{args.tag}" if args.tag else "")   # --tag：同一批圖另建一場（例如重標）
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}_2%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    sc = bench.rj(rd / "scores.json", {"images": {}})["images"]
    base, no_crop = [], []
    for k in sorted(sc):
        if sc[k]["scale"] != args.scale:
            continue
        crop = rd / "crops" / f"{k}.png"
        if not crop.exists():
            no_crop.append(k)
            continue
        base.append({"image_sha": sc[k]["pixel_sha"], "crop": rel(crop, root), "source_ref": k})
    if no_crop:
        print(f"沒有臉部裁切、不放進審核（不入選）：{no_crop}")
    fd.snapshot_db("v10_dataset_review")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, rv["task"], base, batch, rv["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "estimate", "generate", "score", "import", "build-review"])
    ap.add_argument("--scale", choices=list(SCALES), default="smoke")
    ap.add_argument("--tag", help="build-review：場次名稱後綴（同一批圖另建一場，例如 relabel）")
    ap.add_argument("--replan", action="store_true", help="plan：依新設定重排（只保留已送出的冒煙題）")
    args = ap.parse_args()
    cfg = load_cfg()
    {"plan": do_plan, "estimate": do_estimate, "generate": do_generate, "score": do_score, "import": do_import,
     "build-review": do_build_review}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
