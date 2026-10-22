"""m3b：冒煙確認與判定報告（qc 環境；只讀取結果，不做選擇）。設定 configs\\m3b\\experiment.yaml。

check-smoke：冒煙 3 張的確認（1～3 不通過以非 0 結束）→ eval\\smoke_check.json
  1. ComfyUI input 裡的上傳檔（lumen_m3b_*）與來源參考圖 SHA-256 相同
  2. 每張圖的參考圖與條件設定相同（generation.jsonl、upsampled.json）；R1／R1F 只有 1 張參考圖，
     並以同一個 graph 產生函式重建，確認 LoadImage 節點數 = 參考圖數
  3. 3 張都偵測得到臉（eval\\scores.json）
  4. （只記錄）CUR 正面與試點同題圖的 SHA-256、擴寫文字是否相同
report：v0 品質關卡（scripts\\lumen\\s3_gate.evaluate，與流水線同一套程式與門檻）逐張判定 → 依設定檔 decision 套用
  判定 → eval\\m3b_report.json、eval\\m3b_report.html；盲測尚未合併時判定為「待盲測」
  各角度（尤其正面）、照抄率、old／same 備註比例、對 Ref1／Ref2 相似度只供參考

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\m3b_report.py check-smoke --config configs\\m3b\\experiment.yaml --run 20261022_run001
"""
import argparse
import hashlib
import html
import math
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from m1_common import (add_config_arg, jobs, load_config, read_json, read_jsonl, ref_items, ref_upload_name,  # noqa: E402
                       refset_key, run_dir, write_json)

CONFIG = "configs/m3b/experiment.yaml"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def note_kind(n):
    n = (n or "").strip().lower().rstrip("?")
    if n in ("same", "sane", "aame"):
        return "same"
    if n == "old":
        return "old"
    # 「Ref 2」「That's Ref 2」等：盲測者認為像 Ref2（只計數，參考）
    return "ref2" if "ref 2" in n or "ref2" in n else ("" if not n else "other")


def check_smoke(cfg, rd):
    from m1_generate import flux3_graph
    from m1_upsample import upsample_graph
    items = ref_items(cfg)
    used = sorted({r for j in jobs(cfg, "smoke") for r in cfg["conditions"][j["condition"]]["refs"]})
    checks = {}
    ups = {}
    for r in used:
        src, name = items[r]
        f = Path(cfg["references"]["comfy_input_dir"]) / name
        ups[r] = {"source": str(src), "uploaded": str(f), "source_sha256": sha256(src),
                  "uploaded_sha256": sha256(f) if f.exists() else None}
        ups[r]["ok"] = ups[r]["source_sha256"] == ups[r]["uploaded_sha256"]
    checks["1_upload_sha256"] = {"ok": all(v["ok"] for v in ups.values()), "items": ups}
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    up = read_json(rd / "plan" / "upsampled.json", {})
    rows = []
    for j in jobs(cfg, "smoke"):
        want = cfg["conditions"][j["condition"]]["refs"]
        g = gen.get(j["image_id"])
        u = up.get(f"{j['instruction_id']}|{refset_key(want)}")
        names = [ref_upload_name(cfg, r) for r in want]
        n_gen = sum(v["class_type"] == "LoadImage" for v in flux3_graph(cfg, "x", names, 0, "p").values())
        n_up = sum(v["class_type"] == "LoadImage" for v in upsample_graph(cfg, "x", names).values())
        single_ok = len(want) == 1 if j["condition"] in ("R1", "R1F") else True
        rows.append({"image_id": j["image_id"], "condition": j["condition"], "expected_refs": want,
                     "generation_refs": g and g["refs"], "upsample_refs": u and u["refs"],
                     "load_image_nodes_generate": n_gen, "load_image_nodes_upsample": n_up,
                     "ok": bool(g and u and g["refs"] == want and u["refs"] == want and n_gen == len(want)
                                and n_up == len(want) and single_ok)})
    checks["2_references"] = {"ok": bool(rows) and all(r["ok"] for r in rows), "items": rows}
    scores = read_json(rd / "eval" / "scores.json", {})
    faces = {j["image_id"]: bool((scores.get("images", {}).get(j["image_id"]) or {}).get("face"))
             for j in jobs(cfg, "smoke")}
    checks["3_faces_detected"] = {"ok": bool(faces) and all(faces.values()), "items": faces}
    # 4. 只記錄：CUR 與試點同題圖
    pilot = Path(cfg["pilot_run"])
    info = {}
    for j in jobs(cfg, "smoke"):
        if j["condition"] != "CUR":
            continue
        iid = j["instruction_id"]
        cands = list((pilot / "candidates").rglob(f"{iid}.png")) + list((pilot / "rejected").rglob(f"{iid}.png"))
        mine = Path(gen[j["image_id"]]["file"]) if j["image_id"] in gen else None
        pu = read_json(pilot / "plan" / "upsampled.json", {}).get(iid, {})
        mu = up.get(f"{iid}|{refset_key(cfg['conditions']['CUR']['refs'])}", {})
        info[j["image_id"]] = {"pilot_file": str(cands[0]) if cands else None,
                               "image_sha256_same": bool(cands and mine and mine.exists() and sha256(cands[0]) == sha256(mine)),
                               "upsampled_text_same": pu.get("upsampled") == mu.get("upsampled")}
    checks["4_cur_vs_pilot_info"] = {"ok": True, "info_only": True, "items": info}
    out = {"checked_at": datetime.now().astimezone().isoformat(timespec="seconds"), "checks": checks,
           "passed": all(c["ok"] for c in checks.values())}
    write_json(rd / "eval" / "smoke_check.json", out)
    for k, c in checks.items():
        print(f"{k}: {'通過' if c['ok'] else '不通過'}{'（只記錄）' if c.get('info_only') else ''}")
    for r in ups.items():
        print(f"  上傳 {r[0]}: {r[1]['ok']}  {r[1]['source_sha256'][:12]}…")
    for r in rows:
        print(f"  {r['image_id']}: 預期 {r['expected_refs']}，生成 {r['generation_refs']}，擴寫 {r['upsample_refs']}，"
              f"LoadImage 生成 {r['load_image_nodes_generate']}／擴寫 {r['load_image_nodes_upsample']}")
    print(f"臉部偵測：{faces}")
    print(f"CUR 與試點（只記錄）：{info}")
    if not out["passed"]:
        sys.exit("冒煙確認未通過；停止，不跑正式")
    print("冒煙確認都通過")


def gate_rows(cfg, rd, imgs):
    """以流水線的 v0 品質關卡逐張判定（結果快取在 eval\\m3b_gate.json）。"""
    cache_path = rd / "eval" / "m3b_gate.json"
    cache = read_json(cache_path, {})
    todo = [k for k in imgs if k not in cache]
    if todo:
        sys.path.insert(0, str(SCRIPTS / "lumen"))
        from common import load as load_luna
        from s3_gate import evaluate
        from scoring import ClipImageScorer, FaceScorer
        char, pipe = load_luna("luna")
        char["thresholds"].pop("ref2_lean", None)  # m3b 的判定規則定在 ref2_lean 加入之前（2026-10-22），不套用
        scorer = FaceScorer(char, pipe)
        clip = ClipImageScorer({"clip_model_dir": pipe["scoring"]["clip"]["model_dir"],
                                "scene_prompts": char["scene_prompts"]})
        min_age = min(scorer.refs[r]["metrics"]["age"] for r in char["thresholds"]["age"]["reference_images"])
        ins = {i["id"]: i for i in cfg["instructions"]}
        for k in todo:
            r = imgs[k]
            i = ins[r["instruction_id"]]
            refs = [Path(ref_items(cfg)[x][0]).name for x in r["refs"]]
            g = {"angle": i["angle"], "facing": i.get("facing"), "references": refs, "reference": "+".join(refs),
                 "scene": i["scene"]}
            sc = scorer.score(r["file"])
            scene, _ = clip.score(r["file"], i["scene"])
            row = evaluate(g, sc, scene, char, pipe, scorer, min_age)
            cache[k] = {"angle": i["angle"], "reasons": row["reasons"], "pose_copy": row["pose_copy"],
                        "copy_flags": row["copy_flags"], "threshold_class": row["threshold_class"],
                        "face": sc["face"], "sims": sc.get("sim"), "min_age": min_age}
            write_json(cache_path, cache)
    return cache


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def cond_stats(keys, imgs, gate, blind, d):
    n = len(keys)
    det = [k for k in keys if gate[k]["face"]]
    reliable = [k for k in keys if "copy_flag" in gate[k]["reasons"]]
    pose = [k for k in keys if gate[k]["pose_copy"]]
    plain = [k for k in keys if not gate[k]["reasons"] and not gate[k]["pose_copy"]]
    q_cand = sorted((k for k in keys if not gate[k]["reasons"] and gate[k]["pose_copy"]
                     and gate[k]["angle"] in d["copy_quota_angles"]),
                    key=lambda k: (max(gate[k]["copy_flags"][x]["sim"] for x in gate[k]["pose_copy"]), k))
    slots = math.floor(d["copy_quota_ratio"] * n + 1e-9)
    granted = q_cand[:slots]
    labels = {k: (blind.get(k) or {}).get("label") for k in keys}
    notes = {k: note_kind((blind.get(k) or {}).get("note")) for k in keys}
    # 未標記的圖（有備註但沒選標記等）不進分母，張數另列；不替盲測者補標記
    have_blind = bool(blind)
    unlabeled = [k for k in keys if labels[k] is None]
    labeled = [k for k in keys if labels[k] is not None]
    counted = [k for k in labeled if k not in reliable]
    s1 = [gate[k]["sims"]["ref1.png"] for k in det]
    s2 = [gate[k]["sims"]["ref2.png"] for k in det]
    return {
        "images": n, "detected": len(det),
        "yield_pass_plain": len(plain), "yield_pose_copy_granted": len(granted), "copy_quota_slots": slots,
        "yield": round((len(plain) + len(granted)) / n, 4) if n else None,
        "copy_reliable": len(reliable), "copy_reliable_rate": round(len(reliable) / n, 4),
        "copy_pose": len(pose), "copy_pose_rate": round(len(pose) / n, 4),
        "reasons": dict(Counter(x for k in keys for x in gate[k]["reasons"])),
        "age_mean": mean([gate[k]["face"]["age"] for k in det]),
        "age_min": min((gate[k]["face"]["age"] for k in det), default=None),
        "age_max": max((gate[k]["face"]["age"] for k in det), default=None),
        "sim_ref1_mean": mean(s1), "sim_ref2_mean": mean(s2),
        "d_mean": mean([b - a for a, b in zip(s1, s2)]),
        "blind_counted": len(counted) if have_blind else None,
        "blind_yes": sum(labels[k] == "yes" for k in counted) if have_blind else None,
        "blind_yes_rate": round(sum(labels[k] == "yes" for k in counted) / len(counted), 4) if have_blind and counted else None,
        "blind_yes_rate_all": round(sum(labels[k] == "yes" for k in labeled) / len(labeled), 4) if have_blind and labeled else None,
        "blind_unlabeled": unlabeled if have_blind else None,
        "labels": dict(Counter(labels[k] for k in labeled)) if have_blind else None,
        "old": sum(v == "old" for v in notes.values()) if have_blind else None,
        "old_rate": round(sum(v == "old" for v in notes.values()) / n, 4) if have_blind else None,
        "same": sum(v == "same" for v in notes.values()) if have_blind else None,
        "ref2_note": sum(v == "ref2" for v in notes.values()) if have_blind else None,
    }


def report(cfg, rd):
    d = cfg["decision"]
    scores = read_json(rd / "eval" / "scores.json", None)
    if not scores:
        sys.exit("缺少 eval\\scores.json")
    imgs = scores["images"]  # 偵測不到臉的圖也在分母（品質關卡判為 no_face）
    gate = gate_rows(cfg, rd, imgs)
    blind = read_json(rd / "eval" / "blind_summary.json", {}).get("images", {})
    ins = {i["id"]: i for i in cfg["instructions"]}
    groups = {m: sorted(k for k, v in imgs.items() if v["condition"] in conds) for m, conds in d["merge"].items()}
    stats = {m: cond_stats(keys, imgs, gate, blind, d) for m, keys in groups.items()}
    by_angle = {}
    for a in ("front", "three-quarter left", "three-quarter right", "looking down", "profile"):
        by_angle[a] = {m: cond_stats([k for k in keys if ins[imgs[k]["instruction_id"]]["angle"] == a], imgs, gate, blind, d)
                       for m, keys in groups.items()}
    c, r = stats["CUR"], stats["R1"]
    if c["blind_yes_rate"] is None or r["blind_yes_rate"] is None:
        ra, verdict = None, "pending_blind"
    else:
        ra = round((r["blind_yes_rate"] - c["blind_yes_rate"]) * 100, 2) >= d["min_yes_gain_pp"]
    rb = r["age_mean"] is not None and c["age_mean"] is not None and r["age_mean"] <= c["age_mean"]
    rc = round((r["yield"] - c["yield"]) * 100, 2) >= -d["max_yield_drop_pp"]
    if ra is not None:
        verdict = "adopt_R1" if (ra and rb and rc) else "keep_CUR"
    paired = Counter()
    if blind:
        for i in ins:
            lc = [blind.get(k, {}).get("label") for k in groups["CUR"] if imgs[k]["instruction_id"] == i]
            lr = [blind.get(k, {}).get("label") for k in groups["R1"] if imgs[k]["instruction_id"] == i]
            if lc and lr:
                paired[f"CUR {lc[0]} / R1 {lr[0]}"] += 1
    out = {"reported_at": datetime.now().astimezone().isoformat(timespec="seconds"), "rules": d,
           "blind_merged": bool(blind), "stats": stats, "by_angle": by_angle, "paired_labels": dict(paired),
           "decision": {"a_yes_gain_pp": None if ra is None else round((r["blind_yes_rate"] - c["blind_yes_rate"]) * 100, 1),
                        "a_ok": ra, "b_age_diff": None if r["age_mean"] is None else round(r["age_mean"] - c["age_mean"], 3),
                        "b_ok": rb, "c_yield_diff_pp": round((r["yield"] - c["yield"]) * 100, 1), "c_ok": rc,
                        "verdict": verdict}}
    write_json(rd / "eval" / "m3b_report.json", out)
    write_html(rd, cfg, out, imgs, gate, blind, ins)
    dd = out["decision"]
    print(f"CUR vs R1：盲測「是」{c['blind_yes_rate']} vs {r['blind_yes_rate']}（a {dd['a_yes_gain_pp']}pp → {dd['a_ok']}）；"
          f"年齡 {c['age_mean']} vs {r['age_mean']}（b → {rb}）；產出率 {c['yield']} vs {r['yield']}"
          f"（c {dd['c_yield_diff_pp']}pp → {rc}）→ {verdict}")
    print(f"報告：{rd / 'eval' / 'm3b_report.html'}")


def write_html(rd, cfg, out, imgs, gate, blind, ins):
    e = html.escape
    yn = {True: "✓", False: "✗", None: "待盲測"}
    rows_def = [("圖數（偵測到臉）", lambda s: f"{s['images']}（{s['detected']}）"),
                ("盲測「是」（排除可靠照抄）", lambda s: f"{s['blind_yes_rate']}（{s['blind_yes']}/{s['blind_counted']}）"),
                ("盲測「是」（全部圖，參考）", lambda s: s["blind_yes_rate_all"]),
                ("標記分布", lambda s: s["labels"]),
                ("未標記（不進分母）", lambda s: s["blind_unlabeled"]),
                ("old 備註（比例）", lambda s: f"{s['old']}（{s['old_rate']}）"), ("same 備註", lambda s: s["same"]),
                ("Ref 2 備註", lambda s: s["ref2_note"]),
                ("平均估計年齡（最小～最大）", lambda s: f"{s['age_mean']}（{s['age_min']}～{s['age_max']}）"),
                ("產出率（copy_quota 後）", lambda s: f"{s['yield']}（一般 {s['yield_pass_plain']} ＋ 3/4 朝右照抄 "
                                                     f"{s['yield_pose_copy_granted']}／名額 {s['copy_quota_slots']}）"),
                ("可靠照抄（比例）", lambda s: f"{s['copy_reliable']}（{s['copy_reliable_rate']}）"),
                ("姿勢例外照抄（比例）", lambda s: f"{s['copy_pose']}（{s['copy_pose_rate']}）"),
                ("淘汰原因（一張可多項）", lambda s: s["reasons"]),
                ("對 Ref1／Ref2 平均相似度、d", lambda s: f"{s['sim_ref1_mean']}／{s['sim_ref2_mean']}、{s['d_mean']}")]

    def tbl(st):
        return "<table><tr><th>項目</th><th>CUR</th><th>R1</th></tr>" + "".join(
            f"<tr><td>{e(n)}</td><td>{e(str(f(st['CUR'])))}</td><td>{e(str(f(st['R1'])))}</td></tr>" for n, f in rows_def) + "</table>"
    d, dec = out["rules"], out["decision"]
    rules = (f"<ol><li>盲測「是」（排除可靠照抄）R1 ≥ CUR ＋ {d['min_yes_gain_pp']} 個百分點：差 {dec['a_yes_gain_pp']} → {yn[dec['a_ok']]}</li>"
             f"<li>平均估計年齡 R1 ≤ CUR：差 {dec['b_age_diff']} → {yn[dec['b_ok']]}</li>"
             f"<li>copy_quota 後產出率 R1 ≥ CUR − {d['max_yield_drop_pp']} 個百分點：差 {dec['c_yield_diff_pp']} → {yn[dec['c_ok']]}</li></ol>")
    verdict = {"adopt_R1": "規則結果：採用 R1（只用 Ref1）", "keep_CUR": "規則結果：維持 CUR（目前做法）",
               "pending_blind": "規則結果：待盲測合併後判定"}[dec["verdict"]]
    angles = "".join(f"<h3>{e(a)}{'（重點）' if a == 'front' else ''}</h3>{tbl(st)}" for a, st in out["by_angle"].items())
    cards = []
    for i in ins:
        pair = sorted((k for k, v in imgs.items() if v["instruction_id"] == i), key=lambda k: not imgs[k]["condition"].startswith("CUR"))
        for k in pair:
            g = gate[k]
            rel = Path(os.path.relpath(imgs[k]["file"], rd / "eval")).as_posix()
            fm = g["face"] or {}
            b = blind.get(k, {})
            cards.append(f"<div class=card><img src='{e(rel)}' width=150 loading=lazy><br><b>{e(k)}</b><br>"
                         f"{e(g['angle'])}｜yaw {fm.get('yaw')}<br>Ref1 {(g['sims'] or {}).get('ref1.png')}｜Ref2 "
                         f"{(g['sims'] or {}).get('ref2.png')}<br>年齡 {fm.get('age')}｜{e('、'.join(g['reasons']) or ('姿勢照抄' if g['pose_copy'] else '通過'))}"
                         f"<br>盲測 {e(str(b.get('label')))} {e(b.get('note') or '')}</div>")
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>m3b 報告</title>
<style>:root{{--bg:#fff;--fg:#1d1d1f;--line:#ddd;--card:#f5f5f6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--line:#3a3a40;--card:#202024}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,"Microsoft JhengHei",sans-serif;max-width:1200px;
margin:0 auto;padding:16px}} table{{border-collapse:collapse;display:block;overflow-x:auto}}
td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;font-size:14px}}
.grid{{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}} .card{{background:var(--card);padding:5px;font-size:12px;
width:150px;border-radius:6px}} img{{max-width:100%;height:auto;border-radius:4px}}</style>
<h1>m3b 報告：{e(rd.name)}</h1><p>產生於 {e(out['reported_at'])}；盲測已合併：{out['blind_merged']}。
報告只套用事先定好的規則，不做選擇（docs/m3b-plan.md 第 3 節；configs\\m3b\\experiment.yaml decision）。</p>
<h2>整體：CUR（目前做法）vs R1（只用 Ref1）</h2>{tbl(out['stats'])}
<h3>判定規則（事先定好）</h3>{rules}<p><b>{verdict}</b></p>
<p>同題配對的盲測標記（參考）：{e(str(out['paired_labels']))}</p>
<h2>各角度（只供參考）</h2>{angles}
<h2>每題兩條件（CUR 在前）</h2><div class=grid>{''.join(cards)}</div></html>"""
    (rd / "eval" / "m3b_report.html").write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check-smoke", "report"])
    ap.add_argument("--run", required=True)
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config or CONFIG)
    rd = run_dir(cfg, args.run)
    {"check-smoke": check_smoke, "report": report}[args.action](cfg, rd)


if __name__ == "__main__":
    main()
