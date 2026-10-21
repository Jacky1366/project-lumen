"""m3a：冒煙確認與判定報告（qc 環境；只讀取結果，不做選擇）。

check-smoke：冒煙 3 張的四項確認（不通過以非 0 結束）→ eval\\smoke_check.json
  1. ComfyUI input 裡的 ref1_flip 與 reference_derived\\derived.json 記錄的 SHA-256 相同
  2. plan\\generation.jsonl（與 upsampled.json）記錄的參考圖順序與條件設定相同
  3. 3 張都偵測得到臉（eval\\scores.json）
  4. ref1_flip 的實測 yaw 正負號與 Ref1 相反（scores.json 的 calibration）
report：依 docs/m3a-plan.md 第 5 節的規則（設定檔 decision）套用判定 → eval\\m3a_report.json、eval\\m3a_report.html
  盲測尚未合併（eval\\blind_summary.json）時，盲測一項標為「待盲測」，不下判定

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\m3a_report.py check-smoke --run 20261021_run001
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\m3a_report.py report --run 20261021_run001
"""
import argparse
import hashlib
import html
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import add_config_arg, jobs, load_config, read_json, read_jsonl, ref_upload_name, refset_key, run_dir, write_json  # noqa: E402,E501

CONFIG = "configs/m3a/experiment.yaml"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_smoke(cfg, rd):
    refs = cfg["references"]
    record = read_json(refs["derived_record"], {}).get(Path(refs["paths"]["ref1_flip"]).name)
    uploaded = Path(refs["comfy_input_dir"]) / ref_upload_name(cfg, "ref1_flip")
    checks = {}
    want = record["output_sha256"] if record else None
    got = sha256(uploaded) if uploaded.exists() else None
    checks["1_ref1_flip_upload_sha256"] = {"ok": bool(want and got == want), "recorded": want, "uploaded": got,
                                           "file": str(uploaded)}
    gen = {g["image_id"]: g for g in read_jsonl(rd / "plan" / "generation.jsonl")}
    up = read_json(rd / "plan" / "upsampled.json", {})
    rows = []
    for j in jobs(cfg, "smoke"):
        g = gen.get(j["image_id"])
        want_refs = cfg["conditions"][j["condition"]]["refs"]
        u = up.get(f"{j['instruction_id']}|{refset_key(want_refs)}")
        rows.append({"image_id": j["image_id"], "condition": j["condition"], "expected_refs": want_refs,
                     "generation_refs": g and g["refs"], "upsample_refs": u and u["refs"],
                     "ok": bool(g and u and g["refs"] == want_refs and u["refs"] == want_refs)})
    checks["2_reference_order"] = {"ok": bool(rows) and all(r["ok"] for r in rows), "items": rows}
    scores = read_json(rd / "eval" / "scores.json", {})
    faces = {j["image_id"]: bool((scores.get("images", {}).get(j["image_id"]) or {}).get("face"))
             for j in jobs(cfg, "smoke")}
    checks["3_faces_detected"] = {"ok": bool(faces) and all(faces.values()), "items": faces}
    cal = scores.get("calibration", {})
    y1, yf = (cal.get("ref1") or {}).get("yaw"), (cal.get("ref1_flip") or {}).get("yaw")
    checks["4_flip_yaw_sign"] = {"ok": bool(y1 is not None and yf is not None and abs(y1) >= 5 and y1 * yf < 0),
                                 "ref1_yaw": y1, "ref1_flip_yaw": yf}
    out = {"checked_at": datetime.now().astimezone().isoformat(timespec="seconds"), "checks": checks,
           "passed": all(c["ok"] for c in checks.values())}
    write_json(rd / "eval" / "smoke_check.json", out)
    for k, c in checks.items():
        print(f"{k}: {'通過' if c['ok'] else '不通過'}  {({x: y for x, y in c.items() if x not in ('ok', 'items')})}")
    for r in rows:
        print(f"  {r['image_id']}: 預期 {r['expected_refs']}，生成 {r['generation_refs']}，擴寫 {r['upsample_refs']}")
    print(f"臉部偵測：{faces}")
    if not out["passed"]:
        sys.exit("冒煙確認未通過；停止，不跑正式")
    print("冒煙四項確認都通過")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def correct(r, kind):
    if not r["face"]:
        return False
    if kind == "angle_ok":
        return r["angle_ok"] is True
    return r["angle_ok"] is True and r["direction_ok"] is True


def block_stats(rows, kind, labels, age_min):
    det = [r for r in rows if r["face"]]
    lab = [(r, labels.get(r["image_id"])) for r in rows]
    counted = [(r, lb) for r, lb in lab if not r["copy_flag_reliable"]]
    have_blind = bool(labels) and all(lb is not None for _, lb in lab)
    return {
        "images": len(rows), "detected": len(det),
        "correct": sum(correct(r, kind) for r in rows),
        "correct_rate": round(sum(correct(r, kind) for r in rows) / len(rows), 4) if rows else None,
        "angle_ok": sum(r["angle_ok"] is True for r in rows),
        "direction_ok": sum(r["direction_ok"] is True for r in rows),
        "sim_ref1_mean": mean([r["sim_ref1"] for r in det]),
        "sim_ref1_flip_mean_info": mean([r.get("sim_ref1_flip") for r in det]),
        "copy_flag_reliable": sum(r["copy_flag_reliable"] for r in rows),
        "copy_flag_same_pose_info": sum(r["possible_ref_copy"] and not r["copy_flag_reliable"] for r in rows),
        "age_mean": mean([r["face"]["age"] for r in det]),
        "age_below_min": sum(r["face"]["age"] < age_min for r in det),
        "blind_counted": len(counted) if have_blind else None,
        "blind_yes": sum(lb == "yes" for _, lb in counted) if have_blind else None,
        "blind_yes_rate": (round(sum(lb == "yes" for _, lb in counted) / len(counted), 4)
                           if have_blind and counted else None),
        "blind_yes_rate_all_info": (round(sum(lb == "yes" for _, lb in lab) / len(lab), 4) if have_blind else None),
    }


def apply_rule(base, cand, d):
    more = cand["correct"] - base["correct"]
    c1 = more >= d["min_more_correct"]
    if base["blind_yes_rate"] is None or cand["blind_yes_rate"] is None:
        c2 = None
    else:
        c2 = round((base["blind_yes_rate"] - cand["blind_yes_rate"]) * 100, 2) <= d["max_blind_yes_drop_pp"]
    c3 = (base["sim_ref1_mean"] is not None and cand["sim_ref1_mean"] is not None
          and round(base["sim_ref1_mean"] - cand["sim_ref1_mean"], 4) <= d["max_sim_drop"])
    if c2 is None:
        verdict = "pending_blind"
    else:
        verdict = "adopt_candidate" if (c1 and c2 and c3) else "keep_baseline"
    return {"more_correct": more, "more_correct_pp": round((cand["correct_rate"] - base["correct_rate"]) * 100, 1),
            "rule1_correct": c1, "blind_yes_diff_pp": (None if c2 is None else
                                                      round((cand["blind_yes_rate"] - base["blind_yes_rate"]) * 100, 1)),
            "rule2_blind": c2, "sim_diff": (None if base["sim_ref1_mean"] is None or cand["sim_ref1_mean"] is None
                                            else round(cand["sim_ref1_mean"] - base["sim_ref1_mean"], 4)),
            "rule3_sim": c3, "verdict": verdict}


def report(cfg, rd):
    d = cfg["decision"]
    scores = read_json(rd / "eval" / "scores.json", None)
    if not scores:
        sys.exit("缺少 eval\\scores.json")
    imgs = scores["images"]
    cal = scores["calibration"]
    age_min = min(cal["ref1"]["age"], cal["ref2"]["age"])
    blind = read_json(rd / "eval" / "blind_summary.json", {}).get("images", {})
    labels = {k: v.get("label") for k, v in blind.items()}
    flip = read_json(cfg["references"]["derived_record"], {}).get(Path(cfg["references"]["paths"]["ref1_flip"]).name)
    # 解讀 FLIP 相似度底線的參考（判定規則不變）：翻轉本身就會改變 ArcFace 向量與估計年齡
    flip_note = ({"arcface_sim_ref1_vs_ref1_flip": flip["measured"]["arcface_sim_source_output"],
                  "age_ref1": flip["measured"]["source"]["age"], "age_ref1_flip": flip["measured"]["output"]["age"],
                  "yaw_ref1": flip["measured"]["source"]["yaw"], "yaw_ref1_flip": flip["measured"]["output"]["yaw"]}
                 if flip else None)
    out = {"reported_at": datetime.now().astimezone().isoformat(timespec="seconds"), "age_min": age_min,
           "rules": d, "blind_merged": bool(blind), "flip_reference_note": flip_note, "blocks": {}}
    for name, b in d["blocks"].items():
        kind = "angle_ok" if b["correct"] == "angle_ok" else "both"
        stats = {}
        for cond in (b["baseline"], b["candidate"]):
            rows = [r for r in imgs.values() if r["condition"] == cond and r["instruction_id"] in b["instructions"]]
            stats[cond] = block_stats(rows, kind, labels, age_min)
            stats[cond]["by_instruction"] = {
                i: {"correct": sum(correct(r, kind) for r in rows if r["instruction_id"] == i),
                    "images": sum(r["instruction_id"] == i for r in rows),
                    "yaws": [r["face"]["yaw"] if r["face"] else None for r in rows if r["instruction_id"] == i]}
                for i in b["instructions"]}
        out["blocks"][name] = {"baseline": b["baseline"], "candidate": b["candidate"], "correct": b["correct"],
                               "stats": stats, "decision": apply_rule(stats[b["baseline"]], stats[b["candidate"]], d)}
    write_json(rd / "eval" / "m3a_report.json", out)
    write_html(rd, cfg, out, imgs)
    for name, b in out["blocks"].items():
        s0, s1 = b["stats"][b["baseline"]], b["stats"][b["candidate"]]
        dec = b["decision"]
        print(f"[{name}] {b['candidate']} vs {b['baseline']}：正確 {s1['correct']}/{s1['images']} vs "
              f"{s0['correct']}/{s0['images']}（多 {dec['more_correct']} 張）；相似度 {s1['sim_ref1_mean']} vs "
              f"{s0['sim_ref1_mean']}；盲測「是」{s1['blind_yes_rate']} vs {s0['blind_yes_rate']} → {dec['verdict']}")
    print(f"報告：{rd / 'eval' / 'm3a_report.html'}")


def write_html(rd, cfg, out, imgs):
    e = html.escape
    yn = {True: "✓", False: "✗", None: "待盲測"}
    parts = []
    for name, b in out["blocks"].items():
        base, cand = b["baseline"], b["candidate"]
        s0, s1, dec = b["stats"][base], b["stats"][cand], b["decision"]
        rows = [("正確（張）", f"{s0['correct']}/{s0['images']}", f"{s1['correct']}/{s1['images']}"),
                ("正確比例", s0["correct_rate"], s1["correct_rate"]),
                ("偵測到臉", s0["detected"], s1["detected"]),
                ("angle_ok／direction_ok（張）", f"{s0['angle_ok']}／{s0['direction_ok']}",
                 f"{s1['angle_ok']}／{s1['direction_ok']}"),
                ("平均相似度（對 Ref1）", s0["sim_ref1_mean"], s1["sim_ref1_mean"]),
                ("平均相似度（對 ref1_flip，參考）", s0["sim_ref1_flip_mean_info"], s1["sim_ref1_flip_mean_info"]),
                ("盲測「是」比例（排除可靠照抄旗標）", s0["blind_yes_rate"], s1["blind_yes_rate"]),
                ("盲測「是」比例（全部圖，參考）", s0["blind_yes_rate_all_info"], s1["blind_yes_rate_all_info"]),
                ("照抄旗標：可靠／姿勢例外", f"{s0['copy_flag_reliable']}／{s0['copy_flag_same_pose_info']}",
                 f"{s1['copy_flag_reliable']}／{s1['copy_flag_same_pose_info']}"),
                ("估計年齡平均（低於下限 {} 的張數）".format(out["age_min"]),
                 f"{s0['age_mean']}（{s0['age_below_min']}）", f"{s1['age_mean']}（{s1['age_below_min']}）")]
        tr = "".join(f"<tr><td>{e(a)}</td><td>{e(str(x))}</td><td>{e(str(y))}</td></tr>" for a, x, y in rows)
        per_q = "".join(
            f"<tr><td>{e(i)}</td><td>{s0['by_instruction'][i]['correct']}/{s0['by_instruction'][i]['images']} "
            f"{e(str(s0['by_instruction'][i]['yaws']))}</td><td>{s1['by_instruction'][i]['correct']}/"
            f"{s1['by_instruction'][i]['images']} {e(str(s1['by_instruction'][i]['yaws']))}</td></tr>"
            for i in s0["by_instruction"])
        rules = (f"<ol><li>{cand} 比 {base} 至少多 {out['rules']['min_more_correct']} 張正確：多 {dec['more_correct']} 張"
                 f"（{dec['more_correct_pp']} 個百分點）→ {yn[dec['rule1_correct']]}</li>"
                 f"<li>盲測「是」比例差（{cand} − {base}）≥ −{out['rules']['max_blind_yes_drop_pp']} 個百分點："
                 f"{dec['blind_yes_diff_pp']} → {yn[dec['rule2_blind']]}</li>"
                 f"<li>平均相似度差（{cand} − {base}）≥ −{out['rules']['max_sim_drop']}：{dec['sim_diff']} → "
                 f"{yn[dec['rule3_sim']]}</li></ol>")
        verdict = {"adopt_candidate": f"規則結果：採用 {cand}", "keep_baseline": f"規則結果：維持 {base}",
                   "pending_blind": "規則結果：待盲測合併後判定"}[dec["verdict"]]
        cards = []
        for r in sorted((r for r in imgs.values() if r["instruction_id"] in cfg["decision"]["blocks"][name]["instructions"]),
                        key=lambda r: (r["instruction_id"], r["seed"], r["condition"] != base)):
            rel = Path(os.path.relpath(r["file"], rd / "eval")).as_posix()
            fm = r["face"] or {}
            cards.append(f"<div class=card><img src='{e(rel)}' width=150 loading=lazy><br><b>{e(r['image_id'])}</b><br>"
                         f"yaw {fm.get('yaw')}｜Ref1 {r['sim_ref1']}<br>角度 {yn.get(r['angle_ok'], '-')}"
                         f"｜方向 {'-' if r['direction_ok'] is None else yn[r['direction_ok']]}</div>")
        parts.append(f"<h2>{e(name)}：{cand} vs {base}（正確 = {e(b['correct'])}）</h2>"
                     f"<table><tr><th>項目</th><th>{base}</th><th>{cand}</th></tr>{tr}</table>"
                     f"<h3>判定規則（事先定好）</h3>{rules}<p><b>{verdict}</b></p>"
                     f"<h3>各題（正確張數與實測 yaw）</h3><table><tr><th>題</th><th>{base}</th><th>{cand}</th></tr>"
                     f"{per_q}</table><div class=grid>{''.join(cards)}</div>")
    fn = out.get("flip_reference_note")
    flip_html = (f"<p><b>解讀 FLIP 相似度底線的參考（判定規則不變）</b>：原圖 Ref1 與 ref1_flip 的 ArcFace 相似度 "
                 f"{fn['arcface_sim_ref1_vs_ref1_flip']}（同一張圖翻轉後不是 1）；估計年齡 {fn['age_ref1']} → "
                 f"{fn['age_ref1_flip']}；yaw {fn['yaw_ref1']} → {fn['yaw_ref1_flip']}。</p>") if fn else ""
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>m3a 報告</title>
<style>:root{{--bg:#fff;--fg:#1d1d1f;--line:#ddd;--card:#f5f5f6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--line:#3a3a40;--card:#202024}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,"Microsoft JhengHei",sans-serif;max-width:1200px;
margin:0 auto;padding:16px}} table{{border-collapse:collapse;display:block;overflow-x:auto}}
td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;font-size:14px}}
.grid{{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}} .card{{background:var(--card);padding:5px;font-size:12px;
width:150px;border-radius:6px}} img{{max-width:100%;height:auto;border-radius:4px}}</style>
<h1>m3a 報告：{e(rd.name)}</h1><p>產生於 {e(out['reported_at'])}；盲測已合併：{out['blind_merged']}。
報告只套用事先定好的規則，不做選擇（docs/m3a-plan.md 第 5 節）。</p>{flip_html}{''.join(parts)}</html>"""
    (rd / "eval" / "m3a_report.html").write_text(page, encoding="utf-8")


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
