"""v01_basestr：Base × calm 的 LoRA 強度試點＋Lumen Judge 第二次考試（qc 環境；configs\\v01_basestr\\experiment.yaml、
docs/v01-basestr-plan.md、docs/judge-plan.md 15.3）。生成與自動評分由 eval_lora.py（評估組 basestr_s10／s13／s15）完成；
錨點 D-orig 20 張沿用 2×2 的 age2x2_d（不重新生成）。共用 v01_age2x2.py 的計分函式（brate、em、auc），不修改該程式。

模式：
    check    生成後檢查：每條件 20 張、LoRA 強度與設定相符、錨點 20 張；S1.0 與 2×2 B-calm 的像素比對（只記錄）
             → eval\\basestr\\check.json
    build    80 張臉部裁切合成一個盲測頁（洗牌、隱藏條件、只放 Ref1、too young、備註提示、不預先勾選）
             → eval\\basestr\\blind\\、blind_key.json。評審預測必須已封存（docs\\judge-exam-basestr\\ 已 commit）
    serve    127.0.0.1:<blind.port>，標記自動儲存到 blind\\results.json
    merge    → eval\\basestr\\blind_summary.json（各條件與錨點；錨點與 2×2 那一場比較，只記錄）
    decide   套用 decision（事先定好，跑完不改）→ eval\\basestr\\decision.json
    exam     評審第二次考試（只計 60 張 Base 圖；錨點另列）→ <judge_exam.out>\\exam.json、exam.md

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v01_basestr.py check
"""
import argparse
import csv
import html
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, note_flags, now_iso, read_json, read_jsonl, ref_path, run_dir, write_json  # noqa: E402
from v01_age2x2 import brate, em, file_sha, orig_expressions  # noqa: E402

CONFIG = APP_DIR / "configs" / "v01_basestr" / "experiment.yaml"
EXAM_DOC = APP_DIR / "docs" / "judge-exam-basestr"
N_PER = 20


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def dirs(rd):
    root = rd / "eval" / "basestr"
    return root, root / "blind", root / "blind_key.json"


def all_conds(cfg):
    """判定條件＋錨點：名稱 → {set, suffix, strength?, anchor}"""
    return {**{c: {**v, "anchor": False} for c, v in cfg["conditions"].items()},
            **{c: {**v, "anchor": True} for c, v in (cfg.get("anchor") or {}).items() if c != "previous_blind_summary"}}


def summary_of(pipe, rd, set_name):
    es = pipe["evaluation"]["sets"][set_name]
    s = read_json(rd / "eval" / es["out"] / "summary.json", None)
    if not s:
        sys.exit(f"缺少 {set_name} 的 summary.json（尚未生成／評分）")
    if s["problems"]:
        sys.exit(f"{set_name} 評分有問題：{s['problems']}")
    return s, rd / "eval" / es["out"]


def rows_of(cfg, pipe, rd):
    oe = orig_expressions(pipe)
    rows = []
    for c, v in all_conds(cfg).items():
        s, _ = summary_of(pipe, rd, v["set"])
        got = []
        for im in s["images"].values():
            if im["cond"] == "base" or not im["prompt_id"].endswith(v["suffix"]):
                continue
            base = im["prompt_id"][:-len(v["suffix"])]
            got.append({**im, "condition": c, "set": v["set"], "base_prompt": base, "orig_expression": oe[base],
                        "anchor": v["anchor"]})
        if len(got) != N_PER:
            sys.exit(f"{c}（{v['set']}）圖數 {len(got)} ≠ {N_PER}")
        rows += got
    return rows


def do_check(cfg, char, pipe, rd, args):
    from judge_dataset import sha256_pixels
    root, _, _ = dirs(rd)
    rows = rows_of(cfg, pipe, rd)
    out = {"checked_at": now_iso(), "conditions": {}, "pixel_compare": {}}
    for c, v in cfg["conditions"].items():
        _, od = summary_of(pipe, rd, v["set"])
        gen = {r["image_id"]: r for r in read_jsonl(od / "generation.jsonl") if r["status"] == "ok"}
        rs = [r for r in rows if r["condition"] == c]
        st = sorted({gen[r["image_id"]].get("lora_strength") for r in rs})
        out["conditions"][c] = {"n": len(rs), "lora_strength": st, "expected": v["strength"],
                                "ok": st == [v["strength"]], "unet": sorted({gen[r["image_id"]]["unet"] for r in rs}),
                                "steps": sorted({gen[r["image_id"]]["steps"] for r in rs})}
    out["anchor"] = {c: sum(r["condition"] == c for r in rows) for c in (cfg.get("anchor") or {}) if c != "previous_blind_summary"}
    for c, v in (cfg.get("pixel_compare") or {}).items():
        prev, _ = summary_of(pipe, rd, v["set"])
        prev_by = {im["image_id"]: im for im in prev["images"].values() if im["prompt_id"].endswith(v["suffix"])}
        same, diff, missing = [], [], []
        for r in (x for x in rows if x["condition"] == c):
            p = prev_by.get(r["image_id"])
            if not p:
                missing.append(r["image_id"])
            elif sha256_pixels(r["file"]) == sha256_pixels(p["file"]):
                same.append(r["image_id"])
            else:
                diff.append(r["image_id"])
        out["pixel_compare"][c] = {"vs_set": v["set"], "same_pixels": len(same), "different": len(diff),
                                   "missing": missing, "different_ids": diff}
    out["ok"] = all(x["ok"] for x in out["conditions"].values())
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["ok"]:
        sys.exit("LoRA 強度與設定不符；停止")


def check_sealed(cfg):
    ex = cfg["judge_exam"]
    out = Path(ex["out"])
    meta = read_json(out / "predictions_meta.json", None)
    if not meta or not (out / "predictions.csv").exists():
        sys.exit("評審預測尚未產生（judge.py predict）；不建盲測頁")
    if file_sha(out / "predictions.csv") != meta["predictions_csv_sha256"]:
        sys.exit("predictions.csv 的 SHA-256 與 predictions_meta.json 不符；停止")
    doc = EXAM_DOC / "predictions.csv"
    if not doc.exists() or file_sha(doc) != meta["predictions_csv_sha256"]:
        sys.exit(f"{doc} 不存在或與封存檔不同；停止")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(doc)], cwd=APP_DIR, capture_output=True).returncode
    dirty = subprocess.run(["git", "status", "--porcelain", str(EXAM_DOC)], cwd=APP_DIR, capture_output=True,
                           text=True).stdout.strip()
    if tracked or dirty:
        sys.exit(f"{EXAM_DOC} 尚未 commit；先封存（commit 並 push）再建盲測頁")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP_DIR, capture_output=True, text=True).stdout.strip()
    return {"predictions_csv_sha256": meta["predictions_csv_sha256"], "model": meta["model"], "git_head_at_build": head}


def do_build(cfg, char, pipe, rd, args):
    import m1_blind_page as m1b
    import v01_frontfix as ff
    sealed = check_sealed(cfg)
    root, bd, key_path = dirs(rd)
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(rows_of(cfg, pipe, rd), key=lambda r: (r["condition"], r["image_id"]))
    (bd / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["blind"]["shuffle_seed"])
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        if r["face"]:
            m1b.face_crop(r["file"], r["bbox"], fc["expand"], fc["size"], bd / "img" / f"{bid}.png")
        key[bid] = {k: r[k] for k in ("image_id", "condition", "set", "prompt_id", "base_prompt", "orig_expression",
                                      "seed", "group", "file", "similarity", "est_age", "anchor")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    s0 = read_json(rd / "eval" / "stage0.json", {})
    primary = char["references"]["primary_reference"]
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    page = ff.blind_page(m1b, items, f"{rd.name}_basestr")
    old_ph = 'placeholder="備註（可選）"'
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入備註提示")
    page = page.replace(old_ph, f'placeholder="{html.escape(cfg["blind"]["note_placeholder"])}"')
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "sealed": sealed,
                          "conditions": list(all_conds(cfg)), "note_rule": "old = 備註含 old（common.note_flags）",
                          "prefill": False, "order": list(key), "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張；"
          f"含 too young 勾選；不預先勾選；封存 {sealed}）")


def do_serve(cfg, char, pipe, rd, args):
    import m1_blind_page as m1b
    _, bd, _ = dirs(rd)
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=False, folder=bd)


def merged_rows(rd):
    _, bd, key_path = dirs(rd)
    key, res = read_json(key_path, None), read_json(bd / "results.json", None)
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        rows.append({**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
                     "note": got.get("note", ""), **note_flags(got.get("note")), "too_young": bool(got.get("too_young"))})
    return key, rows


def do_merge(cfg, char, pipe, rd, args):
    root, _, _ = dirs(rd)
    key, rows = merged_rows(rd)
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    conds = key["conditions"]
    out = {"merged_at": now_iso(), "unlabeled": unl, "note_rule": key["note_rule"],
           "by_cond": {c: {**brate([r for r in rows if r["condition"] == c]),
                           "by_group": {g: brate([r for r in rows if r["condition"] == c and r["group"] == g])
                                        for g in sorted({r["group"] for r in rows})},
                           "by_orig_expression": {e: brate([r for r in rows if r["condition"] == c
                                                            and r["orig_expression"] == e])
                                                  for e in sorted({r["orig_expression"] for r in rows})}}
                       for c in conds},
           "images": {r["blind_id"]: {k: r[k] for k in ("image_id", "condition", "label", "note", "old", "lines", "same",
                                                        "too_young", "group", "orig_expression")} for r in rows}}
    # 錨點：與 2×2 那一場比較（只記錄）
    prev_path = (cfg.get("anchor") or {}).get("previous_blind_summary")
    if prev_path:
        prev = read_json(APP_DIR / prev_path, None)
        cmp = {}
        for c in (x for x in conds if x in (cfg.get("anchor") or {})):
            pb, now = prev["by_cond"][c], out["by_cond"][c]
            prev_img = {v["image_id"]: v for v in prev["images"].values() if v["condition"] == c}
            pairs = [(prev_img[r["image_id"]]["label"], r["label"]) for r in rows
                     if r["condition"] == c and r["image_id"] in prev_img]
            old_pairs = [(prev_img[r["image_id"]]["old"], r["old"]) for r in rows
                         if r["condition"] == c and r["image_id"] in prev_img]
            cmp[c] = {k: {"previous": pb[k], "this": now[k], "change": round(now[k] - pb[k], 4)}
                      for k in ("yes_rate", "no_rate", "unsure_rate", "old_rate", "lines_rate", "too_young_rate")}
            cmp[c]["same_label_images"] = sum(a == b for a, b in pairs)
            cmp[c]["same_old_flag_images"] = sum(a == b for a, b in old_pairs)
            cmp[c]["n_matched"] = len(pairs)
        out["anchor_vs_previous"] = cmp
    write_json(root / "blind_summary.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if not k.startswith("by_")} for c, d in out["by_cond"].items()},
                     ensure_ascii=False, indent=1))
    if out.get("anchor_vs_previous"):
        print(json.dumps(out["anchor_vs_previous"], ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_decide(cfg, char, pipe, rd, args):
    root, _, _ = dirs(rd)
    b = read_json(root / "blind_summary.json", None)
    if not b or b["unlabeled"]:
        sys.exit("缺少 blind_summary.json，或盲測未標完")
    dec = cfg["decision"]
    eff, tb = dec["effective"], dec["tie_break"]
    ctl = cfg["control"]
    bc = b["by_cond"]
    rows = rows_of(cfg, pipe, rd)
    auto = {}
    for c in bc:
        rs = [r for r in rows if r["condition"] == c]
        ages = [r["est_age"] for r in rs if r.get("est_age") is not None]
        auto[c] = {"est_age_mean": round(sum(ages) / len(ages), 1) if ages else None,
                   "est_age_min": min(ages, default=None), "est_age_max": max(ages, default=None),
                   "est_age_under_24": sum(a < 24 for a in ages),
                   "similarity_mean": round(sum(r["similarity"] for r in rs if r["face"]) / max(1, sum(r["face"] for r in rs)), 4),
                   "angle_dir_ok_rate": round(sum(bool(r.get("angle_dir_ok")) for r in rs) / len(rs), 4),
                   "gate_pass_rate": round(sum(bool(r.get("gate_pass")) for r in rs) / len(rs), 4)}
    res = {}
    for c in dec["judged"]:
        x, k = bc[c], bc[ctl]
        yes_ok = x["yes_rate"] >= eff["yes_rate_min"] - 1e-9
        old_ok = x["old_rate"] <= eff["old_rate_max"] + 1e-9
        res[c] = {"strength": cfg["conditions"][c]["strength"], "yes": x["yes"], "yes_rate": x["yes_rate"], "yes_ok": yes_ok,
                  "old": x["old"], "old_rate": x["old_rate"], "old_ok": old_ok, "effective": yes_ok and old_ok,
                  "record_only": {"vs_control": {m: round(x[m] - k[m], 4) for m in ("yes_rate", "no_rate", "old_rate")},
                                  "no_rate": x["no_rate"], "lines_rate": x["lines_rate"],
                                  "too_young_rate": x["too_young_rate"], **auto[c]}}
    ok = [c for c in dec["judged"] if res[c]["effective"]]
    pick, why = None, None
    if len(ok) == 1:
        pick, why = ok[0], "只有一個條件有效"
    elif len(ok) >= 2:
        a, b2 = ok[0], ok[1]
        gap = abs(res[a]["yes"] - res[b2]["yes"])
        if gap <= tb["close_max_count"]:
            pick = min(ok, key=lambda c: res[c]["strength"])
            why = f"兩者都有效，「是」差 {gap} 張（≤ {tb['close_max_count']}）→ 選強度較低者"
        else:
            pick = max(ok, key=lambda c: res[c]["yes"])
            why = f"兩者都有效，「是」差 {gap} 張 → 選「是」較高者"
    out = {"decided_at": now_iso(), "rules": dec, "control": ctl, "control_record": {**bc[ctl], **auto[ctl]},
           "anchor_record": {c: {**bc[c], **auto[c]} for c in bc if c not in cfg["conditions"]},
           "anchor_vs_previous": b.get("anchor_vs_previous"), "conditions": res,
           "effective_conditions": ok, "selected": pick, "selected_reason": why}
    write_json(root / "decision.json", out)
    print(json.dumps({"control": {m: bc[ctl][m] for m in ("yes_rate", "no_rate", "old_rate")}, "conditions": res,
                      "selected": pick, "selected_reason": why}, ensure_ascii=False, indent=1))


def do_exam(cfg, char, pipe, rd, args):
    ex = cfg["judge_exam"]
    outd = Path(ex["out"])
    _, rows = merged_rows(rd)
    unl = [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]
    if unl:
        sys.exit(f"盲測未標完：{unl}")
    meta = read_json(outd / "predictions_meta.json", None)
    if file_sha(outd / "predictions.csv") != meta["predictions_csv_sha256"]:
        sys.exit("predictions.csv 與封存時不同；停止")
    preds = {r["file"]: r for r in csv.DictReader(open(outd / "predictions.csv", encoding="utf-8"))}
    thr, bands = ex["pass"]["threshold"], ex["bands"]
    for r in rows:
        pr = preds[r["file"]]
        r["p"] = float(pr["p_yes"]) if pr["p_yes"] not in ("", None) else None
        r["in_training_table"] = pr["in_training_table"] == "1"
    scored = [r for r in rows if r["condition"] in ex["scored"]]
    overall = em(scored, thr)
    passed = {"agree": {"value": overall.get("agree"), "min": ex["pass"]["agree_min"],
                        "met": (overall.get("agree") or 0) >= ex["pass"]["agree_min"]},
              "auc": {"value": overall.get("auc"), "min": ex["pass"]["auc_min"],
                      "met": (overall.get("auc") or 0) >= ex["pass"]["auc_min"]}}

    def band(p):
        return None if p is None else ("low" if p < bands["low_below"] else ("high" if p > bands["high_above"] else "mid"))
    sim = {}
    for scope, rs in [("scored", scored)] + [(c, [r for r in rows if r["condition"] == c])
                                             for c in ex["scored"] + ex["report_only"]]:
        sim[scope] = {}
        for b in ("low", "mid", "high", None):
            br = [r for r in rs if band(r["p"]) == b]
            sim[scope][b or "no_prediction"] = {"n": len(br), "yes": sum(r["label"] == "yes" for r in br),
                                                "no": sum(r["label"] == "no" for r in br),
                                                "unsure": sum(r["label"] == "unsure" for r in br),
                                                "yes_rate": round(sum(r["label"] == "yes" for r in br) / len(br), 3)
                                                if br else None}
    out = {"examined_at": now_iso(), "model": meta["model"], "stage": meta.get("stage"), "sealed": meta,
           "pass_criteria": ex["pass"], "pass": passed, "scored": overall,
           "by_condition": {c: em([r for r in rows if r["condition"] == c], thr) for c in ex["scored"]},
           "report_only": {c: em([r for r in rows if r["condition"] == c], thr) for c in ex["report_only"]},
           "by_angle_group": {g: em([r for r in scored if r["group"] == g], thr) for g in sorted({r["group"] for r in scored})},
           "by_orig_expression": {e: em([r for r in scored if r["orig_expression"] == e], thr)
                                  for e in sorted({r["orig_expression"] for r in scored})},
           "scored_in_training_table": sum(r["in_training_table"] for r in scored),
           "scored_excluding_in_training_table": em([r for r in scored if not r["in_training_table"]], thr),
           "report_only_in_training_table": sum(r["in_training_table"] for r in rows if r["condition"] in ex["report_only"]),
           "bands_record_only": sim,
           "unsure_p": sorted(round(r["p"], 3) for r in scored if r["label"] == "unsure" and r["p"] is not None)}
    write_json(outd / "exam.json", out)
    L = ["# Lumen Judge 第二次考試（v01_basestr；只計 60 張 Base 圖；自動產生，不做結論）", "",
         f"模型 {meta['model']}（stage {meta.get('stage')}）；封存 SHA-256 {meta['predictions_csv_sha256'][:16]}…；門檻 {thr}", "",
         "| 範圍 | 標記 | 是／不是 | 是 | 不確定 | 無預測 | 一致率 | 多數類一致率 | AUC |", "|---|---|---|---|---|---|---|---|---|"]

    def line(name, m):
        return (f"| {name} | {m['n_labels']} | {m['n_yes_no']} | {m['yes']} | {m['unsure']} | {m['no_prediction']} | "
                f"{m.get('agree')} | {m.get('majority_agree')} | {m.get('auc')} |")
    L.append(line("計分（60 張 Base）", overall))
    for k in ("by_condition", "by_angle_group", "by_orig_expression"):
        for n, m in out[k].items():
            L.append(line(n, m))
    L.append(line("計分圖排除評審資料表已有的圖（只記錄）", out["scored_excluding_in_training_table"]))
    for n, m in out["report_only"].items():
        L.append(line(f"{n}（錨點，不計入）", m))
    L += ["", f"計分圖中已在評審資料表的張數：{out['scored_in_training_table']}；錨點中：{out['report_only_in_training_table']}", "",
          "及格標準：" + "；".join(f"{k} {v['value']}（≥ {v['min']}）→ {'符合' if v['met'] else '不符合'}"
                                for k, v in passed.items()), "", "## P(是) 三個區間（只記錄；C 流程暫停）", "",
          "| 範圍 | 區間 | 張數 | 是 | 不是 | 不確定 | 是的比例 |", "|---|---|---|---|---|---|---|"]
    for scope, d in sim.items():
        for b, m in d.items():
            L.append(f"| {scope} | {b} | {m['n']} | {m['yes']} | {m['no']} | {m['unsure']} | {m['yes_rate']} |")
    (outd / "exam.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "build", "serve", "merge", "decide", "exam"])
    args = ap.parse_args()
    cfg = load_cfg()
    if cfg["status"] != "confirmed":
        sys.exit(f"experiment.yaml status = {cfg['status']}（需 confirmed）")
    char, pipe = load("luna")
    rd = run_dir(pipe, "luna", cfg["run"])
    sys.path.insert(0, str(SCRIPTS_DIR))
    {"check": do_check, "build": do_build, "serve": do_serve, "merge": do_merge, "decide": do_decide,
     "exam": do_exam}[args.mode](cfg, char, pipe, rd, args)


if __name__ == "__main__":
    sys.exit(main())
