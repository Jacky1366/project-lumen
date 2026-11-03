"""v0.1「老」的 2×2 測試＋Lumen Judge 期末考（qc 環境；configs\\v01_age2x2\\experiment.yaml、docs/v01-age-test-plan.md、
docs/judge-plan.md 第 14 節）。生成與自動評分由 eval_lora.py（評估組 age2x2_d、age2x2_b）完成。

模式：
    build    兩組 80 張臉部裁切合成一個盲測頁（洗牌、隱藏條件、只放 Ref1、too young 勾選、備註提示）
             → runs\\<run>\\eval\\age2x2\\blind\\、blind_key.json。
             **評審預測必須已封存**：judge_exam.out 的 predictions.csv 的 SHA-256 與 predictions_meta.json 相符，
             且 docs\\judge-exam\\ 的副本已 commit（工作目錄沒有未 commit 的修改）；否則停止。
    serve    本機伺服器（127.0.0.1:<blind.port>），標記自動儲存到 blind\\results.json
    merge    → eval\\age2x2\\blind_summary.json：各條件的是／不是／不確定、old（備註含 old）、紋路、same、too young；
             依角度組、原表情分列
    decide   套用 decision（事先定好，跑完不改）→ eval\\age2x2\\decision.json
    exam     評審期末考：封存的 P(是) 對 Jacky 標記 → <judge_exam.out>\\exam.json、exam.md（及格標準 judge_exam.pass）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v01_age2x2.py build
"""
import argparse
import csv
import hashlib
import html
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, note_flags, now_iso, read_json, ref_path, run_dir, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "v01_age2x2" / "experiment.yaml"
EXAM_DOC = APP_DIR / "docs" / "judge-exam"


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dirs(rd):
    root = rd / "eval" / "age2x2"
    return root, root / "blind", root / "blind_key.json"


def summaries(cfg, pipe, rd):
    sets = pipe["evaluation"]["sets"]
    out = {}
    for c, v in cfg["conditions"].items():
        es = sets[v["set"]]
        s = read_json(rd / "eval" / es["out"] / "summary.json", None)
        if not s:
            sys.exit(f"缺少 {v['set']} 的 summary.json（尚未生成／評分）")
        if s["problems"]:
            sys.exit(f"{v['set']} 評分有問題：{s['problems']}")
        out[v["set"]] = s
    return out


def orig_expressions(pipe):
    tp = yaml.safe_load((APP_DIR / pipe["test_prompts_file"]).read_text(encoding="utf-8"))
    return {p["base_prompt"]: p["expression"] for p in tp["age2x2"] if p["id"].endswith("orig")}


def rows_of(cfg, pipe, rd):
    """80 張：條件 = 評估組 × 題目後綴（experiment.yaml conditions）。"""
    ss = summaries(cfg, pipe, rd)
    oe = orig_expressions(pipe)
    rows = []
    for c, v in cfg["conditions"].items():
        for im in ss[v["set"]]["images"].values():
            if im["cond"] == "base" or not im["prompt_id"].endswith(v["suffix"]):
                continue
            base = im["prompt_id"][:-len(v["suffix"])]
            rows.append({**im, "condition": c, "set": v["set"], "base_prompt": base, "orig_expression": oe[base]})
    want = len(cfg["conditions"]) * 10 * len(cfg["seeds"])
    if len(rows) != want:
        sys.exit(f"圖數 {len(rows)} ≠ {want}")
    return rows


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
    return {"predictions_csv_sha256": meta["predictions_csv_sha256"], "git_head_at_build": head}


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
                                      "seed", "group", "file", "similarity", "est_age")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    s0 = read_json(rd / "eval" / "stage0.json", {})
    primary = char["references"]["primary_reference"]
    m1b.face_crop(ref_path(char, primary), s0["references"][primary]["bbox"], fc["expand"], fc["size"], bd / "ref1.png")
    page = ff.blind_page(m1b, items, f"{rd.name}_age2x2")
    old_ph = 'placeholder="備註（可選）"'
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入備註提示")
    page = page.replace(old_ph, f'placeholder="{html.escape(cfg["blind"]["note_placeholder"])}"')
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "sealed": sealed,
                          "conditions": list(cfg["conditions"]), "note_rule": "old = 備註含 old（common.note_flags）",
                          "order": list(key), "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張；"
          f"含 too young 勾選；封存 {sealed}）")


def do_serve(cfg, char, pipe, rd, args):
    import m1_blind_page as m1b
    _, bd, _ = dirs(rd)
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=False, folder=bd)


def brate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    out = {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows)}
    for k in ("yes", "no", "unsure"):
        out[f"{k}_rate"] = round(c[k] / n, 4) if n else None
    for k in ("old", "lines", "same", "too_young"):
        out[k] = sum(bool(r[k]) for r in rows)
        out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
    return out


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
    write_json(root / "blind_summary.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if not k.startswith("by_")} for c, d in out["by_cond"].items()},
                     ensure_ascii=False, indent=1))
    if unl:
        sys.exit(f"有 {len(unl)} 張沒有標記：{unl}")


def do_decide(cfg, char, pipe, rd, args):
    root, _, _ = dirs(rd)
    b = read_json(root / "blind_summary.json", None)
    if not b or b["unlabeled"]:
        sys.exit("缺少 blind_summary.json，或盲測未標完")
    dec = cfg["decision"]
    ctl = cfg["control"]
    bc = b["by_cond"]
    ss = summaries(cfg, pipe, rd)
    auto = {}
    for c, v in cfg["conditions"].items():
        rs = [r for r in rows_of(cfg, pipe, rd) if r["condition"] == c]
        ages = [r["est_age"] for r in rs if r.get("est_age") is not None]
        auto[c] = {"est_age_mean": round(sum(ages) / len(ages), 1) if ages else None,
                   "est_age_min": min(ages, default=None), "est_age_under_24": sum(a < 24 for a in ages),
                   "similarity_mean": round(sum(r["similarity"] for r in rs if r["face"]) / max(1, sum(r["face"] for r in rs)), 4),
                   "angle_dir_ok_rate": round(sum(bool(r.get("angle_dir_ok")) for r in rs) / len(rs), 4),
                   "gate_pass_rate": round(sum(bool(r.get("gate_pass")) for r in rs) / len(rs), 4)}
    eff, flag = dec["effective"], dec["flag_yes_drop"]
    res = {}
    for c in bc:
        if c == ctl:
            continue
        x, k = bc[c], bc[ctl]
        old_ok = x["old_rate"] <= round(k["old_rate"] - eff["old_rate_drop_min"], 4)
        no_ok = x["no_rate"] <= round(k["no_rate"] + eff["no_rate_max_vs_control"], 4)
        res[c] = {"old_rate": x["old_rate"], "control_old_rate": k["old_rate"], "old_ok": old_ok,
                  "no_rate": x["no_rate"], "control_no_rate": k["no_rate"], "no_ok": no_ok, "effective": old_ok and no_ok,
                  "flag_yes_drop": x["yes_rate"] <= round(k["yes_rate"] - flag["yes_rate_drop_min"], 4)
                  and x["old_rate"] < k["old_rate"],
                  "record_only": {"yes_rate_change": round(x["yes_rate"] - k["yes_rate"], 4),
                                  "lines_rate": x["lines_rate"], "too_young_rate": x["too_young_rate"], **auto[c]}}
    out = {"decided_at": now_iso(), "rules": dec, "control": ctl, "control_record": {**bc[ctl], **auto[ctl]},
           "conditions": res, "sets": {k: v["set"] for k, v in ss.items()}}
    write_json(root / "decision.json", out)
    print(json.dumps({"control": {k: bc[ctl][k] for k in ("yes_rate", "no_rate", "old_rate")}, "conditions": res},
                     ensure_ascii=False, indent=1))


# ---- 期末考 ----

def auc(y, p):
    pos = [q for q, t in zip(p, y) if t == 1]
    neg = [q for q, t in zip(p, y) if t == 0]
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return round(s / (len(pos) * len(neg)), 3)


def em(rows, thr):
    """是／不是列（不確定與無預測排除）：一致率、AUC。"""
    h = [r for r in rows if r["label"] in ("yes", "no") and r["p"] is not None]
    y = [1 if r["label"] == "yes" else 0 for r in h]
    p = [r["p"] for r in h]
    out = {"n_labels": len(rows), "n_yes_no": len(h), "yes": sum(y), "unsure": sum(r["label"] == "unsure" for r in rows),
           "no_prediction": sum(r["p"] is None for r in rows)}
    if h:
        out["agree"] = round(sum((q >= thr) == (t == 1) for q, t in zip(p, y)) / len(h), 3)
        out["majority_agree"] = round(max(sum(y), len(y) - sum(y)) / len(y), 3)
        out["auc"] = auc(y, p)
    return out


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
        r["model"] = next(m for m, cs in ex["report_split"].items() if r["condition"] in cs)
    overall = em(rows, thr)
    passed = {"agree": {"value": overall.get("agree"), "min": ex["pass"]["agree_min"],
                        "met": (overall.get("agree") or 0) >= ex["pass"]["agree_min"]},
              "auc": {"value": overall.get("auc"), "min": ex["pass"]["auc_min"],
                      "met": (overall.get("auc") or 0) >= ex["pass"]["auc_min"]}}

    def band(p):
        return None if p is None else ("low" if p < bands["low_below"] else ("high" if p > bands["high_above"] else "mid"))
    sim = {}
    for scope, rs in [("all", rows)] + [(m, [r for r in rows if r["model"] == m]) for m in ex["report_split"]]:
        sim[scope] = {}
        for b in ("low", "mid", "high", None):
            br = [r for r in rs if band(r["p"]) == b]
            sim[scope][b or "no_prediction"] = {"n": len(br), "yes": sum(r["label"] == "yes" for r in br),
                                                "no": sum(r["label"] == "no" for r in br),
                                                "unsure": sum(r["label"] == "unsure" for r in br),
                                                "yes_rate": round(sum(r["label"] == "yes" for r in br) / len(br), 3)
                                                if br else None}
    out = {"examined_at": now_iso(), "model": ex["model"], "sealed": meta, "pass_criteria": ex["pass"], "pass": passed,
           "overall": overall,
           "by_model": {m: em([r for r in rows if r["model"] == m], thr) for m in ex["report_split"]},
           "by_condition": {c: em([r for r in rows if r["condition"] == c], thr) for c in cfg["conditions"]},
           "by_angle_group": {g: em([r for r in rows if r["group"] == g], thr) for g in sorted({r["group"] for r in rows})},
           "by_orig_expression": {e: em([r for r in rows if r["orig_expression"] == e], thr)
                                  for e in sorted({r["orig_expression"] for r in rows})},
           "excluding_in_training_table": em([r for r in rows if not r["in_training_table"]], thr),
           "in_training_table": em([r for r in rows if r["in_training_table"]], thr),
           "band_simulation": sim,
           "unsure_p": sorted(round(r["p"], 3) for r in rows if r["label"] == "unsure" and r["p"] is not None)}
    write_json(outd / "exam.json", out)
    L = ["# Lumen Judge 期末考（2×2 的 80 張；自動產生，不做結論）", "",
         f"模型 {ex['model']}；封存 SHA-256 {meta['predictions_csv_sha256'][:16]}…；門檻 {thr}", "",
         "| 範圍 | 標記 | 是／不是 | 是 | 不確定 | 無預測 | 一致率 | 多數類一致率 | AUC |", "|---|---|---|---|---|---|---|---|---|"]

    def line(name, m):
        return (f"| {name} | {m['n_labels']} | {m['n_yes_no']} | {m['yes']} | {m['unsure']} | {m['no_prediction']} | "
                f"{m.get('agree')} | {m.get('majority_agree')} | {m.get('auc')} |")
    L.append(line("整體", overall))
    for k in ("by_model", "by_condition", "by_angle_group", "by_orig_expression"):
        for n, m in out[k].items():
            L.append(line(n, m))
    L.append(line("排除訓練資料已有的圖", out["excluding_in_training_table"]))
    L.append(line("訓練資料已有的圖", out["in_training_table"]))
    L += ["", "及格標準：" + "；".join(f"{k} {v['value']}（≥ {v['min']}）→ {'符合' if v['met'] else '不符合'}"
                                   for k, v in passed.items()), "", "## C 流程模擬（三個區間）", "",
          "| 範圍 | 區間 | 張數 | 是 | 不是 | 不確定 | 是的比例 |", "|---|---|---|---|---|---|---|"]
    for scope, d in sim.items():
        for b, m in d.items():
            L.append(f"| {scope} | {b} | {m['n']} | {m['yes']} | {m['no']} | {m['unsure']} | {m['yes_rate']} |")
    (outd / "exam.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "serve", "merge", "decide", "exam"])
    args = ap.parse_args()
    cfg = load_cfg()
    if cfg["status"] != "confirmed":
        sys.exit(f"experiment.yaml status = {cfg['status']}（需 confirmed）")
    char, pipe = load("luna")
    rd = run_dir(pipe, "luna", cfg["run"])
    sys.path.insert(0, str(SCRIPTS_DIR))
    {"build": do_build, "serve": do_serve, "merge": do_merge, "decide": do_decide, "exam": do_exam}[args.mode](
        cfg, char, pipe, rd, args)


if __name__ == "__main__":
    sys.exit(main())
