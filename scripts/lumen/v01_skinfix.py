"""v01_skinfix：正面皮膚修飾測試（Jacky 2026-10-31；docs/skin-retouch-plan.md）。不使用生成模型（CPU）；原圖不動。
--config 指定實驗設定（預設 configs\\v01_skinfix\\experiment.yaml = run001，低頻平滑 S／W4S／W6S）；
run002（configs\\v01_skinfix\\experiment_run002.yaml）：retouch.method = dodge，處理與提亮前的輸入由 retouch.ratios／pre 指定
（D65、D90 = 提亮(O)；W4D65、W4D90 = 提亮(W4)），decide 另列 decision.pairwise 的兩兩比較（描述性）。

    prepare      從 m5_angle run 複製 6 張輸入到 input\\（原檔不動，記錄 SHA-256）＋C 槽基準
    process      W4、W6（v01_frontfix 的變形，只換 amount）→ W4\\、W6\\（中間檔，不進盲測）；
                 S = 修飾(O)、W4S = 修飾(W4)、W6S = 修飾(W6) → S\\、W4S\\、W6S\\；
                 身份保護：對 Ref1 相似度比修飾前的輸入下降 > identity_guard_max_drop → 退回修飾前的輸入（留在原處理組）
                 → eval\\process.json（每張的修飾前後相似度、下降值、是否退回）
    score        全部處理（treatments）：對 Ref1 相似度、估計年齡、臉寬／臉長、下巴角度、模糊度 → eval\\scores.json
    blind-build  全部處理的臉部裁切打亂、隱藏條件（不標示退回），只放 Ref1；too young 勾選；備註提示「紋路」→ eval\\blind\\
    blind-serve  本機伺服器（blind.port）
    decide       盲測後套用 decision（事先定好，跑完不改）＋比較表 → eval\\decision.json
    c-check      與 prepare 時的 C 槽基準比較：新增的圖片（不通過 exit 1）
由 scripts\\run_v01_skinfix.ps1 以獨立程序執行 process → score → blind-build → c-check

用法（qc 環境）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\v01_skinfix.py prepare
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, SCRIPTS_DIR, images_on_c_drive, load, note_flags, now_iso, read_json, sha256,  # noqa: E402
                    write_json)

sys.path.insert(0, str(SCRIPTS_DIR))
import v01_frontfix as ff  # noqa: E402

CONFIG = APP_DIR / "configs" / "v01_skinfix" / "experiment.yaml"
PRE = {"S": "O", "W4S": "W4", "W6S": "W6"}   # run001：修飾前的輸入（退回目標）


def load_cfg(path=CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def pre_map(cfg):
    """處理 → 修飾／提亮前的輸入（退回目標）。dodge：retouch.pre；run001：PRE。"""
    return cfg["retouch"]["pre"] if cfg["retouch"].get("method") == "dodge" else PRE


def warp_amounts(cfg):
    """中間檔（變形）→ amount。dodge：warp.amounts 以中間檔為鍵（W4）；run001：以處理為鍵（W4S → W4）。"""
    am = cfg["warp"]["amounts"]
    return am if cfg["retouch"].get("method") == "dodge" else {PRE[tr]: a for tr, a in am.items()}


def run_dir(cfg):
    rd = Path(cfg["experiment_root"]) / cfg["run"]
    for sub in ("input", *warp_amounts(cfg), *pre_map(cfg), "eval", "logs"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    return rd


def image_path(rd, tag, name):
    return rd / ("input" if tag == "O" else tag) / f"{name}.png"


def do_prepare(cfg, rd, args):
    src = Path(cfg["source_run"]) / "candidates"
    rec = read_json(rd / "input" / "inputs.json", {})
    out = {}
    for i in cfg["inputs"]:
        s, d = src / f"{i}.png", rd / "input" / f"{i}.png"
        h = sha256(s)
        if d.exists():
            if sha256(d) != h:
                sys.exit(f"{d} 已存在且與來源不同；停止")
        else:
            d.write_bytes(s.read_bytes())
        out[i] = {"source": str(s), "sha256": h}
    if rec and {k: v["sha256"] for k, v in rec["files"].items()} != {k: v["sha256"] for k, v in out.items()}:
        sys.exit("輸入的 SHA-256 與上次 prepare 不同；停止")
    write_json(rd / "input" / "inputs.json", {"prepared_at": rec.get("prepared_at", now_iso()), "files": out})
    if not (rd / "logs" / "c_drive_baseline.json").exists():
        write_json(rd / "logs" / "c_drive_baseline.json", {"images": images_on_c_drive(), "recorded_at": now_iso()})
    print(f"輸入 {len(out)} 張 → {rd / 'input'}（原檔不動）")


def do_process(cfg, rd, args):
    import cv2
    import skin_retouch as sr
    from m1_score import main_face, read_image
    from scoring import FaceScorer
    char, pipe = load(cfg["character"])
    wc = {**yaml.safe_load((APP_DIR / cfg["warp"]["method_from"]).read_text(encoding="utf-8"))["warp"]}
    rc = cfg["retouch"]
    pres, dodge = pre_map(cfg), rc.get("method") == "dodge"
    if dodge:
        fix = lambda img, lm, tr: sr.dodge(img, lm, rc, rc["ratios"][tr])[:2]  # noqa: E731
    else:
        rcfg = {**rc, "strengths": {"sel": rc["strength"]}}   # skin_retouch.retouch 的設定格式
        fix = lambda img, lm, tr: sr.retouch(img, lm, rcfg, "sel")  # noqa: E731
    app = ff.landmark_app(pipe)
    scorer = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    sim = lambda p: (lambda s: s["sim"][primary] if s["face"] else None)(scorer.score(p))  # noqa: E731
    rec = read_json(rd / "eval" / "process.json", {}).get("images", {})
    for name in cfg["inputs"]:
        o = read_image(image_path(rd, "O", name))
        lm = main_face(app.get(o)).landmark_2d_106.astype(float)
        for tag, amount in warp_amounts(cfg).items():
            dest = image_path(rd, tag, name)
            if not dest.exists():
                out, info, _ = ff.warp(o, lm, wc, amount)
                cv2.imwrite(str(dest), out)
                rec.setdefault(f"{tag}_{name}", {"warp": info, "amount": amount})
        for tr, pre in pres.items():
            iid, dest = f"{tr}_{name}", image_path(rd, tr, name)
            if dest.exists() and iid in rec:
                continue
            src = image_path(rd, pre, name)
            img = read_image(src)
            f = main_face(app.get(img))
            if f is None:
                sys.exit(f"{src}：偵測不到臉")
            res, mask = fix(img, f.landmark_2d_106.astype(float), tr)
            tmp = rd / "eval" / f"_tmp_{iid}.png"
            cv2.imwrite(str(tmp), res)
            s0, s1 = sim(src), sim(tmp)
            drop = round(s0 - s1, 4) if s0 is not None and s1 is not None else None
            reverted = drop is None or drop > rc["identity_guard_max_drop"]
            if reverted:
                shutil.copyfile(src, dest)
                tmp.replace(rd / "eval" / f"rejected_retouch_{iid}.png")   # 退回前的修飾圖保留（不刪除生成結果）
            else:
                tmp.replace(dest)
            rec[iid] = {"pre": pre, "pre_file": str(src), "file": str(dest), "sim_pre": s0, "sim_retouched": s1,
                        "sim_drop": drop, "retouch_reverted": "sim_drop" if reverted else None,
                        "changed_px_frac": round(float((np.abs(res.astype(int) - img.astype(int)).sum(2) > 6).mean()), 4),
                        "mask_area_frac": round(float((mask > 0.05).mean()), 4)}
            if dodge:
                rec[iid]["ratio"] = rc["ratios"][tr]
            print(iid, {k: rec[iid][k] for k in ("sim_pre", "sim_retouched", "sim_drop", "retouch_reverted")}, flush=True)
    write_json(rd / "eval" / "process.json", {"processed_at": now_iso(), "warp": wc, "retouch": rc,
                                              "reverted": {tr: [k for k, v in rec.items() if k.startswith(tr + "_")
                                                                and v.get("retouch_reverted")] for tr in pres},
                                              "images": rec})


def do_score(cfg, rd, args):
    import statistics as st
    import v0_review as vr
    from scoring import FaceScorer
    char, pipe = load(cfg["character"])
    scorer, shaper = FaceScorer(char, pipe), vr.Shaper(pipe)
    primary = char["references"]["primary_reference"]
    smc = cfg["scoring"]
    proc = read_json(rd / "eval" / "process.json", {}).get("images", {})
    rows = {}
    for tr in cfg["treatments"]:
        for name in cfg["inputs"]:
            p = image_path(rd, tr, name)
            if not p.exists():
                sys.exit(f"缺少 {p}")
            s = scorer.score(p)
            sh = shaper.measure(p)
            m = s["face"] or {}
            iid = f"{tr}_{name}"
            pr = proc.get(iid, {})
            rows[iid] = {"image_id": iid, "treatment": tr, "input": name, "file": str(p), "face": bool(m),
                         "bbox": m.get("bbox"), "sim_ref1": s["sim"][primary] if m else None, "est_age": m.get("age"),
                         "blur": m.get("blur"), "yaw": m.get("yaw"),
                         "width": sh["img2d"][smc["width_metric"]] if sh else None,
                         "chin": sh["img2d"][smc["chin_metric"]] if sh else None,
                         "sim_drop": pr.get("sim_drop"), "retouch_reverted": pr.get("retouch_reverted")}
            print(iid, {k: rows[iid][k] for k in ("sim_ref1", "est_age", "blur", "width", "chin", "retouch_reverted")},
                  flush=True)

    def mean(v):
        v = [x for x in v if x is not None]
        return round(st.mean(v), 4) if v else None
    summary = {}
    for tr in cfg["treatments"]:
        rs = [r for r in rows.values() if r["treatment"] == tr]
        summary[tr] = {"n": len(rs), "faces": sum(r["face"] for r in rs),
                       "reverted": [r["image_id"] for r in rs if r["retouch_reverted"]],
                       **{f"{k}_mean": mean(r[k] for r in rs) for k in ("sim_ref1", "est_age", "blur", "width", "chin")}}
    write_json(rd / "eval" / "scores.json", {"scored_at": now_iso(), "summary": summary, "images": rows,
                                             "ref1_bbox": scorer.refs[primary]["metrics"]["bbox"]})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def do_blind_build(cfg, rd, args):
    import random
    import m1_blind_page as m1b
    from common import ref_path
    char, pipe = load(cfg["character"])
    sc = read_json(rd / "eval" / "scores.json", None)
    bd, key_path = rd / "eval" / "blind", rd / "eval" / "blind_key.json"
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(sc["images"].values(), key=lambda r: r["image_id"])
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
        key[bid] = {k: r[k] for k in ("image_id", "treatment", "input", "file", "sim_ref1", "retouch_reverted")}
        key[bid]["face_detected"] = r["face"]
        items.append({"id": bid, "face": r["face"]})
    m1b.face_crop(ref_path(char, char["references"]["primary_reference"]), sc["ref1_bbox"], fc["expand"], fc["size"],
                  bd / "ref1.png")
    page = ff.blind_page(m1b, items, f"v01_skinfix_{rd.name}")
    old_ph = 'placeholder="備註（可選）"'
    if page.count(old_ph) != 1:
        sys.exit("盲測頁的備註欄格式不同，無法加入「紋路」提示")
    page = page.replace(old_ph, f'placeholder="{cfg["blind"]["note_placeholder"]}"')
    write_json(key_path, {"shuffle_seed": cfg["blind"]["shuffle_seed"], "built_at": now_iso(), "order": list(key),
                          "key": key})
    (bd / "index.html").write_text(page, encoding="utf-8")
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；偵測不到臉 {sum(not i['face'] for i in items)} 張）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    m1b.serve({"blind": {"server_port": cfg["blind"]["port"]}}, rd, open_browser=False, folder=rd / "eval" / "blind")


def do_decide(cfg, rd, args):
    """盲測後：套用 decision（事先定好，跑完不改）＋比較表（依處理、依原圖）→ eval\\decision.json。"""
    import statistics as st
    import v0_review as vr
    dec = cfg["decision"]
    # old：decision.old_match = contains → 備註含 old（common.note_flags，2026-10-31 起的盲測）；
    #   未設定 = 完全等於 old／a bit old（v0_review.note_set；已完成的判定照原規則保留）
    old_of = ((lambda n: note_flags(n)["old"]) if dec.get("old_match") == "contains"
              else (lambda n: vr.note_set(n)["old"]))
    sc = read_json(rd / "eval" / "scores.json", None)
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    if not sc or not key or not res:
        sys.exit("缺少 scores.json、blind_key.json 或 blind\\results.json")
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        if k["face_detected"] and got.get("label") not in ("yes", "no", "unsure"):
            sys.exit(f"{k['image_id']} 沒有標記")
        note = got.get("note") or ""
        s = sc["images"][k["image_id"]]
        rows.append({"image_id": k["image_id"], "treatment": k["treatment"], "input": k["input"], "label": got.get("label"),
                     "note": note, "old": old_of(note), "too_young": bool(got.get("too_young")),
                     "lines_note": any(w in note.lower() for w in ff.LINE_WORDS),
                     "retouch_reverted": s.get("retouch_reverted"),
                     **{x: s[x] for x in ("sim_ref1", "est_age", "blur", "width", "chin")}})

    def tab(rs):
        n = len(rs)
        out = {"n": n, **{k: sum(r["label"] == k for r in rs) for k in ("yes", "no", "unsure")},
               "old": sum(r["old"] for r in rs), "too_young": sum(r["too_young"] for r in rs),
               "lines_note": sum(r["lines_note"] for r in rs)}
        for k in ("yes", "no", "unsure", "old", "too_young"):
            out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
        for k in ("sim_ref1", "est_age", "blur", "width", "chin"):
            v = [r[k] for r in rs if r[k] is not None]
            out[f"{k}_mean"] = round(st.mean(v), 4) if v else None
        return out
    by_tr = {t: tab([r for r in rows if r["treatment"] == t]) for t in cfg["treatments"]}
    by_in = {i: tab([r for r in rows if r["input"] == i]) for i in cfg["inputs"]}
    by_in_tr = {i: {t: next(({"label": r["label"], "old": r["old"], "too_young": r["too_young"], "note": r["note"],
                              "sim_ref1": r["sim_ref1"], "retouch_reverted": r["retouch_reverted"]} for r in rows
                             if r["input"] == i and r["treatment"] == t), None) for t in cfg["treatments"]}
                for i in cfg["inputs"]}
    base = by_tr[dec["baseline"]]
    checks, eff, rec = {}, [], None
    if dec.get("undecidable_if_baseline_old_zero") and base["old_rate"] == 0:
        result, why = "undecidable", "無法判定（基準無顯老）：O 的 old 比例為 0%；只列描述性數字，不選建議處理"
    else:
        for t in dec["candidates"]:
            x = by_tr[t]
            c = {"old_rate_below_baseline": {"value": x["old_rate"], "baseline": base["old_rate"],
                                             "ok": x["old_rate"] < base["old_rate"]},
                 "no_rate_not_above_baseline": {"value": x["no_rate"], "baseline": base["no_rate"],
                                                "ok": x["no_rate"] <= base["no_rate"]},
                 "min_sim_ref1_mean": {"value": x["sim_ref1_mean"], "min": dec["min_sim_ref1_mean"],
                                       "ok": x["sim_ref1_mean"] is not None
                                       and x["sim_ref1_mean"] >= dec["min_sim_ref1_mean"]}}
            checks[t] = {"checks": c, "effective": all(v["ok"] for v in c.values())}
        eff = [t for t in dec["candidates"] if checks[t]["effective"]]
        if eff:
            rec = sorted(eff, key=lambda t: (by_tr[t]["old_rate"], -by_tr[t]["yes_rate"], dec["candidates"].index(t)))[0]
            result, why = "recommended", (f"有效處理 {eff}；old 最低（平手看「是」較高，再平手 "
                                          f"{' → '.join(dec['candidates'])}）→ {rec}")
        else:
            result, why = "none_effective", "沒有有效的處理"
    # 兩兩比較（描述性，不影響判定）：差 = 前者 − 後者；並列同一原圖兩者的標記、old、相似度
    keys = ("yes_rate", "no_rate", "old_rate", "too_young_rate", "sim_ref1_mean", "est_age_mean")
    pick = lambda v: v and {x: v[x] for x in ("label", "old", "too_young", "sim_ref1")}  # noqa: E731
    pairwise = [{"pair": [a, b], **{f"{k}_diff": (round(by_tr[a][k] - by_tr[b][k], 4)
                                                 if by_tr[a][k] is not None and by_tr[b][k] is not None else None)
                                    for k in keys},
                 "per_input": {i: {a: pick(by_in_tr[i][a]), b: pick(by_in_tr[i][b])} for i in cfg["inputs"]}}
                for a, b in dec.get("pairwise", [])]
    out = {"decided_at": now_iso(), "rules": dec, "result": result, "by_treatment": by_tr, "by_input": by_in,
           "pairwise": pairwise,
           "by_input_treatment": by_in_tr, "checks": checks, "effective": eff, "recommended": rec, "reason": why,
           "too_young_images": [r["image_id"] for r in rows if r["too_young"]],
           "reverted_images": [r["image_id"] for r in rows if r["retouch_reverted"]],
           "notes": sorted(({"image_id": r["image_id"], "label": r["label"], "note": r["note"], "old": r["old"],
                             "lines_note": r["lines_note"]} for r in rows if r["note"]), key=lambda x: x["image_id"])}
    write_json(rd / "eval" / "decision.json", out)
    print(json.dumps({k: out[k] for k in ("result", "checks", "effective", "recommended", "reason", "too_young_images",
                                          "reverted_images", "notes")}, ensure_ascii=False, indent=1))
    for name, tb in (("處理", by_tr), ("原圖", by_in)):
        for k, v in tb.items():
            print(name, k, {x: v[x] for x in ("yes_rate", "no_rate", "unsure_rate", "old_rate", "too_young_rate",
                                             "sim_ref1_mean", "est_age_mean")})
    for pw in pairwise:
        print("兩兩", " vs ".join(pw["pair"]), {f"{k}_diff": pw[f"{k}_diff"] for k in keys})


def do_c_check(cfg, rd, args):
    base = read_json(rd / "logs" / "c_drive_baseline.json", None)
    if not base:
        sys.exit("缺少 C 槽基準（先執行 prepare）")
    new = sorted(set(images_on_c_drive()) - set(base["images"]))
    write_json(rd / "logs" / "c_drive_check.json", {"checked_at": now_iso(), "baseline_at": base["recorded_at"],
                                                    "new_images": new, "ok": not new})
    print(f"C 槽新圖片：{new or '無'}")
    if new:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "process", "score", "blind-build", "blind-serve", "decide", "c-check"])
    ap.add_argument("--config", default=str(CONFIG), help="實驗設定（預設 run001）")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    rd = run_dir(cfg)
    {"prepare": do_prepare, "process": do_process, "score": do_score, "blind-build": do_blind_build,
     "blind-serve": do_blind_serve, "decide": do_decide, "c-check": do_c_check}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
