"""計分板（#6；計畫第 5 節、決定 0005）：每個版本一列，依新標準（正典 v1.0）重算，舊標準（對 Ref1）另欄。

模式：
    recompute  （qc）v0.1、v0.2 的評估圖（v0.2 評估 v02eval 的 80 張：v02_D／v02_B／v01_D／v01_B）重新量測：
               實測角度、估計年齡、對正典相似度（同角度最近；對全部正典平均）、對 Ref1 → v02eval\\canon_scores.json；
               寫進 lumen.db measurements（reference = canon:v1.0；先備份資料庫）。只量測，不重新審核（Jacky 2026-11-29）
    build      （qc）→ L:\\LumenData\\analysis\\scoreboard\\scoreboard.html、scoreboard.json
               ＝ 版本列（舊審核的「是」「是且沒 K」old、成對年齡；對正典相似度、年齡，都附 95% 信賴區間）
                 ＋ 依角度、生成器分組 ＋ bench_v1 量測（每個已跑的模型）＋ 工廠指標
               scripts\\run_bench.ps1 跑完一輪後自動執行（每輪自動報告）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\scoreboard.py build
"""
import argparse
import html
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, load, now_iso  # noqa: E402
import bench  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[2]))
from lumen.bench.rules import rate  # noqa: E402

RUN = Path(r"L:\LumenData\characters\luna\runs\20261115_v02full001")
V02EVAL = RUN / "eval" / "v02eval"
OUT = Path(r"L:\LumenData\analysis\scoreboard")
VERSIONS = {"v0.1": ("v01_D", "v01_B"), "v0.2": ("v02_D", "v02_B")}
GEN = {"D": "Distilled", "B": "Base"}


def mean_ci(xs):
    """平均與 95% 信賴區間（常態近似；n < 2 時沒有區間）。"""
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    m = st.mean(xs)
    if len(xs) < 2:
        return {"n": len(xs), "mean": m, "ci_low": None, "ci_high": None}
    h = 1.96 * st.stdev(xs) / len(xs) ** 0.5
    return {"n": len(xs), "mean": m, "ci_low": m - h, "ci_high": m + h}


def measure_rows(cfg, scorer, canon, files):
    """files：[(key, path, extra)] → [{key, ..., similarity, anchor_similarity, sim_ref1, est_age, angle_measured}]"""
    import numpy as np
    from lumen.db import pixel_sha
    out = []
    for key, path, extra in files:
        sc = scorer.score(path)
        m = sc["face"] or {}
        bb = m.get("bbox")
        ang = bench.angle_of(cfg, m.get("yaw"), m.get("pitch")) if bb else None
        row = {"key": key, **extra, "file": str(path), "pixel_sha": pixel_sha(path)[0], "n_faces": sc["n_faces"],
               "yaw": m.get("yaw"), "pitch": m.get("pitch"), "angle_measured": ang, "est_age": m.get("age"),
               "face_box_px": max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None,
               "sim_ref1": (sc.get("sim") or {}).get("ref1.png"), "similarity": None, "anchor_similarity": None}
        if sc.get("embedding") is not None:
            sims = [(c["image_id"], c["angle"], float(np.dot(sc["embedding"], c["emb"]))) for c in canon]
            same = [s for s in sims if s[1] == ang]
            best = max(same, key=lambda s: s[2]) if same else None
            row.update({"similarity": round(best[2], 4) if best else None, "similarity_canon": best[0] if best else None,
                        "anchor_similarity": round(sum(s[2] for s in sims) / len(sims), 4)})
        out.append(row)
        print(json.dumps({k: row[k] for k in ("key", "angle_measured", "est_age", "similarity", "anchor_similarity", "sim_ref1")},
                         ensure_ascii=False), flush=True)
    return out


def do_recompute(cfg, args):
    import face_design as fd
    from lumen.db import connect, load_config, rel
    from scoring import FaceScorer
    out_p = V02EVAL / "canon_scores.json"
    if out_p.exists():
        sys.exit(f"{out_p} 已存在（不覆蓋）")
    char, pipe = load("luna")
    plan = bench.rj(V02EVAL / "plan.json")
    scorer = FaceScorer(char, pipe)
    canon = bench.canon_embeddings(cfg, scorer)
    files = [(i["image_id"], i["file"], {"cond": i["cond"], "version": i["version"], "generator": i["generator"],
                                         "angle_group_prompt": i["angle_group"], "pid": i["pid"], "k": i["k"]})
             for i in plan["items"]]
    rows = measure_rows(cfg, scorer, canon, files)
    bench.wj(out_p, {"canon": cfg["canon_reference"], "score_tool": cfg["score_tool"], "scored_at": now_iso(),
                     "images": {r["key"]: r for r in rows}})
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    missing = [r["key"] for r in rows if r["pixel_sha"] not in have]
    if missing:
        print(f"注意：{len(missing)} 張不在 lumen.db 的 images（量測不寫入）：{missing[:5]}")
    fd.snapshot_db("scoreboard_recompute")
    now, src = now_iso(), rel(out_p, root)
    n = 0
    for r in rows:
        if r["pixel_sha"] not in have:
            continue
        for metric, v in (("similarity", r["similarity"]), ("anchor_similarity", r["anchor_similarity"])):
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (r["pixel_sha"], metric, v, cfg["score_tool"], cfg["canon_reference"], src, now, now))
                n += 1
    con.commit()
    print(f"已量測 {len(rows)} 張，寫入 {n} 筆量測（reference = {cfg['canon_reference']}）")


# ---- build ----

def old_review(con):
    """v0.2 評估第 2 場（Ref1 時代的「是不是她」，舊標準）與成對年齡（v02_eval_pairwise）。"""
    labs = con.execute("""SELECT condition, image_sha, label, old, seconds FROM v_labels_current
                          WHERE session_id = 'v02_eval' AND IFNULL(is_anchor, 0) = 0 AND IFNULL(is_repeat, 0) = 0""").fetchall()
    cond_of = {r[1]: r[0] for r in labs}
    out = {}
    for ver, conds in VERSIONS.items():
        rs = [r for r in labs if r[0] in conds]
        out[ver] = {"yes": rate(sum(r[2] == "yes" for r in rs), len(rs)),
                    "yes_no_k": rate(sum(r[2] == "yes" and not r[3] for r in rs), len(rs)),
                    "old": rate(sum(bool(r[3]) for r in rs), len(rs)),
                    "by_generator": {GEN[c[-1]]: {"yes": rate(sum(r[2] == "yes" for r in rs if r[0] == c), sum(r[0] == c for r in rs)),
                                                  "old": rate(sum(bool(r[3]) for r in rs if r[0] == c), sum(r[0] == c for r in rs))}
                                     for c in conds}}
    prs = con.execute("""SELECT left_sha, right_sha, choice FROM v_pairs_current
                         WHERE session_id = 'v02_eval_pairwise' AND IFNULL(is_repeat, 0) = 0""").fetchall()
    w = l_ = t = 0
    for ls, rs_, ch in prs:
        lv, rv = cond_of.get(ls, "")[:3], cond_of.get(rs_, "")[:3]
        if {lv, rv} != {"v02", "v01"}:
            continue
        if ch == "tie":
            t += 1
        elif (ch == "left" and lv == "v02") or (ch == "right" and rv == "v02"):
            w += 1
        else:
            l_ += 1
    older = rate(w, w + l_)
    older.update({"ties": t})
    secs = [r[4] for r in labs if r[4]] + [r[0] for r in con.execute(
        "SELECT seconds FROM pairs WHERE session_id = 'v02_eval_pairwise' AND seconds IS NOT NULL")]
    return out, {"v0.2_picked_older": older}, sum(secs) / 60


def group_stats(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r.get(key)].append(r)
    return {str(k): {"n": len(v), "similarity": mean_ci([r["similarity"] for r in v]),
                     "anchor_similarity": mean_ci([r["anchor_similarity"] for r in v]),
                     "sim_ref1": mean_ci([r["sim_ref1"] for r in v]), "est_age": mean_ci([r["est_age"] for r in v])}
            for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def factory(con, review_minutes):
    """工廠指標（每輪）：Jacky 審核分鐘（標記秒數總和，閒置不計）、訓練時間、費用、天數。"""
    out = {}
    for ver, run in (("v0.1", "20261026_v01full001"), ("v0.2", "20261115_v02full001")):
        s5 = bench.rj(Path(r"L:\LumenData\characters\luna\runs") / run / "eval" / "stage5.json", {})
        out[ver] = {"train_minutes": round(s5.get("seconds", 0) / 60, 1) if s5 else None,
                    "train_finished": s5.get("finished_at"), "external_cost_usd": 0.0}
    out["v0.2"]["review_minutes_v02_eval"] = round(review_minutes, 1)
    out["note"] = ("v0.2 評估第 2 場與成對年齡同時審 v0.1、v0.2，分鐘數記在 v0.2 那一輪；"
                   "外部費用：v0.1、v0.2 只用本機 GPU（0 美元）；每輪天數從資料集到判定的日期另看 docs")
    return out


def bench_models(cfg, pipe):
    out = {}
    for name in cfg["models"]:
        try:
            mi = bench.model_info(cfg, pipe, name)
        except SystemExit:
            continue
        sc = bench.rj(mi["out"] / "scores.json", {"images": {}})["images"]
        rows = list(sc.values())
        if not rows:
            continue
        gates = {k: rate(sum(r["gates"][k] for r in rows), len(rows)) for k in rows[0]["gates"]}
        out[mi["label"]] = {"n": len(rows), "angle_hit": rate(sum(r["angle_hit"] for r in rows), len(rows)),
                            "overall": group_stats(rows, "model")[name] if rows else None,
                            "by_angle_prompt": group_stats(rows, "angle_prompt"),
                            "by_angle_measured": group_stats(rows, "angle_measured"),
                            "by_expression": group_stats(rows, "expression"), "gates": gates}
    return out


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{x * 100:.0f}%" if pct else f"{x:.3f}" if abs(x) < 2 else f"{x:.1f}"


def ci_cell(s, pct=False):
    if not s or s.get("rate" if pct else "mean") is None:
        return "—"
    v = s["rate"] if pct else s["mean"]
    lo, hi = s["ci_low"], s["ci_high"]
    extra = f" ({s['k']}/{s['n']})" if pct else f" (n={s['n']})"
    rng = f"<span class=ci>[{fmt(lo, pct)}, {fmt(hi, pct)}]</span>" if lo is not None else ""
    return f"{fmt(v, pct)} {rng}<span class=n>{extra}</span>"


def table(head, rows):
    h = "".join(f"<th>{html.escape(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def do_build(cfg, args):
    from lumen.db import connect, load_config
    _, pipe = load("luna")
    con = connect(load_config()["db_path"])
    cs = bench.rj(V02EVAL / "canon_scores.json")
    if not cs:
        sys.exit("缺少 v02eval\\canon_scores.json（先 recompute）")
    rows = list(cs["images"].values())
    old, pair, minutes = old_review(con)
    versions = {}
    for ver, conds in VERSIONS.items():
        rs = [r for r in rows if r["cond"] in conds]
        versions[ver] = {"canon": group_stats(rs, "version")[conds[0][:3]],
                         "by_generator": {GEN[k]: v for k, v in group_stats(rs, "generator").items()},
                         "by_angle_measured": group_stats(rs, "angle_measured"), "old_review": old[ver]}
    data = {"built_at": now_iso(), "canon": cfg["canon_reference"], "versions": versions, "pairwise_old_v02_vs_v01": pair,
            "bench": bench_models(cfg, pipe), "factory": factory(con, minutes),
            "sources": {"recompute": str(V02EVAL / "canon_scores.json"), "old_review": "lumen.db v02_eval、v02_eval_pairwise"}}
    OUT.mkdir(parents=True, exist_ok=True)
    bench.wj(OUT / "scoreboard.json", data)
    vr = [[v, ci_cell(d["old_review"]["yes"], True), ci_cell(d["old_review"]["yes_no_k"], True),
           ci_cell(d["old_review"]["old"], True), ci_cell(d["canon"]["similarity"]), ci_cell(d["canon"]["anchor_similarity"]),
           ci_cell(d["canon"]["est_age"]), ci_cell(d["canon"]["sim_ref1"])] for v, d in versions.items()]
    gr = [[v, g, ci_cell(d["old_review"]["by_generator"][g]["yes"], True), ci_cell(d["old_review"]["by_generator"][g]["old"], True),
           ci_cell(s["similarity"]), ci_cell(s["est_age"]), ci_cell(s["sim_ref1"])]
          for v, d in versions.items() for g, s in d["by_generator"].items()]
    ar = [[v, a, str(s["n"]), ci_cell(s["similarity"]), ci_cell(s["anchor_similarity"]), ci_cell(s["est_age"]), ci_cell(s["sim_ref1"])]
          for v, d in versions.items() for a, s in d["by_angle_measured"].items()]
    br = []
    for lab, b in data["bench"].items():
        for a, s in b["by_angle_prompt"].items():
            br.append([lab, a, str(s["n"]), ci_cell(s["similarity"]), ci_cell(s["anchor_similarity"]), ci_cell(s["est_age"]),
                       ci_cell(s["sim_ref1"])])
        br.append([lab, "<b>全部</b>", str(b["n"]), ci_cell(b["overall"]["similarity"]), ci_cell(b["overall"]["anchor_similarity"]),
                   ci_cell(b["overall"]["est_age"]), ci_cell(b["overall"]["sim_ref1"])])
    bg = [[lab, ci_cell(b["angle_hit"], True)] + [ci_cell(b["gates"][k], True) for k in ("single_face", "age_ok", "face_box_ok", "blur_ok")]
          for lab, b in data["bench"].items()]
    fa = data["factory"]
    fr = [[v, fmt(fa[v]["train_minutes"]), str(fa[v].get("review_minutes_v02_eval", "—")), f"${fa[v]['external_cost_usd']:.2f}",
           html.escape(str(fa[v]["train_finished"]))] for v in ("v0.1", "v0.2")]
    p = pair["v0.2_picked_older"]
    page = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>Lumen 計分板</title>
<style>body{{font-family:system-ui,"Microsoft JhengHei",sans-serif;background:#111;color:#eee;padding:16px;max-width:1200px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #444;padding:4px 8px;font-size:14px}}th{{background:#222}}
.ci{{color:#9e9e9e;font-size:12px}}.n{{color:#777;font-size:11px}}h2{{margin-top:28px}}p{{color:#bbb;font-size:13px}}</style></head><body>
<h1>Lumen 計分板</h1><p>建立 {html.escape(data['built_at'])}；身份標準 {html.escape(cfg['canon_reference'])}（決定 0004、0005）。
信賴區間：比例用 Wilson 95%，平均用常態近似 95%。對正典的相似度、年齡在 #6 校正前只記錄、不判定（規則 14b、14d）。</p>
<h2>版本（v0.2 評估的 80 張：每版 Distilled 20＋Base 20）</h2>
<p>「是」「是且沒 K」「old」是 Ref1 時代的審核（舊標準，2026-11-15）；相似度與年齡是依正典 v1.0 重算（只量測，不重新審核）。</p>
{table(["版本", "是（舊）", "是且沒 K（舊）", "old（舊）", "對正典（同角度最近）", "對正典平均", "估計年齡", "對 Ref1（舊標準）"], vr)}
<p>成對年齡（v02_eval_pairwise，舊審核）：v0.2 被選「比較老」{ci_cell(p, True)}，平手 {p['ties']}</p>
<h3>依生成器</h3>{table(["版本", "生成器", "是（舊）", "old（舊）", "對正典（同角度最近）", "估計年齡", "對 Ref1"], gr)}
<h3>依實測角度</h3>{table(["版本", "實測角度", "張數", "對正典（同角度最近）", "對正典平均", "估計年齡", "對 Ref1"], ar)}
<h2>bench_v1（108 題，Distilled；只量測，審核依決定 0005 另建）</h2>
{table(["模型", "角度命中", "單臉", "年齡 ≥ 24", "臉框 ≥ 380 px", "模糊 ≥ 150"], bg)}
{table(["模型", "指定角度", "張數", "對正典（同角度最近）", "對正典平均", "估計年齡", "對 Ref1"], br)}
<h2>工廠指標</h2>{table(["版本", "訓練（分鐘）", "Jacky 審核（分鐘）", "外部費用", "訓練完成"], fr)}
<p>{html.escape(fa['note'])}</p></body></html>"""
    (OUT / "scoreboard.html").write_text(page, encoding="utf-8")
    print(f"計分板：{OUT / 'scoreboard.html'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["recompute", "build"])
    args = ap.parse_args()
    cfg = yaml.safe_load(bench.CFG.read_text(encoding="utf-8"))
    {"recompute": do_recompute, "build": do_build}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
