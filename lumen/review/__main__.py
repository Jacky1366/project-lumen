"""審核 App 指令（issue #4）。qc 環境：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -m lumen.review <指令>

    serve [--db 路徑] [--port N]     開服務（預設正式 lumen.db；只聽 127.0.0.1）
    report <場次> [--db 路徑]         場次報告 → <db 資料夾>\\reports\\session_<場次>.md／.json
    build-trial                      試用：複製正式 lumen.db 到 configs/review.yaml 的 trial.db_path，
                                     建 20 張 v0.2 第 2 場的試用場次（含錨點與重複題）；正式 lumen.db 不寫入
    replay-v02                       驗收：v0.2 第 2 場（盲測＋成對比較）重放到資料庫複本，和當時的紀錄比對
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import yaml

from lumen.db import REPO, connect, init_schema, load_config, rel
from lumen.review.blind import brate
from lumen.review.decisions import v02_criteria
from lumen.review.notes import note_flags

from .app import store
from .app.replay import Running, build_pair_replay, build_single_replay, post, replay_pairs, replay_single
from .app.server import App, serve

REVIEW_CFG = REPO / "configs" / "review.yaml"


def review_config():
    with open(REVIEW_CFG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def copy_db(src: Path, dst: Path):
    """正式資料庫以唯讀開啟、用 SQLite backup 複製（不寫入來源）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)) as s, closing(sqlite3.connect(dst)) as d:
        s.backup(d)
    with closing(sqlite3.connect(dst)) as d:
        init_schema(d)


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cmd_serve(a, dbcfg, rcfg):
    app = App(a.db or dbcfg["db_path"], dbcfg["data_root"], rcfg)
    srv = serve(app, rcfg["host"], a.port or rcfg["port"])
    print(f"審核 App：http://{rcfg['host']}:{srv.server_address[1]}/　資料庫 {app.db_path}（Ctrl+C 結束）", flush=True)
    srv.serve_forever()


def cmd_report(a, dbcfg, rcfg):
    db = Path(a.db or dbcfg["db_path"])
    con = connect(db)
    rep = store.report(con, a.session, rcfg["idle_seconds"])
    p = store.write_report(rep, db.parent / "reports")
    print(p.read_text(encoding="utf-8"))


def cmd_build_trial(a, dbcfg, rcfg):
    t = rcfg["trial"]
    trial = Path(t["db_path"])
    if not trial.exists():
        copy_db(Path(dbcfg["db_path"]), trial)
        print(f"已複製正式資料庫 → {trial}")
    con = connect(trial)
    src = t["from_session"]
    rows = con.execute("""SELECT l.blind_id, l.image_sha FROM v_labels_current l
                          WHERE l.session_id = ? AND l.image_sha IS NOT NULL ORDER BY l.blind_id""", (src,)).fetchall()
    rng = random.Random(t["seed"])
    pick = rng.sample(rows, t["n_items"])
    base = []
    for r in pick:
        crop = con.execute("""SELECT path FROM image_files WHERE image_sha = ? AND role = 'crop'
                              AND path LIKE ? LIMIT 1""", (r["image_sha"], "%/v02eval/blind/img/%")).fetchone()
        base.append({"image_sha": r["image_sha"], "crop": (crop or [store.any_crop(con, r["image_sha"])])[0],
                     "source_ref": f"{src}:{r['blind_id']}"})
    batch = f"trial_{src}_{time.strftime('%Y%m%d_%H%M%S')}"
    # 錨點不從 v02_eval 的 80 張裡挑（避免同一張圖同時是正式題與錨點）
    all_src = {r[0] for r in con.execute("SELECT image_sha FROM labels WHERE session_id = ?", (src,))}
    sids = store.build_batch(con, rcfg, "yes_no", base, batch, t["seed"], anchor_exclude=all_src)
    for sid in sids:
        n = con.execute("""SELECT COUNT(*), SUM(is_anchor), SUM(is_repeat) FROM session_items WHERE session_id = ?""",
                        (sid,)).fetchone()
        print(f"試用場次 {sid}：{n[0]} 題（正式 {n[0] - n[1] - n[2]}、錨點 {n[1]}、重複 {n[2]}）；資料庫 {trial}")


def cmd_replay_v02(a, dbcfg, rcfg):
    root = Path(dbcfg["data_root"])
    formal = Path(dbcfg["db_path"])
    stamp = time.strftime("%Y%m%d_%H%M%S")
    copy = formal.parent / "replay" / f"lumen_replay_{stamp}.db"
    copy_db(formal, copy)
    ev = root / "characters/luna/runs/20261115_v02full001/eval/v02eval"
    key, res = rj(ev / "blind_key.json"), rj(ev / "blind" / "results.json")
    dec, summ = rj(ev / "decision.json"), rj(ev / "blind_summary.json")
    con = connect(copy)
    orig = {r["blind_id"]: r for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = 'v02_eval'")}
    crop = lambda b: rel(ev / "blind" / "img" / f"{b}.png", root)   # noqa: E731
    out = {"db_copy": str(copy), "checks": {}, "mismatches": []}

    sid = "replay_v02_eval"
    build = build_single_replay(con, rcfg, sid, list(key["key"]), lambda b: orig[b]["image_sha"], crop)
    changed = [b for b, v in res["results"].items() if v.get("n_changes")]
    pw_dir = ev / "pairwise"
    pkey, pans, pana = rj(pw_dir / "key.json"), rj(pw_dir / "page" / "results.json")["answers"], rj(pw_dir / "analysis.json")
    by_idx = {im["idx"]: im for im in pkey["images"]}
    psid = "replay_v02_eval_pairwise"
    pbuild = build_pair_replay(con, rcfg, psid, "old", pkey["sequence"], lambda i: orig[by_idx[i]["blind_id"]]["image_sha"],
                               lambda i: crop(by_idx[i]["blind_id"]))
    con.close()
    with Running(copy, root, rcfg) as run:
        codes = replay_single(run.base, sid, build, res["results"], simulate_change=changed)
        pcodes = replay_pairs(run.base, psid, pbuild, pkey["sequence"], pans)
        stale = post(run.base, f"/s/{sid}/save", {"build_id": "stale000000", "results": {}})[0]
        bad = post(run.base, f"/s/{sid}/save", {"build_id": build})[0]
    con = connect(copy)
    new = {r["blind_id"]: r for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}

    def check(name, got, want):
        ok = got == want
        out["checks"][name] = {"ok": ok, "got": got, "want": want}
        if not ok:
            out["mismatches"].append(name)

    check("http_all_200", sorted(set(codes + pcodes)), [200])
    check("stale_build_rejected_409", stale, 409)
    check("malformed_rejected_400", bad, 400)
    diffs = [b for b in orig if b not in new or any(
        (orig[b][k] or 0) != (new[b][k] or 0) for k in ("label", "old", "lines", "too_young", "same"))]
    check("per_item_label_old_lines_too_young_same", diffs, [])
    revs = con.execute("SELECT blind_id, MAX(revision) FROM labels WHERE session_id = ? GROUP BY blind_id HAVING MAX(revision) > 0",
                       (sid,)).fetchall()
    check("changed_answers_have_revision", sorted(r[0] for r in revs), sorted(changed))
    rows = [{"label": new[b]["label"], "face_detected": True, "old": new[b]["old"], "lines": new[b]["lines"],
             "same": new[b]["same"], "too_young": new[b]["too_young"]} for b in key["key"]]
    tot = brate(rows)
    rec = {k: sum(c[k] for c in summ["by_cond"].values()) for k in ("n", "yes", "unsure", "no", "old")}
    check("totals_vs_blind_summary", {k: tot[k] for k in rec}, rec)
    imgs = [{"version": key["key"][b]["version"], "generator": key["key"][b]["generator"], "label": new[b]["label"],
             "old": bool(new[b]["old"])} for b in key["key"]]
    check("decision_combined", v02_criteria(imgs, dec["rule"]), dec["combined"])
    check("decision_distilled_only", v02_criteria(imgs, dec["rule"], lambda r: r["generator"] == "D"),
          dec["record_only"]["distilled_only"])
    check("decision_base_only", v02_criteria(imgs, dec["rule"], lambda r: r["generator"] == "B"),
          dec["record_only"]["base_only"])
    p = con.execute("""SELECT COUNT(*) n, SUM(is_repeat = 0) orig, SUM(choice = 'tie') tie,
                       SUM(is_repeat = 0 AND choice = 'tie') orig_tie FROM v_pairs_current WHERE session_id = ?""",
                    (psid,)).fetchone()
    want_ties = round(pana["tie_rate_originals"] * pana["n_orig"])
    check("pairwise_n_orig_tie", {"n": p["n"], "orig": p["orig"], "orig_tie": p["orig_tie"]},
          {"n": pana["n_pairs"], "orig": pana["n_orig"], "orig_tie": want_ties})
    check("note_rule_tag_equals_contains", sum(note_flags(v.get("note"))["old"] for v in res["results"].values()),
          sum("old" in (v.get("reasons") or []) for v in res["results"].values()))
    rep_dir = formal.parent / "replay"
    (rep_dir / f"replay_{stamp}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# 重放驗收：v0.2 第 2 場（{stamp}）", "", f"資料庫複本：{copy}（正式 lumen.db 未寫入）", "",
         f"**結果：{'全部一致' if not out['mismatches'] else '不一致：' + '、'.join(out['mismatches'])}**", "",
         "| 檢查 | 結果 | 重放 | 當時 |", "| --- | --- | --- | --- |"]
    for k, v in out["checks"].items():
        L.append(f"| {k} | {'一致' if v['ok'] else '**不一致**'} | `{json.dumps(v['got'], ensure_ascii=False)[:160]}` | "
                 f"`{json.dumps(v['want'], ensure_ascii=False)[:160]}` |")
    (rep_dir / f"replay_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 1 if out["mismatches"] else 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m lumen.review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--db")
    s.add_argument("--port", type=int)
    r = sub.add_parser("report")
    r.add_argument("session")
    r.add_argument("--db")
    sub.add_parser("build-trial")
    sub.add_parser("replay-v02")
    a = ap.parse_args(argv)
    dbcfg, rcfg = load_config(), review_config()
    return {"serve": cmd_serve, "report": cmd_report, "build-trial": cmd_build_trial,
            "replay-v02": cmd_replay_v02}[a.cmd](a, dbcfg, rcfg) or 0


if __name__ == "__main__":
    sys.exit(main())
