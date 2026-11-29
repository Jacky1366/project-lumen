"""臉部重新設計 階段 B：正典 v1.0 的同角度成對比較與核准（issue #13；Jacky 2026-11-29；依 #5 流程 B、C）。

設定：configs\\face_design\\b.yaml 的 canon_v1（候選分組、配額、場次前綴）。圖都在 run 20261128_fdB02。

    build-pairs   同角度成對比較「哪張比較像她」：組內兩兩各比一次（循環賽）、左右平衡、隨機順序、10% 重複對、不放錨點
                  → lumen.db（寫入前備份）；臉部裁切
之後（比完）：
    rank          Bradley-Terry 排名（只用正式題的目前標記；差不多算各半）→ canon_rank.json
"""
import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_design as fd  # noqa: E402
import face_design_b as fb  # noqa: E402
from common import now_iso  # noqa: E402
from m1_common import read_jsonl, write_json  # noqa: E402
from lumen.db import load_config  # noqa: E402


def cfg_load():
    cfg = fb.cfg_load()
    c = cfg["canon_v1"]
    return dict(cfg, run=c["run"], cv=c)


def shas(cfg):
    od = fb.run_dir(cfg)
    return {c["image_id"]: c["pixel_sha"] for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}


def do_build_pairs(cfg, args):
    from lumen.db import connect, init_schema, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    root = Path(load_config()["data_root"])
    cv = cfg["cv"]
    od = fb.run_dir(cfg)
    sha = shas(cfg)
    con = connect(load_config()["db_path"])
    prefix = cv["pairs"]["batch_prefix"]
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    base = []
    for g, ids in cv["compare"].items():
        for a, b in itertools.combinations(range(len(ids)), 2):
            l, r = (ids[a], ids[b]) if (a + b) % 2 == 0 else (ids[b], ids[a])   # 左右平衡
            crop = lambda i: rel(od / "crops" / f"{i}.png", root)   # noqa: E731
            base.append({"left_sha": sha[l], "right_sha": sha[r], "left_crop": crop(l), "right_crop": crop(r),
                         "source_ref": f"{g}:{l}|{r}"})
    for b in base:
        for k in ("left_crop", "right_crop"):
            if not (root / b[k]).exists():
                sys.exit(f"缺臉部裁切 {b[k]}")
    fd.snapshot_db("face_design_b_canon_pairs")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, cv["pairs"]["task"], base, batch, cv["pairs"]["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")
    from collections import Counter
    print("各組對數：", dict(Counter(b["source_ref"].split(":")[0] for b in base)))


def bradley_terry(ids, games, iters=200):
    """games：[(winner, loser, weight)]；平手算各 0.5。MM 演算法，加 0.1 的虛擬平手避免發散。"""
    w = {i: 0.0 for i in ids}
    n = {(a, b): 0.0 for a in ids for b in ids if a != b}
    for x, y, wt in games:
        w[x] += wt
        n[(x, y)] += wt
        n[(y, x)] += wt
    for a in ids:
        for b in ids:
            if a != b:
                w[a] += 0.05
                n[(a, b)] += 0.1
    p = {i: 1.0 for i in ids}
    for _ in range(iters):
        q = {i: w[i] / sum(n[(i, j)] / (p[i] + p[j]) for j in ids if j != i and n[(i, j)]) for i in ids}
        s = sum(q.values())
        p = {i: q[i] * len(ids) / s for i in ids}
    return p


def do_rank(cfg, args):
    from lumen.db import connect
    cv = cfg["cv"]
    con = connect(load_config()["db_path"])
    sid = con.execute("SELECT id FROM sessions WHERE batch LIKE ? ORDER BY id DESC",
                      (f"{cv['pairs']['batch_prefix']}%",)).fetchone()[0]
    its = {r["position"]: dict(r) for r in con.execute("SELECT * FROM session_items WHERE session_id = ?", (sid,))}
    ans = {r["n"]: dict(r) for r in con.execute("SELECT * FROM v_pairs_current WHERE session_id = ?", (sid,))}
    by_item = {it["item_id"]: it for it in its.values()}
    inv = {v: k for k, v in shas(cfg).items()}
    out = {"session": sid, "ranked_at": now_iso(), "groups": {}, "repeats": [], "unanswered": []}
    games = {g: [] for g in cv["compare"]}
    for pos, it in sorted(its.items()):
        a = ans.get(pos)
        if not a or not a.get("choice"):
            out["unanswered"].append(pos)
            continue
        l, r = inv[it["left_sha"]], inv[it["right_sha"]]
        if it["is_repeat"]:
            o = by_item[it["repeat_of"]]
            oa = ans.get(o["position"]) or {}
            out["repeats"].append({"pair": f"{l}|{r}", "first": oa.get("choice"), "repeat": a["choice"],
                                   "same": oa.get("choice") == a["choice"]})
            continue
        g = it["source_ref"].split(":")[0]
        c = a["choice"]
        if c == "left":
            games[g].append((l, r, 1.0))
        elif c == "right":
            games[g].append((r, l, 1.0))
        else:
            games[g] += [(l, r, 0.5), (r, l, 0.5)]
    for g, ids in cv["compare"].items():
        p = bradley_terry(ids, games[g])
        wins = {i: sum(wt for x, _y, wt in games[g] if x == i) for i in ids}
        out["groups"][g] = sorted(({"image_id": i, "bt": round(p[i], 3), "wins": wins[i]} for i in ids),
                                  key=lambda x: -x["bt"])
    dest = fb.run_dir(cfg) / "canon_rank.json"
    write_json(dest, out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"build-pairs": do_build_pairs, "rank": do_rank}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    args = ap.parse_args()
    modes[args.mode](cfg_load(), args)


if __name__ == "__main__":
    main()
