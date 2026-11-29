"""臉部重新設計 階段 B：正典 v1.0 的同角度成對比較與核准（issue #13；Jacky 2026-11-29；依 #5 流程 B、C）。

設定：configs\\face_design\\b.yaml 的 canon_v1（候選分組、配額、場次前綴）。圖都在 run 20261128_fdB02。

    build-pairs   同角度成對比較「哪張比較像她」：組內兩兩各比一次（循環賽）、左右平衡、隨機順序、10% 重複對、不放錨點
                  → lumen.db（寫入前備份）；臉部裁切
    rank          Bradley-Terry 排名（只用正式題的目前標記；差不多算各半）→ canon_rank.json
                  （決定 0003：成對比較取消、不參與選圖；本模式保留但不使用）

決定 0003（Jacky 2026-11-29）的選圖方式：
    select        （CPU）InsightFace 特徵 → 各角度組 centroid 相似度、離群（< 組內中位數 − outlier_margin）→
                  多樣性挑選（表情都有、服裝／光線／場景分散、不重複組合）→ 翻轉圖（只做水平翻轉）→ canon_select.json
                  側臉組：右側臉先在記憶體裡水平翻轉成朝左再算 centroid（左右臉的特徵才可比）
    build-approve 核准頁（canon_approve：整張圖縮到長邊 768、顯示生成器與「翻轉圖」）；翻轉圖寫進 lumen.db（images＋edits）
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


ATTRS = ("expression", "outfit", "lighting", "scene")


def plan_items(cfg):
    from m1_common import read_json
    return {i["image_id"]: i for i in read_json(fb.run_dir(cfg) / "plan.json", None)["items"]}


def embeddings(cfg, ids, flip_ids=()):
    import numpy as np
    from common import load
    from scoring import FaceScorer, main_face, read_image
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    files = {c["image_id"]: c["file"] for c in read_jsonl(fb.run_dir(cfg) / "calls.jsonl") if c["status"] == "ok"}
    out = {}
    for i in ids:
        img = read_image(files[i])
        if i in flip_ids:
            img = np.ascontiguousarray(img[:, ::-1])
        out[i] = main_face(sc.app.get(img)).normed_embedding
    return out


def diversity(sel, plan):
    """越大越分散：(表情種類數, 服裝＋光線＋場景的不同值數 − 3 × 完全相同組合數)。"""
    rows = [tuple(plan[i][a] for a in ATTRS) for i in sel]
    return (len({r[0] for r in rows}), len({r[1] for r in rows}) + len({r[2] for r in rows}) + len({r[3] for r in rows})
            - 3 * (len(rows) - len(set(rows))))


def do_select(cfg, args):
    import numpy as np
    cv = cfg["cv"]
    sl = cv["select"]
    plan = plan_items(cfg)
    groups = sl["groups"]
    flip_dir = set(sl.get("normalize_flip", []))
    emb = embeddings(cfg, [i for ids in groups.values() for i in ids], flip_dir)
    out = {"decided": "docs/decisions/0003-canon-select-centroid-diversity.md", "selected_at": now_iso(),
           "outlier_margin": sl["outlier_margin"], "groups": {}}
    keep, simof = {}, {}
    for g, ids in groups.items():
        c = np.mean([emb[i] for i in ids], axis=0)
        c = c / np.linalg.norm(c)
        sims = {i: round(float(emb[i] @ c), 4) for i in ids}
        simof.update(sims)
        med = float(np.median(list(sims.values())))
        rows = [{"image_id": i, "sim_centroid": sims[i], "outlier": sims[i] < med - sl["outlier_margin"],
                 **{a: plan[i][a] for a in ATTRS}, "shot": plan[i].get("shot"),
                 "direction_normalized": i in flip_dir} for i in ids]
        out["groups"][g] = {"median": round(med, 4), "candidates": rows}
        keep[g] = [r["image_id"] for r in rows if not r["outlier"]]
    pick = {}
    for g, n in sl["pick"].items():   # 窮舉；同分取 centroid 相似度總和高的
        best = max(itertools.combinations(keep[g], min(n, len(keep[g]))),
                   key=lambda S: (diversity(S, plan), sum(simof[i] for i in S)))
        pick[g] = {"selected": list(best),
                   "backup_order": sorted((i for i in keep[g] if i not in best), key=lambda i: -simof[i])}
    # 側臉：左 2 張原圖；右＝右側臉原圖＋1 張左側臉翻轉（優先用沒選進左邊的那張），以表情分散為準
    lefts = [i for i in keep["profile"] if plan[i]["group"] == "profile_left"]
    rights = [i for i in keep["profile"] if plan[i]["group"] == "profile_right"]
    best = None
    for L in itertools.combinations(lefts, 2):
        for fl in [i for i in lefts if i not in L] or list(L):
            R = rights + [fl]
            key = (diversity(L, plan)[0] + diversity(R, plan)[0], diversity(list(L) + R, plan))
            if best is None or key > best[0]:
                best = (key, list(L), fl)
    _, L, fl = best
    flips = [fl]
    # 右側臉不足配額（例如右側臉原圖離群）：再翻轉已選進左邊的圖補（同一張圖的鏡像，標 also_used_as_left），挑讓右邊表情最分散的
    while len(rights) + len(flips) < cv["quota"]["profile_right"]:
        more = [i for i in L if i not in flips]
        if not more:
            break
        flips.append(max(more, key=lambda i: (diversity(rights + flips + [i], plan), simof[i])))
    pick.pop("profile", None)
    pick["profile_left"] = {"selected": L, "backup_order": [i for i in lefts if i not in L and i not in flips]}
    pick["profile_right"] = {"selected": rights, "flips": flips, "backup_order": [],
                             "also_used_as_left": [i for i in flips if i in L]}
    pick["three_quarter_left"] = {"selected": cv["fixed"]["three_quarter_left"], "backup_order": []}
    pick["three_quarter_right"] = {"selected": [], "flips": list(cv["fixed"]["three_quarter_left"]), "backup_order": []}
    out["pick"] = pick
    out["total"] = sum(len(v["selected"]) + len(v.get("flips", [])) for v in pick.values())
    write_json(fb.run_dir(cfg) / "canon_select.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def do_build_approve(cfg, args):
    from PIL import Image
    from lumen.db import connect, init_schema, pixel_sha, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    from m1_common import read_json
    rcfg = review_config()
    root = Path(load_config()["data_root"])
    cv = cfg["cv"]
    od = fb.run_dir(cfg)
    sel = read_json(od / "canon_select.json", None) or sys.exit("先 select")
    calls = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    con = connect(load_config()["db_path"])
    prefix = cv["approve"]["batch_prefix"]
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0]:
        sys.exit(f"已有 {prefix} 場次；不重建")
    order = ["front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right", "looking_down"]
    entries = []   # (角度, image_id, 是否翻轉)
    for g in order:
        entries += [(g, i, False) for i in sel["pick"][g]["selected"]]
        entries += [(g, i, True) for i in sel["pick"][g].get("flips", [])]
    fd.snapshot_db("face_design_b_canon_approve")
    init_schema(con)
    now = now_iso()
    pv = od / "canon_v1" / "preview"
    pv.mkdir(parents=True, exist_ok=True)
    base = []
    for g, i, flip in entries:
        c = calls[i]
        if flip:   # 只做水平翻轉（無損），原尺寸 PNG；寫進 images（derived = hflip）與 edits
            fp = od / "canon_v1" / "flips" / f"{i}_hflip.png"
            fp.parent.mkdir(parents=True, exist_ok=True)
            if not fp.exists():
                with open(c["file"], "rb") as fh:
                    Image.open(fh).transpose(Image.FLIP_LEFT_RIGHT).save(fp)
            psha, w, h = pixel_sha(fp)
            params = {"derived": "hflip", "source_sha": c["pixel_sha"], "source_image_id": i, "canon_group": g,
                      "experiment": "#13 face_design stage B canon v1.0", "external_generated": True}
            con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed,
                           params, source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL,
                           ?, ?, 1, ?, ?)""", (psha, w, h, rel(fp, root), cfg["a"]["tools"][c["tool"]]["generator"],
                                                json.dumps(params, ensure_ascii=False), rel(od, root), "face_design_b_canon.py", now))
            con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                           VALUES (?, ?, 'derived', ?, 'pixels', ?)""", (rel(fp, root), psha, fp.stat().st_size, now))
            con.execute("""INSERT OR IGNORE INTO edits (source_sha, edited_sha, tool, tool_version, instruction, status, source,
                           created_at, imported_at) VALUES (?, ?, 'PIL', NULL, 'horizontal flip (lossless)', 'done',
                           'face_design_b_canon.py', ?, ?)""", (c["pixel_sha"], psha, now, now))
            src, sha_, ref = fp, psha, f"{g}:{i}:hflip"
        else:
            src, sha_, ref = Path(c["file"]), c["pixel_sha"], f"{g}:{i}"
        dest = pv / f"{i}{'_hflip' if flip else ''}.jpg"
        if not dest.exists():
            with open(src, "rb") as fh:
                im = Image.open(fh).convert("RGB")
                im.thumbnail((768, 768), Image.LANCZOS)
                im.save(dest, quality=92)
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'derived', ?, 'preview768', ?)""", (rel(dest, root), sha_, dest.stat().st_size, now))
        base.append({"image_sha": sha_, "crop": rel(dest, root), "source_ref": ref})
    con.commit()
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, "canon_approve", base, batch, cv["approve"]["seed"], anchors=False,
                             repeats=False, shuffle=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*) FROM session_items WHERE session_id = ?", (sid,)).fetchone()[0]
        print(f"{sid}：{n} 張（翻轉 {sum(1 for e in entries if e[2])}）；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def do_freeze(cfg, args):
    """凍結正典 v1.0（Jacky 2026-11-29）：核准頁標「是」的圖（不確定＝不核准）→ lumen.db canon 表、
    docs/canon/v1.0.csv 與 v1.0.sha.txt（進 git）；圖檔設為唯讀。翻轉圖標明來源原圖。"""
    import csv
    import os
    import stat
    from lumen.db import connect, rel
    from common import APP_DIR, sha256
    cv = cfg["cv"]
    ver = cv["freeze"]["version"]
    root = Path(load_config()["data_root"])
    od = fb.run_dir(cfg)
    plan = plan_items(cfg)
    calls = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
    con = connect(load_config()["db_path"])
    if con.execute("SELECT COUNT(*) FROM canon WHERE version = ?", (ver,)).fetchone()[0]:
        sys.exit(f"canon 表已有 {ver}；不重寫")
    sid = con.execute("SELECT id FROM sessions WHERE batch LIKE ? ORDER BY id DESC",
                      (f"{cv['approve']['batch_prefix']}%",)).fetchone()[0]
    its = {r["item_id"]: dict(r) for r in con.execute("SELECT * FROM session_items WHERE session_id = ?", (sid,))}
    labs = {r["blind_id"]: dict(r) for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}
    rows = []
    for iid, it in sorted(its.items(), key=lambda x: x[1]["position"]):
        lab = labs.get(iid) or {}
        if lab.get("label") != "yes":
            print(f"不核准（{lab.get('label')}）：{it['source_ref']}")
            continue
        parts = it["source_ref"].split(":")
        g, i, flip = parts[0], parts[1], len(parts) > 2
        img = con.execute("SELECT path FROM images WHERE sha = ?", (it["image_sha"],)).fetchone()[0]
        f = root / img
        rows.append({"version": ver, "image_id": f"{i}_hflip" if flip else i, "angle": g,
                     "expression": plan[i]["expression"], "flip_of": i if flip else "",
                     "source_pixel_sha": calls[i]["pixel_sha"] if flip else "", "pixel_sha": it["image_sha"],
                     "file_sha256": sha256(f), "path": img, "generator": cfg["a"]["tools"][calls[i]["tool"]]["generator"],
                     "reference": cfg["reference_id"], "approved_at": lab["labeled_at"], "approve_session": sid,
                     "note": lab.get("note") or "", "reasons": ",".join(json.loads(lab.get("reasons") or "[]"))})
    fd.snapshot_db("face_design_b_canon_freeze")
    now = now_iso()
    for r in rows:
        con.execute("INSERT INTO canon (version, image_sha, angle, expression, approved_at, imported_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (ver, r["pixel_sha"], r["angle"], r["expression"], r["approved_at"], now))
    con.commit()
    out = APP_DIR / "docs" / "canon"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{ver}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{ver}.sha.txt").write_text("".join(f"{r['file_sha256']}  {r['path']}\n" for r in rows), encoding="utf-8")
    for r in rows:   # 唯讀
        p = root / r["path"]
        os.chmod(p, stat.S_IREAD)
    from collections import Counter
    print(f"{ver}：{len(rows)} 張 → canon 表、{out / (ver + '.csv')}、{out / (ver + '.sha.txt')}；圖檔已設唯讀")
    print("角度：", dict(Counter(r["angle"] for r in rows)), "表情：", dict(Counter(r["expression"] for r in rows)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    modes = {"build-pairs": do_build_pairs, "rank": do_rank, "select": do_select, "build-approve": do_build_approve,
             "freeze": do_freeze}
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(modes))
    args = ap.parse_args()
    modes[args.mode](cfg_load(), args)


if __name__ == "__main__":
    main()
