"""素材庫匯入與對帳（issue #3；docs/architecture.md 第 4 節；設定 configs/db.yaml）。

qc 環境（CPU；需要 PIL）。只讀 L:\\LumenData 的原始檔；只寫 L:\\LumenData\\db\\。

    python scripts/lumen/db_import.py hash        # 掃描並計算像素 SHA（快取在 lumen.db；可續跑）
    python scripts/lumen/db_import.py import      # 匯入（只新增；重跑只補新的列）
    python scripts/lumen/db_import.py reconcile   # 對帳報告（db\\reports\\reconcile_<時間>.md／.json）；不一致 exit 1
    python scripts/lumen/db_import.py all         # 以上三步

規則：
- 盲測標記一律從各場原始的 blind_key.json＋results.json 匯入，經 blind_key 對回「原圖」的像素 SHA
  （標記是標在臉部裁切上的；裁切檔只進 image_files 並指向原圖）。對不回原圖的標記 image_sha = NULL，對帳報告逐場列出
- old 依各場當時的規則（configs/db.yaml 的 old_rule），不用今天的規則重算過去
- 不猜：來歷查不到就留 NULL；同一個 image_id 對到兩張不同的圖就列為 ambiguous，不挑
- 對帳不一致時不調整資料，直接報告並以 exit 1 結束
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO))   # repo 根目錄：lumen 套件（放最後，不遮住既有模組）
from lumen.db import connect, glob_to_regex, load_config, now_iso, pixel_sha, rel  # noqa: E402
from lumen.review.notes import note_flags, note_old  # noqa: E402

# 評審資料表 v3 的 type → 生成器（同 pool_analysis.GEN 的第一欄；只在沒有 generation.jsonl 時當備援）
TYPE_GENERATOR = {"flux3_ref_edit": "FLUX 3 Klein Distilled", "flux2_ref_edit": "FLUX.2 klein 4B",
                  "qwen_edit": "Qwen-Image-Edit-2511", "qwen_young_edit": "Qwen-Image-Edit-2511",
                  "lora_eval_v0": "FLUX 3 Klein Distilled", "lora_eval_v01": "FLUX 3 Klein Distilled",
                  "lora_eval_v01_base": "FLUX 3 Klein Base", "no_lora": "FLUX 3 Klein Distilled"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["data_root"])
        self.roles = [(r["role"], glob_to_regex(r["glob"])) for r in cfg["file_roles"]]
        self.edited = [glob_to_regex(g) for g in cfg["edited_globs"]]
        self.gen_by_path = [(glob_to_regex(r["glob"]), r["generator"]) for r in cfg["generator_by_path"]]
        self.excluded = [e.rstrip("/") + "/" for e in cfg["excluded_sessions"]]

    def abs(self, r):
        return self.root / r

    def role(self, r):
        for role, rx in self.roles:
            if rx.match(r):
                return role
        return "original"

    def is_excluded(self, r):
        return any(r.lower().startswith(e.lower()) for e in self.excluded)


# ---------------------------------------------------------------- 掃描與雜湊

def scan(ctx):
    exts = {e.lower() for e in ctx.cfg["image_exts"]}
    skip = {s.lower() for s in ctx.cfg["skip_dirs"]}
    out = []
    for dp, ds, fs in os.walk(ctx.root):
        r_dp = rel(dp, ctx.root)
        if r_dp.split("/")[0].lower() in skip and r_dp != str(ctx.root).replace("\\", "/"):
            ds[:] = []
            continue
        for f in fs:
            if Path(f).suffix.lower() in exts:
                p = Path(dp) / f
                st = p.stat()
                r = rel(p, ctx.root)
                out.append({"rel": r, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "role": ctx.role(r)})
    out.sort(key=lambda x: x["rel"].lower())
    return out


def do_hash(ctx, con):
    files = [f for f in scan(ctx) if f["role"] in ("original", "copy")]
    cache = {r["path"]: (r["size"], r["mtime_ns"]) for r in con.execute("SELECT path, size, mtime_ns FROM file_hash_cache")}
    todo = [f for f in files if cache.get(f["rel"]) != (f["size"], f["mtime_ns"])]
    log(f"原圖＋複本 {len(files)} 個，需要計算 {len(todo)} 個")
    t0, done = time.time(), 0
    for f in todo:
        try:
            sha, w, h = pixel_sha(ctx.abs(f["rel"]))
            row = (f["rel"], f["size"], f["mtime_ns"], sha, w, h, None)
        except Exception as e:   # 壞檔記下來，不中斷
            row = (f["rel"], f["size"], f["mtime_ns"], None, None, None, f"{type(e).__name__}: {e}")
        con.execute("INSERT OR REPLACE INTO file_hash_cache VALUES (?, ?, ?, ?, ?, ?, ?)", row)
        done += 1
        if done % 200 == 0:
            con.commit()
            rate = done / (time.time() - t0)
            log(f"{done}/{len(todo)}（{rate:.1f} 張／秒，剩約 {(len(todo) - done) / rate / 60:.1f} 分）")
    con.commit()
    bad = con.execute("SELECT COUNT(*) FROM file_hash_cache WHERE error IS NOT NULL").fetchone()[0]
    log(f"完成；無法讀取的檔案 {bad} 個")


# ---------------------------------------------------------------- 來歷

def generation_index(ctx):
    """所有 generation.jsonl：檔案相對路徑 → (紀錄, 來源檔)。只收成功的紀錄。"""
    idx = {}
    for p in ctx.root.rglob("generation.jsonl"):
        src = rel(p, ctx.root)
        if src.split("/")[0] in ctx.cfg["skip_dirs"]:
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status", "ok") != "ok" or not r.get("file"):
                    continue
                idx[rel(r["file"], ctx.root)] = (r, src)
    return idx


def generator_of(ctx, rec):
    """generation.jsonl 的 unet、model 欄位（取檔名）與 configs/db.yaml generator_rules 完全相等才算；否則 None。"""
    for field in ("unet", "model"):
        v = rec.get(field)
        if v:
            name = str(v).replace("\\", "/").rsplit("/", 1)[-1].lower()
            rules = {k.lower(): g for k, g in (ctx.cfg["generator_rules"].get(field) or {}).items()}
            if name in rules:
                return rules[name]
    return None


def source_run(r):
    parts = r.split("/")
    if parts[:3] == ["characters", "luna", "runs"] and len(parts) > 4:
        return "/".join(parts[:4])
    if parts[0] == "experiments" and len(parts) > 3:
        return "/".join(parts[:3])
    return "/".join(parts[:-1])


def checkpoint_of(rec):
    if rec.get("step") is not None:
        return f"ck{rec['step']}"
    m = re.search(r"_0*(\d+)\.safetensors$", str(rec.get("lora") or ""))
    return f"ck{m.group(1)}" if m else None


# ---------------------------------------------------------------- 盲測

def session_paths(ctx, s):
    key = ctx.abs(s["key"])
    if s.get("results"):
        res = ctx.abs(s["results"])
    else:
        res = key.parent / ("blind" if key.name == "blind_key.json" else key.name.replace("_key.json", "")) / "results.json"
    crop_dir = res.parent / "img"
    return key, res, crop_dir


def run_image_index(ctx, files_by_dir, run):
    """run 資料夾內：檔名（不含副檔名）→ 原圖／複本的相對路徑清單。"""
    idx = defaultdict(list)
    prefix = run.rstrip("/") + "/"
    for r in files_by_dir:
        if r.lower().startswith(prefix.lower()):
            idx[Path(r).stem].append(r)
    return idx


def resolve_original(ctx, k, sha_of, run_idx):
    """blind_key 的一列 → (像素 SHA, 狀態)。狀態：ok／file_missing／not_hashed／not_found／ambiguous。"""
    if k.get("file"):
        r = rel(k["file"], ctx.root)
        if not ctx.abs(r).exists():
            return None, "file_missing", r
        sha = sha_of.get(r)
        return (sha, "ok", r) if sha else (None, "not_hashed", r)
    cands = run_idx.get(k["image_id"], []) if run_idx is not None else []
    shas = {sha_of.get(c) for c in cands} - {None}
    if not shas:
        return None, "not_found", k["image_id"]
    if len(shas) > 1:
        return None, "ambiguous", ";".join(sorted(cands))
    return shas.pop(), "ok", sorted(cands)[0]


# ---------------------------------------------------------------- 匯入

def build(ctx, con):
    t0 = time.time()
    files = scan(ctx)
    cache = {r["path"]: dict(r) for r in con.execute("SELECT * FROM file_hash_cache")}
    need = [f for f in files if f["role"] in ("original", "copy")]
    missing = [f["rel"] for f in need if f["rel"] not in cache
               or (cache[f["rel"]]["size"], cache[f["rel"]]["mtime_ns"]) != (f["size"], f["mtime_ns"])]
    if missing:
        sys.exit(f"{len(missing)} 個檔案還沒雜湊或已變更（先跑 hash），例如 {missing[:3]}")
    sha_of = {f["rel"]: cache[f["rel"]]["pixel_sha"] for f in need if cache[f["rel"]]["pixel_sha"]}
    hashable = list(sha_of)
    log(f"掃描 {len(files)} 個圖檔（原圖／複本 {len(need)}，可雜湊 {len(sha_of)}）")

    gen = generation_index(ctx)
    log(f"generation.jsonl 紀錄 {len(gen)} 筆")
    judge_type = {}
    jl = ctx.abs(ctx.cfg["judge_labels"])
    judge_rows = list(csv.DictReader(open(jl, encoding="utf-8"))) if jl.exists() else []
    for r in judge_rows:
        if r.get("sha256") and r.get("type"):
            judge_type.setdefault(r["sha256"], r["type"])

    now = now_iso()
    # ---- images
    paths_by_sha = defaultdict(list)
    for r, sha in sha_of.items():
        paths_by_sha[sha].append(r)
    images, gen_conflicts = {}, []
    for sha, paths in paths_by_sha.items():
        paths.sort(key=lambda p: (0 if ctx.role(p) == "original" else 1, p.lower()))
        rep = paths[0]
        recs = [(p, gen[p]) for p in paths if p in gen]
        c = cache[rep]
        row = {"sha": sha, "width": c["width"], "height": c["height"], "path": rep, "generator": None, "lora": None,
               "checkpoint": None, "prompt": None, "seed": None, "params": None, "source_run": source_run(rep),
               "edited": None, "provenance": None, "imported_at": now}
        if recs:
            p, (rec, src) = recs[0]
            row.update({"generator": generator_of(ctx, rec), "lora": rec.get("lora") or None,
                        "checkpoint": checkpoint_of(rec), "prompt": rec.get("prompt"), "seed": rec.get("seed"),
                        "params": json.dumps({k: rec[k] for k in ("cfg", "steps", "sampler", "scheduler", "lora_strength",
                                                                  "unet", "model", "refs", "reference", "references",
                                                                  "cond", "condition", "negative") if k in rec},
                                             ensure_ascii=False),
                        "source_run": source_run(p), "edited": 0, "provenance": f"{src}"})
        if row["generator"] is None:
            for rx, g in ctx.gen_by_path:
                if any(rx.match(p) for p in paths):
                    row["generator"], row["provenance"] = g, (row["provenance"] or "configs/db.yaml generator_by_path")
                    break
        jt = TYPE_GENERATOR.get(judge_type.get(sha))
        if row["generator"] and jt and row["generator"] != jt:
            gen_conflicts.append({"sha": sha, "path": rep, "generation_jsonl": row["generator"],
                                  "judge_v3_type": judge_type[sha]})
        if row["generator"] is None and sha in judge_type and judge_type[sha] in TYPE_GENERATOR:
            row["generator"] = TYPE_GENERATOR[judge_type[sha]]
            row["provenance"] = row["provenance"] or f"{ctx.cfg['judge_labels']} type={judge_type[sha]}"
        if any(rx.match(p) for p in paths for rx in ctx.edited):
            row["edited"] = 1
        images[sha] = row

    # ---- sessions、labels
    sessions, labels, unmapped, crop_link = [], [], [], {}
    session_label_sha = {}
    for s in ctx.cfg["sessions"]:
        key_p, res_p, crop_dir = session_paths(ctx, s)
        key = rj(key_p)
        res = rj(res_p) if res_p.exists() else None
        run_idx = run_image_index(ctx, hashable, s["run"]) if s.get("run") else None
        status = "labeled" if res else "no_labels_saved"
        sessions.append({"id": s["id"], "kind": "yes_no", "question": "是不是她", "page_id": key.get("build_id"),
                         "date": s["date"], "path": rel(key_p, ctx.root), "old_rule": s["old_rule"], "status": status,
                         "n_items": len(key["key"]),
                         "note": None if res else "盲測頁已建，但沒有存下標記檔（results.json 不存在）", "imported_at": now})
        m = {}
        for bid, k in key["key"].items():
            sha, how, ref = resolve_original(ctx, k, sha_of, run_idx)
            m[bid] = sha
            crop = rel(crop_dir / f"{bid}.png", ctx.root)
            crop_link[crop] = (sha, f"blind_key:{s['id']}")
            if res is None:
                continue
            got = res["results"].get(bid) or {}
            fd = k.get("face_detected", True)
            note = got.get("note", "") or ""
            fl = note_flags(note)
            labels.append({"session_id": s["id"], "blind_id": bid, "revision": 0, "supersedes": None, "image_sha": sha,
                           "image_ref": k.get("image_id"),
                           "condition": k.get("cond") or k.get("condition") or k.get("treatment") or k.get("set"),
                           "grp": k.get("group") or k.get("angle"), "face_detected": int(bool(fd)),
                           "label": got.get("label") if fd else None, "note": note,
                           "old": int(note_old(note, s["old_rule"])), "old_rule": s["old_rule"],
                           "lines": int(fl["lines"]), "same": int(fl["same"]), "too_young": int(bool(got.get("too_young"))),
                           "reasons": json.dumps(got["reasons"], ensure_ascii=False) if got.get("reasons") else None,
                           "seconds": round(got["ms"] / 1000, 3) if isinstance(got.get("ms"), (int, float)) else None,
                           "is_anchor": int(bool(k.get("anchor"))) if "anchor" in k else None, "is_repeat": None,
                           "labeled_at": got.get("at"), "imported_at": now})
            if sha is None:
                unmapped.append({"session": s["id"], "blind_id": bid, "image_id": k.get("image_id"), "reason": how,
                                 "ref": ref, "crop": crop, "crop_exists": ctx.abs(crop).exists()})
        session_label_sha[s["id"]] = m

    # ---- pairs
    pairs = []
    for ps in ctx.cfg["pair_sessions"]:
        d = ctx.abs(ps["dir"])
        key, ans = rj(d / "key.json"), rj(d / "page" / "results.json")["answers"]
        ims = key["images"]
        by_idx = {im["idx"]: im for im in ims}
        src = session_label_sha[ps["from_session"]]
        sessions.append({"id": ps["id"], "kind": "pairwise", "question": ps["question"], "page_id": None,
                         "date": ps["date"], "path": ps["dir"], "old_rule": None, "status": "labeled",
                         "n_items": len(key["sequence"]), "note": f"圖片來自 {ps['from_session']} 的裁切",
                         "imported_at": now})
        for q in key["sequence"]:
            a = ans.get(str(q["n"])) or {}
            li, ri = by_idx[q["l"]], by_idx[q["r"]]
            pairs.append({"session_id": ps["id"], "n": q["n"], "revision": 0, "supersedes": None,
                          "left_sha": src.get(li["blind_id"]), "right_sha": src.get(ri["blind_id"]),
                          "left_ref": li["blind_id"], "right_ref": ri["blind_id"], "question": ps["question"],
                          "choice": a.get("choice"), "seconds": round(a["ms"] / 1000, 3) if a.get("ms") else None,
                          "is_repeat": int(q.get("kind") != "orig"), "answered_at": a.get("answered_at"),
                          "imported_at": now})

    # ---- image_files
    image_files = []
    for f in files:
        r = f["rel"]
        if f["role"] in ("original", "copy"):
            image_files.append({"path": r, "image_sha": sha_of.get(r), "role": f["role"], "size": f["size"],
                                "link": "pixels" if sha_of.get(r) else "unreadable", "imported_at": now})
        elif f["role"] == "crop":
            sha, how = crop_link.get(r, (None, None))
            image_files.append({"path": r, "image_sha": sha, "role": "crop", "size": f["size"],
                                "link": how, "imported_at": now})
        else:
            image_files.append({"path": r, "image_sha": None, "role": "derived", "size": f["size"], "link": None,
                                "imported_at": now})

    # ---- datasets
    datasets = []
    for ds in ctx.cfg["datasets"]:
        d = ctx.abs(ds["dir"])
        for p in sorted(d.glob("*.png")):
            r = rel(p, ctx.root)
            cap = p.with_suffix(".txt")
            datasets.append({"version": ds["version"], "image_sha": sha_of.get(r), "path": r,
                             "caption": cap.read_text(encoding="utf-8").strip() if cap.exists() else None,
                             "imported_at": now})

    # ---- models
    models = []
    keep = {k.lower() for k in ctx.cfg["selected_loras"]}
    for lr in ctx.cfg["lora_runs"]:
        rd = ctx.abs(lr["run"])
        # run 的 lora\ 與試點的 pilots\<日期>\<名稱>\lora\（訓練設定比較；資料集各自不同）
        for p in sorted(x for x in rd.rglob("*.safetensors")
                        if "/lora/" in rel(x, ctx.root) and "_cache" not in rel(x, ctx.root)):
            r = rel(p, ctx.root)
            gc = next((d / "git_commit.txt" for d in [p.parent, *p.parents] if (d / "git_commit.txt").exists()
                       and str(d).lower().startswith(str(rd).lower())), None)
            commit = None
            if gc:   # git_commit.txt：「commit: <hash>」「recorded_at: …」「uncommitted_changes: …」
                kv = dict(l.split(":", 1) for l in gc.read_text(encoding="utf-8").splitlines() if ":" in l)
                commit = kv.get("commit", "").strip() or None
            pm = re.search(r"/pilots/([^/]+/[^/]+)/lora/", r)
            dsv = f"{lr['dataset']}（試點 {pm.group(1)}）" if pm and lr["dataset"] else lr["dataset"]
            m = re.search(r"_0*(\d+)\.safetensors$", p.name)
            tc = p.parent / "train_config.yaml"
            models.append({"path": r, "file_sha256": file_sha256(p), "dataset_version": dsv, "run": lr["run"],
                           "step": int(m.group(1)) if m and len(m.group(0)) > 15 else None, "git_commit": commit,
                           "train_config": rel(tc, ctx.root) if tc.exists() else None, "keep": int(r.lower() in keep),
                           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)),
                           "imported_at": now})

    # ---- measurements（當時記錄的數值；不重新量測）
    measurements = list(collect_measurements(ctx, sha_of, hashable, now))

    # ---- edits
    edits = []
    for e in ctx.cfg["edit_dirs"]:
        root = ctx.abs(e["root"])
        for src in sorted((root / e["source"]).glob("*.png")):
            for t in e["edited"]:
                dst = root / t / src.name
                if dst.exists():
                    edits.append({"source_sha": sha_of.get(rel(src, ctx.root)), "edited_sha": sha_of.get(rel(dst, ctx.root)),
                                  "tool": t, "tool_version": None, "instruction": None, "mask": None, "cost_usd": None,
                                  "verification": None, "status": "ok", "source": f"{e['root']}（{t}）",
                                  "created_at": None, "imported_at": now})
    for pat in ctx.cfg["edit_call_logs"]:
        rx = glob_to_regex(pat)
        for p in ctx.root.glob("experiments/web_edit_test/*/*_api/calls.jsonl"):
            if not rx.match(rel(p, ctx.root)):
                continue
            for line in open(p, encoding="utf-8"):
                try:
                    c = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if c.get("status") != "ok" or not c.get("file"):
                    continue
                edits.append({"source_sha": sha_of.get(rel(c["input"], ctx.root)),
                              "edited_sha": sha_of.get(rel(c["file"], ctx.root)), "tool": c.get("tool"),
                              "tool_version": (c.get("params") or {}).get("model") or c.get("model"),
                              "instruction": (c.get("params") or {}).get("prompt"), "mask": None,
                              "cost_usd": c.get("cost_usd"), "verification": None, "status": c.get("status"),
                              "source": rel(p, ctx.root), "created_at": c.get("finished_at"), "imported_at": now})

    # ---- runs、decisions
    runs = []
    for base in ("characters/luna/runs", "experiments"):
        b = ctx.abs(base)
        dirs = [d for d in b.iterdir() if d.is_dir()] if base != "experiments" else \
            [x for d in b.iterdir() if d.is_dir() for x in d.iterdir() if x.is_dir()]
        for d in sorted(dirs):
            r = rel(d, ctx.root)
            if ctx.is_excluded(r + "/"):
                continue
            starts = [json.loads(l).get("created_at") for g in d.rglob("generation.jsonl")
                      for l in open(g, encoding="utf-8") if l.strip().startswith("{")]
            starts = sorted(s for s in starts if s)
            runs.append({"id": r, "task": "pipeline_run" if base.startswith("characters") else r.split("/")[1],
                         "stage": None, "started_at": starts[0] if starts else None,
                         "finished_at": starts[-1] if starts else None, "location": "local", "cost_usd": None,
                         "status": "legacy", "imported_at": now})
    decisions = []
    dfs = sorted((p for p in ctx.root.rglob("decision.json") if not ctx.is_excluded(rel(p, ctx.root))),
                 key=lambda p: (rj(p).get("decided_at") or "", rel(p, ctx.root)))
    for i, p in enumerate(dfs, 1):
        d = rj(p)
        decisions.append({"number": f"legacy-{i:03d}", "date": (d.get("decided_at") or "")[:10] or None,
                          "title": rel(p.parent, ctx.root), "path": rel(p, ctx.root), "imported_at": now})

    log(f"整理完成（{time.time() - t0:.0f} 秒）")
    return {"images": list(images.values()), "image_files": image_files, "sessions": sessions, "labels": labels,
            "pairs": pairs, "datasets": datasets, "models": models, "measurements": measurements, "edits": edits,
            "runs": runs, "decisions": decisions}, {"unmapped": unmapped, "judge_rows": judge_rows,
                                                       "generator_conflicts": gen_conflicts}


def file_sha256(p, buf=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def collect_measurements(ctx, sha_of, hashable, now):
    """gate_scores.json（流水線 run 的品質關卡）與評估 summary.json 的逐張量測。"""
    tool = "InsightFace buffalo_l（CPU）"
    runs = ctx.abs("characters/luna/runs")
    for gs in sorted(runs.glob("*/eval/gate_scores.json")):
        run = rel(gs.parent.parent, ctx.root)
        idx = run_image_index(ctx, hashable, run)
        src = rel(gs, ctx.root)
        for iid, e in rj(gs).items():
            shas = {sha_of.get(c) for c in idx.get(iid, [])} - {None}
            if len(shas) != 1 or not e.get("face"):
                continue
            sha = shas.pop()
            f = e["face"]
            for metric, v in (("est_age", f.get("age")), ("head_yaw", f.get("yaw")), ("head_pitch", f.get("pitch")),
                              ("det_score", f.get("det_score")), ("blur", f.get("blur")), ("face_size", f.get("face_size"))):
                if v is not None:
                    yield {"image_sha": sha, "metric": metric, "value": v, "tool": tool, "tool_version": None,
                           "reference": None, "source": src, "measured_at": None, "imported_at": now}
            for ref, v in (e.get("sims") or {}).items():
                yield {"image_sha": sha, "metric": "similarity", "value": v, "tool": tool, "tool_version": None,
                       "reference": ref, "source": src, "measured_at": None, "imported_at": now}
            if e.get("anchor_similarity") is not None:
                yield {"image_sha": sha, "metric": "similarity", "value": e["anchor_similarity"], "tool": tool,
                       "tool_version": None, "reference": "anchor(ref1+ref2)", "source": src, "measured_at": None,
                       "imported_at": now}
    for sm in sorted(runs.glob("*/eval/*/summary.json")):
        s = rj(sm)
        if not isinstance(s.get("images"), dict):
            continue
        src = rel(sm, ctx.root)
        for e in s["images"].values():
            sha = sha_of.get(rel(e.get("file") or "", ctx.root))
            if not sha or not e.get("face"):
                continue
            for metric, ref, v in (("similarity", "ref1.png", e.get("similarity")),
                                   ("similarity", "anchor(ref1+ref2)", e.get("anchor_similarity")),
                                   ("est_age", None, e.get("est_age")), ("head_yaw", None, e.get("head_yaw")),
                                   ("head_pitch", None, e.get("head_pitch"))):
                if v is not None:
                    yield {"image_sha": sha, "metric": metric, "value": v, "tool": tool, "tool_version": None,
                           "reference": ref, "source": src, "measured_at": s.get("scored_at"), "imported_at": now}


def insert_all(con, data):
    stats = {}
    for table, rows in data.items():
        if not rows:
            stats[table] = (0, 0)
            continue
        cols = list(rows[0])
        sql = f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        before = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        con.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
        after = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        stats[table] = (len(rows), after - before)
    con.commit()
    return stats


def do_import(ctx, con):
    data, extra = build(ctx, con)
    stats = insert_all(con, data)
    for t, (n, added) in stats.items():
        log(f"{t:14s} 整理 {n:6d} 列，新增 {added:6d} 列")
    return extra


# ---------------------------------------------------------------- 對帳

def recorded_totals(ctx, s):
    """該場當時記錄的總數：{n, yes, unsure, no, no_face?, unlabeled?, old?}。沒有紀錄回傳 None。"""
    rc = s.get("recorded")
    if not rc:
        return None
    d = rj(ctx.abs(rc["file"]))
    fmt = rc["format"]
    keys = ("n", "yes", "unsure", "no", "no_face", "unlabeled", "old")

    def sum_groups(groups, rename=None):
        out = {}
        for g in groups.values():
            for k, v in g.items():
                k2 = (rename or {}).get(k, k)
                if k2 in keys and isinstance(v, (int, float)) and not isinstance(v, bool):
                    out[k2] = out.get(k2, 0) + v
        return out

    if fmt == "all":
        return {k: v for k, v in d["all"].items() if k in keys}
    if fmt == "by_cond":
        return sum_groups(d["by_cond"])
    if fmt == "by_condition":
        return sum_groups(d["by_condition"])
    if fmt == "conditions":
        return sum_groups(d["conditions"], {"total": "n"})
    if fmt == "by_treatment":
        return sum_groups(d["by_treatment"])
    if fmt == "m5_angle":
        c = Counter(v["label"] for v in d["labels"].values())
        return {"n": len(d["labels"]), "yes": c["yes"], "unsure": c["unsure"], "no": c["no"], "old": d["old_notes"]}
    raise ValueError(f"未知的格式 {fmt}")


def db_totals(con, sid):
    r = con.execute("""SELECT COUNT(*) n, SUM(label='yes') yes, SUM(label='unsure') unsure, SUM(label='no') no,
                              SUM(face_detected=0) no_face, SUM(face_detected=1 AND label IS NULL) unlabeled, SUM(old) old,
                              SUM(image_sha IS NULL) unmapped
                       FROM v_labels_current WHERE session_id = ?""", (sid,)).fetchone()
    return {k: (r[k] or 0) for k in r.keys()}


def do_reconcile(ctx, con, extra=None, write=True):
    report = {"generated_at": now_iso(), "sessions": [], "judge_v3": [], "pairs": [], "unmapped": [], "mismatches": []}
    judge_rows = extra["judge_rows"] if extra else list(csv.DictReader(open(ctx.abs(ctx.cfg["judge_labels"]), encoding="utf-8")))
    jv = defaultdict(list)
    for r in judge_rows:
        jv[r["source"]].append(r)
    for s in ctx.cfg["sessions"]:
        st = con.execute("SELECT status FROM sessions WHERE id = ?", (s["id"],)).fetchone()["status"]
        db = db_totals(con, s["id"])
        rec = recorded_totals(ctx, s)
        row = {"session": s["id"], "date": s["date"], "status": st, "old_rule": s["old_rule"], "db": db, "recorded": rec,
               "compared": [], "diff": {}}
        if rec:
            for k, v in rec.items():
                row["compared"].append(k)
                if db.get(k, 0) != v:
                    row["diff"][k] = {"db": db.get(k, 0), "recorded": v}
        row["result"] = ("無標記檔（只匯入場次與圖片）" if st == "no_labels_saved"
                         else "無當時紀錄" if not rec else ("一致" if not row["diff"] else "不一致"))
        if row["diff"]:
            report["mismatches"].append({"what": "session", "session": s["id"], "diff": row["diff"]})
        report["sessions"].append(row)
        # 評審資料表 v3 交叉核對（是／不是／不確定張數、每個 blind_id 的像素 SHA）
        if s["id"] in jv:
            jr = jv[s["id"]]
            jc = Counter(r["label"] for r in jr)
            lab = {r["blind_id"]: r for r in con.execute(
                "SELECT blind_id, label, image_sha FROM v_labels_current WHERE session_id = ?", (s["id"],))}
            sha_diff = [r["blind_id"] for r in jr if r["blind_id"] in lab and r.get("sha256")
                        and lab[r["blind_id"]]["image_sha"] and lab[r["blind_id"]]["image_sha"] != r["sha256"]]
            missing = [r["blind_id"] for r in jr if r["blind_id"] not in lab]
            cmp_ = {k: {"db": db.get(k, 0), "v3": jc.get(k, 0)} for k in ("yes", "no", "unsure")}
            ok = all(v["db"] == v["v3"] for v in cmp_.values()) and not sha_diff and not missing
            report["judge_v3"].append({"session": s["id"], "counts": cmp_, "sha_mismatch": sha_diff,
                                       "missing_blind_ids": missing, "ok": ok})
            if not ok:
                report["mismatches"].append({"what": "judge_v3", "session": s["id"], "counts": cmp_,
                                             "sha_mismatch": sha_diff[:20], "missing": missing[:20]})
    for ps in ctx.cfg["pair_sessions"]:
        a = rj(ctx.abs(ps["dir"]) / "analysis.json")
        r = con.execute("""SELECT COUNT(*) n, SUM(choice='tie') tie, SUM(is_repeat=0) orig,
                                  SUM(is_repeat=0 AND choice='tie') orig_tie, SUM(choice IS NULL) unanswered,
                                  SUM(left_sha IS NULL OR right_sha IS NULL) unmapped
                           FROM v_pairs_current WHERE session_id = ?""", (ps["id"],)).fetchone()
        rec = {"n": a.get("n_pairs")}
        tr = a.get("tie_rate")
        if isinstance(tr, dict):
            for k in ("all_123_n", "all_n"):
                if k in tr:
                    rec["tie"] = tr[k]
            if "originals_n" in tr:
                rec["orig_tie"] = tr["originals_n"]
            if "originals_112_n" in tr:
                rec["orig_tie"] = tr["originals_112_n"]
        if "n_orig" in a:
            rec["orig"] = a["n_orig"]
        dbv = {k: r[k] or 0 for k in r.keys()}
        diff = {k: {"db": dbv.get(k), "recorded": v} for k, v in rec.items() if v is not None and dbv.get(k) != v}
        report["pairs"].append({"session": ps["id"], "db": dbv, "recorded": rec, "diff": diff,
                                "result": "一致" if not diff else "不一致"})
        if diff:
            report["mismatches"].append({"what": "pairs", "session": ps["id"], "diff": diff})
    # 對不回原圖的標記（逐場）
    for r in con.execute("""SELECT session_id, blind_id, image_ref FROM labels WHERE image_sha IS NULL
                            ORDER BY session_id, blind_id"""):
        report["unmapped"].append(dict(r))
    report["unmapped_by_session"] = dict(Counter(u["session_id"] for u in report["unmapped"]))
    if extra and extra.get("unmapped"):
        report["unmapped_detail"] = extra["unmapped"]
    if extra is not None:
        report["generator_conflicts"] = extra.get("generator_conflicts", [])
        if report["generator_conflicts"]:
            report["mismatches"].append({"what": "generator_conflicts", "n": len(report["generator_conflicts"]),
                                         "examples": report["generator_conflicts"][:10]})
    # 沒有指向原圖的裁切檔：依所在資料夾分組，並標出是不是不匯入的測試場次
    unlinked = Counter()
    for (p,) in con.execute("SELECT path FROM image_files WHERE role = 'crop' AND image_sha IS NULL"):
        unlinked[p.split("/eval/")[0] if "/eval/" in p else p.rsplit("/", 2)[0]] += 1
    report["crops_unlinked"] = [{"dir": d, "n": n, "excluded_test_session": ctx.is_excluded(d + "/")}
                                for d, n in sorted(unlinked.items())]
    if any(not u["excluded_test_session"] for u in report["crops_unlinked"]):
        report["mismatches"].append({"what": "crops_unlinked_outside_test_sessions",
                                     "dirs": [u for u in report["crops_unlinked"] if not u["excluded_test_session"]]})
    report["crops"] = dict(con.execute("""SELECT
        SUM(role='crop') AS crops, SUM(role='crop' AND image_sha IS NOT NULL) AS crops_linked,
        SUM(role='derived') AS derived, SUM(role IN ('original','copy') AND image_sha IS NULL) AS unreadable
        FROM image_files""").fetchone())
    report["counts"] = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                        for t in ("images", "image_files", "sessions", "labels", "pairs", "measurements", "datasets",
                                  "models", "edits", "runs", "decisions")}
    if write:
        write_report(ctx, report)
    return report


def write_report(ctx, rep):
    out = Path(ctx.cfg["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"reconcile_{stamp}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    n_bad = len(rep["mismatches"])
    verdict = "全部一致" if not n_bad else f"有 {n_bad} 處不一致"
    L = ["# 素材庫對帳報告", "", f"產生時間：{rep['generated_at']}", "", f"**結果：{verdict}**", "",
         "## 盲測場次（與當時記錄的結果比對）", "",
         "| 場次 | 日期 | old 規則 | 張數 | 是 | 不確定 | 不是 | 偵測不到臉 | old | 對不回原圖 | 比對欄位 | 結果 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rep["sessions"]:
        d = r["db"]
        diff = "；".join(f"{k}: 資料庫 {v['db']} ≠ 當時 {v['recorded']}" for k, v in r["diff"].items())
        L.append(f"| {r['session']} | {r['date']} | {r['old_rule']} | {d['n']} | {d['yes']} | {d['unsure']} | {d['no']} | "
                 f"{d['no_face']} | {d['old']} | {d['unmapped']} | {', '.join(r['compared']) or '-'} | "
                 f"{r['result']}{'：' + diff if diff else ''} |")
    L += ["", "## 評審資料表 v3 交叉核對（是／不是／不確定張數、每張的像素 SHA）", "",
          "| 場次 | 是（庫／v3） | 不是 | 不確定 | SHA 不同 | v3 有但庫沒有 | 結果 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rep["judge_v3"]:
        c = r["counts"]
        L.append(f"| {r['session']} | {c['yes']['db']}／{c['yes']['v3']} | {c['no']['db']}／{c['no']['v3']} | "
                 f"{c['unsure']['db']}／{c['unsure']['v3']} | {len(r['sha_mismatch'])} | {len(r['missing_blind_ids'])} | "
                 f"{'一致' if r['ok'] else '不一致'} |")
    L += ["", "## 成對比較", "", "| 場次 | 題數 | 原題 | 平手 | 原題平手 | 未作答 | 對不回原圖 | 當時記錄 | 結果 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rep["pairs"]:
        d = r["db"]
        L.append(f"| {r['session']} | {d['n']} | {d['orig']} | {d['tie']} | {d['orig_tie']} | {d['unanswered']} | "
                 f"{d['unmapped']} | {json.dumps(r['recorded'], ensure_ascii=False)} | {r['result']} |")
    L += ["", "## 對不回原圖的標記（裁切）", ""]
    if rep["unmapped_by_session"]:
        L += ["| 場次 | 數量 |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in rep["unmapped_by_session"].items()]
        for u in rep.get("unmapped_detail", [])[:200]:
            L.append(f"- {u['session']} {u['blind_id']}（{u['image_id']}）：{u['reason']} {u['ref']}；裁切檔{'存在' if u['crop_exists'] else '不存在'}")
    else:
        L.append("無：所有標記都對回了原圖的像素 SHA。")
    c = rep["crops"]
    L += ["", "## 圖片檔", "", f"- 盲測裁切 {c['crops']} 個，其中 {c['crops_linked']} 個已指向原圖",
          *[f"  - 沒有指向原圖：{u['dir']} {u['n']} 個（{'不匯入的測試場次' if u['excluded_test_session'] else '**不是測試場次，需檢查**'}）"
            for u in rep.get("crops_unlinked", [])],
          f"- 衍生檔（遮罩、縮圖、對照頁等）{c['derived']} 個（不雜湊、不指向原圖）",
          f"- 無法讀取的原圖／複本 {c['unreadable']} 個", "", "## 各表列數", ""]
    L += [f"- {k}：{v}" for k, v in rep["counts"].items()]
    if "generator_conflicts" in rep:
        L += ["", "## 生成器交叉核對（generation.jsonl vs 評審資料表 v3 的 type）", "",
              f"不一致 {len(rep['generator_conflicts'])} 張" + ("" if not rep["generator_conflicts"] else "：")]
        L += [f"- {c['path']}：{c['generation_jsonl']} vs {c['judge_v3_type']}" for c in rep["generator_conflicts"][:50]]
    (out / f"reconcile_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"對帳報告：{out / f'reconcile_{stamp}.md'}")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hash", "import", "reconcile", "all"])
    ap.add_argument("--config", default=str(REPO / "configs" / "db.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    ctx = Ctx(cfg)
    if not ctx.root.exists():
        sys.exit(f"找不到 {ctx.root}")
    con = connect(cfg["db_path"], create=True)
    extra = None
    if a.cmd in ("hash", "all"):
        do_hash(ctx, con)
    if a.cmd in ("import", "all"):
        extra = do_import(ctx, con)
    if a.cmd in ("reconcile", "all", "import"):
        rep = do_reconcile(ctx, con, extra)
        if rep["mismatches"]:
            log(f"對帳不一致 {len(rep['mismatches'])} 處：停止（不調整資料）")
            for m in rep["mismatches"]:
                log(f"  {json.dumps(m, ensure_ascii=False)[:400]}")
            return 1
        log("對帳：全部一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
