"""m5_pony：以舊 Pony 流程（Forge）產生正面參考圖候選（實驗；設定 configs\\m5_pony\\experiment.yaml）。

生成圖永遠不進訓練資料集；最後採用的參考圖須經 Jacky 確認。舊工具 C:\\Stable Diffusion 唯讀。

模式（qc 環境；Forge 用它自己的 Python，由 scripts\\start_forge.ps1 啟動）：
    baseline     記錄 C 槽基準：C:\\Stable Diffusion 全部檔案（大小、修改時間）與 ComfyUI 的圖片 → logs\\c_drive_baseline.json.gz
    c-check      與基準比較：新增的圖片（不通過 exit 1）、C:\\Stable Diffusion 新增或變動的其他檔案（只記錄）
    pool-score   pony_pool 每張：對 Ref1／Ref2 相似度與 d、yaw／pitch、年齡、模糊、臉部大小、內嵌生成參數、重複（> 0.95）、
                 依角度分組、正面組前 n 名 → eval\\pool_scores.json、pool_report.html
    pool-blind   正面組的臉部裁切盲測頁（只和 Ref1 比；不啟動伺服器）→ eval\\blind\\
    blind-serve  盲測頁伺服器
    forge-check  Forge 版本、Python、模型與 LoRA 檔是否存在、雜湊是否與 Ref1 內嵌參數相同 → eval\\forge_check.json
    forge-prep   本 run 的 Forge 資料夾 forge_data\\（複製 config.json，只關閉即時預覽）
    preflight    生成前 VRAM／RAM 檢查（不足等 5 分鐘再查，最多 3 次）
    reproduce    以 ref1.png 內嵌參數經 Forge API 重新生成 Ref1（save_images: false；圖片由本程式存到 L:）→
                 與 Ref1 的 ArcFace 相似度、像素差異、並排圖 → eval\\reproduce.json

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\m5_pony.py pool-score --run 20261023_run001
"""
import argparse
import base64
import gzip
import hashlib
import html
import io
import json
import os
import random
import re
import shutil
import statistics as st
import struct
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, now_iso, read_json, write_json  # noqa: E402
sys.path.insert(0, str(SCRIPTS_DIR))

CONFIG = APP_DIR / "configs" / "m5_pony" / "experiment.yaml"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
RE_PARAM = re.compile(r'\s*([\w][\w \-/+]*?):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')


def load_cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def run_dir(cfg, name):
    d = Path(cfg["experiment_root"]) / name
    if not str(d).upper().startswith("L:"):
        sys.exit(f"run 資料夾必須在 L:：{d}")
    for sub in ("plan", "candidates", "eval", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


# ---- 內嵌生成參數（A1111／Forge infotext）----

def parse_infotext(text):
    """回傳 {prompt, negative, params{...}}；negative 為「Negative prompt: 」標籤之後到參數列之前的原文。"""
    lines = text.strip().split("\n")
    params = {}
    if lines and RE_PARAM.findall(lines[-1]) and "Steps:" in lines[-1]:
        last = lines.pop()
        for k, v in RE_PARAM.findall(last):
            v = v.strip()
            if v.startswith('"') and v.endswith('"'):
                v = json.loads(v)
            params[k.strip()] = v
    body = "\n".join(lines)
    i = body.find("\nNegative prompt: ")
    if i < 0 and body.startswith("Negative prompt: "):
        i = -1
    prompt, negative = (body[:i], body[i + len("\nNegative prompt: "):]) if i >= 0 else (body, "")
    loras = [{"name": n, "weight": float(w)} for n, w in re.findall(r"<lora:([^:>]+):([\d.]+)>", prompt)]
    return {"prompt": prompt, "negative": negative, "params": params, "loras": loras}


def png_infotext(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.info.get("parameters")


# ---- C 槽基準 ----

def scan_tree(root):
    out = {}
    for dp, dns, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                s = os.stat(p)
            except OSError:
                continue
            out[p] = [s.st_size, s.st_mtime_ns]
    return out


def scan_images(dirs):
    out = []
    for d in dirs:
        if os.path.isdir(d):
            out += [str(p) for p in Path(d).rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    return sorted(out)


def do_baseline(cfg, rd, args):
    path = rd / "logs" / "c_drive_baseline.json.gz"
    if path.exists():
        sys.exit(f"{path} 已存在；基準只記錄一次，不覆蓋")
    w = cfg["c_drive_watch"]
    t0 = time.perf_counter()
    tree = scan_tree(w["full_tree"])
    imgs = scan_images(w["image_dirs"])
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"at": now_iso(), "full_tree": w["full_tree"], "files": tree, "image_dirs": w["image_dirs"],
                   "images": imgs}, fh)
    n_img = sum(Path(p).suffix.lower() in IMAGE_EXTS for p in tree)
    print(f"基準：{w['full_tree']} 檔案 {len(tree)}（其中圖片 {n_img}）；ComfyUI 圖片 {len(imgs)}；"
          f"{time.perf_counter() - t0:.0f} 秒 → {path}")


def baseline_path(cfg, rd):
    """本 run 沒有基準時，沿用 bulk.baseline_run（開始前記錄的那一份）。"""
    own = rd / "logs" / "c_drive_baseline.json.gz"
    return own if own.exists() else Path(cfg["experiment_root"]) / cfg["bulk"]["baseline_run"] / "logs" / own.name


def do_c_check(cfg, rd, args):
    bp = baseline_path(cfg, rd)
    print(f"基準：{bp}")
    with gzip.open(bp, "rt", encoding="utf-8") as fh:
        base = json.load(fh)
    w = cfg["c_drive_watch"]
    tree = scan_tree(w["full_tree"])
    imgs = scan_images(w["image_dirs"])
    new_files = sorted(set(tree) - set(base["files"]))
    changed = sorted(p for p in set(tree) & set(base["files"]) if tree[p] != base["files"][p])
    removed = sorted(set(base["files"]) - set(tree))
    new_images = sorted([p for p in new_files if Path(p).suffix.lower() in IMAGE_EXTS] +
                        list(set(imgs) - set(base["images"])))
    out = {"checked_at": now_iso(), "tag": args.tag, "baseline": str(bp), "new_images": new_images,
           "sd_new_files": new_files, "sd_changed_files": changed, "sd_removed_files": removed,
           "ok": not new_images}
    write_json(rd / "logs" / f"c_drive_check_{args.tag}.json", out)
    print(f"C 槽新圖片：{new_images or '無'}")
    print(f"C:\\Stable Diffusion：新增檔案 {len(new_files)}、變動 {len(changed)}、刪除 {len(removed)}"
          + (f"\n  新增：{new_files[:10]}\n  變動：{changed[:10]}" if new_files or changed else ""))
    if new_images:
        sys.exit(1)


# ---- pony_pool 評分 ----

def angle_group(yaw, facing, pc):
    a = abs(yaw)
    if a < pc["front_max_abs_yaw"]:
        return "front"
    side = "left" if facing == "frame-left" else "right"
    return f"three-quarter {side}" if a < pc["profile_min_abs_yaw"] else f"profile {side}"


def score_image(scorer, p, pc, age_flag):
    """一張圖：對 Ref1／Ref2 相似度與 d、yaw／pitch、年齡、模糊、臉部大小、內嵌生成參數、角度組。回傳 (row, embedding)。"""
    sc = scorer.score(p)
    m = sc["face"] or {}
    info = png_infotext(p)
    meta = parse_infotext(info) if info else None
    r = {"image_id": Path(p).stem, "file": str(p), "face": bool(m), "n_faces": sc["n_faces"], "bbox": m.get("bbox"),
         "sim_ref1": sc.get("sim", {}).get("ref1.png"), "sim_ref2": sc.get("sim", {}).get("ref2.png"),
         "sim_canonical": sc.get("sim", {}).get("canonical.png"), "yaw": m.get("yaw"), "pitch": m.get("pitch"),
         "est_age": m.get("age"), "blur": m.get("blur"), "face_size": m.get("face_size"),
         "det_score": m.get("det_score"), "meta": meta}
    if not m:
        r["group"] = "no_face"
        return r, None
    r["d"] = round(r["sim_ref2"] - r["sim_ref1"], 4)
    r["ref2_lean"] = r["d"] > pc["ref2_lean_max_d"]
    r["facing"] = scorer.facing_of(m["yaw"])
    r["group"] = angle_group(m["yaw"], r["facing"], pc)
    lo, hi = age_flag.get("below"), age_flag.get("above")
    r["age_flag"] = ("below" if lo is not None and m["age"] < lo else
                     "above" if hi is not None and m["age"] > hi else None)
    return r, sc["embedding"]


def mark_duplicates(rows, embs, thr):
    """彼此相似度 > thr 的圖連成同一組（union-find）；回傳 (pairs, groups)，並在 rows 標示 duplicate_of_group。"""
    ids = sorted(embs)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            s = float(embs[ids[a]] @ embs[ids[b]])
            if s > thr:
                pairs.append([ids[a], ids[b], round(s, 4)])
                parent[find(ids[a])] = find(ids[b])
    groups = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    dup_groups = [sorted(g) for g in groups.values() if len(g) > 1]
    for g in dup_groups:
        for i in g:
            rows[i]["duplicate_of_group"] = g
    return pairs, dup_groups


def group_summary(rows, key="group"):
    by = {}
    for r in rows.values():
        by.setdefault(r[key], []).append(r)
    out = {}
    for g, rs in sorted(by.items()):
        f = [r for r in rs if r["face"]]
        out[g] = {"n": len(rs), "sim_ref1_mean": round(st.mean(r["sim_ref1"] for r in f), 4) if f else None,
                  "age_mean": round(st.mean(r["est_age"] for r in f), 1) if f else None,
                  "age_min": min((r["est_age"] for r in f), default=None),
                  "age_max": max((r["est_age"] for r in f), default=None),
                  "ref2_lean": sum(r.get("ref2_lean", False) for r in f)}
    return out


def do_pool_score(cfg, rd, args):
    from scoring import FaceScorer
    char, pipe = load("luna")
    pc = cfg["pool"]
    scorer = FaceScorer(char, pipe)
    files = sorted(p for p in Path(cfg["pool_dir"]).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    rows, embs = {}, {}
    for p in files:
        r, emb = score_image(scorer, p, pc, pc["age_flag"])
        rows[p.stem] = r
        if emb is not None:
            embs[p.stem] = emb
        print(f"{p.name}: Ref1 {r['sim_ref1']} Ref2 {r['sim_ref2']} d {r.get('d')} yaw {r['yaw']} pitch {r['pitch']} "
              f"年齡 {r['est_age']} {r['group']}", flush=True)
    pairs, dup_groups = mark_duplicates(rows, embs, pc["duplicate_sim"])
    summary = group_summary(rows)
    front = sorted((r for r in rows.values() if r["group"] == "front"), key=lambda r: -r["sim_ref1"])
    top = [r["image_id"] for r in front[:pc["top_n"]]]
    out = {"scored_at": now_iso(), "pool_dir": cfg["pool_dir"], "n": len(rows), "config": pc, "groups": summary,
           "duplicates": {"pairs": pairs, "groups": dup_groups}, "front_top": top,
           "ref1_bbox": scorer.refs["ref1.png"]["metrics"]["bbox"], "images": rows}
    write_json(rd / "eval" / "pool_scores.json", out)
    write_pool_report(rd, out)
    print(json.dumps({"groups": summary, "duplicate_groups": dup_groups, "front_top": top}, ensure_ascii=False, indent=1))


def write_pool_report(rd, out, name="pool_report.html", title=None, top_title=None, age_flag=None, intro=""):
    e = html.escape
    pc = out["config"]
    age_flag = age_flag or pc["age_flag"]

    def card(r):
        flags = []
        if r.get("age_flag"):
            flags.append(f"年齡{'<' if r['age_flag'] == 'below' else '>'}{age_flag[r['age_flag']]}")
        if r.get("ref2_lean"):
            flags.append("偏 Ref2")
        if r.get("duplicate_of_group"):
            flags.append("重複組 " + "/".join(r["duplicate_of_group"]))
        p = (r.get("meta") or {}).get("params", {})
        return (f"<div class='c'><img src='{Path(r['file']).as_uri()}' width='180'><br><b>{e(r['image_id'])}</b><br>"
                f"Ref1 {r['sim_ref1']}｜Ref2 {r['sim_ref2']}｜d {r.get('d')}<br>yaw {r['yaw']} pitch {r['pitch']}｜"
                f"年齡 {r['est_age']}<br>模糊 {r['blur']}｜臉 {r['face_size']}<br>"
                f"seed {e(str(p.get('Seed')))}｜{e(str(p.get('Steps')))} 步｜CFG {e(str(p.get('CFG scale')))}<br>"
                f"<span class='f'>{e('；'.join(flags))}</span></div>")
    rows = sorted(out["images"].values(), key=lambda r: -(r["sim_ref1"] or -1))
    top = [out["images"][i] for i in out["front_top"]]
    head = "".join(f"<tr><td>{e(g)}</td><td>{s['n']}</td><td>{s['sim_ref1_mean']}</td><td>{s['age_mean']}</td>"
                   f"<td>{s['ref2_lean']}</td></tr>" for g, s in out["groups"].items())
    top_title = top_title or f"正面組（|yaw| &lt; {pc['front_max_abs_yaw']}°）對 Ref1 前 {pc['top_n']} 名"
    sections = [f"<h2>{top_title}（{len(top)} 張）</h2><div class='g'>{''.join(card(r) for r in top)}</div>"]
    for g in out["groups"]:
        rs = [r for r in rows if r["group"] == g]
        sections.append(f"<h2>{e(g)}（{len(rs)} 張）</h2><div class='g'>{''.join(card(r) for r in rs)}</div>")
    title = title or f"pony_pool 評分（{out['n']} 張）"
    age_txt = "、".join(f"{'&lt;' if k == 'below' else '&gt;'} {v}" for k, v in age_flag.items() if v is not None)
    page = f"""<!doctype html><meta charset="utf-8"><title>{e(title)}</title>
<style>body{{font-family:sans-serif;margin:16px}}.g{{display:flex;flex-wrap:wrap;gap:8px}}
.c{{width:190px;font-size:12px}}.f{{color:#c62828}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 8px}}</style>
<h1>{e(title)}</h1><p>{e(out['scored_at'])}；d = 對 Ref2 − 對 Ref1，d &gt; {pc['ref2_lean_max_d']} 標示偏 Ref2；
年齡標示 {age_txt}；重複 = 彼此相似度 &gt; {pc['duplicate_sim']}</p>{intro}
<table><tr><th>角度組</th><th>張數</th><th>對 Ref1 平均</th><th>年齡平均</th><th>偏 Ref2</th></tr>{head}</table>
{''.join(sections)}"""
    (rd / "eval" / name).write_text(page, encoding="utf-8")


def build_blind(cfg, rd, rows, bd, key_path, shuffle_seed, ref1_bbox):
    """臉部裁切盲測頁（只和 Ref1 比）；rows 依 image_id 排序後以 shuffle_seed 打亂。不啟動伺服器。"""
    import m1_blind_page as m1b
    _, pipe = load("luna")
    if key_path.exists():
        sys.exit(f"{bd} 已有盲測頁；為避免覆蓋既有結果，停止")
    rows = sorted(rows, key=lambda r: r["image_id"])
    (bd / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(shuffle_seed)
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    fc = pipe["face_crop"]
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        m1b.face_crop(r["file"], r["bbox"], fc["expand"], fc["size"], bd / "img" / f"{bid}.png")
        key[bid] = {k: r[k] for k in ("image_id", "file", "sim_ref1", "est_age", "d")}
        key[bid]["face_detected"] = True
        items.append({"id": bid, "face": True})
    m1b.face_crop(cfg["reproduce"]["source"], ref1_bbox, fc["expand"], fc["size"], bd / "ref1.png")
    write_json(key_path, {"shuffle_seed": shuffle_seed, "built_at": now_iso(), "order": list(key), "key": key})
    page = m1b.PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", f"m5_pony_{rd.name}_{bd.name}")
    (bd / "index.html").write_text(page, encoding="utf-8")
    return key


def do_pool_blind(cfg, rd, args):
    sc = read_json(rd / "eval" / "pool_scores.json", None)
    if not sc:
        sys.exit("缺少 eval\\pool_scores.json（先執行 pool-score）")
    bd = rd / "eval" / "blind"
    rows = [r for r in sc["images"].values() if r["group"] == "front"]
    key = build_blind(cfg, rd, rows, bd, rd / "eval" / "blind_key.json", cfg["blind"]["shuffle_seed"], sc["ref1_bbox"])
    print(f"盲測頁：{bd / 'index.html'}（正面組 {len(key)} 張；只和 Ref1 比）")


def do_blind_serve(cfg, rd, args):
    import m1_blind_page as m1b
    port, folder = {"pool": (cfg["blind"]["port"], "blind"), "bulk": (cfg["bulk"]["blind"]["port"], "bulk_blind"),
                    "explore": (cfg["bulk"]["explore"]["port"], "explore_blind")}[args.which]
    m1b.serve({"blind": {"server_port": port}}, rd, open_browser=not args.no_browser, folder=rd / "eval" / folder)


# ---- Forge ----

def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sha256_addnet(path):
    """A1111 對 safetensors LoRA 的雜湊：略過標頭，只算張量資料。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n + 8)
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def do_forge_check(cfg, rd, args):
    import subprocess
    fc = cfg["forge"]
    root = Path(fc["root"])
    webui = root / "webui"
    py = root / "system" / "python" / "python.exe"
    out = {"checked_at": now_iso(), "root": str(root)}
    out["kind"] = ("Forge" if (webui / "modules_forge").is_dir() else "A1111" if (webui / "modules").is_dir()
                   else "unknown")
    try:
        out["git_commit"] = subprocess.run(["git", "-C", str(webui), "log", "-1", "--format=%H %cd"],
                                           capture_output=True, text=True).stdout.strip()
    except OSError as e:
        out["git_commit"] = f"git 無法執行：{e}"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([str(py), "-B", "-c", "import sys,torch;print(sys.version.split()[0]);print(torch.__version__);"
                        "print(torch.cuda.is_available())"], capture_output=True, text=True, env=env)
    out["python"] = {"exe": str(py), "ok": r.returncode == 0, "stdout": r.stdout.split(), "stderr": r.stderr[-500:]}
    files = {"checkpoint": webui / "models" / "Stable-diffusion" / fc["checkpoint"]}
    files.update({f"lora:{k}": webui / "models" / "Lora" / v["file"] for k, v in fc["loras"].items()})
    out["files"] = {k: {"path": str(p), "exists": p.exists(), "mib": round(p.stat().st_size / 2**20) if p.exists() else None}
                    for k, p in files.items()}
    out["missing"] = [k for k, v in out["files"].items() if not v["exists"]]
    if not args.skip_hash:
        ck = files["checkpoint"]
        if ck.exists():
            hfull = sha256_full(ck)
            out["files"]["checkpoint"].update({"sha256": hfull, "short": hfull[:10], "expected": fc["model_hash"],
                                               "match": hfull[:10] == fc["model_hash"]})
        for k, v in fc["loras"].items():
            p = files[f"lora:{k}"]
            if p.exists():
                # Forge（sd_forge_lora\network.py）的 LoRA 雜湊：優先用檔案內嵌的 sshs_model_hash，沒有才算 addnet 雜湊
                with open(p, "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    md = json.loads(f.read(n)).get("__metadata__", {})
                h_meta = md.get("sshs_model_hash")
                h_add = sha256_addnet(p)
                used = h_meta or h_add
                out["files"][f"lora:{k}"].update({
                    "sshs_model_hash": h_meta, "addnet_sha256": h_add, "forge_hash_source": "metadata" if h_meta else "addnet",
                    "short": used[:12], "expected": v["hash"], "match": used[:12] == v["hash"],
                    "metadata_matches_content": (h_meta == h_add) if h_meta else None})
    write_json(rd / "eval" / "forge_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def do_forge_prep(cfg, rd, args):
    """forge_data\\：Forge 的 --data-dir（config.json、params.txt、快取都寫在這裡，不寫入 C:\\Stable Diffusion）。
    config.json 從原本的複製；只另外關閉即時預覽（避免下載預覽用模型；不影響生成結果）。"""
    dd = rd / "forge_data"
    dd.mkdir(exist_ok=True)
    src = Path(cfg["forge"]["root"]) / "webui" / "config.json"
    c = json.loads(src.read_text(encoding="utf-8"))
    changed = {"live_previews_enable": False, "show_progress_every_n_steps": -1}
    c.update(changed)
    (dd / "config.json").write_text(json.dumps(c, ensure_ascii=False, indent=4), encoding="utf-8")
    write_json(dd / "prep.json", {"at": now_iso(), "copied_from": str(src), "source_sha256": sha256_full(src),
                                  "changed": changed})
    print(f"forge_data：{dd}（config.json 由 {src} 複製；另設 {changed}）")


def do_preflight(cfg, rd, args):
    import psutil
    from check_vram import query_vram
    pr = cfg["preflight_retry"]
    for attempt in range(pr["retries"] + 1):
        v = query_vram()["free"]
        ram = round(psutil.virtual_memory().available / 2**20)
        ok = v >= cfg["min_free_vram_mib"] and ram >= cfg["min_free_ram_mib"]
        print(f"[{now_iso()}] 第 {attempt + 1} 次檢查：可用 VRAM {v} MiB（需要 ≥ {cfg['min_free_vram_mib']}）、"
              f"可用 RAM {ram} MiB（需要 ≥ {cfg['min_free_ram_mib']}）→ {'通過' if ok else '不足'}", flush=True)
        if ok:
            return
        if attempt < pr["retries"]:
            time.sleep(pr["wait_seconds"])
    sys.exit("VRAM／RAM 重試後仍不足；停止")


def forge_payload(meta, ck):
    p = meta["params"]
    w, h = (int(x) for x in p["Size"].split("x"))
    return {"prompt": meta["prompt"], "negative_prompt": meta["negative"], "seed": int(p["Seed"]),
            "sampler_name": p["Sampler"], "scheduler": p.get("Schedule type", "Automatic"), "steps": int(p["Steps"]),
            "cfg_scale": float(p["CFG scale"]), "width": w, "height": h, "batch_size": 1, "n_iter": 1,
            "override_settings": {"sd_model_checkpoint": Path(ck).stem}, "override_settings_restore_afterwards": False,
            "save_images": False, "send_images": True, "do_not_save_samples": True, "do_not_save_grid": True}


def forge_txt2img(cfg, payload):
    import requests
    from comfy_api import VramSampler
    s = VramSampler(0.5)
    s.start()
    t0 = time.perf_counter()
    try:
        r = requests.post(cfg["forge"]["url"] + "/sdapi/v1/txt2img", json=payload, timeout=cfg["forge"]["timeout"])
        r.raise_for_status()
    finally:
        s.stop()
    js = r.json()
    return js, round(time.perf_counter() - t0, 1), s.peak, s.ram_peak


def do_reproduce(cfg, rd, args):
    import numpy as np
    from PIL import Image
    src = Path(cfg["reproduce"]["source"])
    info = png_infotext(src)
    if not info:
        sys.exit(f"{src} 沒有內嵌參數；請改用 pony_pool 中同 seed 的圖（需 Jacky 確認）")
    meta = parse_infotext(info)
    payload = forge_payload(meta, cfg["forge"]["checkpoint"])
    write_json(rd / "plan" / "reproduce_payload.json", payload)
    seed = payload["seed"]
    out_png = rd / "candidates" / f"repro_ref1_{seed}.png"
    if out_png.exists():
        sys.exit(f"{out_png} 已存在；不覆蓋")
    js, secs, vpeak, rpeak = forge_txt2img(cfg, payload)
    img_bytes = base64.b64decode(js["images"][0].split(",", 1)[-1])
    out_png.write_bytes(img_bytes)
    got_info = json.loads(js["info"]).get("infotexts", [""])[0]
    got = parse_infotext(got_info)
    keys = ("Steps", "Sampler", "Schedule type", "CFG scale", "Seed", "Size", "Model hash", "Model", "Lora hashes",
            "Version")
    param_cmp = {k: {"ref1": meta["params"].get(k), "repro": got["params"].get(k),
                     "same": meta["params"].get(k) == got["params"].get(k)} for k in keys}
    extra = sorted(set(got["params"]) - set(meta["params"]))
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.int16)
    b = np.asarray(Image.open(out_png).convert("RGB")).astype(np.int16)
    pix = {"same_size": a.shape == b.shape}
    if a.shape == b.shape:
        d = np.abs(a - b)
        mse = float((d.astype(np.float64) ** 2).mean())
        pix.update({"identical": bool((d == 0).all()), "mean_abs_diff": round(float(d.mean()), 3),
                    "max_abs_diff": int(d.max()), "share_pixels_diff_gt_8": round(float((d.max(axis=2) > 8).mean()), 4),
                    "psnr_db": round(10 * np.log10(255 ** 2 / mse), 2) if mse > 0 else None})
        heat = np.clip(d.max(axis=2) * 4, 0, 255).astype(np.uint8)
        side = Image.new("RGB", (a.shape[1] * 3, a.shape[0]), "white")
        side.paste(Image.open(src).convert("RGB"), (0, 0))
        side.paste(Image.open(out_png).convert("RGB"), (a.shape[1], 0))
        side.paste(Image.fromarray(heat).convert("RGB"), (a.shape[1] * 2, 0))
        side.save(rd / "eval" / f"reproduce_side_by_side_{seed}.png")
    res = {"at": now_iso(), "source": str(src), "file": str(out_png), "seconds": secs, "vram_peak_mib": vpeak,
           "ram_peak_mib": rpeak, "pixels": pix,
           "params": param_cmp, "repro_extra_params": {k: got["params"][k] for k in extra},
           "prompt_same": got["prompt"] == meta["prompt"], "negative_same": got["negative"] == meta["negative"],
           "side_by_side": str(rd / "eval" / f"reproduce_side_by_side_{seed}.png"), "repro_infotext": got_info}
    write_json(rd / "eval" / "reproduce.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "repro_infotext"}, ensure_ascii=False, indent=1))


def do_reproduce_score(cfg, rd, args):
    """（qc 環境）重現圖的 ArcFace：對 Ref1／Ref2 相似度、yaw／pitch、年齡 → 寫回 eval\\reproduce.json。"""
    from scoring import FaceScorer
    res = read_json(rd / "eval" / "reproduce.json", None)
    if not res:
        sys.exit("缺少 eval\\reproduce.json（先執行 reproduce）")
    char, pipe = load("luna")
    scorer = FaceScorer(char, pipe)
    sc = scorer.score(res["file"])
    m = sc["face"] or {}
    r1 = scorer.refs["ref1.png"]["metrics"]
    res["face"] = {"sim_ref1": sc.get("sim", {}).get("ref1.png"), "sim_ref2": sc.get("sim", {}).get("ref2.png"),
                   "yaw": m.get("yaw"), "pitch": m.get("pitch"), "est_age": m.get("age"),
                   "ref1": {"yaw": r1.get("yaw"), "pitch": r1.get("pitch"), "est_age": r1.get("age")}}
    write_json(rd / "eval" / "reproduce.json", res)
    print(json.dumps(res["face"], ensure_ascii=False, indent=1))


# ---- 第二段：大量生成與篩選 ----

def bulk_plan(cfg):
    """固定的生成清單：random.Random(rng_seed).sample 的 seed，前 counts.front 個給正面、其後 counts.side 個給側臉。"""
    pr = yaml.safe_load((APP_DIR / cfg["bulk"]["prompts"]).read_text(encoding="utf-8"))
    if pr.get("status") != "approved":
        sys.exit(f"{cfg['bulk']['prompts']} 的 status 不是 approved")
    sd = pr["params"]["seeds"]
    n = {k: pr["counts"][k] for k in ("front", "side")}
    if n["front"] + n["side"] != sd["count"]:
        sys.exit("counts 與 seeds.count 不一致")
    seeds = random.Random(sd["rng_seed"]).sample(range(sd["range"][0], sd["range"][1] + 1), sd["count"])
    items = [{"id": f"front_{i:03d}", "kind": "front", "seed": s} for i, s in enumerate(seeds[:n["front"]])]
    items += [{"id": f"side_{i:03d}", "kind": "side", "seed": s} for i, s in enumerate(seeds[n["front"]:])]
    return pr, items


def do_bulk_gen(cfg, rd, args):
    """（comfy 環境）經 Forge API 依序生成；save_images: false，圖片由本程式存到 candidates\\<id>_<seed>.png。
    已存在的跳過（可中斷續跑）；每張一行寫到 logs\\bulk_gen.jsonl。第 1 張檢查模型與 LoRA 雜湊，不符就停止。"""
    pr, items = bulk_plan(cfg)
    plan_path = rd / "plan" / "bulk_plan.json"
    old = read_json(plan_path, None)
    if old and old["items"] != items:
        sys.exit(f"{plan_path} 與目前設定產生的清單不同；停止")
    write_json(plan_path, {"created_at": (old or {}).get("created_at", now_iso()), "prompts_file": cfg["bulk"]["prompts"],
                           "prompts": pr, "items": items})
    fc, pp = cfg["forge"], pr["params"]
    expect_lora = ", ".join(f"{k}: {v['hash']}" for k, v in fc["loras"].items())
    log = rd / "logs" / "bulk_gen.jsonl"
    todo = [it for it in items if not (rd / "candidates" / f"{it['id']}_{it['seed']}.png").exists()]
    print(f"清單 {len(items)} 張；待生成 {len(todo)} 張", flush=True)
    checked = False
    for k, it in enumerate(todo):
        payload = {"prompt": pr[it["kind"]]["prompt"], "negative_prompt": pr[it["kind"]]["negative"], "seed": it["seed"],
                   "sampler_name": pp["sampler_name"], "scheduler": pp["scheduler"], "steps": pp["steps"],
                   "cfg_scale": pp["cfg_scale"], "width": pp["width"], "height": pp["height"], "batch_size": 1,
                   "n_iter": 1, "override_settings": {"sd_model_checkpoint": Path(fc["checkpoint"]).stem},
                   "override_settings_restore_afterwards": False, "save_images": False, "send_images": True,
                   "do_not_save_samples": True, "do_not_save_grid": True}
        js, secs, vpeak, rpeak = forge_txt2img(cfg, payload)
        info = json.loads(js["info"]).get("infotexts", [""])[0]
        got = parse_infotext(info)["params"]
        if not checked:
            want = {"Model hash": fc["model_hash"], "Lora hashes": expect_lora, "Seed": str(it["seed"]),
                    "Steps": str(pp["steps"])}
            bad = {k2: [got.get(k2), v] for k2, v in want.items() if got.get(k2) != v}
            if bad:
                sys.exit(f"第 1 張的參數與設定不符（實際、預期）：{bad}；停止")
            checked = True
        out_png = rd / "candidates" / f"{it['id']}_{it['seed']}.png"
        out_png.write_bytes(base64.b64decode(js["images"][0].split(",", 1)[-1]))
        rec = {"at": now_iso(), **it, "file": str(out_png), "seconds": secs, "vram_peak_mib": vpeak,
               "ram_peak_mib": rpeak, "infotext": info}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{k + 1}/{len(todo)}] {it['id']} seed {it['seed']}：{secs} 秒，VRAM 峰值 {vpeak}、RAM 峰值 {rpeak} MiB",
              flush=True)


def do_bulk_score(cfg, rd, args):
    """（qc 環境）全部評分（同 pool-score）、重複、依 bulk.select 篩選正面候選 → eval\\bulk_scores.json、bulk_report.html。"""
    from scoring import FaceScorer
    plan = read_json(rd / "plan" / "bulk_plan.json", None)
    if not plan:
        sys.exit("缺少 plan\\bulk_plan.json")
    char, pipe = load("luna")
    pc, sel = cfg["pool"], cfg["bulk"]["select"]
    age_flag = {"below": None, "above": sel["age_mark_above"]}
    scorer = FaceScorer(char, pipe)
    rows, embs, missing = {}, {}, []
    for it in plan["items"]:
        p = rd / "candidates" / f"{it['id']}_{it['seed']}.png"
        if not p.exists():
            missing.append(it["id"])
            continue
        r, emb = score_image(scorer, p, pc, age_flag)
        r.update({"kind": it["kind"], "seed": it["seed"]})
        r["meta"] = None if r["meta"] is None else {k: r["meta"][k] for k in ("params", "loras")}
        rows[r["image_id"]] = r
        if emb is not None:
            embs[r["image_id"]] = emb
        print(f"{p.name}: Ref1 {r['sim_ref1']} d {r.get('d')} yaw {r['yaw']} 年齡 {r['est_age']} {r['group']}", flush=True)
    pairs, dup_groups = mark_duplicates(rows, embs, pc["duplicate_sim"])
    face = [r for r in rows.values() if r["face"]]
    yaw_ok = [r for r in face if abs(r["yaw"]) < sel["max_abs_yaw"]]
    passed = sorted((r for r in yaw_ok if r["d"] <= sel["max_d"]), key=lambda r: -r["sim_ref1"])
    picked = [r["image_id"] for r in passed[:sel["top_n"]]]
    for i, r in enumerate(passed[:sel["top_n"]]):
        r["select_rank"] = i + 1
    funnel = {"generated": len(rows), "missing": missing, "no_face": len(rows) - len(face), "face": len(face),
              "yaw_ok": len(yaw_ok), "removed_by_yaw": len(face) - len(yaw_ok),
              "removed_by_d": len(yaw_ok) - len(passed), "passed": len(passed), "picked": len(picked),
              "yaw_ok_by_kind": {k: sum(r["kind"] == k for r in yaw_ok) for k in ("front", "side")}}
    pk = [rows[i] for i in picked]
    out = {"scored_at": now_iso(), "n": len(rows), "config": pc, "select": sel, "funnel": funnel,
           "groups": group_summary(rows), "by_kind": group_summary(rows, "kind"),
           "picked_summary": {"n": len(pk),
                              "sim_ref1_min": min((r["sim_ref1"] for r in pk), default=None),
                              "sim_ref1_max": max((r["sim_ref1"] for r in pk), default=None),
                              "age_mean": round(st.mean(r["est_age"] for r in pk), 1) if pk else None,
                              "age_gt_mark": sum(r["est_age"] > sel["age_mark_above"] for r in pk),
                              "duplicates": sum(bool(r.get("duplicate_of_group")) for r in pk)},
           "duplicates": {"pairs": pairs, "groups": dup_groups}, "front_top": picked,
           "ref1_bbox": scorer.refs["ref1.png"]["metrics"]["bbox"], "images": rows}
    write_json(rd / "eval" / "bulk_scores.json", out)
    intro = (f"<p>篩選（設定檔 bulk.select，開跑前寫定）：|yaw| &lt; {sel['max_abs_yaw']}°、d ≤ {sel['max_d']}，"
             f"依對 Ref1 取前 {sel['top_n']}。有臉 {funnel['face']}；|yaw| 淘汰 {funnel['removed_by_yaw']}；"
             f"d 淘汰 {funnel['removed_by_d']}；符合 {funnel['passed']}；列出 {funnel['picked']}</p>")
    write_pool_report(rd, out, name="bulk_report.html", title=f"m5_pony 大量生成評分（{len(rows)} 張）",
                      top_title="正面候選", age_flag=age_flag, intro=intro)
    print(json.dumps({k: out[k] for k in ("funnel", "groups", "by_kind", "picked_summary")}, ensure_ascii=False,
                     indent=1))
    print(f"重複組：{dup_groups}")


def do_bulk_blind(cfg, rd, args):
    sc = read_json(rd / "eval" / "bulk_scores.json", None)
    if not sc:
        sys.exit("缺少 eval\\bulk_scores.json（先執行 bulk-score）")
    bd = rd / "eval" / "bulk_blind"
    rows = [sc["images"][i] for i in sc["front_top"]]
    key = build_blind(cfg, rd, rows, bd, rd / "eval" / "bulk_blind_key.json", cfg["bulk"]["blind"]["shuffle_seed"],
                      sc["ref1_bbox"])
    print(f"盲測頁：{bd / 'index.html'}（正面候選 {len(key)} 張；只和 Ref1 比；不含 pool 的圖）")


def do_explore_blind(cfg, rd, args):
    """探索性盲測（bulk.explore；只用於校正）：|yaw| < max_abs_yaw、不管 d，排除正面候選，依對 Ref1 取前 top_n。"""
    sc = read_json(rd / "eval" / "bulk_scores.json", None)
    if not sc:
        sys.exit("缺少 eval\\bulk_scores.json（先執行 bulk-score）")
    ex = cfg["bulk"]["explore"]
    skip = set(sc["front_top"]) if ex["exclude_front_top"] else set()
    rows = sorted((r for r in sc["images"].values()
                   if r["face"] and abs(r["yaw"]) < ex["max_abs_yaw"] and r["image_id"] not in skip),
                  key=lambda r: (-r["sim_ref1"], r["image_id"]))[:ex["top_n"]]
    bd = rd / "eval" / "explore_blind"
    key = build_blind(cfg, rd, rows, bd, rd / "eval" / "explore_blind_key.json", ex["shuffle_seed"], sc["ref1_bbox"])
    print(f"盲測頁：{bd / 'index.html'}（{len(key)} 張；只和 Ref1 比；不含 pool 的圖）")
    for r in rows:
        print(f"  {r['image_id']}: Ref1 {r['sim_ref1']} d {r['d']} yaw {r['yaw']} 年齡 {r['est_age']} {r['kind']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "c-check", "pool-score", "pool-blind", "blind-serve", "forge-check",
                                     "forge-prep", "preflight", "reproduce", "reproduce-score", "bulk-gen", "bulk-score",
                                     "bulk-blind", "explore-blind"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="final", help="c-check 的標記")
    ap.add_argument("--skip-hash", action="store_true", help="forge-check 不計算雜湊")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--which", choices=["pool", "bulk", "explore"], default="pool", help="blind-serve 的盲測頁")
    args = ap.parse_args()
    cfg = load_cfg()
    rd = run_dir(cfg, args.run)
    {"baseline": do_baseline, "c-check": do_c_check, "pool-score": do_pool_score, "pool-blind": do_pool_blind,
     "blind-serve": do_blind_serve, "forge-check": do_forge_check, "forge-prep": do_forge_prep,
     "preflight": do_preflight, "reproduce": do_reproduce, "reproduce-score": do_reproduce_score,
     "bulk-gen": do_bulk_gen, "bulk-score": do_bulk_score, "bulk-blind": do_bulk_blind,
     "explore-blind": do_explore_blind}[args.mode](cfg, rd, args)


if __name__ == "__main__":
    main()
