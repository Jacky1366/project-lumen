"""臉部重新設計實驗 階段 A（issue #13；設定 configs\\face_design\\a.yaml；prompt 全文 experiments\\face_design\\prompts.md）。

外部圖片模型設計臉：gpt-image（OpenAI）、Nano Banana Pro（Google）、Seedream（WaveSpeed）各 15 張
（Prompt A 掛 Ref1：三種眼神各 4 張；Prompt B 不掛圖：三種眼睛各 1 張）。冒煙在 smoke_run（舊版 prompt），不進審核場。
資料：L:\\LumenData\\experiments\\face_design\\<run>\\（plan.json、candidates\\、calls.jsonl、scores.json、crops\\）。

    keys          只回報金鑰「有／沒有」（不印出值）
    plan          依 prompts.md 與配額產生 45 題 → plan.json（已存在且內容不同就停止）
    estimate      重新估算：已花費（root 底下所有 run）＋還沒完成的題目 × 每張預估，對照上限
    generate      --tool gpt|nano|seedream（--only <id>）。送出前檢查總預算（所有 run 合計，含冒煙）；
                  每張最多送 max_attempts 次（429 且 quota limit 0 不算）；calls.jsonl 只新增
    score         （CPU）InsightFace：臉框、臉部裁切大小、yaw／pitch、年齡、Ref1 相似度（只記錄）→ scores.json
                  --run 指定其他 run（例如冒煙）
    import        冒煙 run 與正式 run 都匯入 lumen.db（generator＝模型名；params 標外部生成、實驗、商用僅實驗；
                  冒煙圖標 smoke，fd_G_A_01 另標「Jacky 冒煙時看好的圖」）；正式圖做臉部裁切（×1.35、512 px）
    build-review  審核場「這是不是 Jacky 心中的 Luna？」：只放正式 run、不放錨點、10% 重複、亂數排序；不顯示工具與 prompt

金鑰只從環境變數讀（目前程序，沒有再讀 Windows 使用者環境變數），不寫檔、不印出。
用法：C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\face_design.py generate --tool gpt --smoke
"""
import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, SCRIPTS_DIR, load, now_iso, sha256  # noqa: E402
sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import append_jsonl, images_on_c_drive, read_json, read_jsonl, write_json  # noqa: E402
sys.path.append(str(APP_DIR))
from lumen.db import load_config, pixel_sha  # noqa: E402

CONFIG = APP_DIR / "configs" / "face_design" / "a.yaml"
TOOL_KEY = {"gpt": "G", "nano": "N", "seedream": "S"}


def cfg_load():
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dir(cfg, run=None):
    return Path(load_config()["data_root"]) / cfg["root"] / (run or cfg["run"])


def get_key(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0] or None
    except OSError:
        return None


def read_prompts(cfg):
    """prompts.md：「## Prompt A」「## Prompt B」「### G1..G3」「### E1..E3」下面的第一個 ```text 區塊。"""
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^#{2,3} (Prompt A|Prompt B|[EG]\d)\s*$(.*?)^```text\n(.*?)^```", text, re.M | re.S):
        out[m.group(1)] = m.group(3).strip()
    need = {"Prompt A", "Prompt B", "G1", "G2", "G3", "E1", "E2", "E3"}
    if set(out) != need or "{EYES}" not in out["Prompt B"] or "{GAZE}" not in out["Prompt A"]:
        sys.exit(f"prompts.md 解析失敗：找到 {sorted(out)}")
    return out


def ref1_path():
    char, _ = load("luna")
    return Path(char["references"]["dir"]) / "ref1.png"


# ---------------------------------------------------------------- plan
def do_plan(cfg, args):
    p = read_prompts(cfg)
    q = cfg["quota"]
    od = run_dir(cfg)
    items = []
    for tool in cfg["tools"]:
        variants = [("A", g) for g in ("G1", "G2", "G3") for _ in range(q["A_per_gaze"])] + \
                   [("B", e) for e in ("E1", "E2", "E3") for _ in range(q["B_per_eye"])]
        n = {}
        for pv, var in variants:
            n[var] = n.get(var, 0) + 1
            iid = f"fd2_{TOOL_KEY[tool]}_{pv}_{var}_{n[var]:02d}"
            text = p["Prompt A"].replace("{GAZE}", p[var]) if pv == "A" else p["Prompt B"].replace("{EYES}", p[var])
            items.append({"image_id": iid, "tool": tool, "prompt_variant": pv, "variant": var,
                          "gaze": var if pv == "A" else None, "eyes": var if pv == "B" else None,
                          "reference": "ref1.png" if pv == "A" else None, "text": text, "smoke": False})
    out = {"prepared_at": now_iso(), "config": str(CONFIG.relative_to(APP_DIR)), "prompts": cfg["prompts"],
           "prompts_sha256": sha256(APP_DIR / cfg["prompts"]), "items": items}
    old = read_json(od / "plan.json", None)
    key = lambda i: (i["image_id"], i["tool"], i["text"], i["reference"], i["smoke"])
    if old:
        ok, nk = [key(i) for i in old["items"]], [key(i) for i in items]
        if ok == nk:
            print("plan.json 已存在且相同")
            return
        if set(ok) - set(nk):
            sys.exit(f"既有 {od / 'plan.json'} 有題目被改或刪；不覆寫，停止")
        # 只新增題目（例如加入新工具）：舊版另存，既有題目原封不動
        rev = old.get("revision", 0) + 1
        prev = od / f"plan_rev{rev - 1}.json"
        if prev.exists():
            sys.exit(f"{prev} 已存在；不覆寫，停止")
        write_json(prev, old)
        out["revision"], out["previous"] = rev, prev.name
        print(f"plan 改版 {rev}：新增 {len(nk) - len(ok)} 題；舊版存為 {prev.name}")
    (od / "candidates").mkdir(parents=True, exist_ok=True)
    write_json(od / "plan.json", out)
    print(f"plan：{len(items)} 題 → {od / 'plan.json'}")


# ---------------------------------------------------------------- generate
def spent(calls):
    return round(sum(c.get("cost_usd") or 0 for c in calls), 6)


def all_calls(cfg):
    """root 底下所有 run 的 calls.jsonl（預算含冒煙）。"""
    root = Path(load_config()["data_root"]) / cfg["root"]
    return [c for f in sorted(root.glob("*/calls.jsonl")) for c in read_jsonl(f)]


def do_estimate(cfg, args):
    calls = all_calls(cfg)
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    done = {c["image_id"] for c in calls if c["status"] == "ok"}
    tot = spent(calls)
    print(f"已花費（所有 run）：${tot:.4f}")
    rest = 0.0
    for tool in cfg["tools"]:
        todo = [i for i in plan["items"] if i["tool"] == tool and i["image_id"] not in done]
        u = unit_est(cfg, tool, calls)
        rest += len(todo) * u
        print(f"{tool}：剩 {len(todo)} 張 × ${u:.4f} = ${len(todo) * u:.2f}")
    print(f"預估總額 ${tot + rest:.2f}／上限 ${cfg['budget_usd']}：{'通過' if tot + rest <= cfg['budget_usd'] else '超過，停止'}")
    if tot + rest > cfg["budget_usd"]:
        sys.exit(1)


def quota_zero(c):
    return c.get("http_status") == 429 and "limit: 0" in json.dumps(c.get("error"), ensure_ascii=False)


def unit_est(cfg, tool, calls):
    m = [c["cost_usd"] for c in calls if c["tool"] == tool and c.get("cost_usd")]
    return max(m + [cfg["tools"][tool]["estimate_usd"]])


def ext_of(b):
    return "png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ("jpg" if b[:2] == b"\xff\xd8" else ("webp" if b[8:12] == b"WEBP" else "bin"))


def call_gpt(t, it, key):
    params = {"model": t["model"], "prompt": it["text"], "size": t["size"], "quality": t["quality"],
              "output_format": t["output_format"], "n": "1"}
    hdr = {"Authorization": f"Bearer {key}"}
    if it["reference"] or it.get("input_file"):
        src = Path(it["input_file"]) if it.get("input_file") else ref1_path()   # 階段 A2：輸入圖＝原圖本身；兩者都唯讀
        with open(src, "rb") as fh:
            r = requests.post(t["url_edit"], headers=hdr, data=params, files={"image": (src.name, fh, "image/png")}, timeout=600)
        endpoint = t["url_edit"]
    else:
        body = dict(params, n=1)
        r = requests.post(t["url_gen"], headers=hdr, json=body, timeout=600)
        endpoint = t["url_gen"]
    rec = {"endpoint": endpoint, "params": params, "http_status": r.status_code,
           "request_id": r.headers.get("x-request-id")}
    try:
        body = r.json()
    except ValueError:
        return dict(rec, status="error", error=r.text[:2000]), None, 0.0
    if r.status_code != 200:
        return dict(rec, status="rejected" if r.status_code in (400, 403) else "error", error=body.get("error", body)), None, 0.0
    data = body.get("data") or []
    u = body.get("usage") or {}
    det, od = u.get("input_tokens_details") or {}, u.get("output_tokens_details") or {}
    pr = t["price_per_1m"]
    usd = (det.get("text_tokens", 0) * pr["text_in"] + det.get("image_tokens", 0) * pr["image_in"]
           + od.get("image_tokens", u.get("output_tokens", 0)) * pr["image_out"]) / 1e6
    rec["usage"] = u
    rec["cost_basis"] = "usage tokens × developers.openai.com 價目（2026-11-28）"
    b64 = data[0].get("b64_json") if data else None
    return dict(rec, status="ok" if b64 else "error", **({} if b64 else {"error": "回應沒有 b64_json"})), \
        (base64.b64decode(b64) if b64 else None), usd


def call_nano(t, it, key):
    parts = [{"text": it["text"]}]
    if it["reference"]:
        parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(ref1_path().read_bytes()).decode()}})
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"],
                                 "imageConfig": {"aspectRatio": t["aspect_ratio"], "imageSize": t["image_size"]}}}
    r = requests.post(t["url"], headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=600)
    rec = {"endpoint": t["url"], "params": {"model": t["model"], **body["generationConfig"]}, "http_status": r.status_code}
    try:
        res = r.json()
    except ValueError:
        return dict(rec, status="error", error=r.text[:2000]), None, 0.0
    if r.status_code != 200:
        return dict(rec, status="rejected" if r.status_code in (400, 403) else "error", error=res.get("error", res)), None, 0.0
    u = res.get("usageMetadata") or {}
    pr = t["price_per_1m"]
    out_tok = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
    usd = (u.get("promptTokenCount", 0) * pr["in"] + out_tok * pr["image_out"]) / 1e6
    rec.update({"usage": u, "response_id": res.get("responseId"), "model_version": res.get("modelVersion"),
                "cost_basis": "usageMetadata tokens × aistudio.google.com 價目（2026-11-28；思考 token 以圖片輸出價計，偏高估）"})
    img = None
    for c in res.get("candidates") or []:
        for p in (c.get("content") or {}).get("parts") or []:
            d = p.get("inlineData") or p.get("inline_data")
            if d and d.get("data"):
                img = base64.b64decode(d["data"])
        rec["finish_reason"] = c.get("finishReason")
    return dict(rec, status="ok" if img else "error", **({} if img else {"error": "回應沒有圖片"})), img, usd


def ws_balance(t, key):
    r = requests.get(f"{t['base']}/balance", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return float(r.json()["data"]["balance"])


def call_seedream(t, it, key):
    """WaveSpeed：送出 → 輪詢結果 → 下載。費用 = 送出前後餘額差（同 web_edit_api）。"""
    H = {"Authorization": f"Bearer {key}"}
    params = {"prompt": it["text"], "aspect_ratio": t["aspect_ratio"], "resolution": t["resolution"],
              "output_format": t["output_format"]}
    path = t["model_path_edit"] if it["reference"] else t["model_path"]
    rec = {"endpoint": f"{t['base']}/{path}", "params": dict(params)}
    t0 = time.perf_counter()
    bal0 = ws_balance(t, key)
    if bal0 < t["estimate_usd"]:
        return dict(rec, status="error", error=f"WaveSpeed 餘額 ${bal0:.4f} 不足一張；不儲值，請 Jacky 決定"), None, 0.0
    if it["reference"]:
        b = ref1_path().read_bytes()   # 唯讀
        up = requests.post(f"{t['base']}/media/uploads", headers=H, timeout=60,
                           json={"filename": "ref1.png", "size": len(b), "content_type": "image/png"})
        up.raise_for_status()
        ud = up.json()["data"]
        requests.put(ud["upload"]["url"], data=b, headers=ud["upload"].get("headers") or {}, timeout=120).raise_for_status()
        params["images"] = [ud["download_url"]]
        rec["params"]["images"] = ["<uploaded ref1.png>"]
    r = requests.post(rec["endpoint"], headers=H, json=params, timeout=60)
    rec["http_status"] = r.status_code
    body = r.json()
    if r.status_code != 200:
        return dict(rec, status="rejected" if r.status_code in (400, 403) else "error", error=body), None, 0.0
    task = body["data"]
    rec["task_id"] = task["id"]
    res = None
    while time.perf_counter() - t0 < t["timeout_seconds"]:
        time.sleep(t["poll_seconds"])
        g = requests.get(f"{t['base']}/predictions/{task['id']}/result", headers=H, timeout=60)
        g.raise_for_status()
        res = g.json()["data"]
        if res.get("status") in ("completed", "failed", "cancelled", "timeout", "deleted"):
            break
    time.sleep(5)   # 讓扣款入帳後再查餘額
    bal1 = ws_balance(t, key)
    usd = max(0.0, bal0 - bal1)
    rec.update({"response": {k: v for k, v in (res or {}).items() if k != "outputs"}, "balance_before": bal0,
                "balance_after": bal1, "cost_basis": "WaveSpeed 餘額差（前後）", "doc_price_usd": t["doc_price_usd"]})
    if not res or res.get("status") != "completed" or not res.get("outputs"):
        return dict(rec, status="rejected" if res and res.get("status") == "failed" else "error",
                    error=(res or {}).get("error") or f"狀態 {(res or {}).get('status')}"), None, usd
    o = requests.get(res["outputs"][0], timeout=120)
    o.raise_for_status()
    return dict(rec, status="ok"), o.content, usd


CALLS = {"gpt": call_gpt, "nano": call_nano, "seedream": call_seedream}


def do_generate(cfg, args):
    t = cfg["tools"][args.tool]
    key = get_key(t["key_env"])
    if not key:
        sys.exit(f"{t['key_env']}：沒有；停止")
    od = run_dir(cfg)
    plan = read_json(od / "plan.json", None) or sys.exit("缺少 plan.json（先 plan）")
    calls = all_calls(cfg)   # 預算與嘗試次數都看所有 run（image_id 不重複）
    items = [i for i in plan["items"] if i["tool"] == args.tool]
    if args.only:
        items = [i for i in items if i["image_id"] == args.only]
    before_c = images_on_c_drive()
    for it in items:
        # 429 且 quota limit 0（付費方案還沒生效）不算嘗試次數（Jacky 2026-11-28）
        mine = [c for c in calls if c["image_id"] == it["image_id"] and not quota_zero(c)]
        if any(c["status"] == "ok" for c in mine):
            continue
        if len(mine) >= cfg["max_attempts"]:
            print(f"{it['image_id']}：已送 {len(mine)} 次都失敗，不再送")
            continue
        unit, tot = unit_est(cfg, args.tool, calls), spent(calls)
        if tot + unit > cfg["budget_usd"]:
            print(f"預算：已花 ${tot:.4f}＋這張約 ${unit:.3f} > ${cfg['budget_usd']}，停止")
            break
        t0 = time.perf_counter()
        try:
            rec, img, usd = CALLS[args.tool](t, it, key)
        except (requests.RequestException, KeyError, ValueError) as e:
            rec, img, usd = {"status": "error", "error": f"{type(e).__name__}: {e}"}, None, 0.0
        rec = {"image_id": it["image_id"], "tool": args.tool, "model": t["model"], "attempt": len(mine) + 1,
               "started_at": now_iso(), "seconds": round(time.perf_counter() - t0, 1), **rec, "cost_usd": round(usd, 6)}
        if img:
            dest = od / "candidates" / f"{it['image_id']}.{ext_of(img)}"
            if dest.exists():
                sys.exit(f"{dest} 已存在；不覆寫，停止")
            dest.write_bytes(img)
            psha, w, h = pixel_sha(dest)
            rec.update({"file": str(dest), "width": w, "height": h, "pixel_sha": psha, "file_sha256": sha256(dest)})
        append_jsonl(od / "calls.jsonl", rec)
        calls.append(rec)
        print(f"{it['image_id']}：{rec['status']} {rec['seconds']}s ${usd:.4f}"
              + (f" {rec.get('width')}×{rec.get('height')}" if img else f" {str(rec.get('error'))[:300]}"), flush=True)
    new_c = sorted(set(images_on_c_drive()) - set(before_c))
    print(f"累計花費 ${spent(calls):.4f}／上限 ${cfg['budget_usd']}；C 槽新圖片：{new_c or '無'}")


# ---------------------------------------------------------------- score
def do_score(cfg, args):
    from scoring import FaceScorer
    char, pipe = load("luna")
    od = run_dir(cfg, args.run)
    calls = [c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"]
    scores = read_json(od / "scores.json", {"images": {}})
    scorer = None
    ex = cfg["measure"]["crop_expand"]
    for c in calls:
        if c["image_id"] in scores["images"]:
            continue
        scorer = scorer or FaceScorer(char, pipe)
        sc = scorer.score(c["file"])
        m = sc["face"] or {}
        bb = m.get("bbox")
        crop = round(max(bb[2] - bb[0], bb[3] - bb[1]) * (1 + ex)) if bb else None
        row = {"image_id": c["image_id"], "tool": c["tool"], "file": c["file"], "width": c["width"], "height": c["height"],
               "n_faces": sc["n_faces"], "bbox": bb, "crop_px": crop, "crop_ok": bool(crop and crop >= cfg["measure"]["crop_min_px"]),
               "yaw": m.get("yaw"), "pitch": m.get("pitch"), "est_age": m.get("age"),
               "sim_ref1": (sc.get("sim") or {}).get("ref1.png")}
        scores["images"][c["image_id"]] = row
        print(json.dumps(row, ensure_ascii=False))
    scores["scored_at"] = now_iso()
    write_json(od / "scores.json", scores)


def do_keys(cfg, args):
    for t in cfg["tools"].values():
        print(f"{t['key_env']}：{'有' if get_key(t['key_env']) else '沒有'}")


# ---------------------------------------------------------------- 素材庫與審核
SCORE_TOOL = "InsightFace buffalo_l（CPU）"


def snapshot_db(tag):
    import sqlite3
    from contextlib import closing
    dbc = load_config()
    src, out = Path(dbc["db_path"]), Path(dbc["snapshot_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"lumen_{time.strftime('%Y%m%d_%H%M%S')}_before_{tag}.db"
    with closing(sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)) as s, closing(sqlite3.connect(dst)) as d:
        s.backup(d)
    print(f"資料庫備份：{dst}")


def make_crop(cfg, src, bbox, dest):
    from PIL import Image
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + cfg["measure"]["crop_expand"]) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    with open(src, "rb") as fh:
        img = Image.open(fh).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.crop(box).resize((cfg["measure"]["crop_size"],) * 2, Image.LANCZOS).save(dest)


def do_import(cfg, args):
    from lumen.db import connect, rel
    root = Path(load_config()["data_root"])
    con = connect(load_config()["db_path"])
    have = {r[0] for r in con.execute("SELECT sha FROM images")}
    have_files = {r[0] for r in con.execute("SELECT path FROM image_files")}
    rows = []
    for run, smoke in ((cfg["smoke_run"], True), (cfg["run"], False)):
        od = run_dir(cfg, run)
        plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
        calls = {c["image_id"]: c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"}
        scores = read_json(od / "scores.json", {"images": {}})["images"]
        missing = [k for k in calls if k not in scores]
        if missing:
            sys.exit(f"{run}：{missing} 還沒量測（先 score --run {run}）")
        rows += [(od, run, smoke, plan[k], calls[k], scores[k]) for k in calls]
    todo = [r for r in rows if r[4]["pixel_sha"] not in have]
    crops = [r for r in rows if not r[2] and r[5]["bbox"]]
    crop_todo = [r for r in crops if rel(r[0] / "crops" / f"{r[3]['image_id']}.png", root) not in have_files]
    print(f"匯入：{len(rows)} 張，資料庫還沒有 {len(todo)} 張；要做的臉部裁切 {len(crop_todo)} 張", flush=True)
    if not todo and not crop_todo:
        return
    snapshot_db("face_design_import")
    now = now_iso()
    for od, run, smoke, p, c, s in todo:
        t = cfg["tools"][c["tool"]]
        params = {"experiment": "#13 face_design", "external_generated": True, "commercial": "experiment_only",
                  "tool": t["name"], "model": c["model"], "endpoint": c.get("endpoint"), "request": c.get("params"),
                  "prompt_variant": p["prompt_variant"], "variant": p.get("variant") or p.get("eyes"),
                  "reference": p["reference"], "image_id": p["image_id"], "smoke": smoke, "cost_usd": c.get("cost_usd"),
                  "request_id": c.get("request_id") or c.get("response_id") or c.get("task_id")}
        if p["image_id"] == cfg.get("favorite"):
            params["jacky_note"] = "Jacky 冒煙時看好的圖"
        path = rel(c["file"], root)
        con.execute("""INSERT OR IGNORE INTO images (sha, width, height, path, generator, lora, checkpoint, prompt, seed, params,
                       source_run, edited, provenance, imported_at) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL, ?, ?, 0, ?, ?)""",
                    (c["pixel_sha"], c["width"], c["height"], path, t["generator"], p["text"],
                     json.dumps(params, ensure_ascii=False), rel(od, root), rel(od / "calls.jsonl", root), now))
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'original', ?, 'pixels', ?)""", (path, c["pixel_sha"], Path(c["file"]).stat().st_size, now))
        bb = s["bbox"]
        ms = [("est_age", None, s["est_age"]), ("head_yaw", None, s["yaw"]), ("head_pitch", None, s["pitch"]),
              ("face_bbox_long", None, max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None), ("similarity", "ref1.png", s["sim_ref1"])]
        for metric, ref, v in ms:
            if v is not None:
                con.execute("""INSERT OR IGNORE INTO measurements (image_sha, metric, value, tool, tool_version, reference, source,
                               measured_at, imported_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                            (c["pixel_sha"], metric, v, SCORE_TOOL, ref, rel(od / "scores.json", root), now, now))
    for od, run, smoke, p, c, s in crop_todo:
        dest = od / "crops" / f"{p['image_id']}.png"
        if not dest.exists():
            make_crop(cfg, c["file"], s["bbox"], dest)
        con.execute("""INSERT OR IGNORE INTO image_files (path, image_sha, role, size, link, imported_at)
                       VALUES (?, ?, 'crop', ?, 'face_design.py', ?)""", (rel(dest, root), c["pixel_sha"], dest.stat().st_size, now))
    con.commit()
    print(f"已匯入 {len(todo)} 張、臉部裁切 {len(crop_todo)} 張")


def do_build_review(cfg, args):
    from lumen.db import connect, init_schema, rel
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    root = Path(load_config()["data_root"])
    od = run_dir(cfg)
    con = connect(load_config()["db_path"])
    prefix = cfg["review"]["batch_prefix"]
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0] and not args.force:
        sys.exit(f"已有 {prefix} 場次；不重建（要另建請加 --force）")
    calls = [c for c in read_jsonl(od / "calls.jsonl") if c["status"] == "ok"]
    base = []
    for c in calls:
        crop = od / "crops" / f"{c['image_id']}.png"
        if not crop.exists():
            print(f"{c['image_id']}：沒有臉部裁切（量不到臉），不放進審核場")
            continue
        base.append({"image_sha": c["pixel_sha"], "crop": rel(crop, root), "source_ref": c["image_id"]})
    snapshot_db("face_design_review")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, "face_design", base, batch, cfg["review"]["seed"], anchors=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*), SUM(is_repeat) FROM session_items WHERE session_id = ?", (sid,)).fetchone()
        note = json.loads(con.execute("SELECT note FROM sessions WHERE id = ?", (sid,)).fetchone()[0])
        print(f"{sid}：{n[0]} 題（正式 {n[0] - n[1]}、重複 {n[1]}），預估 {note['est_minutes']} 分；"
              f"http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


VARIANTS = ["A-G1", "A-G2", "A-G3", "B-E1", "B-E2", "B-E3"]


def review_rows(cfg, con, sid):
    """審核場每張正式題（不含重複題）的目前標記，配上 plan 與 scores。"""
    od = run_dir(cfg)
    plan = {i["image_id"]: i for i in read_json(od / "plan.json", None)["items"]}
    scores = read_json(od / "scores.json", {"images": {}})["images"]
    its = {r["item_id"]: dict(r) for r in con.execute("SELECT * FROM session_items WHERE session_id = ?", (sid,))}
    cur = {r["blind_id"]: dict(r) for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}
    rows, reps = [], []
    for iid, it in sorted(its.items(), key=lambda x: x[1]["position"]):
        lab = cur.get(iid) or {}
        rs = set(json.loads(lab.get("reasons") or "[]"))
        r = {"item_id": iid, "position": it["position"], "image_id": it["source_ref"], "image_sha": it["image_sha"],
             "crop": it["crop"], "label": lab.get("label"), "K": "old" in rs, "V": "gentle_gaze" in rs,
             "reasons": sorted(rs), "note": lab.get("note") or ""}
        if it["is_repeat"]:
            reps.append({**r, "repeat_of": it["repeat_of"]})
            continue
        p, s = plan[r["image_id"]], scores[r["image_id"]]
        r.update({"tool": cfg["tools"][p["tool"]]["name"], "tool_key": p["tool"], "variant": f"{p['prompt_variant']}-{p['variant']}",
                  "file": s["file"], "est_age": s["est_age"], "sim_ref1": s["sim_ref1"], "yaw": s["yaw"], "pitch": s["pitch"]})
        r["hit"] = r["label"] == "yes" and r["V"] and not r["K"]
        rows.append(r)
    return rows, reps


def do_verdict(cfg, args):
    """事先定好的判定（#13）：至少 1 張「是＋V（眼神溫柔）、沒有 K（old）」。只用正式題（重複題不計）的目前標記。
    年齡、Ref1 相似度只列參考。結果 → <run>\\verdict.json、verdict.md（不覆寫既有檔）。"""
    from lumen.db import connect
    con = connect(load_config()["db_path"])
    sid = args.session or con.execute("SELECT id FROM sessions WHERE batch LIKE ? ORDER BY id DESC",
                                      (f"{cfg['review']['batch_prefix']}%",)).fetchone()[0]
    rows, reps = review_rows(cfg, con, sid)
    unanswered = [r["image_id"] for r in rows + reps if r["label"] is None]
    if unanswered:
        sys.exit(f"{sid}：還有 {len(unanswered)} 題沒作答，不判定")
    byid = {r["item_id"]: r for r in rows}
    rep = [{"image_id": byid[r["repeat_of"]]["image_id"], "first": byid[r["repeat_of"]]["label"], "second": r["label"],
            "agree": byid[r["repeat_of"]]["label"] == r["label"],
            "kv_first": [byid[r["repeat_of"]]["K"], byid[r["repeat_of"]]["V"]], "kv_second": [r["K"], r["V"]]} for r in reps]
    tools = [t["name"] for t in cfg["tools"].values()]
    stats = {}
    for t in tools:
        for v in VARIANTS + ["合計"]:
            g = [r for r in rows if r["tool"] == t and (v == "合計" or r["variant"] == v)]
            stats[f"{t}|{v}"] = {"n": len(g), **{k: sum(r["label"] == k for r in g) for k in ("yes", "no", "unsure")},
                                 "K": sum(r["K"] for r in g), "V": sum(r["V"] for r in g), "hit": sum(r["hit"] for r in g),
                                 "age_mean": round(sum(r["est_age"] for r in g) / len(g), 1) if g else None,
                                 "sim_mean": round(sum(r["sim_ref1"] for r in g) / len(g), 3) if g else None}
    hits = [r for r in rows if r["hit"]]
    out = {"session": sid, "judged_at": now_iso(), "rule": "至少 1 張「是＋V、沒有 K」（正式題、目前標記；重複題不計）",
           "result": "成立" if hits else "不成立", "n_hits": len(hits), "hits": hits, "stats": stats, "repeats": rep,
           "rows": rows}
    od = run_dir(cfg)
    if (od / "verdict.json").exists() and not args.force:
        sys.exit(f"{od / 'verdict.json'} 已存在；不覆寫（要另存請加 --force，舊檔會保留為 verdict_prev*.json）")
    if (od / "verdict.json").exists():
        n = len(list(od.glob("verdict_prev*.json")))
        (od / "verdict.json").rename(od / f"verdict_prev{n}.json")
    write_json(od / "verdict.json", out)
    L = [f"# #13 階段 A 判定（{sid}）", "", f"規則：{out['rule']}", f"結果：**{out['result']}**（{len(hits)} 張）", ""]
    if hits:
        L += ["| 檔名 | 工具 | Prompt | 變化 | 估計年齡 | Ref1 相似度 |", "| --- | --- | --- | --- | --- | --- |"]
        L += [f"| {h['image_id']} | {h['tool']} | {h['variant'][0]} | {h['variant'][2:]} | {h['est_age']} | {h['sim_ref1']:.3f} |"
              for h in hits]
    L += ["", "| 工具 | 變化 | 張數 | 是 | 不是 | 不確定 | K | V | 是＋V、沒有 K | 平均年齡 | 平均 Ref1 相似度 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, s in stats.items():
        t, v = k.split("|")
        L.append(f"| {t} | {v} | {s['n']} | {s['yes']} | {s['no']} | {s['unsure']} | {s['K']} | {s['V']} | {s['hit']} | "
                 f"{s['age_mean']} | {s['sim_mean']} |")
    L += ["", f"重複題：{sum(r['agree'] for r in rep)}／{len(rep)} 前後一致（是／不是／不確定）", ""]
    L += [f"- {r['image_id']}：{r['first']} → {r['second']}；K/V {r['kv_first']} → {r['kv_second']}" for r in rep]
    (od / "verdict.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def do_build_confirm(cfg, args):
    """隔天確認頁：只放判定符合的圖（verdict.json 的 hits），逐張問「是不是她」（yes_no，盲測，可勾 K／V）；
    不放錨點、不加重複題。"""
    from lumen.db import connect, init_schema
    from lumen.review.__main__ import review_config
    from lumen.review.app import store
    rcfg = review_config()
    v = read_json(run_dir(cfg) / "verdict.json", None)
    if not v or not v["hits"]:
        sys.exit("verdict.json 沒有符合的圖，不建確認頁")
    con = connect(load_config()["db_path"])
    prefix = cfg["review"]["confirm_prefix"]
    if con.execute("SELECT COUNT(*) FROM sessions WHERE batch LIKE ?", (f"{prefix}%",)).fetchone()[0] and not args.force:
        sys.exit(f"已有 {prefix} 場次；不重建（要另建請加 --force）")
    base = [{"image_sha": h["image_sha"], "crop": h["crop"], "source_ref": h["image_id"]} for h in v["hits"]]
    snapshot_db("face_design_confirm")
    init_schema(con)
    batch = f"{prefix}_{time.strftime('%Y%m%d_%H%M')}"
    sids = store.build_batch(con, rcfg, "yes_no", base, batch, cfg["review"]["seed"] + 1, anchors=False, repeats=False)
    for sid in sids:
        n = con.execute("SELECT COUNT(*) FROM session_items WHERE session_id = ?", (sid,)).fetchone()[0]
        print(f"{sid}：{n} 題；http://{rcfg['host']}:{rcfg['port']}/s/{sid}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["keys", "plan", "estimate", "generate", "score", "import", "build-review",
                                     "verdict", "build-confirm"])
    ap.add_argument("--session")
    ap.add_argument("--tool", choices=list(TOOL_KEY))
    ap.add_argument("--only")
    ap.add_argument("--run")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.mode == "generate" and not args.tool:
        sys.exit("generate 需要 --tool")
    cfg = cfg_load()
    {"keys": do_keys, "plan": do_plan, "estimate": do_estimate, "generate": do_generate, "score": do_score,
     "import": do_import, "build-review": do_build_review, "verdict": do_verdict,
     "build-confirm": do_build_confirm}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
