"""臉部重新設計實驗 階段 A（issue #13；設定 configs\\face_design\\a.yaml；prompt 全文 experiments\\face_design\\prompts.md）。

外部圖片模型設計臉：gpt-image（OpenAI）與 Nano Banana Pro（Google）各 15 張（Prompt A 掛 Ref1 6 張、Prompt B 三種眼睛各 3 張）。
資料：L:\\LumenData\\experiments\\face_design\\<run>\\（plan.json、candidates\\、calls.jsonl、scores.json）。

    keys      只回報兩把金鑰「有／沒有」（不印出值）
    plan      依 prompts.md 與配額產生 30 題 → plan.json（已存在且內容不同就停止）
    generate  --tool gpt|nano（--smoke：只送冒煙那一張；--only <id>）。送出前檢查總預算；
              每張最多送 max_attempts 次；calls.jsonl 只新增
    score     （CPU）InsightFace：臉框、臉部裁切大小、yaw／pitch、年齡、Ref1 相似度（只記錄）→ scores.json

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


def run_dir(cfg):
    return Path(load_config()["data_root"]) / cfg["root"] / cfg["run"]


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
    """prompts.md：「## Prompt A」「## Prompt B」「### E1..E3」下面的第一個 ```text 區塊。"""
    text = (APP_DIR / cfg["prompts"]).read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^#{2,3} (Prompt A|Prompt B|E\d)\s*$(.*?)^```text\n(.*?)^```", text, re.M | re.S):
        out[m.group(1)] = m.group(3).strip()
    need = {"Prompt A", "Prompt B", "E1", "E2", "E3"}
    if set(out) != need or "{EYES}" not in out["Prompt B"]:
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
        variants = [("A", None)] * q["A"] + [(e, e) for e in ("E1", "E2", "E3") for _ in range(q["B_per_eye"])]
        n = {}
        for v, eye in variants:
            n[v] = n.get(v, 0) + 1
            iid = f"fd_{TOOL_KEY[tool]}_{v}_{n[v]:02d}"
            text = p["Prompt A"] if v == "A" else p["Prompt B"].replace("{EYES}", p[eye])
            items.append({"image_id": iid, "tool": tool, "prompt_variant": "A" if v == "A" else "B", "eyes": eye,
                          "reference": "ref1.png" if v == "A" else None, "text": text,
                          "smoke": v == cfg["smoke"][tool] and n[v] == 1})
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


def quota_zero(c):
    return c.get("http_status") == 429 and "limit: 0" in json.dumps(c.get("error"), ensure_ascii=False)


def unit_est(cfg, tool, calls):
    m = [c["cost_usd"] for c in calls if c["tool"] == tool and c.get("cost_usd")]
    return max(m) if m else cfg["tools"][tool]["estimate_usd"]


def ext_of(b):
    return "png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ("jpg" if b[:2] == b"\xff\xd8" else ("webp" if b[8:12] == b"WEBP" else "bin"))


def call_gpt(t, it, key):
    params = {"model": t["model"], "prompt": it["text"], "size": t["size"], "quality": t["quality"],
              "output_format": t["output_format"], "n": "1"}
    hdr = {"Authorization": f"Bearer {key}"}
    if it["reference"]:
        with open(ref1_path(), "rb") as fh:   # 唯讀
            r = requests.post(t["url_edit"], headers=hdr, data=params, files={"image": ("ref1.png", fh, "image/png")}, timeout=600)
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
    calls = read_jsonl(od / "calls.jsonl") if (od / "calls.jsonl").exists() else []
    items = [i for i in plan["items"] if i["tool"] == args.tool]
    if args.smoke:
        items = [i for i in items if i["smoke"]]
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
    od = run_dir(cfg)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["keys", "plan", "generate", "score"])
    ap.add_argument("--tool", choices=list(TOOL_KEY))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only")
    args = ap.parse_args()
    if args.mode == "generate" and not args.tool:
        sys.exit("generate 需要 --tool")
    cfg = cfg_load()
    {"keys": do_keys, "plan": do_plan, "generate": do_generate, "score": do_score}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
