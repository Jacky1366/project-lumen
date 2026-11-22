"""web_edit_api：網頁圖片編輯工具的 API 測試（Jacky 2026-11-09；方法比較，不進資料集，不改正式流水線）。
webapi 環境（C:\\Lumen\\envs\\webapi，只有 requests）。金鑰只從環境變數 OPENAI_API_KEY、WAVESPEED_API_KEY 讀取，
不寫入檔案、不印出內容。參數依 Jacky 指示寫在本檔（不寫 config），每次呼叫的完整參數記錄在 <tool>\\calls.jsonl。

    keys       只回報兩把金鑰「有／無」
    prepare    --run 20261110_run001：依名單 CSV 把原圖逐位元組複製到 <run>\\original\\<image_id>.png（核對 SHA-256），
               寫 input\\inputs.json（不呼叫 API、不修改任何圖；已存在且內容相同就跳過，內容不同就停止）
    estimate   預估費用（不呼叫 API）
    run        --tool openai|seedream [--only <id>] [--variant p1|p2] [--dry-run]：
               --dry-run：跑完所有檢查（名單、上限、允許的工具、WaveSpeed 餘額查詢是免費的 GET），不呼叫任何付費 API，
               不寫 calls.jsonl、帳本、輸出資料夾（Jacky 2026-11-12：測防呆一律用 --dry-run）。
               每張只送一次（calls.jsonl 有紀錄就跳過，失敗也不重送；
               被拒絕照實記錄）。預算（送出前檢查：目前累計＋該工具實測單價 > 上限就不送、停止）：
               整個 web_edit_test 累計 ≤ $5（所有 run 的 cost_ledger.json 合計）、各 run 上限（ROUNDS 的 run_cap）、
               各 run 單一工具上限（tool_caps）。Seedream 每張送出前查餘額，不足一張就停止（不儲值）。
               連續 3 張技術失敗（status error，不含被拒絕）就停止
    reconcile  --tool …：對帳（Seedream：WaveSpeed 實際餘額差 vs 帳本；OpenAI：usage 計價合計，後台金額由 Jacky 核對）
    --run      20261109_run001（第 1～2 輪，預設）／20261110_run001（第 3 輪）；每個 run 有自己的指令、名單與費用帳
規則 11（第 3 輪起的硬規則，Jacky 2026-11-10）：處理後估計年齡 < Ref1 的 24 歲 → 一律「淘汰」，不進任何後續，不論目視結果。
  年齡要用 InsightFace 量測（qc 環境），判定寫在 web_edit_measure.py；本檔只負責送出與記錄。
"""
import argparse
import base64
import json
import os
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = Path(r"L:\LumenData\experiments\web_edit_test")
ROUNDS = {
    "20261109_run001": {
        "ids": ["a2_D_N04orig_s1", "a2_B_N02orig_s1", "r2_cu_s5", "r2_ms_s6", "a2_D_E01orig_s1"],
        "prompt": "Remove the smile lines around her mouth. Make her look about 5 years younger. Keep her the same person.",
        "run_cap": 3.0, "tool_caps": {"seedream": 1.0},
    },
    # 第 3 輪（Jacky 2026-11-10）：名單 candidates_round3.csv（笑容明顯 10＋calm 5）；兩個工具同一句、每張只送一次
    # 送出順序：先 Seedream 15 張，再 ChatGPT API 15 張（各自依名單 no 順序）
    "20261110_run001": {
        "list_csv": BASE / "candidates_round3.csv",
        "prompt": ("Remove the smile lines around her mouth. Keep her natural skin texture, freckles and pores. "
                   "Keep the same smile and the same face."),
        "run_cap": 3.20, "tool_caps": {"seedream": 0.70},   # Jacky 2026-11-10
    },
    # 指令強度測試（Jacky 2026-11-12）：第 3 輪笑臉組 5 張 × 2 種指令，只用 Seedream；參數與第 3 輪相同，只換指令
    # 送出：--variant p1、--variant p2 各自一次（輸出 seedream_api_p1\、seedream_api_p2\）；這次上限 $1.00
    "20261112_run001": {
        "list_csv": BASE / "candidates_round3.csv",
        "subset": ["E01orig_s2_ck1750", "N07orig_s1_ck1750", "A002", "A047", "A036"],
        "tools": ["seedream"],
        "variants": {
            "p1": ("Remove the smile lines, nasolabial folds and the creases beside her mouth completely. "
                   "Make the skin around her mouth and cheeks smooth and youthful, with natural skin texture and pores. "
                   "Keep the same smile and the same face."),
            "p2": ("Remove the smile lines and nasolabial folds. Soften her smile slightly so her cheeks are less bunched. "
                   "Keep her natural skin texture, freckles and pores, and keep the same face."),
        },
        "run_cap": 1.00, "tool_caps": {"seedream": 1.00},
    },
}
VARIANT = None
RUN = BASE / "20261109_run001"
IDS = ROUNDS["20261109_run001"]["ids"]
PROMPT = ROUNDS["20261109_run001"]["prompt"]
BUDGET_STOP_USD = 3.0                         # 此 run 全部工具合計（main() 依 ROUNDS 的 run_cap 設定）
TOOL_BUDGET_STOP_USD = {"seedream": 1.0}      # 此 run 單一工具（main() 依 ROUNDS 的 tool_caps 設定）
CUMULATIVE_CAP_USD = 5.0                      # 整個 web_edit_test 所有 run 合計（Jacky 2026-11-10，含前兩輪）
MAX_CONSECUTIVE_ERRORS = 3                    # 連續技術失敗（不含被拒絕）就停止（Jacky 2026-11-10）
OPENAI = {
    "out_dir": "chatgpt_api",
    "url": "https://api.openai.com/v1/images/edits",
    "model": "gpt-image-2-2026-04-21",
    "quality": "high",
    "output_format": "png",
    "n": 1,
    # input_fidelity：不傳（文件：gpt-image-2 一律高保真處理輸入圖，要求省略此參數）；moderation 不傳（預設 auto）
    "price_per_1m": {"text_in": 5.0, "image_in": 8.0, "image_out": 30.0},   # developers.openai.com/api/docs/pricing（2026-11-09 讀取）
    "estimate_usd": 0.30,      # high、約 1MP：輸出約 $0.21＋輸入圖（推估）
    "measured_usd_832x1216": 0.151179,   # 第 2 輪實測（usage tokens × 價目，832×1216 三張相同）
}
SEEDREAM = {
    "out_dir": "seedream_api",
    "base": "https://api.wavespeed.ai/api/v3",
    "model_path": "bytedance/seedream-v5.5/edit",
    "resolution": "2k",
    "output_format": "png",
    # aspect_ratio：不設（文件：沿用第一張輸入圖的比例）；seed：此模型文件未列，不傳
    "doc_price_usd": 0.035,    # 2k $0.027＋每張輸入圖 $0.008（wavespeed.ai 模型頁，2026-11-09 讀取）
    "measured_usd": 0.043,     # 第 2 輪實測（WaveSpeed 餘額差，5 張相同）
    "poll_seconds": 3,
    "timeout_seconds": 600,
}


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def png_size(b):
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", b[16:24])
    return [w, h]


def img_size(b):
    s = png_size(b)
    if s:
        return s, "png"
    if b[:2] == b"\xff\xd8":   # JPEG：找 SOF
        i = 2
        while i < len(b) - 9:
            if b[i] != 0xFF:
                i += 1
                continue
            m = b[i + 1]
            if m in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return [w, h], "jpeg"
            i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
        return None, "jpeg"
    return None, "unknown"


def ledger():
    p = RUN / "cost_ledger.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"total_usd": 0.0, "entries": []}


def cumulative_usd():
    """整個 web_edit_test 所有 run 的帳本合計（只算 <日期>_runNNN 資料夾；不含自我測試資料夾）。"""
    return round(sum(json.loads(p.read_text(encoding="utf-8"))["total_usd"]
                     for p in BASE.glob("2*_run*/cost_ledger.json")), 6)


def unit_usd(tool):
    return OPENAI["measured_usd_832x1216"] if tool == "openai" else SEEDREAM["measured_usd"]


def add_cost(tool, image_id, usd, basis):
    lg = ledger()
    lg["entries"].append({"at": now(), "tool": tool, "id": image_id, "usd": round(usd, 6), "basis": basis})
    lg["total_usd"] = round(sum(e["usd"] for e in lg["entries"]), 6)
    (RUN / "cost_ledger.json").write_text(json.dumps(lg, ensure_ascii=False, indent=2), encoding="utf-8")
    return lg["total_usd"]


def calls_done(out):
    p = out / "calls.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["id"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


def log_call(out, rec):
    with open(out / "calls.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def size_of_original(i):
    return png_size((RUN / "original" / f"{i}.png").read_bytes()[:32])


def get_key(name):
    """先讀目前程序的環境變數；沒有時改讀 Windows 使用者環境變數（HKCU\\Environment）。
    只放進本程序的記憶體，不寫入 os.environ 以外的地方、不寫檔、不印出（Jacky 2026-11-09 選項 1）。"""
    v = os.environ.get(name)
    if v:
        return v, "process"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            v = winreg.QueryValueEx(k, name)[0]
    except OSError:
        v = None
    return (v, "user") if v else (None, None)


def do_keys(args):
    for k in ("OPENAI_API_KEY", "WAVESPEED_API_KEY"):
        v, src = get_key(k)
        print(f"{k}：{'有' if v else '無'}" + (f"（來源：{'程序' if src == 'process' else '使用者環境變數'}）" if v else ""))


def round_ids(run):
    cfg = ROUNDS[run]
    if "ids" in cfg:
        return list(cfg["ids"])
    import csv
    with open(cfg["list_csv"], encoding="utf-8-sig") as fh:
        ids = [r["image_id"] for r in csv.DictReader(fh)]
    return [i for i in ids if i in cfg["subset"]] if "subset" in cfg else ids


def do_prepare(args):
    import csv
    import hashlib
    cfg = ROUNDS[args.run]
    if "list_csv" not in cfg:
        sys.exit("此 run 不用 prepare")
    with open(cfg["list_csv"], encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["image_id"] in IDS]
    (RUN / "original").mkdir(parents=True, exist_ok=True)
    (RUN / "input").mkdir(exist_ok=True)
    recs = []
    for r in rows:
        b = Path(r["file"]).read_bytes()
        if hashlib.sha256(b).hexdigest() != r["sha256"]:
            sys.exit(f"{r['image_id']}：原圖 SHA-256 與名單不符，停止")
        dest = RUN / "original" / f"{r['image_id']}.png"
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != r["sha256"]:
                sys.exit(f"{dest} 已存在且內容不同，停止（不覆蓋）")
        else:
            dest.write_bytes(b)
        recs.append({"no": int(r["no"]), "id": r["image_id"], "role": r["role"], "source": r["file"],
                     "sha256": r["sha256"], "est_age_before": int(r["est_age"])})
    (RUN / "input" / "inputs.json").write_text(
        json.dumps({"made_at": now(), "list_csv": str(cfg["list_csv"]),
                    **({"variants": cfg["variants"]} if "variants" in cfg else {"prompt": PROMPT}), "items": recs},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(recs)} 張 → {RUN / 'original'}")


def do_estimate(args):
    cfg = ROUNDS[args.run]
    if "variants" in cfg:
        n, nv = len(IDS), len(cfg["variants"])
        for v, pr in cfg["variants"].items():
            print(f"指令 {v}：{pr}")
        print(f"圖：{', '.join(IDS)}")
        print(f"Seedream {SEEDREAM['model_path']}（{SEEDREAM['resolution']}、不設 aspect_ratio）：{n} 張 × {nv} 指令 = {n * nv} 次")
        print(f"預估：第 3 輪實際扣款每張 $0.04085 → ${0.04085 * n * nv:.4f}；文件價每張 $0.043 → ${0.043 * n * nv:.4f}")
        print(f"此 run 已花 ${ledger()['total_usd']:.4f}；web_edit_test 累計 ${cumulative_usd():.4f}")
        print(f"上限（送出前以每張 ${SEEDREAM['measured_usd']:.3f} 檢查）：web_edit_test 累計 ${CUMULATIVE_CAP_USD:.2f}、"
              f"此 run ${BUDGET_STOP_USD:.2f}、Seedream 此 run ${TOOL_BUDGET_STOP_USD['seedream']:.2f}；"
              f"連續 {MAX_CONSECUTIVE_ERRORS} 張技術失敗停止")
        return
    if "list_csv" in ROUNDS[args.run]:
        n = len(IDS)
        s, o = SEEDREAM["measured_usd"] * n, OPENAI["measured_usd_832x1216"] * n
        print(f"指令：{PROMPT}")
        print(f"1) Seedream {SEEDREAM['model_path']}（{SEEDREAM['resolution']}）：第 2 輪實測每張 ${SEEDREAM['measured_usd']:.3f}"
              f" × {n} = ${s:.3f}（文件價 ${SEEDREAM['doc_price_usd']:.3f}）")
        print(f"2) OpenAI {OPENAI['model']}（{OPENAI['quality']}、832×1216）：第 2 輪實測每張 "
              f"${OPENAI['measured_usd_832x1216']:.4f} × {n} = ${o:.3f}（被拒絕不計費）")
        print(f"合計約 ${o + s:.2f}；此 run 已花 ${ledger()['total_usd']:.4f}；web_edit_test 累計 ${cumulative_usd():.4f}")
        print(f"上限（送出前檢查）：web_edit_test 累計 ${CUMULATIVE_CAP_USD:.2f}、此 run ${BUDGET_STOP_USD:.2f}、"
              f"Seedream 此 run ${TOOL_BUDGET_STOP_USD['seedream']:.2f}；連續 {MAX_CONSECUTIVE_ERRORS} 張技術失敗停止")
        return
    o, s = OPENAI["estimate_usd"] * len(IDS), SEEDREAM["doc_price_usd"] * len(IDS)
    print(f"OpenAI {OPENAI['model']}（{OPENAI['quality']}、原圖尺寸）：每張約 ${OPENAI['estimate_usd']:.2f} × {len(IDS)} = 約 ${o:.2f}")
    print(f"Seedream {SEEDREAM['model_path']}（{SEEDREAM['resolution']}）：每張 ${SEEDREAM['doc_price_usd']:.3f} × {len(IDS)} = ${s:.3f}")
    print(f"合計約 ${o + s:.2f}；累計 > ${BUDGET_STOP_USD:.2f} 即停止；目前已花 ${ledger()['total_usd']:.4f}")


def run_openai(i, out, key):
    src = RUN / "original" / f"{i}.png"
    w, h = size_of_original(i)
    params = {"model": OPENAI["model"], "prompt": PROMPT, "size": f"{w}x{h}", "quality": OPENAI["quality"],
              "output_format": OPENAI["output_format"], "n": str(OPENAI["n"])}
    rec = {"id": i, "tool": "openai", "started_at": now(), "endpoint": OPENAI["url"], "params": params,
           "input": str(src)}
    t0 = time.perf_counter()
    try:
        with open(src, "rb") as fh:
            r = requests.post(OPENAI["url"], headers={"Authorization": f"Bearer {key}"},
                              data=params, files={"image": (src.name, fh, "image/png")}, timeout=600)
    except requests.RequestException as e:
        rec.update({"status": "error", "error": f"{type(e).__name__}: {e}", "seconds": round(time.perf_counter() - t0, 1)})
        return rec, 0.0
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    rec["http_status"] = r.status_code
    try:
        body = r.json()
    except ValueError:
        rec.update({"status": "error", "error": r.text[:2000]})
        return rec, 0.0
    if r.status_code != 200:
        rec.update({"status": "rejected" if r.status_code in (400, 403) else "error", "error": body.get("error", body)})
        return rec, 0.0
    data = body.get("data") or []
    b64 = data[0].get("b64_json") if data else None
    meta = {k: v for k, v in body.items() if k != "data"}
    meta["data"] = [{k: v for k, v in d.items() if k != "b64_json"} for d in data]
    rec["response"] = meta
    u = body.get("usage") or {}
    det = u.get("input_tokens_details") or {}
    od = u.get("output_tokens_details") or {}
    pr = OPENAI["price_per_1m"]
    img_out = od.get("image_tokens", u.get("output_tokens", 0))
    usd = (det.get("text_tokens", 0) * pr["text_in"] + det.get("image_tokens", 0) * pr["image_in"]
           + img_out * pr["image_out"]) / 1e6
    rec["cost_usd"] = round(usd, 6)
    rec["cost_basis"] = "usage tokens × developers.openai.com pricing（文字輸出 token 不計費）"
    if not b64:
        rec.update({"status": "error", "error": "回應沒有 b64_json"})
        return rec, usd
    b = base64.b64decode(b64)
    dest = out / f"{i}.png"
    dest.write_bytes(b)
    rec.update({"status": "ok", "file": str(dest), "output_size": img_size(b)[0], "output_format": img_size(b)[1]})
    return rec, usd


def ws_balance(key):
    r = requests.get(f"{SEEDREAM['base']}/balance", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return float(r.json()["data"]["balance"])


def run_seedream(i, out, key):
    src = RUN / "original" / f"{i}.png"
    H = {"Authorization": f"Bearer {key}"}
    params = {"prompt": PROMPT, "images": ["<uploaded download_url>"], "resolution": SEEDREAM["resolution"],
              "output_format": SEEDREAM["output_format"]}
    rec = {"id": i, "tool": "seedream", "started_at": now(), "endpoint": f"{SEEDREAM['base']}/{SEEDREAM['model_path']}",
           "params": params, "input": str(src)}
    t0 = time.perf_counter()
    try:
        bal0 = ws_balance(key)
        b = src.read_bytes()
        up = requests.post(f"{SEEDREAM['base']}/media/uploads", headers=H, timeout=60,
                           json={"filename": src.name, "size": len(b), "content_type": "image/png"})
        up.raise_for_status()
        ud = up.json()["data"]
        put = requests.put(ud["upload"]["url"], data=b, headers=ud["upload"].get("headers") or {}, timeout=120)
        put.raise_for_status()
        payload = {**params, "images": [ud["download_url"]]}
        r = requests.post(f"{SEEDREAM['base']}/{SEEDREAM['model_path']}", headers=H, json=payload, timeout=60)
        rec["http_status"] = r.status_code
        body = r.json()
        if r.status_code != 200:
            rec.update({"status": "rejected" if r.status_code in (400, 403) else "error", "error": body,
                        "seconds": round(time.perf_counter() - t0, 1)})
            return rec, 0.0
        task = body["data"]
        rec["task_id"] = task["id"]
        res = None
        while time.perf_counter() - t0 < SEEDREAM["timeout_seconds"]:
            time.sleep(SEEDREAM["poll_seconds"])
            g = requests.get(task["urls"]["get"], headers=H, timeout=60)
            g.raise_for_status()
            res = g.json()["data"]
            if res.get("status") in ("completed", "failed", "cancelled", "timeout", "deleted"):
                break
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        rec["response"] = res
        time.sleep(5)   # 讓扣款入帳後再查餘額
        bal1 = ws_balance(key)
        usd = max(0.0, bal0 - bal1)
        rec.update({"balance_before": bal0, "balance_after": bal1, "cost_usd": round(usd, 6),
                    "cost_basis": "WaveSpeed 餘額差（前後）", "doc_price_usd": SEEDREAM["doc_price_usd"]})
        if not res or res.get("status") != "completed" or not res.get("outputs"):
            rec.update({"status": "rejected" if res and res.get("status") == "failed" else "error",
                        "error": (res or {}).get("error") or f"狀態 {(res or {}).get('status')}"})
            return rec, usd
        o = requests.get(res["outputs"][0], timeout=120)
        o.raise_for_status()
        size, fmt = img_size(o.content)
        dest = out / f"{i}.{'jpg' if fmt == 'jpeg' else 'png'}"
        dest.write_bytes(o.content)
        rec.update({"status": "ok", "file": str(dest), "output_size": size, "output_format": fmt,
                    "model": res.get("model")})
        return rec, usd
    except (requests.RequestException, KeyError, ValueError) as e:
        rec.update({"status": "error", "error": f"{type(e).__name__}: {e}", "seconds": round(time.perf_counter() - t0, 1)})
        return rec, 0.0


def do_run(args):
    tool = args.tool
    key, _ = get_key("OPENAI_API_KEY" if tool == "openai" else "WAVESPEED_API_KEY")
    if not key:
        sys.exit("金鑰：無")
    out = RUN / ((OPENAI if tool == "openai" else SEEDREAM)["out_dir"] + (f"_{VARIANT}" if VARIANT else ""))
    dry = args.dry_run
    if not dry:
        out.mkdir(exist_ok=True)
    done = calls_done(out)
    u = unit_usd(tool)
    sim = 0.0      # --dry-run：模擬已花的金額（不寫帳本），讓上限檢查與實際送出時一致
    if dry:
        print(f"[dry-run] 不呼叫任何付費 API、不寫 calls.jsonl／帳本；run {RUN.name}、工具 {tool}"
              + (f"、指令 {VARIANT}" if VARIANT else "") + f"、輸出 {out}、每張以 ${u:.3f} 檢查")

    def over():
        """送出前檢查：目前累計＋這一張的實測單價超過任一上限就不送。"""
        lg = ledger()
        t_all = lg["total_usd"]
        t_tool = round(sum(e["usd"] for e in lg["entries"] if e["tool"] == tool), 6)
        t_cum = cumulative_usd()
        cap = TOOL_BUDGET_STOP_USD.get(tool)
        t_cum, t_all, t_tool = t_cum + sim, t_all + sim, t_tool + sim
        if t_cum + u > CUMULATIVE_CAP_USD:
            return f"web_edit_test 累計 ${t_cum:.4f}＋這張約 ${u:.3f} > ${CUMULATIVE_CAP_USD}，停止"
        if t_all + u > BUDGET_STOP_USD:
            return f"此 run 累計 ${t_all:.4f}＋這張約 ${u:.3f} > ${BUDGET_STOP_USD}，停止"
        if cap is not None and t_tool + u > cap:
            return f"{tool} 此 run 累計 ${t_tool:.4f}＋這張約 ${u:.3f} > ${cap}，停止"
        return None

    errors = 0
    for i in ([args.only] if args.only else IDS):
        if i in done:
            print(f"{i}：已送過一次，跳過（不重送）")
            continue
        if over():
            sys.exit(over())
        if tool == "seedream":
            try:
                bal = ws_balance(key)
            except (requests.RequestException, KeyError, ValueError) as e:
                sys.exit(f"查不到 WaveSpeed 餘額（{type(e).__name__}），停止，{i} 未送出")
            if bal - sim < u:
                sys.exit(f"WaveSpeed 餘額 ${bal - sim:.4f} 不足一張（約 ${u:.3f}），停止，{i} 未送出（不儲值，請 Jacky 決定）")
        if dry:
            sim += u
            print(f"[dry-run] {i}：檢查通過，會送出（模擬累計 +${sim:.3f}）"
                  + (f"；WaveSpeed 餘額 ${bal:.4f}" if tool == "seedream" else ""), flush=True)
            continue
        rec, usd = (run_openai if tool == "openai" else run_seedream)(i, out, key)
        rec["finished_at"] = now()
        log_call(out, rec)
        total = add_cost(tool, f"{VARIANT}/{i}" if VARIANT else i, usd, rec.get("cost_basis", "無扣款")) if usd else ledger()["total_usd"]
        t_tool = sum(e["usd"] for e in ledger()["entries"] if e["tool"] == tool)
        print(f"{i}：{rec['status']}，${usd:.4f}，輸出 {rec.get('output_size')}，{tool} 累計 ${t_tool:.4f}，全部累計 ${total:.4f}"
              + (f"，錯誤：{rec.get('error')}" if rec["status"] != "ok" else ""), flush=True)
        if rec["status"] != "ok" and "balance" in json.dumps(rec.get("error", ""), ensure_ascii=False).lower():
            sys.exit(f"{i}：錯誤訊息提到餘額，停止（不儲值，請 Jacky 決定）")
        errors = errors + 1 if rec["status"] == "error" else 0
        if errors >= MAX_CONSECUTIVE_ERRORS:
            sys.exit(f"連續 {errors} 張技術失敗，停止")


def do_reconcile(args):
    tool = args.tool
    base_dir = (OPENAI if tool == "openai" else SEEDREAM)["out_dir"]
    vs = ROUNDS[args.run].get("variants")
    outs = [RUN / f"{base_dir}_{v}" for v in vs] if vs else [RUN / base_dir]
    recs = [json.loads(x) for out in outs if (out / "calls.jsonl").exists()
            for x in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    lg = ledger()
    t_tool = round(sum(e["usd"] for e in lg["entries"] if e["tool"] == tool), 6)
    st = {s: sum(r["status"] == s for r in recs) for s in ("ok", "rejected", "error")}
    res = {"at": now(), "tool": tool, "calls": len(recs), **st, "ledger_usd": t_tool,
           "run_total_usd": lg["total_usd"], "web_edit_test_total_usd": cumulative_usd()}
    if tool == "seedream":
        key, _ = get_key("WAVESPEED_API_KEY")
        b0 = next(r["balance_before"] for r in recs if "balance_before" in r)
        b1 = ws_balance(key)
        res.update({"balance_start": b0, "balance_now": b1, "actual_usd": round(b0 - b1, 6),
                    "diff_usd": round((b0 - b1) - t_tool, 6), "basis": "WaveSpeed /balance 實際餘額"})
    else:
        res.update({"actual_usd": None, "basis": "usage tokens × 價目；後台實際扣款請 Jacky 在 OpenAI 帳單頁核對"})
    with open(RUN / "reconcile.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["keys", "prepare", "estimate", "run", "reconcile"])
    ap.add_argument("--run", choices=list(ROUNDS), default="20261109_run001")
    ap.add_argument("--tool", choices=["openai", "seedream"])
    ap.add_argument("--only")
    ap.add_argument("--variant")
    ap.add_argument("--dry-run", action="store_true",
                    help="run 的所有檢查（名單、上限、允許的工具、餘額）都跑，但不呼叫任何付費 API；測防呆一律用這個")
    args = ap.parse_args()
    global RUN, IDS, PROMPT, BUDGET_STOP_USD, TOOL_BUDGET_STOP_USD
    global VARIANT
    cfg = ROUNDS[args.run]
    RUN = BASE / args.run
    if "variants" in cfg:
        if args.cmd == "run" and args.variant not in cfg["variants"]:
            sys.exit(f"此 run 必須指定 --variant {'/'.join(cfg['variants'])}")
        VARIANT = args.variant
        PROMPT = cfg["variants"].get(args.variant, "")
    else:
        if args.variant:
            sys.exit("此 run 沒有 --variant")
        PROMPT = cfg["prompt"]
    if args.cmd == "run" and args.tool not in cfg.get("tools", ["openai", "seedream"]):
        sys.exit(f"此 run 只允許 {cfg.get('tools')}")
    BUDGET_STOP_USD, TOOL_BUDGET_STOP_USD = ROUNDS[args.run]["run_cap"], dict(ROUNDS[args.run]["tool_caps"])
    IDS = round_ids(args.run)
    if args.only and args.only not in IDS:
        sys.exit(f"--only {args.only} 不在此 run 的名單")
    if args.cmd == "run" and "list_csv" in ROUNDS[args.run] and not (RUN / "input" / "inputs.json").exists():
        sys.exit("請先執行 prepare")
    {"keys": do_keys, "prepare": do_prepare, "estimate": do_estimate, "run": do_run,
     "reconcile": do_reconcile}[args.cmd](args)


if __name__ == "__main__":
    main()
