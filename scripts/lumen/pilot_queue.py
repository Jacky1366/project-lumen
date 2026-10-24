"""試點佇列（M5 量測基礎設施，docs/m5-infra-plan.md 第 4 節；Jacky 2026-10-23 決定）。

一晚依序跑多個小規模訓練試點；每個試點只比基準多改一項，全部和同一個基準比較。
佇列設定：configs\\pilots\\<佇列>.yaml（佇列名稱 = 檔名）
    run: 20261021_v0full001      # 資料集（dataset\\）與 stage0 的來源 run
    base: v0                     # pipeline.yaml 的 training.<base>
    overrides_all: {steps: 1000, save_every: 250, max_step_saves_to_keep: 4}   # 所有試點（含基準）共同的改動
    eval_set: pilot              # evaluation.sets 的評估組
    baseline: baseline           # 基準的試點名稱（必須是第一個、沒有 change）
    pilots:
      - {name: baseline}
      - {name: lr2e-4, change: {lr: 0.0002}}

檢查（不通過就不開跑）：名稱、基準、每個試點的 change 與基準只差一項
（training.pilot_queue.paired_params 的成對參數算一項，必須同時改且相等，例如 alpha = rank）。

執行（run，qc 環境；由 scripts\\run_pilots.ps1 以獨立程序啟動）：
    佇列開始：ComfyUI 必須未執行；記錄 C 槽圖片基準；文字條件比對（pilots\\<佇列>\\text_cond\\，已通過則跳過）
    每個試點：訓練前檢查 → s5_train prepare／train（--queue、--pilot）→ 生成前檢查 → 啟動 ComfyUI →
              eval_lora generate（--pilot）→ 關閉 ComfyUI → C 槽檢查 → eval_lora score → 完成
    失敗處理（Jacky 2026-10-23）：試點本身失敗 → 記錄後跳到下一個；
              VRAM／RAM 重試後仍不足、ComfyUI 無法啟動或中途停止、C 槽出現新圖片、文字條件比對不通過 → 停止整個佇列
    已完成（或已記錄失敗）的試點跳過；輸出不覆蓋
    結束（含停止）時寫比較報告 pilots\\<佇列>\\report.html、report.json（只列數字，不做選擇）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\pilot_queue.py check  --queue configs\\pilots\\example.yaml
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\pilot_queue.py run    --queue configs\\pilots\\<佇列>.yaml
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\pilot_queue.py report --queue configs\\pilots\\<佇列>.yaml
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, images_on_c_drive, load, now_iso, read_json, run_dir, sha256, write_json  # noqa: E402

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
PY = {"qc": r"C:\Lumen\envs\qc\Scripts\python.exe", "comfy": r"C:\Lumen\envs\comfy\Scripts\python.exe",
      "train": r"C:\Lumen\envs\train\Scripts\python.exe"}
SCRIPTS = APP_DIR / "scripts"


class QueueStop(Exception):
    """系統性問題：停止整個佇列。"""


# ---- 設定 ----

def load_queue(path):
    p = Path(path)
    if not p.is_absolute():
        p = APP_DIR / p
    if not p.exists():
        sys.exit(f"找不到佇列設定：{p}")
    q = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    q.update({"file": str(p), "queue": p.stem, "sha256": sha256(p)})
    return q


def queue_dir(rd, q):
    return rd / "pilots" / q["queue"]


def pilot_dir(rd, q, p):
    return queue_dir(rd, q) / p["name"]


def pilot_settings(tc, q, p):
    """(實際訓練設定, 與基準不同的參數)。基準 = training.<base> ＋ overrides_all。"""
    base = {**tc[q["base"]], **(q.get("overrides_all") or {})}
    ch = p.get("change") or {}
    return {**base, **ch}, sorted(k for k in ch if ch[k] != base.get(k))


def change_items(tc, keys):
    """改動的「項目」：paired_params 的成對參數算一項。"""
    rest, items = set(keys), []
    for grp in tc["pilot_queue"]["paired_params"]:
        if rest & set(grp):
            items.append("/".join(grp))
            rest -= set(grp)
    return items + sorted(rest)


def change_text(p):
    ch = p.get("change") or {}
    return "、".join(f"{k} = {v}" for k, v in ch.items()) or "（基準，不改）"


def validate(tc, q, pipe=None):
    problems = []
    for k in ("run", "base", "eval_set", "baseline", "pilots"):
        if k not in q:
            problems.append(f"缺少 {k}")
    if problems:
        return problems
    if q["base"] not in tc or not isinstance(tc[q["base"]], dict) or "rank" not in tc[q["base"]]:
        return [f"training 沒有訓練設定 {q['base']}"]
    keys = set(tc[q["base"]])
    bad = sorted(set(q.get("overrides_all") or {}) - keys)
    if bad:
        problems.append(f"overrides_all 有 training.{q['base']} 沒有的參數：{bad}")
    if pipe is not None and q["eval_set"] not in pipe["evaluation"]["sets"]:
        problems.append(f"evaluation.sets 沒有 {q['eval_set']}")
    names = [p.get("name") for p in q["pilots"]]
    for n in names:
        if not isinstance(n, str) or not NAME_RE.match(n):
            problems.append(f"試點名稱不合規則（小寫英數、_.-，最多 32 字）：{n}")
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        problems.append(f"試點名稱重複：{dup}")
    if not q["pilots"] or names[0] != q["baseline"]:
        problems.append(f"第一個試點必須是基準 {q['baseline']}")
    for p in q["pilots"]:
        ch = p.get("change") or {}
        if p.get("name") == q["baseline"]:
            if ch:
                problems.append(f"基準 {p['name']} 不得有 change")
            continue
        extra = sorted(set(ch) - keys)
        if extra:
            problems.append(f"{p.get('name')}：training.{q['base']} 沒有的參數 {extra}")
            continue
        _, changed = pilot_settings(tc, q, p)
        same = sorted(set(ch) - set(changed))
        if same:
            problems.append(f"{p['name']}：{same} 的值與基準相同（不是改動）")
        items = change_items(tc, changed)
        if len(items) != 1:
            problems.append(f"{p['name']}：與基準相差 {len(items)} 項 {items}，必須剛好 1 項")
        for grp in tc["pilot_queue"]["paired_params"]:
            if set(grp) & set(ch):
                missing = [k for k in grp if k not in ch]
                if missing or len({ch[k] for k in grp}) != 1:
                    problems.append(f"{p['name']}：成對參數 {grp} 必須同時改且相等（目前 "
                                    f"{ {k: ch.get(k) for k in grp} }）")
    return problems


# ---- 執行 ----

def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


def run_step(env, args, log_path):
    log(f">> {Path(PY[env]).parts[-3]}: {' '.join(str(a) for a in args)}（log：{log_path}）")
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {now_iso()} {' '.join(str(a) for a in args)}\n")
        fh.flush()
        rc = subprocess.run([PY[env], "-X", "utf8", *[str(a) for a in args]], cwd=APP_DIR, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    log(f"   結束代碼 {rc}")
    return rc


def tail(path, n=6):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return " | ".join(lines[-n:])[-800:]
    except OSError:
        return ""


def comfy_alive(pipe):
    try:
        urllib.request.urlopen(pipe["comfy"]["url"] + "/system_stats", timeout=2)
        return True
    except OSError:
        return False


def start_comfy(pipe, logs, tag):
    subprocess.Popen(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPTS / "start_comfy.ps1"),
                      "-SmartMemory"], stdout=open(logs / f"comfy_eval_{tag}.out.log", "w"),
                     stderr=open(logs / f"comfy_eval_{tag}.err.log", "w"), creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(150):
        if comfy_alive(pipe):
            log("ComfyUI 已啟動")
            return
        time.sleep(2)
    raise QueueStop("ComfyUI 無法啟動")


def stop_comfy(pipe):
    if comfy_alive(pipe):
        subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPTS / "stop_comfy.ps1")],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def free_ram_mib():
    """可用 RAM（MiB）。qc 環境沒有 psutil，改在已有 psutil 的 comfy 環境查（與 m5_pony preflight 相同；不安裝套件）。"""
    out = subprocess.run([PY["comfy"], "-c", "import psutil; print(psutil.virtual_memory().available)"],
                         capture_output=True, text=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return round(int(out.stdout.strip()) / 2**20)


def preflight_retry(limits, retry, what):
    """不足就等 wait_seconds 再查，最多 retries 次；仍不足 → 停止整個佇列。"""
    sys.path.insert(0, str(SCRIPTS))
    from check_vram import query_vram
    for attempt in range(retry["retries"] + 1):
        v = query_vram()["free"]
        ram = free_ram_mib()
        ok = v >= limits["min_free_vram_mib"] and ram >= limits["min_free_ram_mib"]
        log(f"{what}前檢查（第 {attempt + 1} 次）：可用 VRAM {v} MiB（需要 ≥ {limits['min_free_vram_mib']}）、"
            f"可用 RAM {ram} MiB（需要 ≥ {limits['min_free_ram_mib']}）→ {'通過' if ok else '不足'}")
        if ok:
            return {"vram_free_mib": v, "ram_free_mib": ram, "attempts": attempt + 1}
        if attempt < retry["retries"]:
            time.sleep(retry["wait_seconds"])
    raise QueueStop(f"{what}前 VRAM／RAM 重試 {retry['retries']} 次後仍不足")


def check_c_drive(baseline):
    new = sorted(set(images_on_c_drive()) - set(baseline))
    if new:
        raise QueueStop(f"C 槽出現新圖片：{new[:5]}")


def text_cond(args, rd, q, qd, logs):
    tdir = qd / "text_cond"
    if (read_json(tdir / "compare_after.json", {}) or {}).get("passed"):
        log("文字條件比對已通過（本佇列），跳過")
        return
    lp = logs / "text_cond.log"
    base = ["--character", args.character, "--run", rd.name, "--out", str(tdir)]
    chk = SCRIPTS / "lumen" / "check_text_cond.py"
    for env, mode, extra in (("qc", "prepare", []), ("comfy", "comfy", []), ("train", "aitk", ["--tag", "after"]),
                             ("qc", "compare", ["--tag", "after"])):
        if run_step(env, [chk, mode, *base, *extra], lp):
            raise QueueStop(f"文字條件比對（{mode}）不通過或失敗：{tail(lp)}")


def run_pilot(args, pipe, rd, q, p, qd, logs, c_base, status):
    tc, ec = pipe["training"], pipe["evaluation"]
    retry = tc["pilot_queue"]["preflight_retry"]
    pd = pilot_dir(rd, q, p)
    st = status[p["name"]] = {"status": "running", "started_at": now_iso(), "change": p.get("change") or {}}
    write_json(qd / "status.json", status)
    s5 = read_json(pd / "eval" / "stage5.json", None)
    common = ["--character", args.character, "--run", rd.name]
    lp = logs / f"{p['name']}.log"
    if s5 and not s5.get("problems"):
        log(f"{p['name']}：已訓練，跳過訓練")
    else:
        st["train_preflight"] = preflight_retry(tc["preflight"], retry, "訓練")
        for mode in ("prepare", "train"):
            if run_step("train", [SCRIPTS / "lumen" / "s5_train.py", mode, *common, "--queue", q["file"],
                                  "--pilot", p["name"]], lp):
                return f"訓練（{mode}）失敗：{tail(lp)}"
        check_c_drive(c_base)
    tag = f"{p['name']}_{q['eval_set']}"
    ev = [SCRIPTS / "lumen" / "eval_lora.py"]
    pilot_arg = ["--set", q["eval_set"], "--pilot", f"{q['queue']}/{p['name']}"]
    st["gen_preflight"] = preflight_retry(pipe["preflight"], retry, "生成")
    start_comfy(pipe, logs, tag)
    try:
        rc = run_step("comfy", [*ev, "generate", *common, *pilot_arg], lp)
        alive = comfy_alive(pipe)
    finally:
        stop_comfy(pipe)
    if rc and not alive:
        raise QueueStop(f"{p['name']}：評估生成中 ComfyUI 停止：{tail(lp)}")
    check_c_drive(c_base)
    if rc:
        return f"評估生成失敗：{tail(lp)}"
    if run_step("qc", [*ev, "score", *common, *pilot_arg], lp):
        return f"評分失敗或有問題：{tail(lp)}"
    od = pd / "eval" / ec["sets"][q["eval_set"]]["out"]
    st.update({"curve": str(od / "curve.json"), "report": str(od / "report.html")})
    return None


def do_run(args, char, pipe):
    q = load_queue(args.queue)
    problems = validate(pipe["training"], q, pipe)
    if problems:
        sys.exit("佇列設定不通過，不開跑：\n  " + "\n  ".join(problems))
    rd = run_dir(pipe, args.character, q["run"])
    qd = queue_dir(rd, q)
    logs = qd / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = read_json(qd / "status.json", {})
    status.setdefault("_queue", {})
    status["_queue"].update({"file": q["file"], "sha256": q["sha256"], "started_at": now_iso(), "stopped": None})
    log(f"佇列 {q['queue']}（{len(q['pilots'])} 個試點）→ {qd}")
    try:
        if comfy_alive(pipe):
            raise QueueStop("ComfyUI 已在執行（不是本佇列啟動的）")
        c_base = images_on_c_drive()
        write_json(qd / "c_drive_baseline.json", {"at": now_iso(), "images": c_base})
        text_cond(args, rd, q, qd, logs)
        for p in q["pilots"]:
            prev = status.get(p["name"], {})
            if prev.get("status") in ("done", "failed"):
                log(f"{p['name']}：已{'完成' if prev['status'] == 'done' else '記錄失敗'}，跳過")
                continue
            log(f"=== 試點 {p['name']}：{change_text(p)}")
            err = run_pilot(args, pipe, rd, q, p, qd, logs, c_base, status)
            status[p["name"]].update({"status": "failed" if err else "done", "error": err, "finished_at": now_iso()})
            write_json(qd / "status.json", status)
            log(f"{p['name']}：{'失敗，跳到下一個：' + err if err else '完成'}")
    except QueueStop as e:
        stop_comfy(pipe)
        status["_queue"]["stopped"] = str(e)
        for p in q["pilots"]:
            if status.get(p["name"], {}).get("status") == "running":
                status[p["name"]].update({"status": "stopped", "error": str(e), "finished_at": now_iso()})
        log(f"停止整個佇列：{e}")
    status["_queue"]["finished_at"] = now_iso()
    write_json(qd / "status.json", status)
    rep = build_report(pipe, rd, q)
    log(f"比較報告：{qd / 'report.html'}")
    if status["_queue"]["stopped"]:
        sys.exit(2)
    if rep["failed"]:
        sys.exit(1)


# ---- 比較報告 ----

def best_checkpoint(curve, group, metric):
    """指標最高的 checkpoint（同分取較早的步數）。"""
    cks = [c for c in curve["checkpoints"] if c[group].get(metric) is not None]
    return max(cks, key=lambda c: (c[group][metric], -c["step"])) if cks else None


def decide(q, rep):
    """判定規則（佇列設定的 decision；開跑前寫定，跑完不改）。只是自動評分，不做盲測。"""
    dc = q["decision"]
    nz, im = dc["noise"], dc["improve"]
    base, ref = rep["baseline_curve"], rep["reference_curve"]
    out = {"rules": dc}
    if not base or not ref:
        out["error"] = "基準或參考（v0 原本）曲線不存在，無法判定"
        return out
    bsteps = {c["step"]: c for c in base["checkpoints"]}
    rsteps = {c["step"]: c for c in ref["checkpoints"]}
    diffs = {}
    for s in nz["steps"]:
        b, r = bsteps.get(s), rsteps.get(s)
        diffs[str(s)] = {g: (round(abs(b[g][nz["metric"]] - r[g][nz["metric"]]), 4) if b and r else None)
                         for g in ("overall", "front")}
    if (nz["metric"], nz["group"]) != (im["metric"], im["group"]):
        out["error"] = (f"雜訊（{nz['metric']}/{nz['group']}）與改善條件（{im['metric']}/{im['group']}）"
                        "必須是同一個指標")
        return out
    if any(v[nz["group"]] is None for v in diffs.values()):
        out["error"] = f"雜訊需要的步數不齊：{diffs}"
        return out
    noise = {g: round(sum(v[g] for v in diffs.values()) / len(diffs), 4) for g in ("overall", "front")}
    need = round(max(im["min_gain"], im["noise_multiplier"] * noise[nz["group"]]), 4)
    sel = dc["best_checkpoint"]
    bb = best_checkpoint(base, sel["group"], sel["metric"])
    out.update({"noise_diffs": diffs, "noise": noise[nz["group"]], "noise_by_group": noise, "required_gain": need,
                "baseline_best": {"step": bb["step"], "sim": bb[im["group"]][im["metric"]],
                                  "age": bb[im["age_group"]][im["age_metric"]],
                                  "age_front": bb["front"][im["age_metric"]]}, "pilots": {}})
    for p in rep["pilots"]:
        if p["name"] == rep["baseline"]:
            continue
        cv = p.get("curve")
        if p["status"] != "done" or not cv:
            out["pilots"][p["name"]] = {"verdict": "無法判定", "reason": f"狀態 {p['status']}"}
            continue
        pb = best_checkpoint(cv, sel["group"], sel["metric"])
        sim, age = pb[im["group"]][im["metric"]], pb[im["age_group"]][im["age_metric"]]
        gain = round(sim - out["baseline_best"]["sim"], 4)
        age_d = round(age - out["baseline_best"]["age"], 1)
        ok_sim, ok_age = gain >= need, age_d <= 0
        out["pilots"][p["name"]] = {"best_step": pb["step"], "sim": sim, "gain": gain, "gain_ok": ok_sim, "age": age,
                                    "age_front": pb["front"][im["age_metric"]], "age_diff": age_d, "age_ok": ok_age,
                                    "verdict": "有改善" if ok_sim and ok_age else "未達改善"}
    return out


def build_report(pipe, rd, q):
    import curve_report
    qd = queue_dir(rd, q)
    status = read_json(qd / "status.json", {})
    out_name = pipe["evaluation"]["sets"][q["eval_set"]]["out"]
    curves = {p["name"]: read_json(pilot_dir(rd, q, p) / "eval" / out_name / "curve.json", None) for p in q["pilots"]}
    base = curves.get(q["baseline"])
    pilots = []
    for p in q["pilots"]:
        cv = curves[p["name"]]
        st = status.get(p["name"], {})
        delta = {}
        if base and cv and p["name"] != q["baseline"]:
            bsteps = {c["step"]: c for c in base["checkpoints"]}
            for m in base["metrics"]:
                delta[m] = {}
                for c in cv["checkpoints"]:
                    b = bsteps.get(c["step"])
                    if b:
                        delta[m][str(c["step"])] = {
                            g: (round(c[g][m] - b[g][m], 4) if c[g].get(m) is not None and b[g].get(m) is not None
                                else None) for g in base["groups"]}
        pilots.append({"name": p["name"], "change": p.get("change") or {}, "change_text": change_text(p),
                       "status": st.get("status", "未執行"), "error": st.get("error"), "curve": cv, "delta": delta})
    rep = {"built_at": now_iso(), "queue": q["queue"], "queue_file": q["file"], "queue_sha256": q["sha256"],
           "run": rd.name, "eval_set": q["eval_set"], "baseline": q["baseline"], "stopped": status.get("_queue", {}).get("stopped"),
           "baseline_curve": base, "pilots": pilots, "failed": [p["name"] for p in pilots if p["status"] == "failed"]}
    if q.get("decision"):
        rep["reference_curve"] = read_json(rd / q["decision"]["noise"]["reference_curve"], None)
        rep["decision"] = decide(q, rep)
    qd.mkdir(parents=True, exist_ok=True)
    write_json(qd / "report.json", rep)
    curve_report.write_compare_page(qd / "report.html", rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run", "report"])
    ap.add_argument("--queue", required=True, help="configs\\pilots\\<佇列>.yaml")
    ap.add_argument("--character", default="luna")
    args = ap.parse_args()
    char, pipe = load(args.character)
    if args.mode == "run":
        return do_run(args, char, pipe)
    q = load_queue(args.queue)
    problems = validate(pipe["training"], q, pipe)
    if args.mode == "check":
        for p in q["pilots"]:
            s, changed = pilot_settings(pipe["training"], q, p)
            print(f"{p.get('name')}: {change_text(p)}；改動項目 {change_items(pipe['training'], changed)}；"
                  f"rank {s['rank']} alpha {s['alpha']} lr {s['lr']} steps {s['steps']} save_every {s['save_every']}")
        print("通過" if not problems else "不通過：\n  " + "\n  ".join(problems))
        sys.exit(1 if problems else 0)
    rd = run_dir(pipe, args.character, q["run"])
    rep = build_report(pipe, rd, q)
    print(json.dumps({p["name"]: p["status"] for p in rep["pilots"]}, ensure_ascii=False))
    print(f"報告：{queue_dir(rd, q) / 'report.html'}")


if __name__ == "__main__":
    main()
