"""M4 訓練加速測試（docs/m3-plan.md C 節；設定 configs\\m4\\speedtest.yaml）。由 scripts\\run_m4_speed.ps1 依序執行。

    prepare（qc）     ：建立 <experiment_root>\\<session>\\；smoke003 的訓練圖與標註複製到 dataset\\（文字條件比對用）
                        與各組的 <組>\\dataset\\；各組的 AI Toolkit 設定（pipeline.yaml training.<base_scale>＋該組的一個變數）
    train --test T（train）：ComfyUI 必須關閉、VRAM／RAM 檢查（training.preflight）、文字條件比對已通過 →
                        AI Toolkit 訓練 20 步（aitk_launch.py：記錄開啟的權重檔、禁止生成用權重）；同時取樣
                        nvidia-smi VRAM、psutil RAM、typeperf 共用 GPU 記憶體，並記錄每一步出現的時間
                        → <組>\\result.json
    should-run --test T（qc）：條件式的組（T3）是否要跑；結束代碼 0 = 要跑、10 = 不跑
    report（qc）      ：套用事先定好的判定 → <session>\\speed_report.json、speed_report.html（報告不做選擇）

- 每步秒數：第 measure_from_step～steps 步，相鄰兩步出現時間差的中位數（log 每 0.5 秒檢查一次）；另列 tqdm 的平均
- 共用 GPU 記憶體：NVIDIA 介面卡（專用用量最大者）的 Shared Usage；「增加量」= 訓練步驟期間峰值 − 開訓前基準
- 峰值分載入（開始 → 訓練進度列出現）與訓練步驟兩段
"""
import argparse
import csv
import html
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "lumen"))
from common import APP_DIR, PIPELINE_CONFIG, git_info, now_iso, read_json, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "m4" / "speedtest.yaml"
EXIT_SKIP = 10


def load_cfg():
    return (yaml.safe_load(CONFIG.read_text(encoding="utf-8")),
            yaml.safe_load(PIPELINE_CONFIG.read_text(encoding="utf-8")))


def session_dir(cfg, session):
    d = Path(cfg["experiment_root"]) / session
    if not str(d).upper().startswith("L:"):
        sys.exit(f"資料夾必須在 L:（規則 12）：{d}")
    return d


def test_config(cfg, pipe, td, name, overrides):
    from s5_train import build_config
    tc = dict(pipe["training"])
    s = {**tc[cfg["base_scale"]], "steps": cfg["steps"]}
    model_extra = {}
    for k, v in overrides.items():
        if k == "model":
            model_extra.update(v)
        else:
            s[k] = v
    tc["speedtest"] = s
    out = build_config(tc, "speedtest", td, name)
    out["config"]["process"][0]["model"].update(model_extra)
    return out, s


def do_prepare(cfg, pipe, sd, args):
    src = Path(cfg["source_dataset"])
    files = sorted(src.glob("*.png")) + sorted(src.glob("*.txt"))
    if not files:
        sys.exit(f"{src} 沒有訓練圖")
    for d in [sd / "dataset"] + [sd / t / "dataset" for t in cfg["tests"]]:
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            if not (d / f.name).exists():
                shutil.copyfile(f, d / f.name)
    tests = {}
    for t, ov in cfg["tests"].items():
        (sd / t / "lora").mkdir(parents=True, exist_ok=True)
        c, s = test_config(cfg, pipe, sd / t, f"lumen_speed_{sd.name}_{t}", ov)
        (sd / t / "train_config.yaml").write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        tests[t] = {"overrides": ov, "settings": s, "model": c["config"]["process"][0]["model"]}
    info = git_info()
    write_json(sd / "session.json", {"prepared_at": now_iso(), "git_commit": info["commit"],
                                     "uncommitted_changes": info["dirty_files"], "config": cfg,
                                     "source_files": [f.name for f in files], "tests": tests})
    print(f"已準備 {sd}：{list(tests)}；訓練圖 {[f.name for f in files]}")


class Monitor(threading.Thread):
    """每 interval 秒記錄 (時間, VRAM 已用, RAM 已用)。"""

    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], threading.Event()

    def run(self):
        from comfy_api import ram_used_mib
        from check_vram import query_vram
        while not self._halt.is_set():
            self.samples.append((time.time(), query_vram()["used"], ram_used_mib()))
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join()


class StepWatcher(threading.Thread):
    """每 0.5 秒讀 log，記錄訓練進度列第一次出現每一步的時間。"""

    def __init__(self, log_path, name, steps):
        super().__init__(daemon=True)
        self.log_path, self.steps, self._halt = log_path, steps, threading.Event()
        self.pat = re.compile(rf"{re.escape(name)}:[^|]*\|[^|]*\|\s*(\d+)/{steps} \[")
        self.seen = {}

    def run(self):
        while not self._halt.is_set():
            self.poll()
            self._halt.wait(0.5)
        self.poll()

    def poll(self):
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        now = time.time()
        for seg in re.split(r"[\r\n]+", text):
            m = self.pat.search(seg)
            if m:
                self.seen.setdefault(int(m.group(1)), now)

    def stop(self):
        self._halt.set()
        self.join()


def read_typeperf(path):
    """typeperf CSV → [(時間, shared MiB, dedicated MiB)]，取 NVIDIA 介面卡（專用用量最大者）。"""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return [], None
    head = rows[0]
    shared = {i: h for i, h in enumerate(head) if h.endswith("\\Shared Usage")}
    dedicated = {i: h for i, h in enumerate(head) if h.endswith("\\Dedicated Usage")}
    data = [r for r in rows[1:] if len(r) == len(head)]

    def num(x):
        try:
            return float(x)
        except ValueError:
            return 0.0
    best = max(dedicated, key=lambda i: max(num(r[i]) for r in data))
    adapter = dedicated[best].split("(")[1].split(")")[0]
    si = next(i for i, h in shared.items() if adapter in h)
    out = []
    for r in data:
        t = datetime.strptime(r[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
        out.append((t, round(num(r[si]) / 2**20), round(num(r[best]) / 2**20)))
    return out, adapter


def do_train(cfg, pipe, sd, args):
    from comfy_api import ram_used_mib
    from m1_common import preflight as _preflight
    from s5_train import comfy_running, parse_log
    t, tc = args.test, pipe["training"]
    td = sd / t
    if comfy_running(pipe):
        sys.exit("ComfyUI 仍在執行；訓練前必須關閉（規則 5）")
    compare = read_json(sd / "eval" / "text_cond" / "compare_after.json", None)
    if not compare or not compare.get("passed"):
        sys.exit("文字條件比對未通過或未執行；不訓練")
    if (td / "result.json").exists():
        sys.exit(f"{td / 'result.json'} 已存在；不重跑（要重跑請先確認並移走舊結果）")
    _preflight(tc["preflight"])
    name = f"lumen_speed_{sd.name}_{t}"
    log_path = td / "train.log"
    perf_csv = td / "gpu_memory.csv"
    perf = subprocess.Popen(["typeperf", r"\GPU Adapter Memory(*)\Shared Usage",
                             r"\GPU Adapter Memory(*)\Dedicated Usage", "-si", str(cfg["monitor_interval"]),
                             "-o", str(perf_csv), "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mon = Monitor(cfg["monitor_interval"])
    mon.start()
    time.sleep(3 * cfg["monitor_interval"])  # 開訓前基準
    t_launch = time.time()
    ram_baseline = ram_used_mib()
    env = {**os.environ, "MODELS_PATH": tc["models_path"], "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
           "PYTHONIOENCODING": "utf-8"}
    cmd = [tc["python"], "-X", "utf8", str(SCRIPTS / "lumen" / "aitk_launch.py"), str(td / "train_config.yaml"),
           *tc["forbidden_weight_dirs"]]
    watcher = StepWatcher(log_path, name, cfg["steps"])
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=tc["aitk_dir"], env=env, stdout=fh, stderr=subprocess.STDOUT)
        watcher.start()
        try:
            rc = proc.wait(timeout=tc["timeout"])
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = "timeout"
    t_end = time.time()
    watcher.stop()
    time.sleep(cfg["monitor_interval"])
    mon.stop()
    perf.terminate()
    perf.wait(timeout=30)

    text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_log(text, tc, cfg["steps"])
    seen = watcher.seen
    t_train = seen.get(0, seen[min(seen)] if seen else None)
    k0 = cfg["measure_from_step"]
    steps = [k for k in sorted(seen) if k >= k0 - 1]
    deltas = [round(seen[b] - seen[a], 2) for a, b in zip(steps, steps[1:]) if b == a + 1 and b >= k0]
    tq = {int(n): int(m) * 60 + int(s) for n, m, s in
          re.findall(rf"{re.escape(name)}:[^\r\n]*?\|\s*(\d+)/{cfg['steps']} \[(\d+):(\d+)<", text)}
    tq_mean = (round((tq[cfg["steps"]] - tq[k0 - 1]) / (cfg["steps"] - k0 + 1), 2)
               if cfg["steps"] in tq and k0 - 1 in tq else None)
    gpu, adapter = read_typeperf(perf_csv) if perf_csv.exists() else ([], None)

    def peaks(lo, hi):
        ss = [s for s in mon.samples if lo <= s[0] <= hi]
        gg = [g for g in gpu if lo <= g[0] <= hi]
        return {"vram_peak_mib": max((s[1] for s in ss), default=None),
                "ram_peak_mib": max((s[2] for s in ss), default=None),
                "shared_peak_mib": max((g[1] for g in gg), default=None)}
    base = [g[1] for g in gpu if g[0] < t_launch]
    shared_base = round(statistics.median(base)) if base else None
    load_p = peaks(t_launch, t_train or t_end)
    train_p = peaks(t_train or t_end, t_end)
    out = {"test": t, "finished_at": now_iso(), "return_code": rc, "seconds_total": round(t_end - t_launch, 1),
           "seconds_load": round((t_train or t_end) - t_launch, 1),
           "steps_seen": max(seen) if seen else None, "steps_target": cfg["steps"],
           "seconds_per_step_median": statistics.median(deltas) if deltas else None,
           "seconds_per_step_mean_tqdm": tq_mean, "step_deltas": deltas,
           "load": load_p, "train": train_p,
           "vram_peak_mib": max((s[1] for s in mon.samples), default=None),
           "ram_peak_mib": max((s[2] for s in mon.samples), default=None), "ram_baseline_mib": ram_baseline,
           "shared_baseline_mib": shared_base, "gpu_adapter": adapter,
           "shared_increase_train_mib": (train_p["shared_peak_mib"] - shared_base)
           if train_p["shared_peak_mib"] is not None and shared_base is not None else None,
           "shared_increase_load_mib": (load_p["shared_peak_mib"] - shared_base)
           if load_p["shared_peak_mib"] is not None and shared_base is not None else None,
           "loss_by_step": parsed["loss_by_step"], "base_loaded": parsed["base_loaded"],
           "dit_files_opened": parsed["dit_files"], "other_dit_loaded": parsed["other_dit_loaded"],
           "log": str(log_path), "config": str(td / "train_config.yaml"),
           "lora_files": sorted(str(p) for p in (td / "lora").rglob("*.safetensors"))}
    problems = []
    if rc != 0:
        problems.append(f"AI Toolkit 結束代碼 {rc}")
    if out["steps_seen"] != cfg["steps"]:
        problems.append(f"完成步數 {out['steps_seen']}，目標 {cfg['steps']}")
    if not parsed["base_loaded"] or parsed["other_dit_loaded"]:
        problems.append(f"載入的 DiT 不是 Base：{parsed['dit_files']}")
    if len(mon.samples) < 3 or not gpu:
        problems.append(f"VRAM／RAM 或共用記憶體取樣失敗（取樣 {len(mon.samples)} 筆、typeperf {len(gpu)} 筆）")
    out["problems"] = problems
    write_json(td / "result.json", out)
    print(f"{t}：每步 {out['seconds_per_step_median']} 秒（tqdm 平均 {tq_mean}）｜VRAM 峰值 {out['vram_peak_mib']}｜"
          f"RAM 峰值 {out['ram_peak_mib']}｜共用記憶體增加（訓練）{out['shared_increase_train_mib']} MiB｜"
          f"載入 {out['seconds_load']}s｜問題 {problems or '無'}")
    if problems:
        sys.exit(1)


def verdict_of(r, d):
    """單組的判定（事先定好的規則）。"""
    if not r or r.get("problems"):
        return "failed", "測試未完成或有問題"
    s = r["seconds_per_step_median"]
    mem_ok = (r["shared_increase_train_mib"] is not None and r["shared_increase_train_mib"] < d["max_shared_increase_mib"]
              and r["ram_peak_mib"] <= d["max_ram_peak_mib"])
    if s <= d["local_max_seconds_per_step"] and mem_ok:
        return "local", f"每步 {s} 秒 ≤ {d['local_max_seconds_per_step']}，不溢出、RAM 峰值 ≤ {d['max_ram_peak_mib']}"
    if s > d["cloud_min_seconds_per_step"]:
        return "cloud", f"每步 {s} 秒 > {d['cloud_min_seconds_per_step']}"
    if s <= d["local_max_seconds_per_step"]:
        return "jacky", f"每步 {s} 秒達標，但記憶體條件不成立（共用增加 {r['shared_increase_train_mib']}、RAM {r['ram_peak_mib']}）"
    return "jacky", f"每步 {s} 秒在 {d['local_max_seconds_per_step']}～{d['cloud_min_seconds_per_step']} 之間"


def do_should_run(cfg, pipe, sd, args):
    need = cfg.get("conditional", {}).get(args.test)
    if not need:
        sys.exit(0)
    d = cfg["decision"]
    vs = {t: verdict_of(read_json(sd / t / "result.json", None), d)[0] for t in need}
    if any(v == "local" for v in vs.values()):
        print(f"{args.test} 不跑：{vs}（已有組達本機門檻）")
        sys.exit(EXIT_SKIP)
    print(f"{args.test} 要跑：{vs}")
    sys.exit(0)


def do_report(cfg, pipe, sd, args):
    d = cfg["decision"]
    sess = read_json(sd / "session.json", {})
    results = {t: read_json(sd / t / "result.json", None) for t in cfg["tests"]}
    per = {t: {"verdict": verdict_of(r, d)[0], "reason": verdict_of(r, d)[1]} if r else
           {"verdict": "not_run", "reason": "未執行"} for t, r in results.items()}
    ran = {t: r for t, r in results.items() if r and not r.get("problems")}
    order = {"local": 0, "jacky": 1, "cloud": 2}
    best = min(ran, key=lambda t: (order.get(per[t]["verdict"], 3), ran[t]["seconds_per_step_median"])) if ran else None
    overall = per[best]["verdict"] if best else "failed"
    out = {"reported_at": now_iso(), "session": sd.name, "decision_rules": d, "tests": per, "results": results,
           "best_test": best, "overall": overall,
           "overall_text": {"local": "本機訓練 v0", "cloud": "改租雲端", "jacky": "由 Jacky 決定",
                            "failed": "測試未完成"}[overall],
           "note": "每組只改一個變數；若有兩組以上都有效，合併設定開 v0 前另跑一組確認測試（需 Jacky 同意）"}
    write_json(sd / "speed_report.json", out)
    e = html.escape
    rows = ""
    for t, r in results.items():
        ov = e(json.dumps(cfg["tests"][t], ensure_ascii=False))
        if not r:
            rows += f"<tr><td>{t}</td><td>{ov}</td><td colspan='9'>未執行</td><td>{e(per[t]['reason'])}</td></tr>"
            continue
        rows += (f"<tr><td>{t}</td><td>{ov}</td><td>{r['seconds_per_step_median']}</td><td>{r['seconds_per_step_mean_tqdm']}</td>"
                 f"<td>{r['seconds_load']}</td><td>{r['load']['vram_peak_mib']}／{r['train']['vram_peak_mib']}</td>"
                 f"<td>{r['load']['ram_peak_mib']}／{r['train']['ram_peak_mib']}</td><td>{r['shared_baseline_mib']}</td>"
                 f"<td>{r['shared_increase_load_mib']}／{r['shared_increase_train_mib']}</td><td>{r['steps_seen']}/{r['steps_target']}</td>"
                 f"<td>{r['base_loaded']}</td><td><b>{e(per[t]['verdict'])}</b>：{e(per[t]['reason'])}</td></tr>")
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>訓練加速測試</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--line:#ddd;--muted:#666}}@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--line:#3a3a40;--muted:#a0a0a8}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,"Microsoft JhengHei",sans-serif;max-width:1200px;margin:0 auto;padding:16px}}
table{{border-collapse:collapse;display:block;overflow-x:auto}}td,th{{border:1px solid var(--line);padding:4px 8px;font-size:14px;text-align:left}}
.note{{color:var(--muted)}}</style>
<h1>訓練加速測試 {e(sd.name)}</h1>
<p class="note">{e(out['reported_at'])}｜commit {e(str(sess.get('git_commit')))}｜資料 {e(cfg['source_dataset'])}（{e(str(sess.get('source_files')))}）｜{cfg['steps']} 步</p>
<p><b>判定：{e(out['overall_text'])}</b>（最佳組 {e(str(best))}）。規則：每步 ≤ {d['local_max_seconds_per_step']} 秒且訓練期間共用 GPU 記憶體增加 &lt; {d['max_shared_increase_mib']} MiB、
RAM 峰值 ≤ {d['max_ram_peak_mib']} MiB → 本機；&gt; {d['cloud_min_seconds_per_step']} 秒 → 雲端；其他 → Jacky 決定。</p>
<table><tr><th>組</th><th>變數</th><th>每步秒數（中位數，第 {cfg['measure_from_step']} 步起）</th><th>tqdm 平均</th><th>載入秒數</th>
<th>VRAM 峰值 載入／訓練</th><th>RAM 峰值 載入／訓練</th><th>共用記憶體基準</th><th>共用增加 載入／訓練</th><th>步數</th><th>載入 Base</th><th>判定</th></tr>{rows}</table>
<p class="note">{e(out['note'])}</p></html>"""
    (sd / "speed_report.html").write_text(page, encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("tests", "best_test", "overall_text")}, ensure_ascii=False, indent=1))
    print(f"報告：{sd / 'speed_report.html'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train", "should-run", "report"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--test")
    args = ap.parse_args()
    cfg, pipe = load_cfg()
    sd = session_dir(cfg, args.session)
    {"prepare": do_prepare, "train": do_train, "should-run": do_should_run, "report": do_report}[args.mode](cfg, pipe, sd, args)


if __name__ == "__main__":
    main()
