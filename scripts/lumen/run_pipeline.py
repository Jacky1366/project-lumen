"""一個指令依序跑完階段 0～7（qc 環境；本身由 scripts\\run_pipeline.ps1 以獨立程序啟動）。

- 續跑（m2-plan §9）：每個階段完成時在 state.json 記錄輸入雜湊（common.stage_inputs）；
  已完成且輸入沒變就跳過，輸入有變（上游重跑、設定檔或資料改動）就重跑；--force 全部重跑，--from N 從階段 N 起重跑
- 雜湊功能加入前完成的階段（舊 run）：補記目前的輸入雜湊並跳過（state.json 註明 hash_note）
- 有階段需要執行時，目前 repo 的設定檔必須與本 run 的快照相同（同一個 run 不可更換設定）；不同就停止
- 長時間階段照原本的方式以獨立程序執行（scripts\\run_stage2.ps1、run_stage5.ps1、run_stage6.ps1；
  ComfyUI 的啟動／關閉、文字條件比對都在這些執行器裡）；CPU 階段直接以 qc 環境執行。
  各階段輸出寫到該 run 的 logs\\stageN.out.log／.err.log（附加）
- 品質關卡 3 → 2 迴圈：配額未滿或入選 0 張時補圖（s1_plan.py --refill → 階段 2 → 階段 3），
  最多 pipeline.yaml gate.max_refill_rounds（各規模）輪；補完仍入選 0 張就停止（不放寬標準）
- --until N：只跑到階段 N（M3 試點跑到 4，不訓練）
- 任何階段出錯就停止（不繼續下一階段）；最後產生 eval\\run_report.html（出錯時也產生到已完成的部分）
- 開跑前：ComfyUI 必須關閉、檢查 VRAM／RAM（pipeline.yaml preflight）；各階段載入模型前另外再檢查

用法（一般由 scripts\\run_pipeline.ps1 啟動）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\run_pipeline.py --run 20261021_smoke003 --scale smoke --seed 20261023
    ... --dry-run   只列出各階段會跳過或執行，不執行
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, EXIT_NO_SELECTION, STAGES, images_on_c_drive, load, max_refill_rounds,  # noqa: E402
                    now_iso, read_json, record_input_hash, run_dir, snapshot_diff, stage_status)

ENVS = Path(r"C:\Lumen\envs")
QC = str(ENVS / "qc" / "Scripts" / "python.exe")
COMFY = str(ENVS / "comfy" / "Scripts" / "python.exe")
LUMEN = APP_DIR / "scripts" / "lumen"
RUNNERS = {"stage2": "run_stage2.ps1", "stage5": "run_stage5.ps1", "stage6": "run_stage6.ps1"}


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


def comfy_running(pipe):
    import requests
    try:
        requests.get(pipe["comfy"]["url"] + "/system_stats", timeout=2)
        return True
    except requests.RequestException:
        return False


class Pipeline:
    def __init__(self, args, char, pipe, rd):
        self.args, self.char, self.pipe, self.rd = args, char, pipe, rd
        self.ran = []

    def command(self, stage):
        a, c = self.args, ["--character", self.args.character, "--run", self.args.run]
        if stage in RUNNERS:
            ps = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                  str(APP_DIR / "scripts" / RUNNERS[stage]), "-Run", a.run, "-Character", a.character]
            return ps + (["-Scale", a.scale] if stage in ("stage5", "stage6") else [])
        script = {"stage0": "s0_reference.py", "stage1": "s1_plan.py", "stage3": "s3_gate.py",
                  "stage4": "s4_caption.py", "stage7": "s7_iterate.py"}[stage]
        extra = {"stage0": ["--seed", str(a.seed)] if a.seed is not None else [],
                 "stage1": ["--scale", a.scale],
                 "stage3": ["--force"] if self.forced(stage) else [],
                 "stage7": ["--scale", a.scale]}.get(stage, [])
        return [QC, "-X", "utf8", str(LUMEN / script), *c, *extra]

    def execute(self, name, cmd):
        """執行一個子程序，輸出附加到 logs\\<name>.out.log／.err.log；回傳結束代碼。"""
        logs = self.rd / "logs"
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        t0 = time.perf_counter()
        with open(logs / f"{name}.out.log", "a", encoding="utf-8") as out, \
                open(logs / f"{name}.err.log", "a", encoding="utf-8") as err:
            out.write(f"\n===== {now_iso()} run_pipeline：{' '.join(cmd)}\n")
            out.flush()
            rc = subprocess.run(cmd, cwd=APP_DIR, env=env, stdout=out, stderr=err,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        log(f"  {name} 結束代碼 {rc}，{round(time.perf_counter() - t0, 1)}s（log：logs\\{name}.out.log）")
        if rc:
            tail = (logs / f"{name}.err.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
            tail += (logs / f"{name}.out.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
            for line in tail:
                log(f"    | {line}")
        return rc

    def forced(self, stage):
        n = STAGES.index(stage)
        return self.args.force or (self.args.from_stage is not None and n >= self.args.from_stage)

    def decide(self, stage):
        """回傳 (要不要執行, 理由)。"""
        if self.forced(stage):
            return True, "--force／--from"
        status, changed = stage_status(self.rd, stage)
        if status == "unchanged":
            return False, "已完成，輸入沒變"
        if status == "no_hash":
            return False, "已完成（雜湊功能加入前）；補記目前的輸入雜湊"
        if status == "changed":
            return True, f"輸入有變：{', '.join(changed[:6])}{' …' if len(changed) > 6 else ''}"
        return True, "尚未完成"

    def run_stage(self, stage):
        rc = self.execute(stage, self.command(stage))
        self.ran.append(stage)
        return rc

    def gate_loop(self):
        """階段 3 與補圖迴圈；回傳 None（繼續）或停止理由。"""
        max_rounds = max_refill_rounds(self.pipe, self.args.scale)
        while True:
            rc = self.run_stage("stage3")
            if rc not in (0, EXIT_NO_SELECTION):
                return f"階段 3 失敗（結束代碼 {rc}）"
            s3 = read_json(self.rd / "eval" / "stage3.json", {})
            shots = read_json(self.rd / "plan" / "shot_list.json", [])
            rounds = max((s["round"] for s in shots), default=0)
            need = rc == EXIT_NO_SELECTION or not s3.get("quota_filled")
            log(f"  品質關卡：入選 {s3.get('selected')}／{s3.get('images')}；配額 "
                f"{ {g: v['missing'] for g, v in s3.get('quota', {}).items()} }（缺額）；已補圖 {rounds} 輪")
            if not need:
                return None
            if rounds >= max_rounds:
                if rc == EXIT_NO_SELECTION:
                    return f"補圖 {rounds} 輪後品質關卡仍入選 0 張，停止（不放寬標準）"
                log(f"  配額未滿，已達補圖上限 {max_rounds} 輪，以目前入選的圖繼續")
                return None
            log(f"  補圖第 {rounds + 1} 輪：s1_plan.py --refill → 階段 2 → 階段 3")
            rc = self.execute("stage1", [QC, "-X", "utf8", str(LUMEN / "s1_plan.py"), "--character",
                                         self.args.character, "--run", self.args.run, "--scale", self.args.scale,
                                         "--refill"])
            if rc:
                return f"補抽拍攝項目失敗（結束代碼 {rc}）"
            if self.run_stage("stage2"):
                return "補圖的階段 2 失敗"

    def run(self):
        a, rd = self.args, self.rd
        plan = []
        for stage in STAGES:
            if a.until is not None and STAGES.index(stage) > a.until:
                log(f"{stage}: 不執行（--until {a.until}）")
                continue
            go, why = self.decide(stage)
            plan.append((stage, go, why))
            log(f"{stage}: {'執行' if go else '跳過'}（{why}）")
        if a.dry_run:
            return 0
        todo = [s for s, go, _ in plan if go]
        if todo:
            diff = snapshot_diff(rd, a.character)
            if diff:
                log(f"停止：目前 repo 的 {diff} 與本 run 的快照不同；同一個 run 不可更換設定，請開新的 run")
                return 2
            if comfy_running(self.pipe):
                log("停止：ComfyUI 仍在執行；請先執行 scripts\\stop_comfy.ps1")
                return 2
            # qc 環境沒有 psutil：VRAM／RAM 檢查在 comfy 環境執行（與階段 2、6 相同的 preflight）
            rc = subprocess.run([COMFY, "-X", "utf8", "-c", "import sys; sys.path.insert(0, r'%s'); from common import "
                                 "load, preflight; preflight(load('%s')[1])" % (LUMEN, a.character)],
                                cwd=APP_DIR, capture_output=True, text=True, encoding="utf-8")
            for line in (rc.stdout + rc.stderr).strip().splitlines():
                log(f"  {line}")
            if rc.returncode:
                log("停止：開跑前 VRAM／RAM 檢查未通過")
                return 2
        c_before = set(images_on_c_drive())
        stop = None
        rerun = False  # 上游有階段重跑後，下游一律重新判斷（雜湊會反映上游輸出的變化）
        for stage, go, why in plan:
            if rerun:
                go, why = self.decide(stage)
                if go:
                    log(f"{stage}: 執行（{why}）")
            if not go:
                if stage_status(rd, stage)[0] == "no_hash":
                    record_input_hash(rd, stage, note=f"雜湊功能加入前完成；{now_iso()} 由 run_pipeline 補記")
                continue
            rerun = True
            log(f"== {stage} 開始")
            if stage == "stage3":
                stop = self.gate_loop()
            else:
                rc = self.run_stage(stage)
                if rc:
                    stop = f"{stage} 失敗（結束代碼 {rc}）"
            if stop:
                break
            if stage_status(rd, stage)[0] != "unchanged":
                stop = f"{stage} 結束但 state.json 沒有完成紀錄"
                break
            log(f"== {stage} 完成")
        new_c = sorted(set(images_on_c_drive()) - c_before)
        if new_c:
            log(f"C 槽 ComfyUI 新圖片：{new_c}")
            stop = stop or "C 槽出現新圖片"
        if (rd / "plan" / "targets.json").exists() and (rd / "eval" / "stage3.json").exists():  # M3 起
            if self.execute("gate_report", [QC, "-X", "utf8", str(LUMEN / "gate_report.py"), "--character",
                                            a.character, "--run", a.run]) == 0:
                log(f"品質關卡報告：{rd / 'eval' / 'gate_report.html'}")
        if (rd / "eval" / "stage0.json").exists():
            if self.execute("run_report", [QC, "-X", "utf8", str(LUMEN / "run_report.py"), "--character",
                                           a.character, "--run", a.run]) == 0:
                log(f"總報告：{rd / 'eval' / 'run_report.html'}")
        log(f"本次執行的階段：{self.ran or '無（全部跳過）'}")
        if stop:
            log(f"停止：{stop}")
            return 1
        log("全部階段完成")
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="luna")
    ap.add_argument("--run", required=True)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--seed", type=int, help="新 run 的抽樣種子（傳給階段 0；已有快照時以快照為準）")
    ap.add_argument("--force", action="store_true", help="全部階段重跑（階段內已完成的圖片仍跳過，不刪除結果）")
    ap.add_argument("--from", dest="from_stage", type=int, choices=range(8), help="從階段 N 起重跑")
    ap.add_argument("--until", type=int, choices=range(8), help="只跑到階段 N（例如試點跑到 4：不訓練）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    log(f"run_pipeline：{rd}（規模 {args.scale}）")
    sys.exit(Pipeline(args, char, pipe, rd).run())


if __name__ == "__main__":
    main()
