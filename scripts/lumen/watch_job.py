"""監看獨立程序（Jacky 2026-10-24：監看一律以程序是否結束為準，不能只等某一行 log）。

讀執行器寫的 launch.json（pid、out_log、err_log、exit_file）：
- exit_file 出現 → 印出狀態（成功或失敗、退出碼、最後 20 行 log），以該退出碼結束
- 程序已結束但沒有 exit_file（被強制結束等）→ 印出兩個 log 的最後 20 行，退出碼 3
- 否則每 --interval 秒再查；--once 只查一次（執行中退出碼 4）
不需要 psutil（Windows API 查程序），任何環境都可執行。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\watch_job.py --launch <...launch.json> [--interval 60] [--once]
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

STILL_ACTIVE = 259
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def alive(pid):
    k = ctypes.windll.kernel32
    h = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == STILL_ACTIVE
    finally:
        k.CloseHandle(h)


def tail(path, n=20):
    try:
        return Path(path).read_text(encoding="utf-8-sig", errors="replace").strip().splitlines()[-n:]
    except OSError:
        return []


def report_exit(la):
    ex = json.loads(Path(la["exit_file"]).read_text(encoding="utf-8-sig"))
    print(f"{la['job']}：{ex['status']}（退出碼 {ex['exit_code']}，{ex['finished_at']}）")
    if ex.get("error"):
        print(f"錯誤：{ex['error']}")
    for k in ("out_tail", "err_tail"):
        lines = ex.get(k) or []
        if isinstance(lines, str):
            lines = [lines]
        if lines:
            print(f"--- {k}（最後 {len(lines)} 行）")
            print("\n".join(lines))
    rc = ex["exit_code"]
    return rc if isinstance(rc, int) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", required=True)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    la = json.loads(Path(args.launch).read_text(encoding="utf-8-sig"))
    while True:
        if Path(la["exit_file"]).exists():
            sys.exit(report_exit(la))
        if not alive(la["pid"]):
            time.sleep(10)   # 狀態檔可能剛好在寫
            if Path(la["exit_file"]).exists():
                sys.exit(report_exit(la))
            print(f"{la['job']}：程序 {la['pid']} 已結束，但沒有狀態檔（可能被強制結束）")
            for k in ("out_log", "err_log"):
                print(f"--- {k} 最後 20 行")
                print("\n".join(tail(la[k])))
            sys.exit(3)
        if args.once:
            print(f"{la['job']}：執行中（PID {la['pid']}）")
            sys.exit(4)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
