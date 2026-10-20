"""回報目前 GPU 顯存使用狀況（透過 nvidia-smi，不需 torch，任何環境都可執行）。

用法：
    python scripts\\check_vram.py                 # 只回報
    python scripts\\check_vram.py --need 10000    # 可用 < 10000 MiB 時回傳 exit code 1
"""
import argparse
import subprocess
import sys


def query_vram():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    name, total, used, free = [s.strip() for s in out.split(",")]
    return {"name": name, "total": int(total), "used": int(used), "free": int(free)}


def query_processes():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip()
    return [line for line in out.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", type=int, default=0, help="需要的可用顯存（MiB）")
    args = ap.parse_args()

    v = query_vram()
    print(f"GPU   : {v['name']}")
    print(f"總量  : {v['total']} MiB")
    print(f"已用  : {v['used']} MiB")
    print(f"可用  : {v['free']} MiB")
    procs = query_processes()
    if procs:
        print("運算程序（pid, 名稱, MiB）：")
        for p in procs:
            print(f"  {p}")

    if args.need and v["free"] < args.need:
        print(f"\n[不足] 需要 {args.need} MiB，目前可用 {v['free']} MiB；請先關閉佔用顯存的程式。")
        sys.exit(1)
    if args.need:
        print(f"\n[足夠] 需要 {args.need} MiB，目前可用 {v['free']} MiB。")


if __name__ == "__main__":
    main()
