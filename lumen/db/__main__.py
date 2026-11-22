"""python -m lumen.db list | query <名稱> [--param k=v ...] [--db <路徑>] [--json]"""
import argparse
import json
import sys

from . import CONFIG, connect, load_config
from .queries import QUERIES, run


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m lumen.db")
    ap.add_argument("--db", help=f"預設讀 {CONFIG.name} 的 db_path")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    q = sub.add_parser("query")
    q.add_argument("name")
    q.add_argument("--param", action="append", default=[], help="k=v")
    q.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for k, (desc, _) in QUERIES.items():
            print(f"{k:24s} {desc}")
        return 0
    con = connect(a.db or load_config()["db_path"])
    rows = run(con, a.name, **dict(p.split("=", 1) for p in a.param))
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    elif rows:
        cols = list(rows[0])
        print("\t".join(cols))
        for r in rows:
            print("\t".join("" if r[c] is None else str(r[c]) for c in cols))
    else:
        print("（沒有資料）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
