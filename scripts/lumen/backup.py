"""L:\\LumenData 備份到 Backblaze B2（issue #1；docs/architecture.md 第 9 節；設定 configs/backup.yaml）。

在 ops 環境執行（C:\\Lumen\\envs\\ops，含 b2sdk）：

    python scripts/lumen/backup.py plan [--hash]          # 只讀：分類並列出上傳清單（不需金鑰）
    python scripts/lumen/backup.py upload [--class C ...] [--dry-run]
    python scripts/lumen/backup.py restore --to DIR [--class C ...]
    python scripts/lumen/backup.py verify --to DIR        # 還原資料夾與原檔逐檔比對 SHA-256
    python scripts/lumen/backup.py db-snapshot            # lumen.db 一致性快照（階段 3 起）
    python scripts/lumen/backup.py daily                  # db-snapshot ＋ 上傳「不可重建」（排程用）

規則：
- 只讀 data_root 的資料；不刪、不搬、不改任何原檔。輸出只寫到 <data_root>/logs/backup/
- 沒有 B2 金鑰時印提醒並以 exit 0 結束（architecture.md 第 9 節：不在就跳過並提醒，不報錯）
- 上傳只送 B2 上沒有或 SHA-256 不同的檔案；中斷後重跑會從沒傳完的地方繼續
- 還原目的地必須是不存在或空的資料夾，而且不能在 C 槽（規則 12）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Protocol

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secrets_check  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "backup.yaml"
UPLOAD_ORDER = ("irreplaceable", "cloud_required", "backup_only")


# ---------------------------------------------------------------- 設定與分類

def load_config(path: Path = CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    known = set(cfg["classes"])
    for r in cfg["rules"]:
        if r["class"] not in known:
            raise ValueError(f"規則 {r['name']} 的類別 {r['class']} 不在 classes 裡")
    return cfg


def glob_to_regex(pattern: str) -> re.Pattern:
    """* = 不跨資料夾、** = 任意層（含零層）、? = 單一字元；不分大小寫。"""
    p = pattern.replace("\\", "/")
    out, i = [], 0
    while i < len(p):
        if p.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif p.startswith("**", i):
            out.append(".*")
            i += 2
        elif p[i] == "*":
            out.append("[^/]*")
            i += 1
        elif p[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(p[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


@dataclass
class _Rule:
    name: str
    cls: str
    include: list[re.Pattern]
    exclude: list[re.Pattern]


class Classifier:
    def __init__(self, cfg: dict):
        self.rules: list[_Rule] = []
        for r in cfg["rules"]:
            inc = list(r.get("include", []))
            if "include_from" in r:  # 完整路徑清單（不含萬用字元，等同精確比對）
                inc += list(cfg.get(r["include_from"], []))
            self.rules.append(_Rule(r["name"], r["class"],
                                    [glob_to_regex(x) for x in inc],
                                    [glob_to_regex(x) for x in r.get("exclude", [])]))
        self.ignore = [glob_to_regex(x) for x in cfg.get("ignore", [])]

    def ignored(self, rel: str) -> bool:
        return any(rx.match(rel) for rx in self.ignore)

    def classify(self, rel: str) -> tuple[str | None, str | None]:
        rel = rel.replace("\\", "/")
        for r in self.rules:
            if any(rx.match(rel) for rx in r.include) and not any(rx.match(rel) for rx in r.exclude):
                return r.cls, r.name
        return None, None


# ---------------------------------------------------------------- 掃描

@dataclass
class Entry:
    rel: str
    size: int
    mtime_ns: int
    cls: str | None
    rule: str | None
    sha256: str | None = None


def scan(root: Path, cfg: dict) -> list[Entry]:
    clf = Classifier(cfg)
    entries: list[Entry] = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            if clf.ignored(rel):
                continue
            st = full.stat()
            cls, rule = clf.classify(rel)
            entries.append(Entry(rel, st.st_size, st.st_mtime_ns, cls, rule))
    entries.sort(key=lambda e: e.rel.lower())
    return entries


def summarize(entries: list[Entry]) -> dict:
    by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_rule: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    by_top: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for e in entries:
        c = e.cls or "UNCLASSIFIED"
        for d, k in ((by_class, c), (by_rule, (c, e.rule or "-")), (by_top, (c, e.rel.split("/")[0]))):
            d[k][0] += e.size
            d[k][1] += 1
    return {
        "by_class": {k: {"bytes": v[0], "files": v[1]} for k, v in by_class.items()},
        "by_rule": [{"class": k[0], "rule": k[1], "bytes": v[0], "files": v[1]} for k, v in sorted(by_rule.items())],
        "by_top": [{"class": k[0], "folder": k[1], "bytes": v[0], "files": v[1]} for k, v in sorted(by_top.items())],
        "unclassified": [e.rel for e in entries if e.cls is None],
    }


def _gb(n: int) -> str:
    return f"{n / 1024**3:,.2f} GB"


def summary_markdown(summ: dict, cfg: dict) -> str:
    lines = ["# 備份清單摘要", "", f"產生時間：{datetime.now():%Y-%m-%d %H:%M}", "",
             "| 類別 | 大小 | 檔案數 | 上傳 |", "| --- | --- | --- | --- |"]
    order = list(UPLOAD_ORDER) + ["skip", "UNCLASSIFIED"]
    for c in order:
        if c in summ["by_class"]:
            v = summ["by_class"][c]
            label = cfg["classes"].get(c, {}).get("label", c)
            up = "是" if cfg["classes"].get(c, {}).get("upload") else "否"
            lines.append(f"| {label}（{c}） | {_gb(v['bytes'])} | {v['files']:,} | {up} |")
    lines += ["", "## 依規則", "", "| 類別 | 規則 | 大小 | 檔案數 |", "| --- | --- | --- | --- |"]
    for r in sorted(summ["by_rule"], key=lambda r: (order.index(r["class"]) if r["class"] in order else 99, -r["bytes"])):
        lines.append(f"| {r['class']} | {r['rule']} | {_gb(r['bytes'])} | {r['files']:,} |")
    lines += ["", "## 依頂層資料夾", "", "| 類別 | 資料夾 | 大小 | 檔案數 |", "| --- | --- | --- | --- |"]
    for r in sorted(summ["by_top"], key=lambda r: (order.index(r["class"]) if r["class"] in order else 99, r["folder"])):
        lines.append(f"| {r['class']} | {r['folder']} | {_gb(r['bytes'])} | {r['files']:,} |")
    if summ["unclassified"]:
        lines += ["", f"## 未分類（{len(summ['unclassified'])}）— 必須為 0", ""]
        lines += [f"- {p}" for p in summ["unclassified"][:200]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- SHA-256

def sha256_file(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


class ShaCache:
    """相對路徑 → [大小, 修改時間 ns, sha256]；大小與修改時間不變就沿用。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, list] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        self.dirty = 0

    def get(self, root: Path, e: Entry) -> str:
        hit = self.data.get(e.rel)
        if hit and hit[0] == e.size and hit[1] == e.mtime_ns:
            return hit[2]
        sha = sha256_file(root / e.rel)
        self.data[e.rel] = [e.size, e.mtime_ns, sha]
        self.dirty += 1
        if self.dirty >= 200:
            self.save()
        return sha

    def save(self) -> None:
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)
        self.dirty = 0


# ---------------------------------------------------------------- 儲存端

@dataclass
class RemoteFile:
    name: str
    size: int
    sha256: str | None


class Storage(Protocol):
    def list(self, prefix: str) -> dict[str, RemoteFile]: ...
    def upload(self, local: Path, name: str, sha256: str) -> None: ...
    def download(self, name: str, dest: Path) -> None: ...


class DirStorage:
    """以本機資料夾模擬 bucket（只供測試；不提供 CLI，B2 前不做暫時備份）。"""

    def __init__(self, root: Path):
        self.root = root

    def list(self, prefix: str) -> dict[str, RemoteFile]:
        out = {}
        base = self.root / prefix
        if not base.exists():
            return out
        for p in base.rglob("*"):
            if p.is_file() and not p.name.endswith(".sha256"):
                name = p.relative_to(self.root).as_posix()
                side = p.with_name(p.name + ".sha256")
                out[name] = RemoteFile(name, p.stat().st_size, side.read_text() if side.exists() else None)
        return out

    def upload(self, local: Path, name: str, sha256: str) -> None:
        dest = self.root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(local.read_bytes())
        dest.with_name(dest.name + ".sha256").write_text(sha256)

    def download(self, name: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((self.root / name).read_bytes())


class B2Storage:
    def __init__(self, bucket_name: str, key_id: str, app_key: str):
        from b2sdk.v2 import B2Api, InMemoryAccountInfo  # 只在 ops 環境需要

        api = B2Api(InMemoryAccountInfo())
        api.authorize_account("production", key_id, app_key)
        self.bucket = api.get_bucket_by_name(bucket_name)

    def list(self, prefix: str) -> dict[str, RemoteFile]:
        out = {}
        for fv, _folder in self.bucket.ls(prefix, recursive=True, latest_only=True):
            out[fv.file_name] = RemoteFile(fv.file_name, fv.size, (fv.file_info or {}).get("sha256"))
        return out

    def upload(self, local: Path, name: str, sha256: str) -> None:
        self.bucket.upload_local_file(local_file=str(local), file_name=name, file_info={"sha256": sha256})

    def download(self, name: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.bucket.download_file_by_name(name).save_to(str(dest))


def open_b2(cfg: dict) -> B2Storage | None:
    creds = secrets_check.credentials("b2")
    if creds is None:
        return None
    return B2Storage(cfg["b2"]["bucket"], creds["B2_KEY_ID"], creds["B2_APPLICATION_KEY"])


# ---------------------------------------------------------------- 動作

def remote_name(cfg: dict, rel: str) -> str:
    return f"{cfg['b2']['prefix'].strip('/')}/{rel}"


def ordered_uploads(entries: Iterable[Entry], classes: list[str]) -> Iterator[Entry]:
    for c in UPLOAD_ORDER:
        if c in classes:
            yield from (e for e in entries if e.cls == c)


def do_upload(root: Path, cfg: dict, entries: list[Entry], storage: Storage, classes: list[str],
              cache: ShaCache, log_path: Path | None, dry_run: bool = False) -> dict:
    remote = storage.list(cfg["b2"]["prefix"].strip("/") + "/")
    stats = {"uploaded": 0, "skipped_same": 0, "bytes": 0, "would_upload": 0}
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        for e in ordered_uploads(entries, classes):
            sha = cache.get(root, e)
            name = remote_name(cfg, e.rel)
            r = remote.get(name)
            if r and r.sha256 == sha and r.size == e.size:
                stats["skipped_same"] += 1
                continue
            if dry_run:
                stats["would_upload"] += 1
                stats["bytes"] += e.size
                continue
            t0 = time.time()
            storage.upload(root / e.rel, name, sha)
            stats["uploaded"] += 1
            stats["bytes"] += e.size
            if log:
                log.write(json.dumps({"rel": e.rel, "class": e.cls, "size": e.size, "sha256": sha,
                                      "seconds": round(time.time() - t0, 1),
                                      "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
                log.flush()
    finally:
        cache.save()
        if log:
            log.close()
    return stats


def check_restore_target(target: Path) -> None:
    t = target.resolve()
    if t.drive.upper() == "C:":
        raise SystemExit("還原目的地不能在 C 槽（規則 12：圖片只能存在 L:\\LumenData）")
    if t.exists() and any(t.iterdir()):
        raise SystemExit(f"還原目的地必須是不存在或空的資料夾：{t}")


def do_restore(cfg: dict, storage: Storage, target: Path, classes: list[str] | None,
               entries: list[Entry] | None) -> dict:
    """從儲存端下載到 target，並以儲存端記錄的 sha256 驗證。classes 指定時只還原那些類別（依 entries 判斷）。"""
    prefix = cfg["b2"]["prefix"].strip("/") + "/"
    remote = storage.list(prefix)
    wanted = None
    if classes and entries is not None:
        wanted = {remote_name(cfg, e.rel) for e in entries if e.cls in classes}
    stats = {"restored": 0, "bytes": 0, "sha_mismatch": [], "no_sha": []}
    for name, r in sorted(remote.items()):
        if wanted is not None and name not in wanted:
            continue
        dest = target / name[len(prefix):]
        storage.download(name, dest)
        stats["restored"] += 1
        stats["bytes"] += r.size
        if r.sha256 is None:
            stats["no_sha"].append(name)
        elif sha256_file(dest) != r.sha256:
            stats["sha_mismatch"].append(name)
    return stats


def do_verify(root: Path, target: Path, entries: list[Entry], cache: ShaCache, classes: list[str]) -> dict:
    """還原資料夾的每個檔案都要存在且 SHA 與原檔相同。"""
    res = {"checked": 0, "missing": [], "mismatch": []}
    for e in ordered_uploads(entries, classes):
        res["checked"] += 1
        p = target / e.rel
        if not p.exists():
            res["missing"].append(e.rel)
        elif sha256_file(p) != cache.get(root, e):
            res["mismatch"].append(e.rel)
    cache.save()
    return res


def db_snapshot(cfg: dict) -> Path | None:
    db = cfg.get("db") or {}
    if not db.get("path") or not db.get("snapshot_dir"):
        print("[提醒] lumen.db 尚未建立（configs/backup.yaml 的 db.path 為 null；階段 3 設定），跳過快照", file=sys.stderr)
        return None
    src = Path(db["path"])
    if not src.exists():
        print(f"[提醒] 找不到 {src}，跳過快照", file=sys.stderr)
        return None
    out_dir = Path(db["snapshot_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"lumen_{datetime.now():%Y%m%d}.db"
    if dest.exists():
        print(f"今天的快照已存在：{dest}")
        return dest
    tmp = dest.with_suffix(".db.tmp")
    # sqlite3 的 with 只 commit 不關閉；Windows 上沒關閉就無法改名，所以用 closing
    with closing(sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)) as s, \
         closing(sqlite3.connect(tmp)) as d:
        s.backup(d)
    with closing(sqlite3.connect(tmp)) as d:
        ok = d.execute("PRAGMA integrity_check").fetchone()[0]
    if ok != "ok":
        raise SystemExit(f"快照完整性檢查失敗：{ok}")
    os.replace(tmp, dest)
    print(f"快照：{dest}")
    return dest


# ---------------------------------------------------------------- CLI

def _out_dir(root: Path, cfg: dict) -> Path:
    d = root / cfg["output_dir"] / datetime.now().strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_plan(root: Path, cfg: dict, args) -> int:
    entries = scan(root, cfg)
    if args.hash:
        cache = ShaCache(root / cfg["sha_cache"])
        for e in entries:
            if e.cls in UPLOAD_ORDER:
                e.sha256 = cache.get(root, e)
        cache.save()
    summ = summarize(entries)
    out = _out_dir(root, cfg)
    with open(out / "plan.json", "w", encoding="utf-8") as f:
        json.dump({"data_root": str(root), "created_at": datetime.now().isoformat(timespec="seconds"),
                   "summary": summ, "files": [asdict(e) for e in entries]}, f, ensure_ascii=False, indent=1)
    md = summary_markdown(summ, cfg)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"清單：{out / 'plan.json'}")
    if summ["unclassified"]:
        print(f"錯誤：{len(summ['unclassified'])} 個檔案沒有分類（見 summary.md）", file=sys.stderr)
        return 1
    return 0


def cmd_upload(root: Path, cfg: dict, args) -> int:
    storage = open_b2(cfg)
    if storage is None:
        return 0
    entries = scan(root, cfg)
    if any(e.cls is None for e in entries):
        print("有未分類的檔案，先執行 plan 修正 configs/backup.yaml", file=sys.stderr)
        return 1
    out = _out_dir(root, cfg)
    stats = do_upload(root, cfg, entries, storage, args.cls or list(UPLOAD_ORDER),
                      ShaCache(root / cfg["sha_cache"]), out / "upload.jsonl", dry_run=args.dry_run)
    (out / "upload_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


def cmd_restore(root: Path, cfg: dict, args) -> int:
    target = Path(args.to)
    check_restore_target(target)
    storage = open_b2(cfg)
    if storage is None:
        return 0
    entries = scan(root, cfg) if args.cls else None
    stats = do_restore(cfg, storage, target, args.cls, entries)
    print(json.dumps({**stats, "sha_mismatch": len(stats["sha_mismatch"]), "no_sha": len(stats["no_sha"])}, ensure_ascii=False))
    return 1 if stats["sha_mismatch"] else 0


def cmd_verify(root: Path, cfg: dict, args) -> int:
    entries = scan(root, cfg)
    res = do_verify(root, Path(args.to), entries, ShaCache(root / cfg["sha_cache"]), args.cls or list(UPLOAD_ORDER))
    print(json.dumps({"checked": res["checked"], "missing": len(res["missing"]), "mismatch": len(res["mismatch"])}))
    for p in (res["missing"] + res["mismatch"])[:50]:
        print("  -", p)
    return 1 if res["missing"] or res["mismatch"] else 0


def cmd_daily(root: Path, cfg: dict, args) -> int:
    db_snapshot(cfg)
    args.cls, args.dry_run = ["irreplaceable"], False
    return cmd_upload(root, cfg, args)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="只讀：分類並列出清單")
    p.add_argument("--hash", action="store_true", help="同時計算要上傳檔案的 SHA-256（慢，有快取）")
    for name in ("upload", "restore", "verify"):
        q = sub.add_parser(name)
        q.add_argument("--class", dest="cls", action="append", choices=list(UPLOAD_ORDER))
        if name == "upload":
            q.add_argument("--dry-run", action="store_true")
        else:
            q.add_argument("--to", required=True)
    sub.add_parser("db-snapshot")
    sub.add_parser("daily")
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    root = Path(cfg["data_root"])
    if args.cmd == "db-snapshot":
        db_snapshot(cfg)
        return 0
    if not root.exists():
        print(f"找不到 {root}（USB 未接上？）", file=sys.stderr)
        return 1
    return {"plan": cmd_plan, "upload": cmd_upload, "restore": cmd_restore,
            "verify": cmd_verify, "daily": cmd_daily}[args.cmd](root, cfg, args)


if __name__ == "__main__":
    sys.exit(main())
