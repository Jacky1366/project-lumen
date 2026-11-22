"""素材庫 lumen.db（階段 3，issue #3；docs/architecture.md 第 4 節）。

- 只用 Python 內建 sqlite3
- 位置：configs/db.yaml 的 db_path（L:\\LumenData\\db\\lumen.db，Jacky 2026-11-22）
- 只新增不覆寫：APPEND_ONLY 的資料表裝了 trigger，UPDATE／DELETE 一律被擋（sqlite3.IntegrityError）
- 查詢：lumen.db.queries（`python -m lumen.db query <名稱>`）
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import yaml

SCHEMA_VERSION = 1
SCHEMA_FILE = Path(__file__).with_name("schema.sql")
REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "db.yaml"

APPEND_ONLY = ("images", "image_files", "measurements", "sessions", "labels", "pairs", "edits", "canon",
               "datasets", "models", "runs", "decisions", "schema_version")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(path: Path = CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _append_only_triggers() -> str:
    out = []
    for t in APPEND_ONLY:
        for op in ("UPDATE", "DELETE"):
            out.append(f"CREATE TRIGGER IF NOT EXISTS ao_{t}_{op.lower()} BEFORE {op} ON {t} "
                       f"BEGIN SELECT RAISE(ABORT, 'lumen.db is append-only: {op} on {t} is not allowed'); END;")
    return "\n".join(out)


def connect(path: str | Path, create: bool = False) -> sqlite3.Connection:
    """開啟 lumen.db。create=True 時建立 schema（已存在則不動）。"""
    p = Path(path)
    if not create and not p.exists():
        raise FileNotFoundError(f"找不到 {p}（先執行 db_import.py import）")
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    if create:
        init_schema(con)
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))
    con.executescript(_append_only_triggers())
    if not con.execute("SELECT 1 FROM schema_version WHERE version = ?", (SCHEMA_VERSION,)).fetchone():
        con.execute("INSERT INTO schema_version VALUES (?, ?, ?)", (SCHEMA_VERSION, now_iso(), "initial schema (#3)"))
    con.commit()


# ---------------------------------------------------------------- 像素 SHA

def pixel_sha(path: str | Path) -> tuple[str, int, int]:
    """(像素 SHA-256, 寬, 高)；同 scripts/lumen/pool_analysis.sha256_pixels（尺寸字串＋RGB 位元組）。"""
    from PIL import Image
    with open(path, "rb") as fh:
        im = Image.open(fh).convert("RGB")
        return hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest(), im.size[0], im.size[1]


# ---------------------------------------------------------------- 路徑樣式

def glob_to_regex(pattern: str) -> re.Pattern:
    """* = 不跨資料夾、** = 任意層（含零層）、? = 單一字元；不分大小寫（同 backup.py）。"""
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


def rel(path: str | Path, root: str | Path) -> str:
    """相對 data_root 的 / 路徑（輸入可以是 Windows 絕對路徑）。"""
    s = str(path).replace("\\", "/")
    r = str(root).replace("\\", "/").rstrip("/") + "/"
    if s.lower().startswith(r.lower()):
        s = s[len(r):]
    return s
