"""列出沒有被現行流程呼叫的一次性程式（issue #2 步驟 5；docs/architecture.md 第 10 節）。只讀，不刪任何檔案。

    python scripts/lumen/find_unused.py [--out <檔案.json>]   # 結果為 JSON；人看的清單在 docs/cleanup-candidates.md

方法（靜態分析）：
1. 引用關係：Python import（AST，含函式內的 import）、任何程式／設定／啟動檔文字中出現的檔名（例如
   .ps1 呼叫 xxx.py、Python 用 subprocess 呼叫 xxx.ps1、"module.py" 字串）。docs/ 裡的提及另外列，不算引用
2. 根（現行流程的入口）：ROOTS；從根出發走引用關係，走得到的都算「現行流程在用」
3. 其餘的程式列為候選，附上：誰引用它、最後 commit 日期、對應的實驗與 L: 資料夾、建議
建議只是建議；刪除清單由 Jacky 核准後才刪（可從 tag pre-cleanup 找回）。
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 現行流程的入口（docs/operating.md、launchers\、architecture.md 第 13 節之後仍要用的）
ROOTS = [
    "scripts/run_pipeline.ps1",            # 階段 0～7 一鍵執行（operating.md 第 1 節）
    "scripts/run_stage2.ps1", "scripts/run_stage5.ps1", "scripts/run_stage6.ps1",
    "scripts/start_comfy.ps1", "scripts/stop_comfy.ps1", "scripts/load_env.ps1",
    "scripts/check_vram.py",
    "scripts/lumen/blind.py",              # 盲測頁（審核 App 之前仍在用）
    "scripts/lumen/blind_cleanup.py",
    "scripts/lumen/watch_job.py",
    "scripts/lumen/check_text_cond.py",    # AI Toolkit patch 驗證（CLAUDE.md M0 紀錄）
    "scripts/lumen/pool_analysis.py",      # 素材庫匯入的基礎（architecture.md 第 4 節）
    "scripts/lumen/web_edit_api.py",       # 外部工具介接層的基礎（architecture.md 第 11 節）
    "scripts/lumen/v02.py", "scripts/run_v02.ps1",  # 最近一輪；v1.0 前仍是範本
    "scripts/lumen/backup.py", "scripts/lumen/secrets_check.py", "scripts/lumen/precommit_check.py",
    "scripts/setup_ops_env.ps1", "scripts/register_backup_task.ps1",
]

# 回歸測試（步驟 7）需要它們的判定邏輯：判定邏輯搬進 lumen/ 並通過測試之前不刪
REGRESSION_SOURCES = {
    "scripts/lumen/eval_lora.py": "v0／v0.1 評估判定（規則 a、b）",
    "scripts/lumen/v01_age2x2.py": "v01_age2x2 判定",
    "scripts/lumen/m6_base.py": "m6_base run002 判定",
}

SCAN_GLOBS = ["scripts/**/*.py", "scripts/**/*.ps1", "launchers/*.bat", "configs/**/*.yaml",
              "configs/**/*.yml", "configs/**/*.json", ".githooks/*", "tests/**/*.py"]
CODE_GLOBS = ["scripts/**/*.py", "scripts/**/*.ps1"]


def git_files(globs: list[str]) -> list[str]:
    specs = [f":(glob){g}" for g in globs]  # 沒有 glob magic 時 git 的 ** 不會比對零層資料夾
    out = subprocess.run(["git", "ls-files", "-z", "--", *specs], cwd=REPO, capture_output=True, check=True)
    return sorted({p for p in out.stdout.decode("utf-8").split("\0") if p and "__pycache__" not in p})


def last_commit(path: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%ad", "--date=short", "--", path],
                         cwd=REPO, capture_output=True, text=True)
    return out.stdout.strip() or "-"


def read(path: str) -> str:
    return (REPO / path).read_text(encoding="utf-8-sig", errors="replace")


def strip_comments(path: str, text: str) -> str:
    """PowerShell／bat／YAML 的註解不算引用（說明文字常提到其他腳本）。"""
    if path.endswith(".ps1"):
        text = re.sub(r"<#.*?#>", "", text, flags=re.S)
        return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    if path.endswith(".bat"):
        return "\n".join(l for l in text.splitlines() if not l.lstrip().upper().startswith(("REM", "::")))
    if path.endswith((".yaml", ".yml")):
        return "\n".join(re.sub(r"(^|\s)#.*$", "", l) for l in text.splitlines())
    return text


def build_graph(code: list[str], scan: list[str]) -> dict[str, set[str]]:
    """回傳 引用者 → 被引用的程式 集合。"""
    by_stem: dict[str, list[str]] = defaultdict(list)
    by_name: dict[str, str] = {}
    for c in code:
        p = Path(c)
        by_name[p.name.lower()] = c
        if p.suffix == ".py":
            by_stem[p.stem].append(c)
    edges: dict[str, set[str]] = defaultdict(set)
    name_rx = re.compile(r"[A-Za-z0-9_\-]+\.(?:py|ps1)\b", re.IGNORECASE)
    def add_names(src: str, text: str) -> None:
        for m in name_rx.findall(text):
            tgt = by_name.get(m.lower())
            if tgt and tgt != src:
                edges[src].add(tgt)

    for src in scan:
        text = read(src)
        if not src.endswith(".py"):
            add_names(src, strip_comments(src, text))
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            add_names(src, text)
            continue
        # Python：只看 import 與「不是 docstring 的字串常數」（subprocess 參數、路徑），不看註解與說明文字
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docstrings.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                add_names(src, node.value)
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                for tgt in by_stem.get(mod.split(".")[-1], []):
                    if tgt != src:
                        edges[src].add(tgt)
    return edges


def reachable(roots: list[str], edges: dict[str, set[str]]) -> set[str]:
    seen, stack = set(), [r for r in roots]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(edges.get(n, ()))
    return seen


def doc_mentions(code: list[str]) -> dict[str, list[str]]:
    docs = git_files(["docs/**/*.md", "*.md"])
    texts = {d: read(d) for d in docs}
    out: dict[str, list[str]] = {}
    for c in code:
        name = Path(c).name
        out[c] = [d for d, t in texts.items() if name in t]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="輸出 JSON 檔（預設印到畫面）")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    code = git_files(CODE_GLOBS)
    # 本檔的設定常數列有其他程式的路徑，不能當成引用
    scan = [s for s in git_files(SCAN_GLOBS) if s != "scripts/lumen/find_unused.py"]
    edges = build_graph(code, scan)
    live = reachable([r for r in ROOTS if r in code], edges)
    referenced_by: dict[str, set[str]] = defaultdict(set)
    for s, ts in edges.items():
        for t in ts:
            referenced_by[t].add(s)
    mentions = doc_mentions(code)
    candidates = [c for c in code if c not in live]

    rows = []
    for c in candidates:
        refs = sorted(referenced_by.get(c, ()))
        rows.append({"path": c, "date": last_commit(c), "refs": refs, "docs": mentions.get(c, []),
                     "regression": REGRESSION_SOURCES.get(c)})
    text = json.dumps({"code": len(code), "live": len(live & set(code)), "candidates": rows,
                       "live_list": sorted(live & set(code))}, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"{len(code)} 個程式，現行流程在用 {len(live & set(code))} 個，候選 {len(rows)} 個 → {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
