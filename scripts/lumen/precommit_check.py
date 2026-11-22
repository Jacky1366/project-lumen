"""pre-commit 檢查：擋下金鑰、圖片／模型、大檔案（issue #2 步驟 2）。

由 .githooks/pre-commit 呼叫；設定在 configs/precommit.yaml。
只檢查這次 commit 暫存（staged）的內容，不看工作目錄。

    python scripts/lumen/precommit_check.py            # 檢查 staged 檔案（hook 用）
    python scripts/lumen/precommit_check.py --all      # 檢查所有已追蹤檔案（手動稽核用）

發現問題時印出「檔案：原因」並以 exit 1 結束；權杖只印出種類與行號，不印內容。
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "precommit.yaml"


@dataclass
class Problem:
    path: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def load_config(path: Path = CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_file(path: str, size: int, content: bytes | None, cfg: dict) -> list[Problem]:
    """檢查單一檔案。content 為 None 表示不檢查內容（例如刪除）。"""
    problems: list[Problem] = []
    p = PurePosixPath(path.replace("\\", "/"))
    name = p.name
    ext = p.suffix.lower()

    if ext in {e.lower() for e in cfg.get("blocked_extensions", [])}:
        problems.append(Problem(path, f"副檔名 {ext} 不得進 git（圖片、模型或資料庫請放 L:\\LumenData）"))

    allowed = set(cfg.get("allowed_names", []))
    if name not in allowed:
        for pat in cfg.get("blocked_names", []):
            if fnmatch.fnmatch(name, pat):
                problems.append(Problem(path, f"檔名符合 {pat!r}（可能含機密）"))
                break

    max_bytes = int(cfg.get("max_bytes", 1048576))
    if size > max_bytes:
        problems.append(Problem(path, f"檔案 {size:,} bytes 超過上限 {max_bytes:,}"))

    skip = {s.replace("\\", "/") for s in cfg.get("skip_content_paths", [])}
    if content is not None and str(p) not in skip and b"\x00" not in content[:8192]:
        text = content.decode("utf-8", errors="replace")
        for kind, pat in cfg.get("secret_patterns", {}).items():
            rx = re.compile(pat)
            for lineno, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    problems.append(Problem(path, f"第 {lineno} 行疑似 {kind} 權杖（內容不印出）"))
                    break
    return problems


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True).stdout


def staged_files() -> list[str]:
    out = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    return [s for s in out.decode("utf-8").split("\0") if s]


def tracked_files() -> list[str]:
    out = _git("ls-files", "-z")
    return [s for s in out.decode("utf-8").split("\0") if s]


def blob(path: str, staged: bool) -> bytes:
    return _git("show", f":{path}") if staged else (REPO / path).read_bytes()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="檢查所有已追蹤檔案（工作目錄版本）")
    args = ap.parse_args(argv)

    cfg = load_config()
    files = tracked_files() if args.all else staged_files()
    problems: list[Problem] = []
    for f in files:
        try:
            data = blob(f, staged=not args.all)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue  # 已刪除或為 submodule
        problems += check_file(f, len(data), data, cfg)

    if problems:
        sys.stdout.reconfigure(encoding="utf-8")
        print("pre-commit 檢查未通過（設定：configs/precommit.yaml）：")
        for pr in problems:
            print(f"  - {pr}")
        print("確認是誤判時，調整 configs/precommit.yaml（需 Jacky 同意）；不要用 --no-verify。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
