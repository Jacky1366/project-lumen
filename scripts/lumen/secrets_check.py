"""外部服務金鑰佔位（issue #1；docs/architecture.md 第 9 節「帳號佔位」）。

金鑰放在 Windows 使用者環境變數（不貼進對話、不進 git）。本模組只回報「有／沒有」，
任何情況都不印出、不寫出金鑰內容。沒有金鑰時提醒並讓呼叫端跳過該功能，不報錯。

    python scripts/lumen/secrets_check.py        # 列出各服務是否就緒

讀取順序：目前程序的環境變數 → Windows 使用者環境變數（HKCU\\Environment）。
後者讓「Claude Code 開著時才新增的變數」不必重開也讀得到。
"""
from __future__ import annotations

import os
import sys

# 服務 → (環境變數, 沒有金鑰時的行為)。對應 architecture.md 第 9 節的表
SERVICES: dict[str, tuple[tuple[str, ...], str]] = {
    "runpod": (("RUNPOD_API_KEY",), "任務留在本機跑"),
    "b2": (("B2_KEY_ID", "B2_APPLICATION_KEY"), "只做本機備份提醒，不上傳"),
    "gemini": (("GEMINI_API_KEY",), "精修跳過 Gemini 組"),
}


def _user_env(name: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            v, _ = winreg.QueryValueEx(k, name)
            return str(v) if v else None
    except OSError:
        return None


def get_secret(name: str) -> str | None:
    """回傳金鑰值或 None。呼叫端不得印出或寫入回傳值。"""
    v = os.environ.get(name)
    if v:
        return v
    return _user_env(name)


def service_ready(service: str, *, warn: bool = True) -> bool:
    """該服務的金鑰是否都在。沒有時（warn=True）印一行提醒到 stderr，回傳 False，不丟例外。"""
    names, fallback = SERVICES[service]
    missing = [n for n in names if not get_secret(n)]
    if missing and warn:
        print(f"[提醒] {service}：缺少環境變數 {', '.join(missing)} → {fallback}", file=sys.stderr)
    return not missing


def credentials(service: str) -> dict[str, str] | None:
    """金鑰齊全時回傳 {變數名: 值}，否則提醒並回傳 None。"""
    if not service_ready(service):
        return None
    names, _ = SERVICES[service]
    return {n: get_secret(n) for n in names}  # type: ignore[misc]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for svc, (names, fallback) in SERVICES.items():
        ok = service_ready(svc, warn=False)
        state = "就緒" if ok else f"未設定（{fallback}）"
        print(f"{svc:8s} {state:24s} {', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
