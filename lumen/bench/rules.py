"""bench 判定規則（#6；configs\\bench\\rules_v1.yaml）：Wilson 信賴區間、以題為單位的 bootstrap、R1～R3 判定。

輸入是整理好的作答（不讀資料庫）：
  A：[{prompt_id, angle, expression, label, reasons}]，每題一筆正式題（沒有臉部裁切的題 label = None，算「不是」）
  B、C：[{prompt_id, winner}]，winner = new／old／tie（新版是「被選的那張」= new）
"""
from __future__ import annotations

import math
import random

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci_low": lo, "ci_high": hi}


def yes_no_k(row: dict) -> bool:
    return row.get("label") == "yes" and "old" not in (row.get("reasons") or [])


def a_stat(rows: list[dict], angle: str | None = None, expression: str | None = None) -> dict:
    rs = [r for r in rows if (angle is None or r["angle"] == angle) and (expression is None or r["expression"] == expression)]
    return rate(sum(yes_no_k(r) for r in rs), len(rs))


def pair_stat(rows: list[dict]) -> dict:
    """新版勝率：平手不計入分母，另外報告。"""
    w = sum(r["winner"] == "new" for r in rows)
    l_ = sum(r["winner"] == "old" for r in rows)
    t = sum(r["winner"] == "tie" for r in rows)
    out = rate(w, w + l_)
    out.update({"ties": t, "total": len(rows)})
    return out


def bootstrap(rows: list[dict], stat, n: int, seed: int) -> tuple[float | None, float | None]:
    """以題為單位重抽（每題一筆），回傳統計量的 2.5％、97.5％ 分位數。"""
    if not rows:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = stat([rows[rng.randrange(len(rows))] for _ in rows])["rate"]
        if v is not None:
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def check(test: str, st: dict, value: float) -> bool | None:
    if test == "point_ge":
        return None if st["rate"] is None else st["rate"] >= value
    if test == "ci_low_gt":
        return None if st["ci_low"] is None else st["ci_low"] > value
    if test == "ci_low_le":
        return None if st["ci_low"] is None else st["ci_low"] <= value
    raise ValueError(f"未知的檢定 {test}")


def judge(rules: dict, data: dict) -> dict:
    """data：{A: [...], B: [...], C: [...]}（缺的場次 = 尚未作答 → 該條結果 None，整體不判定）。"""
    bs = rules.get("bootstrap") or {}
    out = {"rules": {}, "success": None, "failed": [], "missing": []}
    for name, r in rules["rules"].items():
        rows = data.get(r["session"])
        if rows is None:
            out["rules"][name] = {"passed": None, "reason": f"{r['session']} 場沒有資料"}
            out["missing"].append(name)
            continue
        if r["stat"] == "yes_no_k_rate":
            if r.get("angle"):
                rows = [x for x in rows if x["angle"] == r["angle"]]   # 先篩角度，bootstrap 只在該角度的題裡重抽
            f = a_stat
        elif r["stat"] == "new_win_rate":
            f = pair_stat
        else:
            raise ValueError(f"未知的統計量 {r['stat']}")
        st = f(rows)
        res = {**st, "test": r["test"], "value": r["value"], "passed": check(r["test"], st, r["value"])}
        if bs:
            res["bootstrap_low"], res["bootstrap_high"] = bootstrap(rows, f, bs["n"], bs["seed"])
        out["rules"][name] = res
    need = rules["success"]
    results = [out["rules"][k]["passed"] for k in need]
    out["failed"] = [k for k in need if out["rules"][k]["passed"] is False]
    if out["failed"]:
        out["success"] = False
    elif all(x is True for x in results):
        out["success"] = True
    return out
