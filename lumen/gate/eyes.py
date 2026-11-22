"""閉眼判定與低頭例外（原 scripts/lumen/v02.py eye_closed_reason，2026-11-22 搬入，內容不變）。

- 一般圖：眼睛長寬比平均（ear_mean）< open_min（0.175，Jacky 2026-11-14）或量不到 → eye_closed
- 低頭圖（|pitch| ≥ 15，r["down"]）且有 down_exception（Jacky 2026-11-15）：改用目視標記；標記為 closed_label → eye_closed_visual
- 低頭圖在目視檔沒有標記：停止（sys.exit），不猜
"""
import sys


def eye_closed_reason(r, eo, dex, ex_log):
    """回傳排除原因或 None。低頭圖（r['down']）有例外時用目視；其他用長寬比 ≥ eo。ex_log 記錄例外改變結果的圖。"""
    by_ear = r["ear_mean"] is None or r["ear_mean"] < eo
    if dex is None or not r["down"]:
        return "eye_closed" if by_ear else None
    lab = dex["labels"].get(r["name"])
    if lab is None:
        sys.exit(f"{r['name']} 是低頭圖但目視檔沒有標記；停止")
    closed = lab == dex["closed_label"]
    if closed != by_ear:
        ex_log.append({"name": r["name"], "ear_mean": r["ear_mean"], "head_pitch": r["head_pitch"], "visual": lab,
                       "by_ear": "eye_closed" if by_ear else "open", "by_rule": "eye_closed_visual" if closed else "open"})
    return "eye_closed_visual" if closed else None
