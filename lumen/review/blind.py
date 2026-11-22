"""盲測結果合併與比例（2026-11-22 搬入，內容不變）。

- merge_rows：原 v02.merged／v01_age2x2.merged_rows／m6_base.merged_rows／eval_lora.do_blind_merge 中相同的合併迴圈
- brate：原 v02／v01_age2x2／m6_base 三份逐字相同的 brate
- blind_rate：原 eval_lora.blind_rate（v0、v0.1 評估用；欄位不同，分開保留）
"""
from .notes import note_flags


def merge_rows(key, res, page_fields=False):
    """blind_key.json 的 key 與 results.json 的 results 合併成每張一列。page_fields：加速頁另存的勾選理由與耗時（v0.2 起）。"""
    rows = []
    for bid, k in key["key"].items():
        got = res["results"].get(bid) or {}
        row = {**k, "blind_id": bid, "label": got.get("label") if k["face_detected"] else None,
               "note": got.get("note", ""), **note_flags(got.get("note")), "too_young": bool(got.get("too_young"))}
        if page_fields:
            row.update({"reasons_ticked": got.get("reasons"), "ms": got.get("ms")})
        rows.append(row)
    return rows


def unlabeled(rows):
    return [r["blind_id"] for r in rows if r["face_detected"] and r["label"] not in ("yes", "unsure", "no")]


def brate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    out = {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows)}
    for k in ("yes", "no", "unsure"):
        out[f"{k}_rate"] = round(c[k] / n, 4) if n else None
    for k in ("old", "lines", "same", "too_young"):
        out[k] = sum(bool(r[k]) for r in rows)
        out[f"{k}_rate"] = round(out[k] / n, 4) if n else None
    return out


def blind_rate(rows):
    n = len(rows)
    c = {k: sum(r["label"] == k for r in rows) for k in ("yes", "unsure", "no")}
    decided = c["yes"] + c["no"]
    return {"n": n, **c, "no_face": sum(not r["face_detected"] for r in rows),
            "unlabeled": n - sum(c.values()) - sum(not r["face_detected"] for r in rows),
            "yes_rate": round(c["yes"] / n, 4) if n else None,                       # 不確定、偵測不到臉都算「非是」
            "yes_rate_excl_unsure": round(c["yes"] / decided, 4) if decided else None,
            # 備註旗標（old = 備註含 old）與 too young：只記錄；舊的結果沒有這些欄位時為 0
            **{k: sum(bool(r.get(k)) for r in rows) for k in ("old", "lines", "same", "too_young")},
            **{f"{k}_rate": round(sum(bool(r.get(k)) for r in rows) / n, 4) if n else None
               for k in ("old", "lines", "same", "too_young")}}
