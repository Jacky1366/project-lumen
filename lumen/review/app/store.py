"""審核 App 的資料層（issue #4）：建場次、讀頁面狀態、存檔（只新增 revision）、事件、場次報告。

全部讀寫 lumen.db（或試用／重放用的複本），不寫 results.json。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from datetime import date
from pathlib import Path

from lumen.db import now_iso

SINGLE_TASKS = ("yes_no", "canon_approve")
PAIR_TASKS = ("like", "old", "retouch")


class BuildIdMismatch(Exception):
    pass


# ---------------------------------------------------------------- 建場次

def build_id(items: list[dict]) -> str:
    """建頁 ID：題目清單（ID、順序、左右）的 SHA-256 前 12 碼（同 m1_blind_page.build_id 的做法）。"""
    key = [[it["item_id"], it["position"], it.get("image_sha"), it.get("left_sha"), it.get("right_sha")] for it in items]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def history_seconds(con, task: str, idle: float) -> list[float]:
    if task in PAIR_TASKS:
        rows = con.execute("SELECT seconds FROM pairs WHERE seconds IS NOT NULL AND seconds > 0 AND seconds <= ?", (idle,))
    else:
        rows = con.execute("""SELECT l.seconds FROM labels l JOIN sessions s ON s.id = l.session_id
                              WHERE s.kind = 'yes_no' AND l.seconds IS NOT NULL AND l.seconds > 0 AND l.seconds <= ?""",
                           (idle,))
    return sorted(r[0] for r in rows)


def seconds_per_item(con, task: str, bcfg: dict, idle: float) -> float:
    xs = history_seconds(con, task, idle)
    if len(xs) < bcfg["time_min_samples"]:
        return float(bcfg["default_seconds"])
    k = (len(xs) - 1) * bcfg["time_percentile"] / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def plan_parts(n_real: int, extra_per_part, spi: float, bcfg: dict) -> int:
    """最少的段數，使每段（含錨點與重複題）預估 ≤ part_minutes 且題數 ≤ part_max_items。"""
    parts = 1
    while True:
        per = math.ceil(n_real / parts)
        total = per + extra_per_part(per)
        if total * spi / 60 <= bcfg["part_minutes"] and total <= bcfg["part_max_items"]:
            return parts
        if per <= 1:
            return parts
        parts += 1


def anchor_candidates(con, exclude: set[str], min_labels: int) -> dict[str, list[tuple[str, str]]]:
    """Jacky 以前在「是不是她」場次標過的圖，依一致程度分組：{yes: [(sha, crop)], no: [...]}，標過次數多的優先。"""
    rows = con.execute("""
        SELECT l.image_sha AS sha, GROUP_CONCAT(l.label) AS labels, COUNT(*) AS n
        FROM v_labels_current l JOIN sessions s ON s.id = l.session_id
        WHERE s.kind = 'yes_no' AND IFNULL(s.question, '是不是她') = '是不是她'
          AND l.image_sha IS NOT NULL AND l.label IN ('yes', 'no')
        GROUP BY l.image_sha""").fetchall()
    out = {"yes": [], "no": []}
    for r in rows:
        if r["sha"] in exclude:
            continue
        labs = set(r["labels"].split(","))
        if len(labs) != 1:
            continue                      # 前後不一致的不當錨點
        crop = any_crop(con, r["sha"])
        if not crop:
            continue
        out[labs.pop()].append((r["n"], r["sha"], crop))
    for k in out:
        strong = sorted([x for x in out[k] if x[0] >= min_labels], key=lambda x: (-x[0], x[1]))
        weak = sorted([x for x in out[k] if x[0] < min_labels], key=lambda x: x[1])
        out[k] = [(s, c) for _, s, c in strong + weak]
    return out


def item_info(con, sha: str | None) -> dict:
    """正典核准頁的題目資訊：生成器、是否為水平翻轉圖（images.params 的 derived = hflip）。"""
    r = con.execute("SELECT generator, params FROM images WHERE sha = ?", (sha,)).fetchone() if sha else None
    if r is None:
        return {"generator": None, "flip": False}
    try:
        params = json.loads(r["params"] or "{}")
    except (TypeError, ValueError):
        params = {}
    return {"generator": r["generator"], "flip": isinstance(params, dict) and params.get("derived") == "hflip"}


def any_crop(con, sha: str) -> str | None:
    r = con.execute("SELECT path FROM image_files WHERE image_sha = ? AND role = 'crop' ORDER BY path LIMIT 1",
                    (sha,)).fetchone()
    return r[0] if r else None


def create_session(con, sid: str, task: str, items: list[dict], batch: str, tcfg: dict, note: str | None = None) -> str:
    """寫入一段場次與題目；回傳建頁 ID。items：已排好 position 的題目。"""
    now = now_iso()
    bid = build_id(items)
    kind = "pairwise" if task in PAIR_TASKS else "yes_no"
    con.execute("""INSERT INTO sessions (id, kind, question, page_id, date, path, old_rule, status, n_items, note,
                   imported_at, batch) VALUES (?, ?, ?, ?, ?, ?, 'tag', 'open', ?, ?, ?, ?)""",
                (sid, kind, tcfg["question"], bid, date.today().isoformat(), f"db/sessions/{sid}", len(items),
                 note, now, batch))
    for it in items:
        con.execute("""INSERT INTO session_items (session_id, item_id, position, image_sha, left_sha, right_sha, crop,
                       left_crop, right_crop, is_anchor, anchor_expected, is_repeat, repeat_of, source_ref, imported_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (sid, it["item_id"], it["position"], it.get("image_sha"), it.get("left_sha"), it.get("right_sha"),
                     it.get("crop"), it.get("left_crop"), it.get("right_crop"), int(it.get("is_anchor", 0)),
                     it.get("anchor_expected"), int(it.get("is_repeat", 0)), it.get("repeat_of"), it.get("source_ref"),
                     now))
    add_event(con, sid, "build", {"build_id": bid, "n_items": len(items), "task": task})
    con.commit()
    return bid


def build_batch(con, cfg: dict, task: str, base: list[dict], batch: str, seed: int,
                anchors: bool = True, repeats: bool = True, shuffle: bool = True,
                anchor_exclude: set[str] | None = None) -> list[str]:
    """base：正式題 [{image_sha, crop}]（單張）或 [{left_sha, right_sha, left_crop, right_crop}]（成對）。
    依設定加錨點（只有單張的「是不是她」）與重複題、拆段；回傳各段 session id。"""
    bcfg, tcfg = cfg["build"], cfg["tasks"][task]
    rng = random.Random(seed)
    base = list(base)
    if shuffle:
        rng.shuffle(base)
    use_anchor = anchors and task == "yes_no"
    n_anchor = sum(bcfg["anchors_per_part"].values()) if use_anchor else 0
    rep_n = (lambda per: round(per * bcfg["repeat_fraction"])) if repeats else (lambda per: 0)
    spi = seconds_per_item(con, task, bcfg, cfg["idle_seconds"])
    parts = plan_parts(len(base), lambda per: n_anchor + rep_n(per), spi, bcfg)
    excl = {b.get("image_sha") for b in base} | set(anchor_exclude or ())   # 正式題的圖不當錨點
    cands = anchor_candidates(con, excl, bcfg["anchor_min_labels"]) if use_anchor else {}
    used_anchor: set[str] = set()
    ids: set[str] = set()

    def new_id():
        while True:
            x = f"r{rng.randrange(16 ** 7):07x}"
            if x not in ids:
                ids.add(x)
                return x

    sids = []
    chunks = [base[i::parts] for i in range(parts)]
    for pi, chunk in enumerate(chunks, 1):
        seq = [{**b, "item_id": b.get("item_id") or new_id()} for b in chunk]
        for b in seq:
            ids.add(b["item_id"])
        # 錨點：隨機插入
        log = {}
        if use_anchor:
            for lab, k in bcfg["anchors_per_part"].items():
                pool = [x for x in cands.get(lab, []) if x[0] not in used_anchor]
                pick = pool[:k]
                log[lab] = len(pick)
                for sha, crop in pick:
                    used_anchor.add(sha)
                    seq.insert(rng.randrange(len(seq) + 1), {"item_id": new_id(), "image_sha": sha, "crop": crop,
                                                             "is_anchor": 1, "anchor_expected": lab})
        # 重複題：從正式題挑，放在原題之後至少 repeat_min_gap 題
        real = [b for b in seq if not b.get("is_anchor")]
        n_rep = rep_n(len(real))
        gap = bcfg["repeat_min_gap"]
        # 只從「後面還放得下（相隔 gap 題）」的正式題裡挑原題
        eligible = [b for b in real if seq.index(b) + gap + 1 <= len(seq)]
        skipped = max(0, n_rep - len(eligible))
        for orig in rng.sample(eligible, min(n_rep, len(eligible))):
            p = seq.index(orig)
            lo = p + gap + 1
            if lo > len(seq):
                skipped += 1
                continue
            dup = {k: v for k, v in orig.items() if k not in ("item_id", "source_ref")}
            seq.insert(rng.randrange(lo, len(seq) + 1), {**dup, "item_id": new_id(), "is_repeat": 1,
                                                         "repeat_of": orig["item_id"]})
        for i, it in enumerate(seq, 1):
            it["position"] = i
        sid = f"{batch}_p{pi}" if parts > 1 else batch
        note = json.dumps({"part": pi, "parts": parts, "seconds_per_item_est": round(spi, 2),
                           "est_minutes": round(len(seq) * spi / 60, 1), "anchors": log,
                           "repeats": n_rep - skipped, "repeats_skipped": skipped}, ensure_ascii=False)
        create_session(con, sid, task, seq, batch, tcfg, note)
        sids.append(sid)
    return sids


# ---------------------------------------------------------------- 頁面狀態與存檔

def session_row(con, sid):
    r = con.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    if not r:
        raise KeyError(sid)
    return r


def items_of(con, sid):
    return con.execute("SELECT * FROM session_items WHERE session_id = ? ORDER BY position", (sid,)).fetchall()


def page_state(con, sid) -> dict:
    """伺服器上目前有效的標記（給頁面開頁時合併用）：{item_id: {...}}。"""
    s = session_row(con, sid)
    out = {}
    if s["kind"] == "pairwise":
        pos = {r["position"]: r["item_id"] for r in items_of(con, sid)}
        for r in con.execute("SELECT * FROM v_pairs_current WHERE session_id = ?", (sid,)):
            out[pos[r["n"]]] = {"choice": r["choice"], "mt": r["answered_at"], "ms": _ms(r["seconds"])}
    else:
        for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,)):
            out[r["blind_id"]] = {"label": r["label"], "reasons": json.loads(r["reasons"] or "[]"),
                                  "note_free": r["note"] or "", "mt": r["labeled_at"], "ms": _ms(r["seconds"])}
    return out


def _ms(sec):
    return None if sec is None else int(round(sec * 1000))


def _norm_single(v, reason_keys):
    reasons = [k for k in reason_keys if k in set(v.get("reasons") or [])]   # 設定的順序、去掉不認識的
    label = v.get("label") if v.get("label") in ("yes", "no", "unsure") else None
    return label, reasons, (v.get("note_free") or "").strip()


def save(con, sid: str, payload: dict, reason_keys: list[str], journal_dir: Path | None) -> dict:
    """頁面存檔：建頁 ID 必須相同；只對有變更的題目新增 revision。回傳 {ok, labeled, changed}。"""
    s = session_row(con, sid)
    if payload.get("build_id") != s["page_id"]:
        add_event(con, sid, "reject", {"why": "build_id", "got": payload.get("build_id"), "want": s["page_id"]})
        con.commit()
        raise BuildIdMismatch(payload.get("build_id"))
    results = payload["results"]
    if journal_dir is not None:   # 先寫 journal（事故時可重建），再寫資料庫
        journal_dir.mkdir(parents=True, exist_ok=True)
        with open(journal_dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now_iso(), "build_id": payload.get("build_id"), "results": results},
                               ensure_ascii=False) + "\n")
    items = {r["item_id"]: r for r in items_of(con, sid)}
    now = now_iso()
    changed = 0
    if s["kind"] == "pairwise":
        cur = {r["n"]: r for r in con.execute("SELECT * FROM v_pairs_current WHERE session_id = ?", (sid,))}
        for iid, v in results.items():
            it = items.get(iid)
            choice = v.get("choice") if v.get("choice") in ("left", "right", "tie") else None
            if it is None or choice is None:
                continue
            old = cur.get(it["position"])
            if old is not None and old["choice"] == choice:
                continue
            con.execute("""INSERT INTO pairs (session_id, n, revision, supersedes, left_sha, right_sha, left_ref, right_ref,
                           question, choice, seconds, is_repeat, answered_at, imported_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (sid, it["position"], 0 if old is None else old["revision"] + 1, None if old is None else old["id"],
                         it["left_sha"], it["right_sha"], it["item_id"], it["item_id"], s["question"], choice,
                         _sec(v.get("ms")), it["is_repeat"], v.get("mt") or now, now))
            changed += 1
        labeled = con.execute("SELECT COUNT(*) FROM v_pairs_current WHERE session_id = ?", (sid,)).fetchone()[0]
    else:
        cur = {r["blind_id"]: r for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}
        for iid, v in results.items():
            it = items.get(iid)
            if it is None:
                continue
            label, reasons, note = _norm_single(v, reason_keys)
            old = cur.get(iid)
            if label is None and not reasons and not note and old is None:
                continue
            if old is not None and (old["label"], json.loads(old["reasons"] or "[]"), old["note"] or "") == (label, reasons, note):
                continue
            rs = set(reasons)
            con.execute("""INSERT INTO labels (session_id, blind_id, revision, supersedes, image_sha, image_ref, condition,
                           grp, face_detected, label, note, old, old_rule, lines, same, too_young, reasons, seconds,
                           is_anchor, is_repeat, labeled_at, imported_at)
                           VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, 1, ?, ?, ?, 'tag', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (sid, iid, 0 if old is None else old["revision"] + 1, None if old is None else old["id"],
                         it["image_sha"], it["source_ref"], label, note, int("old" in rs), int("lines" in rs),
                         int("same" in rs), int("too_young" in rs), json.dumps(reasons, ensure_ascii=False),
                         _sec(v.get("ms")), it["is_anchor"], it["is_repeat"], v.get("mt") or now, now))
            changed += 1
        labeled = con.execute("SELECT COUNT(*) FROM v_labels_current WHERE session_id = ? AND label IS NOT NULL",
                              (sid,)).fetchone()[0]
    con.commit()
    return {"ok": True, "labeled": labeled, "changed": changed}


def _sec(ms):
    return round(ms / 1000, 3) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None


def add_event(con, sid, kind, detail=None):
    con.execute("INSERT INTO session_events (session_id, at, kind, detail, imported_at) VALUES (?, ?, ?, ?, ?)",
                (sid, now_iso(), kind, json.dumps(detail or {}, ensure_ascii=False), now_iso()))


# ---------------------------------------------------------------- 場次報告

def report(con, sid: str, idle: float) -> dict:
    """錨點與重複題不計入統計；另列錨點一致率（和過去的標記比對）與重複一致率。"""
    s = session_row(con, sid)
    its = {r["item_id"]: r for r in items_of(con, sid)}
    out = {"session": sid, "batch": s["batch"], "question": s["question"], "kind": s["kind"],
           "n_items": len(its), "note": json.loads(s["note"]) if s["note"] and s["note"].startswith("{") else s["note"]}
    if s["kind"] == "pairwise":
        rows = {r["n"]: r for r in con.execute("SELECT * FROM v_pairs_current WHERE session_id = ?", (sid,))}
        by_item = {iid: rows.get(it["position"]) for iid, it in its.items()}
        val = lambda r: r["choice"] if r else None   # noqa: E731
    else:
        rows = {r["blind_id"]: r for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}
        by_item = {iid: rows.get(iid) for iid in its}
        val = lambda r: r["label"] if r else None   # noqa: E731
    real = [iid for iid, it in its.items() if not it["is_anchor"] and not it["is_repeat"]]
    vals = [val(by_item[i]) for i in real]
    out["counted"] = len(real)
    out["answered"] = sum(v is not None for v in vals)
    if s["kind"] == "pairwise":
        out.update({k: vals.count(k) for k in ("left", "right", "tie")})
    else:
        out.update({k: vals.count(k) for k in ("yes", "unsure", "no")})
        out["reasons"] = {}
        for i in real:
            r = by_item[i]
            for k in json.loads(r["reasons"] or "[]") if r else []:
                out["reasons"][k] = out["reasons"].get(k, 0) + 1
        out["old"] = out["reasons"].get("old", 0)
        anchors = [(iid, it) for iid, it in its.items() if it["is_anchor"]]
        a_rows = [{"item": iid, "expected": it["anchor_expected"], "got": val(by_item[iid])} for iid, it in anchors]
        a_done = [a for a in a_rows if a["got"] is not None]
        out["anchors"] = {"n": len(a_rows), "answered": len(a_done),
                          "agree": round(sum(a["got"] == a["expected"] for a in a_done) / len(a_done), 4) if a_done else None,
                          "items": a_rows}
    reps = [(iid, it) for iid, it in its.items() if it["is_repeat"]]
    pairs_ = [(val(by_item[it["repeat_of"]]), val(by_item[iid])) for iid, it in reps]
    done = [p for p in pairs_ if p[0] is not None and p[1] is not None]
    out["repeats"] = {"n": len(reps), "answered": len(done),
                      "agree": round(sum(a == b for a, b in done) / len(done), 4) if done else None}
    secs = [r["seconds"] for r in by_item.values() if r is not None and r["seconds"] is not None]
    out["minutes"] = round(sum(x for x in secs if x <= idle) / 60, 1)
    out["idle_items"] = sum(x > idle for x in secs)
    act = sorted(x for x in secs if x <= idle)
    pct = lambda q: round(act[min(len(act) - 1, int(round((len(act) - 1) * q)))], 2) if act else None   # noqa: E731
    out["seconds"] = {"n": len(act), "median": pct(0.5), "p75": pct(0.75), "max": act[-1] if act else None,
                      "per_item": [{"position": it["position"], "item": iid,
                                    "kind": "anchor" if it["is_anchor"] else "repeat" if it["is_repeat"] else "item",
                                    "answer": val(by_item[iid]),
                                    "seconds": by_item[iid]["seconds"] if by_item[iid] is not None else None}
                                   for iid, it in sorted(its.items(), key=lambda x: x[1]["position"])]}
    return out


def write_report(rep: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"session_{rep['session']}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# 審核場次 {rep['session']}", "", f"- 問題：{rep['question']}（{rep['kind']}）",
         f"- 題目 {rep['n_items']}（計入統計 {rep['counted']}，已作答 {rep['answered']}）",
         f"- 耗時 {rep['minutes']} 分鐘（閒置不計：{rep['idle_items']} 題）"]
    if rep["kind"] == "pairwise":
        L.append(f"- 左 {rep['left']}、右 {rep['right']}、差不多 {rep['tie']}")
    else:
        L.append(f"- 是 {rep['yes']}、不確定 {rep['unsure']}、不是 {rep['no']}；old（勾選）{rep['old']}")
        L.append(f"- 理由勾選：{json.dumps(rep['reasons'], ensure_ascii=False)}")
        a = rep["anchors"]
        L.append(f"- **錨點一致率**（和該圖過去的標記比對；不計入統計）：{a['agree']}（{a['answered']}／{a['n']} 題）")
    r = rep["repeats"]
    L.append(f"- 重複一致率：{r['agree']}（{r['answered']}／{r['n']} 對）")
    s = rep["seconds"]
    L += [f"- 每張耗時（秒，閒置不計）：中位數 {s['median']}、第 75 百分位 {s['p75']}、最長 {s['max']}（{s['n']} 張）", "",
          "| 題號 | 類型 | 答案 | 秒數 |", "| --- | --- | --- | --- |"]
    kz = {"anchor": "錨點", "repeat": "重複", "item": "正式"}
    L += [f"| {x['position']} | {kz[x['kind']]} | {x['answer'] or '-'} | {x['seconds'] if x['seconds'] is not None else '-'} |"
          for x in s["per_item"]]
    p = out_dir / f"session_{rep['session']}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
