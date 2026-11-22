"""重放（issue #4 驗收）：把過去一場的作答，照時間順序用和網頁相同的 HTTP API 送進審核 App，
再從資料庫算數字，和當時的紀錄比對。重放一律寫進資料庫複本，不碰正式 lumen.db。
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from . import store
from .server import App, serve


def post(base, path, obj):
    req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class Running:
    """在背景執行緒開審核 App（隨機埠），with 區塊結束就關閉。"""

    def __init__(self, db_path, data_root, review_cfg):
        self.app = App(db_path, data_root, review_cfg)
        self.srv = serve(self.app, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()
        self.app.con.close()


def build_single_replay(con, review_cfg, sid, key_items, sha_of, crop_of):
    """原場次的題目原樣重建：題號＝原 blind_key 的順序、item_id＝原 blind_id、沒有錨點與重複題。"""
    items = [{"item_id": bid, "position": i, "image_sha": sha_of(bid), "crop": crop_of(bid), "source_ref": bid}
             for i, bid in enumerate(key_items, 1)]
    return store.create_session(con, sid, "yes_no", items, sid, review_cfg["tasks"]["yes_no"], note="replay")


def replay_single(base, sid, build, results, simulate_change=None):
    """依作答時間（at）順序，一題一題送出「到目前為止的完整狀態」（和網頁一樣）。
    simulate_change：先送一個不同的標記、再送原標記的題目（驗證改答案會產生 revision）。"""
    order = sorted(results, key=lambda b: (results[b].get("at") or "", b))
    state, codes = {}, []
    for bid in order:
        v = results[bid]
        entry = {"label": v.get("label"), "reasons": v.get("reasons") or [], "note_free": v.get("note_free") or "",
                 "ms": v.get("ms"), "at": v.get("at"), "mt": v.get("mt") or v.get("at")}
        if simulate_change and bid in simulate_change:
            other = {"yes": "no", "no": "yes", "unsure": "yes"}.get(entry["label"], "yes")
            state[bid] = {**entry, "label": other}
            codes.append(post(base, f"/s/{sid}/save", {"build_id": build, "results": state})[0])
        state[bid] = entry
        codes.append(post(base, f"/s/{sid}/save", {"build_id": build, "results": state})[0])
    return codes


def build_pair_replay(con, review_cfg, sid, question, seq, sha_of_idx, crop_of_idx):
    """成對比較原樣重建：題號＝原 sequence 的 n；左右圖照原樣。"""
    items = [{"item_id": f"q{q['n']:03d}", "position": q["n"], "left_sha": sha_of_idx(q["l"]),
              "right_sha": sha_of_idx(q["r"]), "left_crop": crop_of_idx(q["l"]), "right_crop": crop_of_idx(q["r"]),
              "is_repeat": int(q.get("kind") != "orig"), "source_ref": str(q["n"])} for q in seq]
    return store.create_session(con, sid, question, items, sid, review_cfg["tasks"][question], note="replay")


def replay_pairs(base, sid, build, seq, answers):
    order = sorted(seq, key=lambda q: ((answers.get(str(q["n"])) or {}).get("answered_at") or "", q["n"]))
    state, codes = {}, []
    for q in order:
        a = answers.get(str(q["n"])) or {}
        if not a.get("choice"):
            continue
        state[f"q{q['n']:03d}"] = {"choice": a["choice"], "ms": a.get("ms"), "mt": a.get("answered_at")}
        codes.append(post(base, f"/s/{sid}/save", {"build_id": build, "results": state})[0])
    return codes
