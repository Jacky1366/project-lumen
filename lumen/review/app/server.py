"""審核 App 的本機網頁服務（issue #4；Python 內建 http.server，只聽 127.0.0.1）。

路徑：
  GET  /                     待審場次清單
  GET  /ping                 頁面每 10 秒確認伺服器還在
  GET  /s/<場次>/            審核頁
  GET  /s/<場次>/state       伺服器上目前有效的標記（開頁時與瀏覽器暫存合併）
  GET  /s/<場次>/img/<題>.png（成對：<題>_L.png、<題>_R.png）
  GET  /s/<場次>/ref.png     任務設定的固定參考圖（review.yaml 的 ref；例如 bench A 場的正典正面）
  POST /s/<場次>/save        存檔：{build_id, results}；建頁 ID 不同 → 409；格式不對 → 400
  POST /s/<場次>/event       頁面事件（restore：暫存補存筆數）
"""
from __future__ import annotations

import html
import json
import sqlite3
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lumen.db import init_schema
from . import store

HERE = Path(__file__).resolve().parent


class App:
    def __init__(self, db_path, data_root, review_cfg):
        self.db_path = Path(db_path)
        self.data_root = Path(data_root)
        self.cfg = review_cfg
        self.lock = threading.Lock()
        if not self.db_path.exists():
            raise FileNotFoundError(self.db_path)
        self.con = sqlite3.connect(self.db_path, check_same_thread=False)   # 只在 self.lock 內使用
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        init_schema(self.con)   # 舊資料庫升級到 schema v2（只新增表與欄位）
        self.reason_keys = [r["k"] for r in review_cfg["reasons"]]
        self.core = (HERE / "core.js").read_text(encoding="utf-8")
        self.page = (HERE / "page.html").read_text(encoding="utf-8")

    def journal_dir(self, sid):
        return self.db_path.parent / "sessions" / sid

    def task_of(self, s):
        for name, t in self.cfg["tasks"].items():
            if t["question"] == s["question"]:
                return name, t
        return ("yes_no", self.cfg["tasks"]["yes_no"]) if s["kind"] == "yes_no" else ("like", self.cfg["tasks"]["like"])

    def render_page(self, sid):
        with self.lock:
            s = store.session_row(self.con, sid)
            items = store.items_of(self.con, sid)
            store.add_event(self.con, sid, "open", {})
            self.con.commit()
        task, t = self.task_of(s)
        mode = "pair" if s["kind"] == "pairwise" else "single"
        buttons = t.get("buttons") or [["left", "左", "1"], ["tie", "差不多", "2"], ["right", "右", "3"]]
        info = {}
        if t.get("show_info") and mode == "single":   # 正典核准頁：生成器、翻轉圖（粗篩不顯示）
            with self.lock:
                info = {r["item_id"]: store.item_info(self.con, r["image_sha"]) for r in items}
        page = (self.page.replace("__CORE__", self.core)
                .replace("__SID_JSON__", json.dumps(sid)).replace("__SID__", html.escape(sid))
                .replace("__QUESTION__", html.escape(s["question"] or ""))
                .replace("__BUILD__", json.dumps(s["page_id"])).replace("__MODE__", json.dumps(mode))
                .replace("__ITEMS__", json.dumps([{"id": r["item_id"], **({"info": info[r["item_id"]]} if r["item_id"] in info else {})}
                                                  for r in items], ensure_ascii=False))
                .replace("__REASONS__", json.dumps(self.cfg["reasons"], ensure_ascii=False))
                .replace("__BUTTONS__", json.dumps(buttons, ensure_ascii=False))
                .replace("__REF__", self.ref_html(t) if mode == "single" else ""))
        return page.encode("utf-8")

    @staticmethod
    def ref_html(t):
        """固定的參考圖（bench A 場：正典正面）；任務沒有 ref 時不顯示。"""
        ref = t.get("ref")
        if not ref:
            return ""
        return (f'<div id="ref"><img src="ref.png" alt="正典"><div class="rl">{html.escape(ref.get("label") or "")}</div></div>')

    def ref_path(self, sid):
        with self.lock:
            s = store.session_row(self.con, sid)
        _, t = self.task_of(s)
        ref = t.get("ref")
        return self.data_root / ref["path"] if ref else None

    def image_path(self, sid, name):
        stem = name[:-4] if name.endswith(".png") else name
        side = None
        if stem.endswith("_L") or stem.endswith("_R"):
            stem, side = stem[:-2], stem[-1]
        with self.lock:
            r = self.con.execute("SELECT * FROM session_items WHERE session_id = ? AND item_id = ?", (sid, stem)).fetchone()
        if r is None:
            return None
        rel = r["left_crop"] if side == "L" else r["right_crop"] if side == "R" else r["crop"]
        return self.data_root / rel if rel else None

    def index(self):
        with self.lock:
            rows = self.con.execute("""SELECT s.id, s.question, s.n_items, s.batch, s.date,
                   (SELECT COUNT(*) FROM v_labels_current l WHERE l.session_id = s.id AND l.label IS NOT NULL)
                 + (SELECT COUNT(*) FROM v_pairs_current p WHERE p.session_id = s.id) AS done
                FROM sessions s WHERE s.status = 'open' ORDER BY s.date DESC, s.id""").fetchall()
        li = "".join(f'<li><a href="/s/{urllib.parse.quote(r["id"])}/">{html.escape(r["id"])}</a>　{html.escape(r["question"] or "")}'
                     f'　{r["done"]}／{r["n_items"]}</li>' for r in rows) or "<li>（沒有待審場次）</li>"
        db = html.escape(str(self.db_path))
        return (f'<!doctype html><meta charset="utf-8"><title>Lumen 審核</title>'
                f'<body style="font-family:system-ui;background:#111;color:#eee;padding:20px">'
                f'<style>a{{color:#90caf9}}a:visited{{color:#ce93d8}}li{{margin:6px 0;font-size:16px}}</style>'
                f'<h2>待審場次</h2><ul>{li}</ul><p style="color:#999">資料庫：{db}</p></body>').encode("utf-8")


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):   # 存檔很頻繁，不逐筆印
            pass

        def _send(self, code, body: bytes, ctype="text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _route(self):
            path = urllib.parse.urlparse(self.path).path
            parts = [urllib.parse.unquote(p) for p in path.split("/") if p]
            return path, parts

        def do_GET(self):
            path, parts = self._route()
            try:
                if path == "/":
                    return self._send(200, app.index())
                if path == "/ping":
                    return self._json(200, {"ok": True})
                if len(parts) >= 2 and parts[0] == "s":
                    sid = parts[1]
                    if len(parts) == 2:
                        if not path.endswith("/"):
                            self.send_response(301)
                            self.send_header("Location", f"/s/{urllib.parse.quote(sid)}/")
                            self.end_headers()
                            return
                        return self._send(200, app.render_page(sid))
                    if parts[2] == "state":
                        with app.lock:
                            st = store.page_state(app.con, sid)
                        return self._json(200, {"results": st})
                    if parts[2] == "ref.png" and len(parts) == 3:
                        p = app.ref_path(sid)
                        if p is None or not p.exists():
                            return self._send(404, b"no ref")
                        return self._send(200, p.read_bytes(), "image/png")
                    if parts[2] == "img" and len(parts) == 4:
                        p = app.image_path(sid, parts[3])
                        if p is None or not p.exists():
                            return self._send(404, b"no image")
                        return self._send(200, p.read_bytes(), "image/png")
                self._send(404, b"not found")
            except KeyError:
                self._send(404, "沒有這個場次".encode("utf-8"))

        def do_POST(self):
            path, parts = self._route()
            if len(parts) != 3 or parts[0] != "s" or parts[2] not in ("save", "event"):
                return self._send(404, b"not found")
            sid = parts[1]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
            except json.JSONDecodeError:
                return self._json(400, {"ok": False, "error": "JSON 格式錯誤"})
            if not isinstance(body, dict):
                return self._json(400, {"ok": False, "error": "內容不是物件"})
            try:
                with app.lock:
                    if parts[2] == "event":
                        store.add_event(app.con, sid, str(body.get("kind") or "event")[:32],
                                        {k: v for k, v in body.items() if k != "kind"})
                        app.con.commit()
                        return self._json(200, {"ok": True})
                    if not isinstance(body.get("results"), dict):
                        return self._json(400, {"ok": False, "error": "results 不是物件"})
                    out = store.save(app.con, sid, body, app.reason_keys, app.journal_dir(sid))
                return self._json(200, out)
            except store.BuildIdMismatch:
                return self._json(409, {"ok": False, "error": "建頁 ID 不同：這個頁面已過期"})
            except KeyError:
                return self._json(404, {"ok": False, "error": "沒有這個場次"})

    return H


def serve(app: App, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))
