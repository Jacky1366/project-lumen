"""B 成對比較（年齡）：configs\\judge\\pairwise_age.yaml（d8413a0、73eedc9；跑完不改）。qc 環境，CPU。不生成任何新圖片。

模式：
    build    28 張（v01_age2x2 標「是」）→ 配對（seed、k = 8、左右平衡、重複對）→ <pairwise_age>\\key.json（頁面資料夾之外）、
             page\\img\\<新 ID>.png（原盲測裁切的位元組複本）、page\\ref1.png、page\\pairs.json、page\\index.html
    serve    127.0.0.1:<port>，只提供 page\\；每次標記 POST /save → page\\results.json（L:）
    analyze  key.json ＋ results.json → <pairwise_age>\\analysis.json、report.md（只記錄；可用標準見設定檔 usable）
"""
import argparse
import csv
import hashlib
import http.server
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[2]
PC = yaml.safe_load((APP / "configs" / "judge" / "pairwise_age.yaml").read_text(encoding="utf-8"))
JC = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
DATA = Path(JC["out_dir"]) / JC[PC["stage"]].get("data_subdir", "")
PAGE = Path(PC["page"]["dir"])
BASE = PAGE.parent
KEY = BASE / "key.json"
RES = PAGE / "results.json"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def load_images():
    ic = PC["images"]
    rows = [r for r in csv.DictReader(open(DATA / "labels.csv", encoding="utf-8"))
            if r["source"] == ic["source"] and r["label"] == ic["label"]]
    if len(rows) != ic["expected"] or len({r["sha256"] for r in rows}) != ic["expected"]:
        sys.exit(f"STOP：{len(rows)} 張 ≠ {ic['expected']}")
    return sorted(rows, key=lambda r: r["sha256"])


# ---------- 配對（設定檔 pairing 的步驟 1～5，同一個 rng 依序使用） ----------
def connected(E, n):
    adj = defaultdict(set)
    for a, b in E:
        adj[a].add(b)
        adj[b].add(a)
    seen, st = {0}, [0]
    while st:
        for v in adj[st.pop()] - seen:
            seen.add(v)
            st.append(v)
    return len(seen) == n


def make_sequence(n):
    pc = PC["pairing"]
    k = pc["k"]
    rng = random.Random(pc["seed"])
    perm = list(range(n))
    rng.shuffle(perm)
    E = {tuple(sorted((perm[i], perm[(i + d) % n]))) for i in range(n) for d in range(1, k // 2 + 1)}
    accepted = 0
    for _ in range(pc["swaps"]):
        (a, b), (c, d) = rng.sample(sorted(E), 2)
        if rng.random() < 0.5:
            c, d = d, c
        n1, n2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if len({a, b, c, d}) < 4 or n1 in E or n2 in E:
            continue
        E2 = (E - {(a, b), tuple(sorted((c, d)))}) | {n1, n2}
        if connected(E2, n):
            E = E2
            accepted += 1
    E = sorted(E)
    # 尤拉迴路定方向（左 = 起點）
    inc = defaultdict(list)
    for idx, (a, b) in enumerate(E):
        inc[a].append(idx)
        inc[b].append(idx)
    for v in sorted(inc):
        rng.shuffle(inc[v])
    used, pairs, stack = set(), [None] * len(E), [0]
    while stack:
        v = stack[-1]
        while inc[v] and inc[v][-1] in used:
            inc[v].pop()
        if inc[v]:
            idx = inc[v].pop()
            used.add(idx)
            a, b = E[idx]
            w = b if a == v else a
            pairs[idx] = (v, w)
            stack.append(w)
        else:
            stack.pop()
    # 順序：相鄰兩對沒有共同的圖
    restarts = 0
    while True:
        rem, seq = list(pairs), []
        while rem:
            c = [p for p in rem if not seq or not set(p) & set(seq[-1])]
            if not c:
                break
            p = rng.choice(c)
            seq.append(p)
            rem.remove(p)
        if not rem:
            break
        restarts += 1
    pairs = seq
    # 重複對（左右對調）
    rp = pc["repeats"]
    src = sorted(rng.sample(range(rp["from_first"]), rp["n"]))
    items = [{"pair": i, "kind": "orig", "l": p[0], "r": p[1]} for i, p in enumerate(pairs)]
    for s in src:
        pos = next(j for j, x in enumerate(items) if x["kind"] == "orig" and x["pair"] == s)
        P = set(pairs[s])
        cands = [j for j in range(pos + rp["min_gap"] + 1, len(items) + 1)
                 if not P & {items[j - 1]["l"], items[j - 1]["r"]} and (j == len(items) or not P & {items[j]["l"], items[j]["r"]})]
        if not cands:
            sys.exit(f"STOP：重複對 {s} 找不到位置")
        items.insert(rng.choice(cands), {"pair": s, "kind": "repeat", "l": pairs[s][1], "r": pairs[s][0]})
    if len(items) != pc["total"]:
        sys.exit(f"STOP：{len(items)} 對 ≠ {pc['total']}")
    # 檢查
    app = Counter(v for p in pairs for v in p)
    L, R = Counter(p[0] for p in pairs), Counter(p[1] for p in pairs)
    ca = Counter(v for x in items for v in (x["l"], x["r"]))
    cl = Counter(x["l"] for x in items)
    adj_ok = all(not ({items[i]["l"], items[i]["r"]} & {items[i + 1]["l"], items[i + 1]["r"]}) for i in range(len(items) - 1))
    chk = {"swaps_accepted": accepted, "order_restarts": restarts, "unique_pairs": len(pairs), "repeats": len(src), "total": len(items),
           "each_appears_k": sorted(set(app.values())) == [k] and len(app) == n,
           "left_per_image": sorted(set(L.values())), "right_per_image": sorted(set(R.values())),
           "with_repeats_appear_min_max": [min(ca.values()), max(ca.values())],
           "with_repeats_left_min_max": [min(cl.values()), max(cl.values())],
           "no_adjacent_shared": adj_ok,
           "repeat_gaps": [next(j for j, x in enumerate(items) if x["kind"] == "repeat" and x["pair"] == s)
                           - next(j for j, x in enumerate(items) if x["kind"] == "orig" and x["pair"] == s) for s in src]}
    if not (chk["each_appears_k"] and chk["left_per_image"] == [k // 2] and chk["right_per_image"] == [k // 2] and adj_ok):
        sys.exit(f"STOP：配對檢查不符 {chk}")
    return items, chk


PAGE_HTML = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>年齡成對比較</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#1d1d1f;color:#eee;text-align:center}
#top{padding:10px 16px 4px}#ref img{width:150px;height:150px;border-radius:6px}#ref div{font-size:13px;color:#aaa}
h2{margin:8px 0 6px;font-size:22px}#prog{font-size:14px;color:#bbb}
#pair{display:flex;justify-content:center;gap:24px;padding:8px 16px;flex-wrap:wrap}
.side{display:flex;flex-direction:column;align-items:center}.side img{width:min(42vw,440px);height:auto;border-radius:6px;border:4px solid transparent}
.side img.sel{border-color:#ffd54a}.lab{font-size:16px;margin-top:4px;color:#ccc}
#btns{margin:10px 0 6px}button{font-size:17px;padding:8px 18px;margin:0 6px;border-radius:6px;border:1px solid #666;background:#2c2c2e;color:#eee;cursor:pointer}
button.sel{background:#ffd54a;color:#111}#help{font-size:13px;color:#999}#msg{color:#ffb4a8;font-size:14px;min-height:18px}
</style></head><body>
<div id="top"><div id="ref"><img src="ref1.png" alt="Ref1"><div>Ref1（參考）</div></div>
<h2>哪一張看起來比較老？</h2><div id="prog"></div></div>
<div id="pair"><div class="side"><img id="L"><div class="lab">左（1）</div></div><div class="side"><img id="R"><div class="lab">右（3）</div></div></div>
<div id="btns"><button id="bl" onclick="pick('left')">左（1）</button><button id="bt" onclick="pick('tie')">差不多（2）</button><button id="br" onclick="pick('right')">右（3）</button></div>
<div id="help">1 = 左、2 = 差不多、3 = 右；選完自動下一對；Backspace = 回上一對（可改答案）。每次選擇自動存檔。</div><div id="msg"></div>
<script>
let P = [], S = {answers: {}}, cur = 0, shownAt = null;
const pre = [];
async function init() {
  P = await (await fetch("pairs.json", {cache: "no-store"})).json();
  try { const r = await fetch("results.json", {cache: "no-store"}); if (r.ok) S = await r.json(); } catch (e) {}
  S.answers = S.answers || {};
  cur = P.findIndex(p => !S.answers[p.n]); if (cur < 0) cur = P.length;
  show();
}
function show() {
  const done = Object.keys(S.answers).length;
  if (cur >= P.length) { document.getElementById("pair").style.visibility = "hidden";
    document.getElementById("prog").textContent = `已完成 ${done}/${P.length}` + (done === P.length ? "（全部完成，可以關閉）" : "（還有未標記的對：按 Backspace 回去）"); setSel(null); return; }
  document.getElementById("pair").style.visibility = "visible";
  const p = P[cur]; document.getElementById("L").src = p.l; document.getElementById("R").src = p.r;
  document.getElementById("prog").textContent = `第 ${cur + 1} 對／${P.length}（已標 ${done}）`;
  const a = S.answers[p.n]; setSel(a ? a.choice : null); shownAt = new Date();
  for (const q of P.slice(cur + 1, cur + 3)) { for (const s of [q.l, q.r]) { const i = new Image(); i.src = s; pre.push(i); } }
}
function setSel(c) {
  document.getElementById("L").className = c === "left" ? "sel" : ""; document.getElementById("R").className = c === "right" ? "sel" : "";
  for (const [id, v] of [["bl", "left"], ["bt", "tie"], ["br", "right"]]) document.getElementById(id).className = c === v ? "sel" : "";
}
async function save() {
  S.saved_at = new Date().toISOString();
  try { const r = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(S)});
    document.getElementById("msg").textContent = r.ok ? "" : "存檔失敗（請不要關閉頁面，告訴 Claude）"; }
  catch (e) { document.getElementById("msg").textContent = "存檔失敗（伺服器沒有回應）"; }
}
function pick(c) {
  if (cur >= P.length) return;
  const p = P[cur], t = new Date(), old = S.answers[p.n];
  const rec = {choice: c, shown_at: shownAt.toISOString(), answered_at: t.toISOString(), ms: t - shownAt,
               history: old ? [...(old.history || []), {choice: old.choice, shown_at: old.shown_at, answered_at: old.answered_at, ms: old.ms}] : []};
  S.answers[p.n] = rec; save(); cur += 1; show();
}
document.addEventListener("keydown", e => {
  if (e.key === "1") pick("left"); else if (e.key === "2") pick("tie"); else if (e.key === "3") pick("right");
  else if (e.key === "Backspace") { e.preventDefault(); if (cur > 0) { cur -= 1; show(); } }
});
init();
</script></body></html>"""


def do_build(args):
    rows = load_images()
    n = len(rows)
    if KEY.exists() or PAGE.exists():
        sys.exit(f"STOP：{BASE} 已有 key.json 或 page\\（不覆蓋）")
    items, chk = make_sequence(n)
    rr = random.Random(PC["images"]["rename_seed"])
    ids = []
    while len(ids) < n:
        x = f"{rr.getrandbits(32):08x}"
        if x not in ids:
            ids.append(x)
    (PAGE / "img").mkdir(parents=True, exist_ok=True)
    imgs = []
    for i, r in enumerate(rows):
        srcp = Path(PC["images"]["crop_dir"]) / f"{r['blind_id']}.png"
        dst = PAGE / "img" / f"{ids[i]}.png"
        shutil.copyfile(srcp, dst)
        imgs.append({"idx": i, "page_id": ids[i], "sha256": r["sha256"], "blind_id": r["blind_id"], "image_id": r["image_id"],
                     "condition": r["condition"], "expression": r["expression"], "angle": r["angle"], "old": r["old"],
                     "crop_src": str(srcp), "crop_sha256": sha256(srcp), "copy_sha256": sha256(dst)})
    shutil.copyfile(PC["images"]["ref1_crop"], PAGE / "ref1.png")
    seq = [{"n": j + 1, **x, "l_id": ids[x["l"]], "r_id": ids[x["r"]]} for j, x in enumerate(items)]
    write_json(PAGE / "pairs.json", [{"n": s["n"], "l": f"img/{s['l_id']}.png", "r": f"img/{s['r_id']}.png"} for s in seq])
    (PAGE / "index.html").write_text(PAGE_HTML, encoding="utf-8")
    write_json(KEY, {"built_at": now(), "config": PC, "checks": chk, "images": imgs, "sequence": seq,
                     "ref1": {"src": PC["images"]["ref1_crop"], "sha256": sha256(PC["images"]["ref1_crop"])}})
    print(json.dumps(chk, ensure_ascii=False))
    print(f"page：{PAGE}（{len(seq)} 對）；key：{KEY}")


def do_serve(args):
    port = PC["page"]["port"]

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(PAGE), **k)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_POST(self):
            if self.path.rstrip("/") != "/save":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            write_json(RES, body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, fmt, *a):
            if "POST" in (a[0] if a else ""):
                print(f"{now()} {fmt % a}", flush=True)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"{now()} http://127.0.0.1:{port}/ （{PAGE}）", flush=True)
    srv.serve_forever()


# ---------- 分析 ----------
def bt_fit(n, wins, prior_sd, w=None):
    """MAP Bradley-Terry：wins = [(勝, 負)]，w = 權重；θ ~ N(0, prior_sd²)。Newton 法。"""
    th = np.zeros(n)
    W = np.ones(len(wins)) if w is None else np.asarray(w, float)
    a = np.array([x[0] for x in wins], int)
    b = np.array([x[1] for x in wins], int)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(th[a] - th[b])))
        g = -th / prior_sd ** 2
        np.add.at(g, a, W * (1 - p))
        np.add.at(g, b, -W * (1 - p))
        Hm = -np.eye(n) / prior_sd ** 2
        q = W * p * (1 - p)
        np.add.at(Hm, (a, a), -q)
        np.add.at(Hm, (b, b), -q)
        np.add.at(Hm, (a, b), q)
        np.add.at(Hm, (b, a), q)
        step = np.linalg.solve(Hm, g)
        th = th - step
        if np.abs(step).max() < 1e-10:
            break
    return th


def ranks_desc(x):
    from scipy.stats import rankdata
    return rankdata(-np.asarray(x), method="min")


def do_analyze(args):
    from scipy.stats import spearmanr
    key = json.loads(KEY.read_text(encoding="utf-8"))
    res = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {"answers": {}}
    A = res.get("answers", {})
    seq, imgs = key["sequence"], key["images"]
    n = len(imgs)
    miss = [s["n"] for s in seq if str(s["n"]) not in A]
    if miss:
        sys.exit(f"STOP：還有 {len(miss)} 對未標記（例：{miss[:5]}）")
    an = PC["analysis"]

    def chosen(s):  # → 圖片 idx 或 None（差不多）
        c = A[str(s["n"])]["choice"]
        return s["l"] if c == "left" else s["r"] if c == "right" else None
    orig = [s for s in seq if s["kind"] == "orig"]
    rep = [s for s in seq if s["kind"] == "repeat"]
    out = {"analyzed_at": now(), "n_images": n, "n_pairs": len(seq), "results_saved_at": res.get("saved_at")}
    # 差不多、選左
    tie_all = sum(A[str(s["n"])]["choice"] == "tie" for s in seq)
    tie_o = sum(A[str(s["n"])]["choice"] == "tie" for s in orig)
    nt_o = [s for s in orig if A[str(s["n"])]["choice"] != "tie"]
    out["tie_rate"] = {"all_123": round(tie_all / len(seq), 4), "all_123_n": tie_all,
                       "originals_112": round(tie_o / len(orig), 4), "originals_112_n": tie_o}
    out["left_rate_originals_no_tie"] = {"rate": round(sum(A[str(s["n"])]["choice"] == "left" for s in nt_o) / max(1, len(nt_o)), 4),
                                         "n": len(nt_o)}
    # 一致性
    by_pair = {s["pair"]: s for s in orig}
    cons = []
    for s in rep:
        o = by_pair[s["pair"]]
        cons.append({"pair": s["pair"], "orig_n": o["n"], "repeat_n": s["n"], "orig": chosen(o), "repeat": chosen(s),
                     "orig_choice": A[str(o["n"])]["choice"], "repeat_choice": A[str(s["n"])]["choice"]})
    ex = [c for c in cons if c["orig"] is not None and c["repeat"] is not None]
    out["consistency"] = {
        "exclude_tie": {"n": len(ex), "agree": round(sum(c["orig"] == c["repeat"] for c in ex) / len(ex), 4) if ex else None},
        "include_tie": {"n": len(cons), "agree": round(sum(c["orig"] == c["repeat"] for c in cons) / len(cons), 4)},
        "pairs": cons}
    # 可用標準
    u = PC["usable"]
    ce = out["consistency"]["exclude_tie"]
    if ce["n"] < u["min_repeat_n"]:
        verdict = "樣本不足"
    else:
        verdict = "可用" if (ce["agree"] >= u["min_repeat_agree"] and out["tie_rate"]["originals_112"] <= u["max_tie_rate_originals"]) else "不可用"
    out["usable"] = {"rule": u, "repeat_n": ce["n"], "repeat_agree": ce["agree"], "tie_rate_originals": out["tie_rate"]["originals_112"],
                     "verdict": verdict}
    # BT
    sd = an["bt"]["prior_sd"]

    def wins_of(items):
        return [(chosen(s), s["r"] if chosen(s) == s["l"] else s["l"]) for s in items if chosen(s) is not None]
    main_w = wins_of(orig)
    th = bt_fit(n, main_w, sd)
    th_all = bt_fit(n, wins_of(seq), sd)
    half, hw = [], []
    for s in orig:
        c = chosen(s)
        if c is None:
            half += [(s["l"], s["r"]), (s["r"], s["l"])]
            hw += [0.5, 0.5]
        else:
            half.append((c, s["r"] if c == s["l"] else s["l"]))
            hw.append(1.0)
    th_half = bt_fit(n, half, sd, hw)
    bs = an["bt"]["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    B = np.array([bt_fit(n, [main_w[i] for i in rng.integers(0, len(main_w), len(main_w))], sd) for _ in range(bs["n"])])
    BR = np.array([ranks_desc(b) for b in B])
    rk = ranks_desc(th)
    wins_c, games_c = Counter(), Counter()
    for s in orig:
        games_c[s["l"]] += 1
        games_c[s["r"]] += 1
        c = chosen(s)
        if c is not None:
            wins_c[c] += 1
    fe = {r["sha256"]: r for r in csv.DictReader(open(DATA / "features.csv", encoding="utf-8"))}
    wr = {r["sha256"]: r for r in csv.DictReader(open(DATA / "wrinkle.csv", encoding="utf-8"))}
    table = []
    for im in imgs:
        i = im["idx"]
        table.append({"rank": int(rk[i]), "score": round(float(th[i]), 4),
                      "ci95": [round(float(np.percentile(B[:, i], 2.5)), 3), round(float(np.percentile(B[:, i], 97.5)), 3)],
                      "rank_ci95": [int(np.percentile(BR[:, i], 2.5)), int(np.percentile(BR[:, i], 97.5))],
                      "score_all_no_tie": round(float(th_all[i]), 4), "score_tie_as_half": round(float(th_half[i]), 4),
                      "older_wins": wins_c[i], "ties": sum(1 for s in orig if i in (s["l"], s["r"]) and chosen(s) is None),
                      "games": games_c[i], "image_id": im["image_id"], "condition": im["condition"], "expression": im["expression"],
                      "angle": im["angle"], "est_age": fe[im["sha256"]]["est_age"], "old_2x2": im["old"], "sha256": im["sha256"]})
    table.sort(key=lambda x: (x["rank"], x["image_id"]))
    out["bt"] = {"prior_sd": sd, "main_judgments": len(main_w), "ranking": table,
                 "spearman_main_vs_all_no_tie": round(float(spearmanr(th, th_all)[0]), 4),
                 "spearman_main_vs_tie_as_half": round(float(spearmanr(th, th_half)[0]), 4)}
    # Spearman（只記錄；n = 28、多重比較，不做判定）
    sp = an["spearman"]
    cols = {"est_age": [float(fe[im["sha256"]]["est_age"]) for im in imgs],
            "old_2x2": [float(im["old"]) for im in imgs],
            "base": [1.0 if im["condition"].startswith("B") else 0.0 for im in imgs],
            "calm": [1.0 if im["condition"].endswith("calm") else 0.0 for im in imgs]}
    for c in sp["wrinkle"]:
        cols[c] = [float(wr[im["sha256"]][c]) if wr[im["sha256"]][c] != "" else np.nan for im in imgs]
    for c in sp["hand_crease"]:
        cols[c] = [float(fe[im["sha256"]][c]) if fe[im["sha256"]][c] not in ("", None) else np.nan for im in imgs]
    rows = []
    for k, v in cols.items():
        v = np.asarray(v, float)
        ok = ~np.isnan(v)
        if np.nanstd(v) == 0:
            rows.append({"item": k, "n": int(ok.sum()), "rho": None, "p": None, "note": "常數"})
            continue
        r = spearmanr(th[ok], v[ok])
        rows.append({"item": k, "n": int(ok.sum()), "rho": round(float(r[0]), 4), "p": round(float(r[1]), 4)})
    out["spearman"] = {"note": PC["analysis"].get("spearman_note"), "count": len(rows), "rows": rows}
    # 時間
    t_first = [min([A[str(s["n"])]["answered_at"]] + [h["answered_at"] for h in A[str(s["n"])].get("history", [])]) for s in seq]
    t_last = [A[str(s["n"])]["answered_at"] for s in seq]
    from datetime import datetime
    pt = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))  # noqa: E731
    out["timing"] = {"median_sec_per_pair": round(float(np.median([A[str(s["n"])]["ms"] for s in seq])) / 1000, 2),
                     "total_min": round((max(map(pt, t_last)) - min(map(pt, t_first))).total_seconds() / 60, 1),
                     "changed_answers": sum(1 for s in seq if A[str(s["n"])].get("history"))}
    write_json(BASE / "analysis.json", out)
    write_report(out)
    print(json.dumps({k: out[k] for k in ("tie_rate", "left_rate_originals_no_tie", "usable", "timing")}, ensure_ascii=False, indent=1))


def write_report(o):
    L = ["# 年齡成對比較（v01_age2x2「是」28 張；自動產生，不做結論）", "",
         f"設定：configs/judge/pairwise_age.yaml；{o['n_pairs']} 對（112 原對＋11 重複）；分析 {o['analyzed_at']}", "",
         "## 可用標準（事先定，只回答之後的年齡評估能不能改用成對比較）", "",
         f"- 重複一致率（排除差不多）：{o['consistency']['exclude_tie']['agree']}（n = {o['consistency']['exclude_tie']['n']}，需 n ≥ 6 且 ≥ 0.75）",
         f"- 差不多比例（112 原對）：{o['tie_rate']['originals_112']}（{o['tie_rate']['originals_112_n']} 對，需 ≤ 0.30）",
         f"- 判定：**{o['usable']['verdict']}**", "",
         "## 其他數字", "",
         f"- 重複一致率（含差不多，n = {o['consistency']['include_tie']['n']}）：{o['consistency']['include_tie']['agree']}",
         f"- 差不多比例（全部 123）：{o['tie_rate']['all_123']}（{o['tie_rate']['all_123_n']} 對）",
         f"- 選「左」比例（112 原對、排除差不多，n = {o['left_rate_originals_no_tie']['n']}）：{o['left_rate_originals_no_tie']['rate']}",
         f"- 時間：每對中位數 {o['timing']['median_sec_per_pair']} 秒、總共 {o['timing']['total_min']} 分鐘、改過答案 {o['timing']['changed_answers']} 對",
         f"- BT 主分數 vs 含重複：Spearman {o['bt']['spearman_main_vs_all_no_tie']}；vs 差不多算各半：{o['bt']['spearman_main_vs_tie_as_half']}", "",
         "## Bradley-Terry 排序（分數高 = 看起來比較老；112 原對、排除差不多；MAP prior sd 1；bootstrap 1000）", "",
         "| 排名 | 分數 | 95% | 排名 95% | 老勝／差不多／場數 | 圖 | 條件 | 原表情 | 角度 | 估計年齡 | 2×2 old |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in o["bt"]["ranking"]:
        L.append(f"| {r['rank']} | {r['score']} | {r['ci95'][0]}～{r['ci95'][1]} | {r['rank_ci95'][0]}～{r['rank_ci95'][1]} | "
                 f"{r['older_wins']}／{r['ties']}／{r['games']} | {r['image_id']} | {r['condition']} | {r['expression']} | {r['angle']} | "
                 f"{r['est_age']} | {r['old_2x2']} |")
    L += ["", f"## Spearman（BT 主分數 vs 各項；只記錄：n = 28、{o['spearman']['count']} 項多重比較，不做判定）", "",
          "| 項目 | n | ρ | p |", "|---|---|---|---|"]
    L += [f"| {r['item']} | {r['n']} | {r['rho']} | {r['p']} |" for r in o["spearman"]["rows"]]
    L += ["", "## 重複對", "", "| 原對 | 重複 | 原答 | 重複答（左右已對調） | 同一張 |", "|---|---|---|---|---|"]
    L += [f"| {c['orig_n']} | {c['repeat_n']} | {c['orig_choice']} | {c['repeat_choice']} | {c['orig'] == c['repeat']} |"
          for c in o["consistency"]["pairs"]]
    (BASE / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "serve", "analyze"])
    args = ap.parse_args()
    {"build": do_build, "serve": do_serve, "analyze": do_analyze}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
