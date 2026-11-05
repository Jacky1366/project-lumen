"""皺紋分割 2e：20 張人工檢查頁（Jacky 2026-11-04 決定 2e、新決定 3b；wrinkle 環境）。不生成任何新圖片（只有疊圖）；輸出只在 L:。

模式：
    select  依固定規則抽 20 張 → <資料夾>\\wrinkle\\check20\\shas.txt、selection.json
            規則（跑前定，跑後不改）：labels.csv 每個 sha 的 angle、expression（同一 sha 多列且不一致者排除）；
            smile = soft smile、laughing；calm = calm。格子與張數：front×calm 4、front×smile 4、three_quarter×calm 3、
            three_quarter×smile 3、down×calm 3、down×smile 3（= 20）；每格內依 sha256 排序後以 random.Random(20261104) 抽。
    page    讀 masks\\<sha>_aligned.png、<sha>.png、<sha>_skin.png → check20\\img\\（對齊原圖、疊圖）＋ check20\\index.html
            疊圖：皺紋像素紅色（不透明度 0.75）、BiSeNet 皮膚＋鼻子遮罩邊界青色 1 px。
            每張「合理／不合理」＋備註；瀏覽器 localStorage 暫存，按鈕下載 answers JSON。
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml

APP = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
import os  # noqa: E402
STAGE = os.environ.get("LUMEN_JUDGE_STAGE", "stage3_v3")
DATA = Path(CFG["out_dir"]) / CFG[STAGE].get("data_subdir", "")
WDIR = DATA / "wrinkle"
OUT = WDIR / "check20"
SEED = 20261104
CELLS = [("front", "calm", 4), ("front", "smile", 4), ("three_quarter", "calm", 3), ("three_quarter", "smile", 3),
         ("down", "calm", 3), ("down", "smile", 3)]
EXPR = {"calm": "calm", "soft smile": "smile", "laughing": "smile"}


def do_select(args):
    imgs = {r["sha256"]: r for r in csv.DictReader(open(DATA / "images.csv", encoding="utf-8"))}
    lab = defaultdict(set)
    rows = {}
    for r in csv.DictReader(open(DATA / "labels.csv", encoding="utf-8")):
        if r["sha256"] in imgs:
            lab[r["sha256"]].add((r["angle"], r["expression"]))
            rows.setdefault(r["sha256"], r)
    cells = defaultdict(list)
    conflict = 0
    for s, v in lab.items():
        if len(v) != 1:
            conflict += 1
            continue
        a, e = next(iter(v))
        if e in EXPR:
            cells[(a, EXPR[e])].append(s)
    rng = random.Random(SEED)
    pick = []
    for a, e, n in CELLS:
        pool = sorted(cells[(a, e)])
        if len(pool) < n:
            sys.exit(f"{a}×{e} 只有 {len(pool)} 張")
        for s in rng.sample(pool, n):
            r = rows[s]
            pick.append({"sha256": s, "angle": a, "expression": r["expression"], "cell_expr": e, "old": r["old"],
                         "lines": r["lines"], "path": imgs[s]["path"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shas.txt").write_text("".join(p["sha256"] + "\n" for p in pick), encoding="utf-8")
    sel = {"seed": SEED, "cells": CELLS, "conflict_shas_excluded": conflict,
           "pool_sizes": {f"{a}×{e}": len(cells[(a, e)]) for a, e, _ in CELLS}, "picks": pick}
    (OUT / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: sel[k] for k in ("conflict_shas_excluded", "pool_sizes")}, ensure_ascii=False))
    for p in pick:
        print(p["angle"], p["expression"], p["old"], p["sha256"][:10], p["path"])


PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>皺紋遮罩 20 張</title><style>
body{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f4;color:#111}
.item{background:#fff;margin:0 0 20px;padding:10px;border-radius:6px}
.pair{display:flex;gap:8px;flex-wrap:wrap}.pair img{width:calc(50% - 4px);min-width:300px;height:auto;cursor:zoom-in}
.meta{font-size:13px;color:#555;margin:4px 0 8px;word-break:break-all}
label{margin-right:14px;font-size:15px}input[type=text]{width:60%}
#bar{position:sticky;top:0;background:#222;color:#fff;padding:8px;z-index:9;border-radius:6px;margin-bottom:12px}
button{font-size:14px;padding:4px 10px}
</style></head><body>
<div id="bar">皺紋遮罩人工檢查（左：FFHQ 對齊原圖；右：紅 = 模型判為皺紋，青線 = 皮膚＋鼻子遮罩邊界）
 ｜ 已答 <b id="n">0</b>/20，合理 <b id="y">0</b> ｜ <button onclick="dl()">下載 answers.json</button></div>
<div id="list"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "lumen_wrinkle_check20";
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} tally(); }
function tally() { const v = Object.values(st); document.getElementById("n").textContent = v.filter(x => x.ok).length;
  document.getElementById("y").textContent = v.filter(x => x.ok === "yes").length; }
const L = document.getElementById("list");
ITEMS.forEach((it, i) => { const s = st[it.id] || {}; const d = document.createElement("div"); d.className = "item";
  d.innerHTML = `<b>${i + 1}. ${it.id}</b><div class="meta">${it.angle} · ${it.expression} · 皺紋占皮膚 ${it.frac}% · ${it.path}</div>
  <div class="pair"><a href="${it.a}" target="_blank"><img src="${it.a}" loading="lazy"></a><a href="${it.o}" target="_blank"><img src="${it.o}" loading="lazy"></a></div>
  <p><label><input type="radio" name="r${i}" value="yes" ${s.ok === "yes" ? "checked" : ""}> 合理</label>
  <label><input type="radio" name="r${i}" value="no" ${s.ok === "no" ? "checked" : ""}> 不合理</label>
  <input type="text" placeholder="備註（可選）" value="${(s.note || "").replace(/"/g, "&quot;")}"></p>`;
  d.querySelectorAll("input[type=radio]").forEach(r => r.onchange = () => { st[it.id] = {...(st[it.id] || {}), ok: r.value}; save(); });
  d.querySelector("input[type=text]").oninput = e => { st[it.id] = {...(st[it.id] || {}), note: e.target.value}; save(); };
  L.appendChild(d); });
tally();
function dl() { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({page: "wrinkle_check20", saved_at: new Date().toISOString(),
    answers: ITEMS.map(it => ({sha256: it.sha256, id: it.id, ...(st[it.id] || {})}))}, null, 2)], {type: "application/json"}));
  a.download = "answers.json"; a.click(); }
</script></body></html>"""


def do_page(args):
    import numpy as np
    from PIL import Image
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    img = OUT / "img"
    img.mkdir(parents=True, exist_ok=True)
    masks = WDIR / "masks"
    items = []
    for n, p in enumerate(sel["picks"], 1):
        s = p["sha256"]
        rgb = np.asarray(Image.open(masks / f"{s}_aligned.png").convert("RGB"), np.uint8)
        w = np.asarray(Image.open(masks / f"{s}.png")) > 0
        k = np.asarray(Image.open(masks / f"{s}_skin.png")) > 0
        edge = k & ~(np.roll(k, 1, 0) & np.roll(k, -1, 0) & np.roll(k, 1, 1) & np.roll(k, -1, 1))
        ov = rgb.astype(np.float32).copy()
        ov[w] = ov[w] * 0.25 + np.array([255, 0, 0], np.float32) * 0.75
        ov[edge] = [0, 255, 255]
        a, o = f"img/{n:02d}_aligned.jpg", f"img/{n:02d}_overlay.png"
        Image.fromarray(rgb).save(OUT / a, quality=92)
        Image.fromarray(ov.astype(np.uint8)).save(OUT / o)
        items.append({"id": f"W{n:02d}", "sha256": s, "angle": p["angle"], "expression": p["expression"], "path": p["path"],
                      "frac": round(100 * float(w.sum()) / max(1, int(k.sum())), 2), "a": a, "o": o})
    (OUT / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    (OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{OUT / 'index.html'}（{len(items)} 張）")
    for it in items:
        print(it["id"], it["angle"], it["expression"], it["frac"], it["sha256"][:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "page"])
    args = ap.parse_args()
    {"select": do_select, "page": do_page}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
