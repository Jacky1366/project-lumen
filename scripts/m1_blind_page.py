"""M1 人工盲測頁（qc 環境）：只顯示臉部裁切圖，問「跟 Ref1 是不是同一個人？」。

    build ：讀 eval\\scores.json 的主臉框，往外擴 face_crop_expand 後裁成正方形，以隨機 ID 存到
            eval\\blind\\img\\；Ref1 用同樣方式裁切。偵測不到臉的圖不裁切，頁面顯示「無法偵測臉部」
            並自動標為失敗。對照表寫到 eval\\blind_key.json（在伺服器提供的資料夾之外）
    serve ：以本機伺服器（127.0.0.1）開啟 eval\\blind\\；每次標記自動儲存到 eval\\blind\\results.json，
            重新開啟時載入已儲存的標記並從第一張未標記的圖繼續
    merge ：合併 blind_key.json 與 results.json，輸出 eval\\blind_summary.json（各條件 是／不確定／不是／
            無法偵測 的數量與「是」的比例；分母為全部圖片）

需先執行 m1_score.py。頁面拿不到對照表；原始圖片保留不動。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1_blind_page.py build --run 20261020_run001
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1_blind_page.py serve --run 20261020_run001
"""
import argparse
import http.server
import json
import random
import shutil
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import add_config_arg, load_config, read_json, ref_items, run_dir, write_json  # noqa: E402

LABELS = {"yes": "是", "unsure": "不確定", "no": "不是"}

PAGE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Luna 盲測</title>
<style>
  :root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#dcdad5;
          --yes:#2f7d4f; --unsure:#a07a1a; --no:#b23b3b; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151517; --card:#202024; --ink:#ececee; --muted:#9a9aa2; --line:#34343a;
            --yes:#5fbf85; --unsure:#d8ae4a; --no:#e06a6a; } }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, "Microsoft JhengHei", sans-serif; }
  header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header .ref { text-align:center; font-size:12px; color:var(--muted); }
  header .ref img { display:block; width:140px; height:140px; border-radius:6px; cursor:zoom-in; }
  header .info { flex:1; min-width:200px; }
  header .q { font-size:20px; font-weight:600; }
  header .hint { font-weight:600; margin:2px 0; }
  button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
           border-radius:6px; padding:6px 10px; cursor:pointer; }
  main { padding:16px; display:grid; gap:14px; grid-template-columns:repeat(auto-fill, minmax(200px, 1fr)); }
  .card { background:var(--card); border:2px solid var(--line); border-radius:8px; padding:8px; }
  .card.yes { border-color:var(--yes); } .card.unsure { border-color:var(--unsure); } .card.no { border-color:var(--no); }
  .card img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:4px; cursor:zoom-in; background:var(--line); }
  .noface { width:100%; aspect-ratio:1; border-radius:4px; background:var(--line); color:var(--muted);
            display:flex; align-items:center; justify-content:center; text-align:center; }
  .auto { color:var(--no); font-size:13px; margin:6px 0; }
  .id { color:var(--muted); font-size:12px; }
  .btns { display:flex; gap:4px; margin:6px 0; }
  .btns button { flex:1; padding:6px 2px; font-size:13px; }
  .btns button.on[data-v=yes] { background:var(--yes); color:#fff; }
  .btns button.on[data-v=unsure] { background:var(--unsure); color:#fff; }
  .btns button.on[data-v=no] { background:var(--no); color:#fff; }
  .card input { width:100%; font:inherit; font-size:13px; padding:4px 6px; border:1px solid var(--line);
                border-radius:4px; background:var(--bg); color:var(--ink); }
  #zoom { position:fixed; inset:0; background:rgba(0,0,0,.85); display:none; align-items:center; justify-content:center; z-index:10; }
  #zoom img { max-width:96vw; max-height:96vh; }
  #msg { color:var(--muted); }
</style>
</head>
<body>
<header>
  <div class="ref"><img src="ref1.png" alt="Ref1">Ref1</div>
  <div class="info">
    <div class="q">跟 Ref1 是不是同一個人？</div>
    <div class="hint">只根據五官與臉型判斷。</div>
    <div>已標 <span id="done">0</span>／<span id="total">0</span>。每次標記都會自動儲存；點圖可放大。</div>
  </div>
  <div><button id="save">儲存</button> <button id="export">匯出 JSON</button> <div id="msg"></div></div>
</header>
<main id="grid"></main>
<div id="zoom"><img alt=""></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "lumen_m1_blind___RUN__";
const LABELS = {yes: "是", unsure: "不確定", no: "不是"};
let state = {};
const grid = document.getElementById("grid");
const msg = document.getElementById("msg");
document.getElementById("total").textContent = ITEMS.length;

function payload() { return {saved_at: new Date().toISOString(), total: ITEMS.length, results: state}; }

let saveTimer = null;
async function saveNow() {
  try {
    const r = await fetch("save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload())});
    msg.textContent = r.ok ? "已自動儲存 " + new Date().toLocaleTimeString() : "自動儲存失敗，請用「匯出 JSON」";
  } catch (e) { msg.textContent = "沒有本機伺服器，進度只存在這個瀏覽器；請用「匯出 JSON」"; }
}
function persist(autosave) {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
  document.getElementById("done").textContent = ITEMS.filter(it => state[it.id] && state[it.id].label).length;
  if (autosave) { clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 400); }
}

async function loadState() {
  // 以已儲存的 results.json 為準；瀏覽器暫存只補上伺服器沒有的標記
  let local = {};
  try { local = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
  let saved = {};
  try {
    const r = await fetch("results.json", {cache: "no-store"});
    if (r.ok) saved = (await r.json()).results || {};
  } catch (e) {}
  return {...local, ...saved};
}

function render() {
for (const it of ITEMS) {
  const id = it.id;
  const card = document.createElement("div");
  if (!it.face) {
    state[id] = {label: "no_face", auto: true};
    card.className = "card no";
    card.innerHTML = `<div class="noface">無法偵測臉部</div><div class="auto">已自動標為失敗</div><div class="id">${id}</div>`;
    grid.appendChild(card);
    continue;
  }
  const s = state[id] || {};
  card.className = "card " + (s.label || "");
  card.innerHTML = `<img loading="lazy" src="img/${id}.png" alt="${id}"><div class="id">${id}</div>
    <div class="btns">${Object.entries(LABELS).map(([v, t]) =>
      `<button data-v="${v}" class="${s.label === v ? "on" : ""}">${t}</button>`).join("")}</div>
    <input placeholder="備註（可選）" value="${(s.note || "").replace(/"/g, "&quot;")}">`;
  card.dataset.id = id;
  card.querySelectorAll(".btns button").forEach(b => b.onclick = () => {
    state[id] = {...(state[id] || {}), label: b.dataset.v, at: new Date().toISOString()};
    card.className = "card " + b.dataset.v;
    card.querySelectorAll(".btns button").forEach(x => x.classList.toggle("on", x === b));
    persist(true);
  });
  card.querySelector("input").oninput = e => { state[id] = {...(state[id] || {}), note: e.target.value}; persist(true); };
  grid.appendChild(card);
}
}
const zoom = document.getElementById("zoom");
document.addEventListener("click", e => {
  if (e.target.tagName === "IMG" && !zoom.contains(e.target)) { zoom.querySelector("img").src = e.target.src; zoom.style.display = "flex"; }
  else if (zoom.contains(e.target)) zoom.style.display = "none";
});
document.getElementById("save").onclick = saveNow;
document.getElementById("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload(), null, 2)], {type: "application/json"}));
  a.download = "results.json"; a.click();
};
(async () => {
  state = await loadState();
  render();
  persist(false);
  // 從第一張未標記的圖繼續
  const next = ITEMS.find(it => !(state[it.id] && state[it.id].label));
  if (next) grid.querySelector(`[data-id="${next.id}"]`).scrollIntoView({block: "center"});
  else msg.textContent = "全部已標記";
})();
</script>
</body>
</html>
"""


# ---- 加速盲測頁（2026-11-14；之後新建的盲測頁都用這個；舊的 PAGE 保留不動，已建好的頁面不受影響） ----
# 理由勾選（key：鍵盤快捷鍵）。勾選後以「[文字]」寫進 note（old／紋路 沿用 note_flags 的「含」規則；
# same 由 note_flags 的「[same]」標籤規則判斷）；too young 另外寫入 too_young（與舊頁面的勾選欄位相同）
REASONS = [("eyes", "眼睛", "a"), ("nose", "鼻子", "s"), ("mouth", "嘴巴", "d"), ("chin", "下巴", "f"),
           ("round", "臉太圓", "g"), ("long", "臉太長", "h"), ("hair", "髮型", "j"), ("old", "old", "k"),
           ("lines", "紋路", "l"), ("too_young", "too young", "z"), ("same", "same", "x"), ("blur", "糊", "c")]
PAGE_VERSION = "fast1"

PAGE_FAST = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Luna 盲測</title>
<style>
  :root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#dcdad5;
          --yes:#2f7d4f; --unsure:#a07a1a; --no:#b23b3b; --warn:#c62828; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151517; --card:#202024; --ink:#ececee; --muted:#9a9aa2; --line:#34343a;
            --yes:#5fbf85; --unsure:#d8ae4a; --no:#e06a6a; --warn:#ef5350; } }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, "Microsoft JhengHei", sans-serif; }
  #badge { position:sticky; top:0; z-index:6; padding:8px 16px; font-weight:700; text-align:center; }
  #badge.ok { background:var(--yes); color:#fff; }
  #badge.bad { background:var(--warn); color:#fff; font-size:17px; }
  #badge.wait { background:var(--line); color:var(--ink); }
  .top { display:flex; gap:16px; padding:12px 16px; flex-wrap:wrap; align-items:flex-start; }
  .pane { text-align:center; font-size:12px; color:var(--muted); }
  .pane img { display:block; width:min(42vw, 400px); aspect-ratio:1; object-fit:cover; border-radius:8px;
              background:var(--line); cursor:zoom-in; }
  .noface { width:min(42vw, 400px); aspect-ratio:1; border-radius:8px; background:var(--line);
            display:flex; align-items:center; justify-content:center; color:var(--muted); }
  .side { flex:1; min-width:260px; }
  .q { font-size:20px; font-weight:600; }
  .hint { color:var(--muted); font-size:13px; }
  button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
           border-radius:6px; padding:6px 10px; cursor:pointer; }
  .lbl { display:flex; gap:6px; margin:10px 0; }
  .lbl button { flex:1; font-size:17px; padding:10px 4px; }
  .lbl button.on[data-v=yes] { background:var(--yes); color:#fff; }
  .lbl button.on[data-v=no] { background:var(--no); color:#fff; }
  .lbl button.on[data-v=unsure] { background:var(--unsure); color:#fff; }
  .rs { display:grid; grid-template-columns:repeat(auto-fill, minmax(110px, 1fr)); gap:4px; margin:8px 0; }
  .rs label { border:1px solid var(--line); border-radius:6px; padding:4px 6px; cursor:pointer; user-select:none; }
  .rs label.on { background:var(--ink); color:var(--bg); }
  .rs kbd, .lbl kbd { font-size:11px; opacity:.7; }
  #note { width:100%; font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px;
          background:var(--card); color:var(--ink); }
  .nav { display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; }
  #ov { display:none; padding:0 16px 16px; grid-template-columns:repeat(auto-fill, minmax(72px, 1fr)); gap:6px; }
  #ov.show { display:grid; }
  #ov div { border:3px solid var(--line); border-radius:6px; cursor:pointer; font-size:10px; text-align:center; }
  #ov div.yes { border-color:var(--yes); } #ov div.no { border-color:var(--no); } #ov div.unsure { border-color:var(--unsure); }
  #ov div.cur { outline:3px solid var(--ink); }
  #ov img { width:100%; aspect-ratio:1; object-fit:cover; display:block; }
  #zoom { position:fixed; inset:0; background:rgba(0,0,0,.85); display:none; align-items:center; justify-content:center; z-index:10; }
  #zoom img { max-width:96vw; max-height:96vh; }
</style>
</head>
<body>
<div id="badge" class="wait">檢查伺服器中…</div>
<div id="notice" class="hint" style="padding:4px 16px"></div>
<div class="top">
  <div class="pane"><img id="ref" src="ref1.png" alt="Ref1">Ref1</div>
  <div class="pane"><div id="curbox"></div><span id="curid"></span></div>
  <div class="side">
    <div class="q">跟 Ref1 是不是同一個人？</div>
    <div class="hint">只根據五官與臉型判斷。</div>
    <div>第 <b id="pos">0</b>／<span class="tot">0</span> 張　已標 <b id="done">0</b>／<span class="tot">0</span></div>
    <div class="lbl">
      <button data-v="yes"><kbd>1</kbd> 是</button>
      <button data-v="no"><kbd>2</kbd> 不是</button>
      <button data-v="unsure"><kbd>3</kbd> 不確定</button>
    </div>
    <div class="hint">理由（可複選；先勾理由再按 1／2／3）</div>
    <div class="rs" id="rs"></div>
    <input id="note" placeholder="備註（可選）" autocomplete="off">
    <div class="nav">
      <button id="prev">← 上一張（Backspace）</button><button id="next">下一張 →</button>
      <button id="first">第一張未標記</button><button id="ovbtn">總覽</button>
      <button id="retry">重試儲存</button><button id="export">匯出 JSON</button>
    </div>
    <div class="hint">鍵盤：1 是、2 不是、3 不確定（標完自動跳下一張）；Backspace 回上一張；← → 移動；
      字母鍵勾理由；N 輸入備註（Enter／Esc 離開）。點圖可放大。</div>
  </div>
</div>
<div id="ov"></div>
<div id="zoom"><img alt=""></div>
<script>
const ITEMS = __ITEMS__;
const REASONS = __REASONS__;
const BUILD = "__BUILD__";                         // 建頁 ID（圖片清單的 hash）
const KEY_PREFIX = "lumen_blind_fast___RUN___";
const KEY = KEY_PREFIX + BUILD;                    // 瀏覽器暫存只屬於這一次建頁
const VERSION = "__VERSION__";
const FACE = ITEMS.filter(it => it.face);
const IDS = new Set(ITEMS.map(it => it.id));
let state = {}, cur = 0, shownAt = performance.now(), dirty = 0, saving = false, timer = null, restoreLog = [];
const $ = id => document.getElementById(id);
document.querySelectorAll(".tot").forEach(e => e.textContent = ITEMS.length);

function badge(kind, text) { const b = $("badge"); b.className = kind; b.textContent = text; }
function warnText(why) {
  return `⚠ 未存到伺服器：${why}。標記暫存在這個瀏覽器（${dirty} 筆變更未存）；請用伺服器網址開啟或重啟伺服器後按「重試儲存」`;
}
function payload() {
  return {saved_at: new Date().toISOString(), total: ITEMS.length, page_version: VERSION, build_id: BUILD,
          restore_log: restoreLog, results: state};
}
function composeNote(s) {
  const tags = REASONS.filter(r => (s.reasons || []).includes(r.k)).map(r => "[" + r.t + "]");
  const free = (s.note_free || "").trim();
  return [...tags, free].filter(Boolean).join(" ");
}
function touch(id) {
  const s = state[id];
  s.note = composeNote(s);
  s.too_young = (s.reasons || []).includes("too_young");
  s.mt = new Date().toISOString();                 // 最後修改時間（補存時比較新舊用）
  dirty += 1;
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
  clearTimeout(timer); timer = setTimeout(saveNow, 300);
  $("done").textContent = ITEMS.filter(it => state[it.id] && state[it.id].label).length;
}
async function saveNow() {
  if (location.protocol === "file:") { badge("bad", warnText("用 file:// 開啟，沒有伺服器")); return; }
  if (saving) { clearTimeout(timer); timer = setTimeout(saveNow, 300); return; }
  saving = true; const n = dirty;
  try {
    const r = await fetch("save", {method: "POST", cache: "no-store", headers: {"Content-Type": "application/json"},
                                   body: JSON.stringify(payload())});
    const j = r.ok ? await r.json() : null;
    if (!j || !j.ok) throw new Error("bad response");
    dirty = Math.max(0, dirty - n);
    if (dirty === 0) badge("ok", `已存到伺服器 ✓　${new Date().toLocaleTimeString()}（${j.labeled}／${ITEMS.length}）`);
  } catch (e) { badge("bad", warnText("伺服器沒有回應")); }
  saving = false;
}
async function ping() {
  if (location.protocol === "file:") { badge("bad", warnText("用 file:// 開啟，沒有伺服器")); return; }
  try {
    const r = await fetch("ping", {cache: "no-store"});
    if (!r.ok) throw new Error();
    if (dirty > 0) saveNow();
    else if ($("badge").className !== "ok") badge("ok", "已存到伺服器 ✓（伺服器連線中，無未存變更）");
  } catch (e) { badge("bad", warnText("伺服器沒有回應")); }
}
window.addEventListener("beforeunload", e => { if (dirty > 0) { e.preventDefault(); e.returnValue = ""; } });

const stamp = v => (v && (v.mt || v.at)) || "";
async function loadState() {
  // 伺服器的 results.json ＋ 這次建頁的瀏覽器暫存：
  //   只採用圖片 ID 在目前頁面裡的暫存標記；同一張圖兩邊都有時以修改時間較新的為準；補存筆數記在 restore_log
  let local = {}, saved = {}, savedDoc = {};
  try { local = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
  try { const r = await fetch("results.json", {cache: "no-store"}); if (r.ok) { savedDoc = await r.json(); saved = savedDoc.results || {}; } } catch (e) {}
  restoreLog = Array.isArray(savedDoc.restore_log) ? savedDoc.restore_log : [];
  let skipped = Object.keys(local).filter(k => !IDS.has(k)).length;
  try {   // 同一個 run、其他建頁 ID 的暫存：一律不採用，只計數
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k.startsWith(KEY_PREFIX) && k !== KEY) skipped += Object.keys(JSON.parse(localStorage.getItem(k) || "{}")).length;
    }
  } catch (e) {}
  const s = {...saved};
  let restored = 0;
  for (const [id, v] of Object.entries(local)) {
    if (!IDS.has(id) || !v) continue;
    if (!(id in saved) || stamp(v) > stamp(saved[id])) { s[id] = v; restored += 1; }
  }
  for (const v of Object.values(s)) {   // 舊格式（只有 note）：當成自由備註
    if (v && v.note_free === undefined && !v.reasons) v.note_free = v.note || "";
  }
  const msgs = [];
  if (restored) {
    dirty += restored;
    restoreLog.push({at: new Date().toISOString(), restored: restored, skipped: skipped, build_id: BUILD});
    msgs.push(`從瀏覽器暫存補存 ${restored} 筆到伺服器`);
  }
  if (skipped) msgs.push(`略過 ${skipped} 筆不屬於這個頁面的暫存標記`);
  $("notice").textContent = msgs.join("；");
  return s;
}

function render() {
  const it = FACE[cur];
  $("pos").textContent = cur + 1;
  if (!it) return;
  const s = state[it.id] || {};
  $("curbox").innerHTML = `<img src="img/${it.id}.png" alt="">`;
  $("curid").textContent = it.id;
  document.querySelectorAll(".lbl button").forEach(b => b.classList.toggle("on", s.label === b.dataset.v));
  document.querySelectorAll("#rs label").forEach(l => l.classList.toggle("on", (s.reasons || []).includes(l.dataset.k)));
  $("note").value = s.note_free || "";
  document.querySelectorAll("#ov div").forEach(d => {
    const v = state[d.dataset.id] || {};
    d.className = (v.label || "") + (d.dataset.id === it.id ? " cur" : "");
  });
  shownAt = performance.now();
}
function go(i) { cur = Math.max(0, Math.min(FACE.length - 1, i)); render(); }
function ensure(id) { state[id] = state[id] || {}; return state[id]; }
function setLabel(v) {
  const it = FACE[cur]; if (!it) return;
  const s = ensure(it.id);
  if (s.label && s.label !== v) s.n_changes = (s.n_changes || 0) + 1;
  s.label = v; s.at = new Date().toISOString();
  s.ms = Math.round(performance.now() - shownAt);            // 這次停留到標記的毫秒數
  s.ms_total = (s.ms_total || 0) + s.ms;                      // 累計（回頭修改時累加）
  touch(it.id);
  if (cur < FACE.length - 1) go(cur + 1);
  else { render(); badge($("badge").className, $("badge").textContent + "　全部看完（可按「第一張未標記」檢查）"); }
}
function toggleReason(k) {
  const it = FACE[cur]; if (!it) return;
  const s = ensure(it.id); const rs = new Set(s.reasons || []);
  rs.has(k) ? rs.delete(k) : rs.add(k);
  s.reasons = REASONS.map(r => r.k).filter(x => rs.has(x));
  touch(it.id); render();
}

$("rs").innerHTML = REASONS.map(r => `<label data-k="${r.k}"><kbd>${r.key.toUpperCase()}</kbd> ${r.t}</label>`).join("");
document.querySelectorAll("#rs label").forEach(l => l.onclick = () => toggleReason(l.dataset.k));
document.querySelectorAll(".lbl button").forEach(b => b.onclick = () => setLabel(b.dataset.v));
$("note").oninput = e => { const it = FACE[cur]; if (!it) return; ensure(it.id).note_free = e.target.value; touch(it.id); };
$("prev").onclick = () => go(cur - 1);
$("next").onclick = () => go(cur + 1);
$("first").onclick = () => { const i = FACE.findIndex(it => !(state[it.id] && state[it.id].label)); go(i < 0 ? 0 : i); };
$("ovbtn").onclick = () => $("ov").classList.toggle("show");
$("retry").onclick = saveNow;
$("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload(), null, 2)], {type: "application/json"}));
  a.download = "results.json"; a.click();
};
const KEYMAP = Object.fromEntries(REASONS.map(r => [r.key, r.k]));
document.addEventListener("keydown", e => {
  if (e.target.id === "note") { if (e.key === "Enter" || e.key === "Escape") e.target.blur(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "1") setLabel("yes");
  else if (k === "2") setLabel("no");
  else if (k === "3") setLabel("unsure");
  else if (e.key === "Backspace") { e.preventDefault(); go(cur - 1); }
  else if (e.key === "ArrowLeft") go(cur - 1);
  else if (e.key === "ArrowRight") go(cur + 1);
  else if (k === "n") { e.preventDefault(); $("note").focus(); }
  else if (KEYMAP[k]) toggleReason(KEYMAP[k]);
});
const zoom = $("zoom");
document.addEventListener("click", e => {
  if (e.target.tagName === "IMG" && !zoom.contains(e.target) && !$("ov").contains(e.target)) {
    zoom.querySelector("img").src = e.target.src; zoom.style.display = "flex"; }
  else if (zoom.contains(e.target)) zoom.style.display = "none";
});
(async () => {
  state = await loadState();
  for (const it of ITEMS) if (!it.face) state[it.id] = {label: "no_face", auto: true};   // 同舊頁面
  $("ov").innerHTML = FACE.map(it => `<div data-id="${it.id}"><img loading="lazy" src="img/${it.id}.png" alt="">${it.id}</div>`).join("");
  document.querySelectorAll("#ov div").forEach(d => d.onclick = () => go(FACE.findIndex(it => it.id === d.dataset.id)));
  $("done").textContent = ITEMS.filter(it => state[it.id] && state[it.id].label).length;
  const i = FACE.findIndex(it => !(state[it.id] && state[it.id].label));   // 從第一張未標記的圖繼續
  go(i < 0 ? 0 : i);
  await ping();
  setInterval(ping, 10000);
})();
</script>
</body>
</html>
"""


def fast_page(items, run_name):
    """加速盲測頁：一次一張、鍵盤標記、理由勾選、標記時間、明顯的存檔狀態。results.json 格式向下相容
    （label／note／too_young／at 同舊頁面；另加 reasons、note_free、ms、ms_total、n_changes 與頂層 page_version）。"""
    reasons = [{"k": k, "t": t, "key": key} for k, t, key in REASONS]
    build = build_id(items)
    return (PAGE_FAST.replace("__ITEMS__", json.dumps(items)).replace("__REASONS__", json.dumps(reasons, ensure_ascii=False))
            .replace("__RUN__", run_name).replace("__VERSION__", PAGE_VERSION).replace("__BUILD__", build))


def build_id(items):
    """建頁 ID：圖片清單（順序與 ID）的 SHA-256 前 12 碼；瀏覽器暫存的 key 含此 ID，重建頁面就不會混用舊暫存。"""
    import hashlib
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def face_crop(src, bbox, expand, size, dest):
    """以臉框中心為準，邊長取臉框長邊 ×(1+expand) 的正方形；超出畫面的部分補黑。唯讀讀取原圖。"""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + expand) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    with open(src, "rb") as fh:
        img = Image.open(fh).convert("RGB")
        img.crop(box).resize((size, size), Image.LANCZOS).save(dest)


def build(cfg, rd):
    bc = cfg["blind"]
    blind_conds = {c for c, v in cfg["conditions"].items() if v["blind"]}
    scores = read_json(rd / "eval" / "scores.json", None)
    if not scores:
        sys.exit("缺少 eval\\scores.json；請先執行 m1_score.py")
    rows = [r for r in scores["images"].values() if r["condition"] in blind_conds]
    if not rows:
        sys.exit("沒有可放入盲測的圖片")
    out = rd / "eval" / "blind"
    key_path = rd / "eval" / "blind_key.json"  # 放在伺服器提供的資料夾之外，頁面看不到
    if key_path.exists():
        sys.exit(f"{out} 已有盲測頁；為避免覆蓋既有結果，請先確認後再處理")
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(bc["shuffle_seed"])
    rows.sort(key=lambda r: r["image_id"])
    rng.shuffle(rows)
    ids = rng.sample(range(100000, 999999), len(rows))
    key, items = {}, []
    for r, n in zip(rows, ids):
        bid = f"b{n}"
        has_face = r["face"] is not None
        if has_face:
            face_crop(r["file"], r["face"]["bbox"], bc["face_crop_expand"], bc["crop_size"], out / "img" / f"{bid}.png")
        key[bid] = {**{k: r[k] for k in ("image_id", "condition", "instruction_id", "group", "seed", "file")},
                    "face_detected": has_face}
        items.append({"id": bid, "face": has_face})
    # 身份唯一的真實來源是 Ref1：頁面只放 Ref1，裁切方式相同
    face_crop(ref_items(cfg)["ref1"][0], scores["calibration"]["ref1"]["bbox"],
              bc["face_crop_expand"], bc["crop_size"], out / "ref1.png")
    write_json(key_path, {"shuffle_seed": bc["shuffle_seed"], "order": list(key), "key": key})
    html = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RUN__", rd.name)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"盲測頁：{out / 'index.html'}（{len(key)} 張，其中無法偵測臉部 {sum(not i['face'] for i in items)} 張）")


def serve(cfg, rd, open_browser=True, folder=None):
    """folder：提供的資料夾（預設 eval\\blind\\；LoRA 評估的盲測用 eval\\<評估組>\\blind\\）。"""
    out = Path(folder) if folder else rd / "eval" / "blind"
    target = out / "results.json"
    if target.exists():  # 每次開啟伺服器時備份一次既有結果（自動儲存很頻繁，不逐次備份）
        shutil.copyfile(target, out / f"results_backup_{datetime.now():%Y%m%d_%H%M%S}.json")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out), **kw)

        def log_message(self, fmt, *args):  # 自動儲存很頻繁，不逐筆印出存取紀錄
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") == "/ping":   # 加速頁每 10 秒確認伺服器還在
                self._json(200, {"ok": True})
                return
            super().do_GET()

        def do_POST(self):
            if self.path.rstrip("/") != "/save":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not isinstance(body, dict) or not isinstance(body.get("results"), dict):   # 格式不對不覆蓋既有結果
                self._json(400, {"ok": False, "error": "results 不是物件"})
                return
            write_json(target, body)   # 先寫暫存檔再取代
            # 舊頁面只看 HTTP 200；加速頁另外讀 ok／labeled 確認已寫入
            self._json(200, {"ok": True, "labeled": sum(1 for v in body["results"].values()
                                                         if isinstance(v, dict) and v.get("label"))})

    port = cfg["blind"]["server_port"]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"盲測頁：{url}（Ctrl+C 結束）", flush=True)
    if open_browser:
        webbrowser.open(url)
    srv.serve_forever()


def merge(cfg, rd):
    key = read_json(rd / "eval" / "blind_key.json", None)
    res = read_json(rd / "eval" / "blind" / "results.json", None)
    scores = read_json(rd / "eval" / "scores.json", {}).get("images", {})
    if not key or not res:
        sys.exit("缺少 blind_key.json 或 results.json")
    summary, per_image = {}, {}
    for bid, k in key["key"].items():
        s = summary.setdefault(k["condition"], {"total": 0, "yes": 0, "unsure": 0, "no": 0, "no_face": 0,
                                                "unlabeled": 0, "excluded_copy": 0, "counted": 0, "counted_yes": 0})
        row = scores.get(k["image_id"], {})
        label = "no_face" if not k.get("face_detected", True) else (res["results"].get(bid) or {}).get("label")
        per_image[k["image_id"]] = {"blind_id": bid, "label": label, "copy_flag_reliable": row.get("copy_flag_reliable"),
                                    "same_pose_as_ref": row.get("same_pose_as_ref"),
                                    "note": (res["results"].get(bid) or {}).get("note", "")}
        s["total"] += 1
        s[label if label in LABELS or label == "no_face" else "unlabeled"] += 1  # no_face：自動標為失敗
        # 「是」的比例：剔除可靠的複製旗標（姿勢與 Ref1 不同的題目被標記者）
        if row.get("copy_flag_reliable"):
            s["excluded_copy"] += 1
            continue
        s["counted"] += 1
        s["counted_yes"] += label == "yes"
    for s in summary.values():
        s["yes_rate"] = round(s["counted_yes"] / s["counted"], 4) if s["counted"] else None
        s["yes_rate_all_info"] = round(s["yes"] / s["total"], 4)
    write_json(rd / "eval" / "blind_summary.json", {"merged_at": datetime.now().isoformat(timespec="seconds"),
                                                     "conditions": summary, "images": per_image})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "serve", "merge"])
    ap.add_argument("--run", help="run 資料夾名稱，預設 <YYYYMMDD>_run001")
    ap.add_argument("--no-browser", action="store_true", help="serve 時不自動開啟瀏覽器")
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run)
    if args.action == "serve":
        serve(cfg, rd, open_browser=not args.no_browser)
    else:
        {"build": build, "merge": merge}[args.action](cfg, rd)


if __name__ == "__main__":
    main()
