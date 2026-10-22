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

        def do_POST(self):
            if self.path.rstrip("/") != "/save":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            write_json(target, body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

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
