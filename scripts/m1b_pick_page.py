"""M1b 標準臉挑選頁（qc 環境）：顯示候選圖（整張＋臉部裁切），由 Jacky 挑一張作為 canonical。

    build ：讀 eval\\scores.json，把候選圖的臉部裁切與縮圖存到 eval\\pick\\；Ref1 置頂，裁切方式同 M1 盲測頁。
            分數預設隱藏，可展開（避免挑選被分數影響）
    serve ：以本機伺服器（127.0.0.1）開啟 eval\\pick\\；點選一張後存到 eval\\pick\\pick.json，
            並把原圖複製到 run 資料夾的 canonical\\canonical.png
    設定檔 pick.extra 可指定其他 run 的圖一起放進來比較（只讀取，不搬動），ID 顯示為 <run>/<image_id>

規則 4：程式不得寫入 reference\\。canonical 由 Jacky 確認後手動複製到 reference\\ 並設為唯讀。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1b_pick_page.py build --config configs\\m1b\\experiment.yaml --run 20261020_run001
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1b_pick_page.py serve --config configs\\m1b\\experiment.yaml --run 20261020_run001
"""
import argparse
import http.server
import json
import shutil
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_blind_page import face_crop  # noqa: E402
from m1_common import add_config_arg, load_config, read_json, run_dir, write_json  # noqa: E402

PAGE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>標準臉挑選</title>
<style>
  :root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#dcdad5; --pick:#2f7d4f; --warn:#b23b3b; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151517; --card:#202024; --ink:#ececee; --muted:#9a9aa2; --line:#34343a; --pick:#5fbf85; --warn:#e06a6a; } }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, "Microsoft JhengHei", sans-serif; }
  header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header .ref { text-align:center; font-size:12px; color:var(--muted); }
  header .ref img { display:block; width:140px; height:140px; border-radius:6px; cursor:zoom-in; }
  header .info { flex:1; min-width:200px; }
  header .q { font-size:20px; font-weight:600; }
  button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
           border-radius:6px; padding:6px 10px; cursor:pointer; }
  main { padding:16px; display:grid; gap:14px; grid-template-columns:repeat(auto-fill, minmax(320px, 1fr)); }
  .card { background:var(--card); border:2px solid var(--line); border-radius:8px; padding:8px; }
  .card.on { border-color:var(--pick); box-shadow:0 0 0 2px var(--pick); }
  .imgs { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .imgs img { width:100%; border-radius:4px; cursor:zoom-in; background:var(--line); }
  .imgs img.face { aspect-ratio:1; object-fit:cover; }
  .imgs img.full { aspect-ratio:832/1216; object-fit:cover; }
  .id { font-weight:600; margin:6px 0 2px; }
  .scores { display:none; font-size:13px; color:var(--muted); margin:4px 0; }
  body.show .scores { display:block; }
  .warn { color:var(--warn); }
  .agebtn { font-size:12px; padding:2px 8px; margin-left:6px; }
  .age { display:none; font-size:13px; color:var(--muted); }
  .card.age-on .age, body.show .age { display:inline; }
  .card .pickbtn { width:100%; margin:6px 0; }
  .card.on .pickbtn { background:var(--pick); color:#fff; }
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
    <div class="q">選一張作為 Luna 的標準臉</div>
    <div>正面、淡妝、均勻光線、中性表情；左為臉部裁切，右為整張圖。點圖放大。</div>
    <div><button id="toggle">顯示分數</button> <span id="msg"></span></div>
  </div>
</header>
<main id="grid"></main>
<div id="zoom"><img alt=""></div>
<script>
const ITEMS = __ITEMS__;
let state = {pick: null, notes: {}};
const grid = document.getElementById("grid"), msg = document.getElementById("msg");
const zoom = document.getElementById("zoom");
zoom.onclick = () => zoom.style.display = "none";
function showZoom(src) { zoom.querySelector("img").src = src; zoom.style.display = "flex"; }
document.querySelector(".ref img").onclick = e => showZoom(e.target.src);
document.getElementById("toggle").onclick = e => {
  document.body.classList.toggle("show");
  e.target.textContent = document.body.classList.contains("show") ? "隱藏分數" : "顯示分數";
};
async function save() {
  const body = {saved_at: new Date().toISOString(), pick: state.pick, notes: state.notes};
  try {
    const r = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    msg.textContent = r.ok ? (state.pick ? `已選 ${state.pick}，已儲存` : "已儲存") : "儲存失敗";
  } catch (e) { msg.textContent = "儲存失敗（伺服器未開啟？）"; }
}
function render() {
  grid.innerHTML = "";
  for (const it of ITEMS) {
    const c = document.createElement("div");
    c.className = "card" + (state.pick === it.id ? " on" : "");
    const s = it.scores;
    c.innerHTML = `<div class="imgs"><img class="face" src="${it.face}" alt=""><img class="full" src="${it.full}" alt=""></div>
      <div class="id">${it.id}<button class="agebtn">年齡</button> <span class="age">估計 ${s.age} 歲</span></div>
      <div class="scores">對 Ref1 ${s.sim_ref1}・對 Ref2 ${s.sim_ref2}<br>yaw ${s.yaw}°・pitch ${s.pitch}°<br>
        ${s.flags.map(f => `<span class="warn">${f}</span>`).join("<br>")}</div>
      <button class="pickbtn">${state.pick === it.id ? "已選這張" : "選這張"}</button>
      <input placeholder="備註（可選）" value="${(state.notes[it.id] || "").replace(/"/g, "&quot;")}">`;
    c.querySelectorAll("img").forEach(img => img.onclick = () => showZoom(img.src));
    c.querySelector(".agebtn").onclick = () => c.classList.toggle("age-on");
    c.querySelector(".pickbtn").onclick = () => { state.pick = it.id; render(); save(); };
    c.querySelector("input").onchange = e => { state.notes[it.id] = e.target.value; save(); };
    grid.appendChild(c);
  }
}
(async () => {
  try { const r = await fetch("pick.json", {cache: "no-store"}); if (r.ok) state = Object.assign(state, await r.json()); } catch (e) {}
  render();
  if (state.pick) msg.textContent = `目前選擇：${state.pick}`;
})();
</script>
</body>
</html>
"""


def flags(cfg, r, calib):
    """挑選參考用的提醒；不自動淘汰。"""
    sc = cfg["scoring"]
    f = r["face"]
    out = []
    if r["n_faces"] != 1:
        out.append(f"偵測到 {r['n_faces']} 張臉")
    if not r["angle_ok"]:
        out.append(f"|yaw| ≥ 15°（不算正面）")
    if abs(f["pitch"]) >= sc["canonical_pitch_abs_max"]:
        out.append(f"|pitch| ≥ {sc['canonical_pitch_abs_max']}°")
    if r["possible_ref_copy"]:
        out.append("可能接近照抄 Ref1")
    rc = sc["ref2_copy_flag"]
    if r["sim_ref2"] > rc["sim_min"] and abs(f["yaw"] - calib["ref2"]["yaw"]) < rc["yaw_delta_max"]:
        out.append("可能接近照抄 Ref2")
    if not r["age_ok"]:
        out.append("估計年齡低於 Ref1")
    return out


def candidates(cfg, rd):
    """本 run 的候選圖＋設定檔 pick.extra 指定的其他 run 的圖；回傳 [(顯示 ID, scores 列)] 與本 run 的校正值。"""
    scores = read_json(rd / "eval" / "scores.json", None)
    if not scores:
        sys.exit("缺少 eval\\scores.json；請先執行 m1_score.py")
    rows = [(r["image_id"], r) for r in sorted(scores["images"].values(), key=lambda r: r["image_id"])]
    for x in (cfg["pick"].get("extra") or {}).get(rd.name, []):
        other = read_json(Path(cfg["experiment_root"]) / x["run"] / "eval" / "scores.json", {}).get("images", {})
        if x["image_id"] not in other:
            sys.exit(f"找不到 {x['run']}/{x['image_id']} 的評分")
        rows.append((f"{x['run']}/{x['image_id']}", other[x["image_id"]]))
    return rows, scores["calibration"]


def build(cfg, rd):
    pc = cfg["pick"]
    out = rd / "eval" / "pick"
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows, calib = candidates(cfg, rd)
    items = []
    for iid, r in rows:
        if r["face"] is None:
            print(f"{iid}：偵測不到臉，不放入挑選頁")
            continue
        fname = iid.replace("/", "__")
        face_crop(r["file"], r["face"]["bbox"], pc["face_crop_expand"], pc["crop_size"], out / "img" / f"{fname}_face.png")
        with open(r["file"], "rb") as fh:  # 唯讀讀取原圖，縮圖另存
            img = Image.open(fh).convert("RGB")
            img.thumbnail((832, 1216))
            img.save(out / "img" / f"{fname}_full.jpg", quality=92)
        f = r["face"]
        items.append({"id": iid, "face": f"img/{fname}_face.png", "full": f"img/{fname}_full.jpg",
                      "scores": {"sim_ref1": r["sim_ref1"], "sim_ref2": r["sim_ref2"], "yaw": f["yaw"],
                                 "pitch": f["pitch"], "age": f["age"], "flags": flags(cfg, r, calib)}})
    face_crop(Path(cfg["references"]["dir"]) / cfg["references"]["ref1"], calib["ref1"]["bbox"],
              pc["face_crop_expand"], pc["crop_size"], out / "ref1.png")
    (out / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    print(f"挑選頁：{out / 'index.html'}（{len(items)} 張）")


def serve(cfg, rd, open_browser=True):
    out = rd / "eval" / "pick"
    target = out / "pick.json"
    files = {iid: r["file"] for iid, r in candidates(cfg, rd)[0]}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out), **kw)

        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            if self.path.rstrip("/") != "/save":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            pick = body.get("pick")
            if pick is not None and pick not in files:
                self.send_error(400)
                return
            if pick:
                # 選中的圖複製到 run 資料夾（不寫入 reference\\，規則 4）
                dest = rd / "canonical" / "canonical.png"
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(files[pick], dest)
                body["source_file"] = files[pick]
                body["canonical_file"] = str(dest)
            write_json(target, body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    port = cfg["pick"]["server_port"]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"挑選頁：{url}（Ctrl+C 結束）", flush=True)
    if open_browser:
        webbrowser.open(url)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "serve"])
    ap.add_argument("--run", help="run 資料夾名稱，預設 <YYYYMMDD>_run001")
    ap.add_argument("--no-browser", action="store_true", help="serve 時不自動開啟瀏覽器")
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run)
    if args.action == "serve":
        serve(cfg, rd, open_browser=not args.no_browser)
    else:
        build(cfg, rd)


if __name__ == "__main__":
    main()
