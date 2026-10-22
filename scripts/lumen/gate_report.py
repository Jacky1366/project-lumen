"""品質關卡報告（M3 試點／正式；qc 環境；只讀取，不改任何結果）→ eval\\gate_report.html。

供 Jacky 確認門檻與試點結果：
- 各角度產出率（候選、入選、pending、淘汰原因）與規劃時的預估通過率比較；各組各角度配額
- 每項淘汰原因的張數與縮圖（新的暫定門檻：場景、模糊、臉部大小、重複另列「通過但接近門檻」的圖）
- copy_quota：名額、取得與被拒的圖
- 估計年齡分布（整體、入選、各角度；規則 14d 年齡偏大標示）
- 入選圖與標註（擴寫改動服裝的圖另外標示）；pending（目標已滿的合格圖）
- 生成耗時、VRAM／RAM 峰值、C 槽新圖片

用法（試點完成後執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\gate_report.py --run 20261021_pilot001
"""
import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_common_args, load, now_iso, read_json, run_dir  # noqa: E402
from run_report import Report, table  # noqa: E402

e = html.escape
REASONS = {"no_face": "偵測不到臉", "low_det_score": "臉部偵測分數低", "multi_face": "多張臉",
           "angle_mismatch": "角度不符", "low_similarity": "相似度不足", "age_below_min": "年齡低於下限",
           "copy_flag": "照抄參考圖（可靠旗標）", "scene_mismatch": "場景不符（新，暫定）", "blur": "模糊（新，暫定）",
           "face_too_small": "臉太小（新，暫定）", "duplicate": "重複（新，暫定）",
           "copy_quota": "copy_quota（姿勢照抄超過名額或角度不適用）", "ref2_lean": "偏 Ref2（新，暫定）"}
NEW_CHECKS = ("scene_mismatch", "blur", "face_too_small", "duplicate", "ref2_lean")


def caption(r, extra=""):
    m = r["face"] or {}
    sc = r["scene_check"]
    status = {"selected": "<span class='ok'>入選</span>", "pending": "<span class='note'>pending</span>",
              "rejected": "<span class='bad'>淘汰</span>"}[r["status"]]
    why = "、".join(REASONS.get(x, x) for x in r["reasons"]) or r.get("pending_reason") or "通過"
    pose = f"<br>姿勢照抄：{e(', '.join(r['pose_copy']))}" if r.get("pose_copy") else ""
    return (f"<b>{e(r['image_id'])}</b> {status}<br>{e(why)}<br>{e(r['angle'])}/{e(str(r['facing'] or '-'))}｜"
            f"{e(str(r.get('framing')))}<br>Ref1 {r['similarity']}（門檻 {r.get('identity_threshold')}）｜"
            f"d {r.get('ref2_lean_d')}｜"
            f"yaw {m.get('yaw')}<br>年齡 {m.get('age')}｜場景 {e(sc['scene_top1'])}（要求 {e(r['scene'])}，"
            f"margin {sc['scene_margin']}）<br>模糊 {r['blur']}｜臉 {r['face_size']}{pose}{extra}")


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    rep = Report(rd, pipe)
    rep.cap = 200  # 試點每段張數不多，全部顯示
    s1, s2, s3, s4 = (read_json(rd / "eval" / f"stage{i}.json", None) for i in (1, 2, 3, 4))
    if not s3:
        sys.exit("缺少 eval\\stage3.json")
    store = read_json(rd / "eval" / "gate_scores.json", {})
    rows = sorted(store.values(), key=lambda r: r["image_id"])
    q = s3.get("quality_thresholds") or {}
    targets = s3.get("targets") or {}
    factors = char["shot_plan"].get("oversample_by_angle", {})
    parts = []

    # 1. 總覽
    g2 = (s2 or {}).get("generate", {})
    u2 = (s2 or {}).get("upsample", {})
    parts.append("<h2>1. 總覽</h2>" + table([
        ["規模", targets.get("scale")], ["拍攝項目（候選）", (s1 or {}).get("shots")],
        ["評分", s3["images"]], ["入選", s3["selected"]], ["pending（目標已滿的合格圖）", s3["pending"]],
        ["淘汰", s3["rejected"]], ["入選目標合計", targets.get("target_total")],
        ["擴寫", f"{round(u2.get('seconds', 0), 1)} 秒；VRAM 峰值 {u2.get('vram_peak_mib')}；RAM 峰值 {u2.get('ram_peak_mib')} MiB"],
        ["生成", f"{round(g2.get('seconds', 0), 1)} 秒；VRAM 峰值 {g2.get('vram_peak_mib')}；RAM 峰值 {g2.get('ram_peak_mib')} MiB"],
        ["C 槽新圖片", g2.get("c_drive_new_images") or "無"],
        ["補圖輪數", max((r.get("round") or 0 for r in rows), default=0)]], ["項目", "值"]))

    # 2. 各角度產出率
    yrows = []
    for key, a in s3["by_angle"].items():
        angle = key.split("/")[0]
        f = factors.get(angle)
        yrows.append([key, a["candidates"], a["selected"], a["pending"], a["rejected"], f"{round(a['pass_rate'] * 100)}%",
                      f"{round(100 / f)}%" if f else "", "、".join(f"{REASONS.get(k, k)} {v}" for k, v in a["reasons"].items())])
    parts.append("<h2>2. 各角度產出率</h2><p class='note'>通過率 =（入選＋pending）／候選；"
                 "預估 = 規劃時的通過率（候選倍數的倒數，luna.yaml shot_plan.oversample_by_angle）。"
                 "copy_quota 被拒的圖算淘汰。</p>"
                 + table(yrows, ["角度/方向", "候選", "入選", "pending", "淘汰", "通過率", "預估", "淘汰原因（一張可多項）"]))
    qrows = [[g, a, v["target"], v["selected"], v["missing"]] for g, gv in s3["quota"].items()
             for a, v in gv.get("by_angle", {}).items()]
    parts.append("<h3>配額（各組各角度）</h3>" + table(qrows, ["組", "角度", "目標", "入選", "缺額"]))

    # 3. 淘汰原因
    fc = s3["failed_checks"]
    parts.append("<h2>3. 淘汰原因</h2><p class='note'>一張圖可同時有多項原因；「唯一原因」= 只因這一項被淘汰的張數"
                 "（調整該門檻會直接影響的張數）。</p>" + table(
        [[REASONS.get(k, k), v, s3.get("only_reason", {}).get(k, 0)] for k, v in fc.items()],
        ["原因", "張數", "唯一原因"]))
    parts.append("<p>新的暫定門檻（pipeline.yaml gate.quality）：場景 margin &lt; "
                 f"{q.get('scene_min_margin')}｜模糊 &lt; {q.get('blur_min')}｜臉部大小 &lt; {q.get('face_size_min')}｜"
                 f"重複 CLIP ≥ {q.get('duplicate_clip_sim')}｜偏 Ref2 d &gt; "
                 f"{(s3.get('ref2_lean') or {}).get('max_d')}（luna.yaml thresholds.ref2_lean）</p>")
    for k in fc:
        hit = [r for r in rows if k in r["reasons"]]
        if not hit:
            continue
        cards = []
        for r in hit:
            extra = ""
            if k == "duplicate" and r.get("duplicate_of"):
                d = r["duplicate_of"]
                other = store.get(d["image_id"])
                extra = f"<br>重複對象 {e(d['image_id'])}（CLIP {d['clip_sim']}）"
                cards.append(rep.img(r["file"], caption(r, extra)))
                if other:
                    cards.append(rep.img(other["file"], caption(other, "<br>（上一張的重複對象）")))
                continue
            cards.append(rep.img(r["file"], caption(r, extra)))
        parts.append(f"<h3>{e(REASONS.get(k, k))}：{len(hit)} 張</h3>" + rep.cards(cards))

    # 4. 新門檻：通過但接近門檻的圖
    ok = [r for r in rows if r["face"] and not (set(r["reasons"]) & set(NEW_CHECKS))]
    near = {
        "場景：第一名不是指定場景、但 margin 未低於門檻（保留）":
            [r for r in ok if r["scene_check"]["scene_top1"] != r["scene"]],
        "模糊：通過的圖中最低 6 張": sorted(ok, key=lambda r: r["blur"])[:6],
        "臉部大小：通過的圖中最小 6 張": sorted(ok, key=lambda r: r["face_size"])[:6],
        "偏 Ref2：通過的圖中 d 最高的 6 張":
            sorted([r for r in ok if r.get("ref2_lean_d") is not None], key=lambda r: -r["ref2_lean_d"])[:6],
        "重複：通過的圖中與已保留圖 CLIP 最高的 6 張":
            sorted([r for r in ok if r.get("duplicate_of")], key=lambda r: -r["duplicate_of"]["clip_sim"])[:6],
    }
    parts.append("<h2>4. 新門檻：通過但接近門檻的圖</h2><p class='note'>用來判斷門檻是否太鬆。</p>")
    for title, rs in near.items():
        cards = [rep.img(r["file"], caption(r, f"<br>重複對象 {e(r['duplicate_of']['image_id'])}（CLIP "
                                                 f"{r['duplicate_of']['clip_sim']}）" if r.get("duplicate_of") else ""))
                 for r in rs]
        parts.append(f"<h3>{e(title)}：{len(rs)} 張</h3>" + (rep.cards(cards) if cards else "<p>（無）</p>"))

    # 5. copy_quota
    cq = s3.get("copy_quota") or {}
    granted = [store[i] for i in cq.get("granted", []) if i in store]
    denied = [r for r in rows if "copy_quota" in r["reasons"]]
    parts.append(f"<h2>5. copy_quota</h2><p>名額 {cq.get('slots')}（floor({cq.get('max_ratio')} × "
                 f"{targets.get('dataset_target')})，只給 {e(str(cq.get('angles')))}）｜本 run 已用 {cq.get('used_after')}｜"
                 f"淘汰 {len(denied)} 張（含角度不適用者）</p>"
                 + "<h3>取得名額</h3>"
                 + (rep.cards([rep.img(r["file"], caption(r)) for r in granted]) if granted else "<p>（無）</p>"))

    # 6. 年齡
    ar = s3["age_record"]
    def arow(name, a):
        if not a:
            return [name, "", "", "", "", "", ""]
        return [name, a["n"], a["min"], a["max"], a["mean_est_age"], a["gap_to_ref1"], "年齡偏大" if a["overage_flag"] else ""]
    arows = [arow("全部", ar["all"]), arow("入選", ar["selected"])]
    arows += [arow(f"全部：{k}", v) for k, v in ar["by_angle"].items()]
    arows += [arow(f"入選：{k}", v) for k, v in ar["selected_by_angle"].items()]
    parts.append(f"<h2>6. 估計年齡分布</h2><p>Ref1 估計 {ar['ref1_age']}，年齡下限 {ar['reference_min_age']}；"
                 f"平均比 Ref1 高 {ar['overage_flag_years']} 歲以上標示「年齡偏大」（規則 14d，只標示）</p>"
                 + table(arows, ["範圍", "張數", "最小", "最大", "平均", "比 Ref1", "標示"]))

    # 7. 入選圖與標註
    if s4:
        changed = set(s4.get("upsample_outfit_changed", []))
        cards = [rep.img(rd / "dataset" / f"{iid}.png",
                         f"<b>{e(iid)}</b>{' <span class=bad>擴寫改動服裝</span>' if iid in changed else ''}<br>"
                         f"<code>{e(t)}</code>") for iid, t in s4["captions"].items()]
        parts.append(f"<h2>7. 入選圖與標註（{s4['count']} 張）</h2><p class='note'>標註的角度依實測；"
                     f"服裝取自拍攝清單。擴寫改動服裝 {len(changed)} 張（標紅，抽查時優先看）。</p>" + rep.cards(cards))
    pend = [r for r in rows if r["status"] == "pending"]
    if pend:
        parts.append(f"<h2>8. pending（目標已滿的合格圖，{len(pend)} 張）</h2>"
                     + rep.cards([rep.img(r["file"], caption(r)) for r in pend]))

    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(rd.name)} 品質關卡報告</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--ok:#1a7f37;--bad:#c62828;--card:#f6f6f7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--muted:#a0a0a8;--line:#3a3a40;--ok:#4cc26a;
--bad:#ff6b6b;--card:#202024}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,"Microsoft JhengHei",sans-serif;margin:0 auto;
max-width:1200px;padding:16px;line-height:1.5}}
a{{color:inherit}} h2{{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:32px}}
table{{border-collapse:collapse;margin:8px 0;display:block;overflow-x:auto;max-width:100%}}
td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top;font-size:14px}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}} .card{{background:var(--card);padding:6px;border-radius:6px;
font-size:13px;width:{rep.width}px}} .card img{{display:block;border-radius:4px;max-width:100%;height:auto}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .note,.missing{{color:var(--muted)}}
code{{white-space:pre-wrap;word-break:break-word}}
</style>
<h1>{e(rd.name)} 品質關卡報告</h1>
<p class="note">產生於 {e(now_iso())}｜{e(str(rd))}｜<a href="run_report.html">run 總報告</a></p>
{''.join(parts)}
</html>
"""
    out = rd / "eval" / "gate_report.html"
    out.write_text(page, encoding="utf-8")
    print(f"品質關卡報告：{out}")


if __name__ == "__main__":
    main()
