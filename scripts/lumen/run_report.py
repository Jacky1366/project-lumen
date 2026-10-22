"""run 總報告（qc 環境；只讀取，不改任何結果）：依階段整理 stage0～7 的摘要 → eval\\run_report.html。

- 階段 0：參考圖（縮圖、SHA-256、角度、年齡）、相似度、年齡下限
- 階段 1：拍攝清單；階段 2：張數、耗時、VRAM／RAM 峰值、擴寫改動服裝
- 階段 3：配額、淘汰原因分布、每張候選圖的縮圖與分數（入選在 candidates\\、淘汰在 rejected\\）
- 階段 4：入選圖與標註；階段 5：訓練數字、實際載入的權重檔、文字條件比對
- 階段 6：評估圖（掛／不掛 LoRA）與分數；階段 7：判斷
- 圖片直接引用原檔（相對路徑），不另存縮圖；每段最多 pipeline.yaml report.max_thumbs_per_section 張

用法（run_pipeline.py 結束時自動執行）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\run_report.py --run 20261021_smoke003
"""
import argparse
import html
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import STAGES, add_common_args, load, now_iso, read_json, read_manifest, run_dir  # noqa: E402

e = html.escape
STAGE_NAMES = {"stage0": "參考臉準備", "stage1": "拍攝計畫", "stage2": "資料集生成", "stage3": "品質關卡",
               "stage4": "標註", "stage5": "訓練", "stage6": "評估", "stage7": "迭代判斷"}
REASONS = {"no_face": "偵測不到臉", "low_det_score": "臉部偵測分數低", "multi_face": "多張臉",
           "angle_mismatch": "角度不符", "low_similarity": "相似度不足", "age_below_min": "年齡低於下限",
           "copy_flag": "照抄參考圖", "scene_mismatch": "場景不符", "blur": "模糊", "face_too_small": "臉太小",
           "duplicate": "重複", "copy_quota": "copy_quota", "ref2_lean": "偏 Ref2"}


class Report:
    def __init__(self, rd, pipe):
        self.rd, self.eval = rd, rd / "eval"
        self.width = pipe["report"]["thumb_width"]
        self.cap = pipe["report"]["max_thumbs_per_section"]
        self.parts = []

    def j(self, name):
        return read_json(self.eval / f"{name}.json", None)

    def img(self, path, caption=""):
        p = Path(path)
        if not p.exists():
            return f"<div class='card'><div class='missing'>（找不到 {e(p.name)}）</div>{caption}</div>"
        rel = Path(os.path.relpath(p, self.eval)).as_posix()
        return (f"<div class='card'><a href='{e(rel)}'><img src='{e(rel)}' width='{self.width}' loading='lazy'></a>"
                f"{caption}</div>")

    def cards(self, items):
        shown = items[:self.cap]
        more = f"<p class='note'>另有 {len(items) - len(shown)} 張未顯示（見表格／manifest）</p>" if items[self.cap:] else ""
        return f"<div class='grid'>{''.join(shown)}</div>{more}"

    def add(self, stage, body):
        done = (read_json(self.rd / "state.json", {}).get(stage) or {}).get("done_at")
        badge = f"<span class='ok'>完成 {e(done)}</span>" if done else "<span class='bad'>未完成</span>"
        self.parts.append(f"<section id='{stage}'><h2>階段 {stage[-1]}：{STAGE_NAMES[stage]} {badge}</h2>{body}</section>")


def table(rows, head):
    th = "".join(f"<th>{e(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{e('' if c is None else str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{tr}</table>"


def stage0(rep, char):
    s = rep.j("stage0")
    if not s:
        return "<p>（沒有摘要）</p>"
    ref_dir = Path(char["references"]["dir"])
    cards = [rep.img(v.get("path") or ref_dir / r,f"<b>{e(r)}</b><br>yaw {v['yaw']}｜pitch {v['pitch']}<br>年齡 {v['est_age']}｜"
                                  f"{e(str(v['angle_class']))}<br>唯讀 {v['read_only']}｜{v['sha256'][:12]}…")
             for r, v in s["references"].items()]
    return (rep.cards(cards) + f"<p>參考圖相似度：{e(str(s['similarities']))}</p>"
            f"<p>年齡下限：實測 {s['age_min']['measured']}（設定 {s['age_min']['expected']}）｜"
            f"錨點成員 {e(str(s['anchor']['members']))}，對成員相似度 {e(str(s['anchor']['sim_to_members']))}</p>")


def stage1(rep):
    s, shots = rep.j("stage1"), read_json(rep.rd / "plan" / "shot_list.json", [])
    if not s:
        return "<p>（沒有摘要）</p>"
    rows = [[x["shot_item"], x["group"], x["round"], f"{x['angle']}/{x['facing'] or '-'}", x["framing"], x["scene"],
             x["lighting"], x["outfit"], x["expression"], x["makeup"], x["seed"]] for x in shots]
    return (f"<p>種子 {s['seed']}｜{s['shots']} 項｜各組 {e(str(s['by_group']))}｜各輪 {e(str(s['by_round']))}</p>"
            + table(rows, ["項目", "組", "輪", "角度/方向", "構圖", "場景", "光線", "服裝", "表情", "妝容", "seed"]))


def stage2(rep):
    s = rep.j("stage2")
    if not s:
        return "<p>（沒有摘要）</p>"
    u, g = s["upsample"], s["generate"]
    return (f"<p>拍攝 {s['shots']} 項｜擴寫 {s['upsampled']}｜生成 {s['generated']}｜失敗 {e(str(s['failed']))}｜"
            f"各組 {e(str(s['by_group']))}</p>"
            f"<p>擴寫：{round(u['seconds'], 1)} 秒，VRAM 峰值 {u['vram_peak_mib']} MiB，RAM 峰值 {u['ram_peak_mib']} MiB，"
            f"改動服裝 {e(str(u['outfit_changed']))}</p>"
            f"<p>生成：{round(g['seconds'], 1)} 秒（每張 {e(str(g['seconds_per_image']))}），VRAM 峰值 {g['vram_peak_mib']} MiB，"
            f"RAM 峰值 {g['ram_peak_mib']} MiB，C 槽新圖片 {e(str(g['c_drive_new_images'] or '無'))}</p>")


def stage3(rep):
    s, store = rep.j("stage3"), read_json(rep.eval / "gate_scores.json", {})
    if not s:
        return "<p>（沒有摘要）</p>"
    quota = table([[g, v["target"], v["selected"], v["missing"]] for g, v in s["quota"].items()],
                  ["組", "目標", "入選", "缺額"])
    fails = "、".join(f"{REASONS.get(k, k)} {v}" for k, v in s["failed_checks"].items() if v) or "無"
    cards = []
    for iid, r in sorted(store.items(), key=lambda kv: (kv[1]["status"] != "selected", kv[0])):
        m = r["face"] or {}
        why = "、".join(REASONS.get(x, x) for x in r["reasons"]) or "通過"
        cls = "ok" if r["status"] == "selected" else "bad"
        label = {"selected": "入選", "pending": "pending（目標已滿）"}.get(r["status"], "淘汰")
        cards.append(rep.img(r["file"], (
            f"<b>{e(iid)}</b> <span class='{cls}'>{label}</span><br>"
            f"{e(why)}<br>Ref1 {r['similarity']}（門檻 {r.get('identity_threshold')}）｜錨點 {r['anchor_similarity']}<br>"
            f"yaw {m.get('yaw')}｜目標 {e(r['angle'])}/{e(str(r['facing']))}｜實測 {e(str(r.get('measured_class')))}/"
            f"{e(str(r.get('measured_facing')))}<br>年齡 {m.get('age')}｜場景 {e(str(r['scene_check']['scene_top1']))}"
            f"｜模糊 {r['blur']}")))
    age = s.get("age_record", {}).get("all") or {}
    gr = "<p><a href='gate_report.html'>品質關卡報告（各角度產出率、淘汰縮圖、年齡分布）</a></p>" \
        if (rep.eval / "gate_report.html").exists() else ""
    return (gr + f"<p>評分 {s['images']} 張：入選 {s['selected']}、淘汰 {s['rejected']}｜淘汰原因：{e(fails)}｜"
            f"年齡下限 {s['age_min']}，平均估計年齡 {age.get('mean_est_age')}"
            f"（差 {age.get('gap_to_ref1', age.get('gap_to_reference_min'))}"
            f"{'，年齡偏大' if age.get('overage_flag') else ''}）</p>"
            + quota + rep.cards(cards))


def stage4(rep):
    s = rep.j("stage4")
    if not s:
        return "<p>（沒有摘要）</p>"
    cards = [rep.img(rep.rd / "dataset" / f"{iid}.png", f"<b>{e(iid)}</b><br><code>{e(t)}</code>")
             for iid, t in s["captions"].items()]
    return f"<p>標註 {s['count']} 張（dataset\\）</p>" + rep.cards(cards)


def stage5(rep):
    s = rep.j("stage5")
    if not s:
        return "<p>（沒有摘要）</p>"
    by_step = s.get("loss_by_step") or {}
    keys = sorted(by_step, key=int)
    step = max(1, len(keys) // 20)
    loss = table([[k, by_step[k]] for k in keys[::step]], ["步", "loss"]) if keys else ""
    tc = read_json(rep.eval / "text_cond" / "compare_after.json", None)
    tct = ""
    if tc:
        tct = (f"<h3>文字條件比對（開訓前；{'通過' if tc['passed'] else '未通過'}，補齊差距上限 {tc['max_pad_gap']}）</h3>"
               + table([[k, v["real"], v["pad"], v["input_ids_same"], v["position_ids_same"], v.get("cos_real_mean"),
                         v.get("cos_pad_mean"), v.get("pad_gap")] for k, v in tc["items"].items()],
                       ["句子", "文字 token", "補齊 token", "token 相同", "position_ids 相同", "文字 cos", "補齊 cos", "差距"]))
    return (table([["結束代碼", s["return_code"]], ["步數", f"{s['last_step_seen']}／{s['steps_target']}"],
                   ["總秒數", s["seconds"]], ["每步秒數（總秒數／步數）", s["seconds_per_step"]],
                   ["loss（第 1 步 → 最後，最低）", f"{s['loss_first']} → {s['loss_last']}（{s['loss_min']}）"],
                   ["VRAM 峰值 MiB", s["vram_peak_mib"]], ["RAM 峰值 MiB（開始前已用）",
                                                           f"{s['ram_peak_mib']}（{s['ram_baseline_mib']}）"],
                   ["載入 Base", s["base_loaded"]], ["DiT 檔", "；".join(s["dit_files_opened"])],
                   ["LoRA", "；".join(s["lora_files"])], ["Git commit", s["git_commit"]],
                   ["訓練圖", s["dataset_images"]]], ["項目", "值"])
            + "<h3>loss</h3>" + loss + tct)


def stage6(rep):
    s = rep.j("stage6")
    if not s:
        return "<p>（沒有摘要）</p>"
    cards = []
    for iid, r in sorted(s["images"].items()):
        cards.append(rep.img(r["file"], (
            f"<b>{e(iid)}</b>（{'掛 LoRA' if r['with_lora'] else '不掛 LoRA'}）<br>Ref1 {r['similarity']}"
            f"（門檻 {r.get('identity_threshold')}）｜錨點 {r['anchor_similarity']}<br>yaw {r['head_yaw']}｜目標 "
            f"{e(r['angle_target'])}｜實測 {e(str(r.get('measured_class')))}/{e(str(r.get('measured_facing')))}<br>"
            f"年齡 {r['est_age']}｜訓練圖最高 {r.get('max_train_similarity')}")))
    return (f"<p>{e(s['note'])}</p><p>相似度變化（掛 − 不掛）：{e(str(s['similarity_delta_lora_minus_base']))}｜"
            f"死背率 {s['memorization_rate']}｜LoRA 載入警告 {len(s['lora_load_warnings'])} 行｜"
            f"<a href='report.html'>階段 6 評估報告</a></p>" + rep.cards(cards))


def stage7(rep):
    s = rep.j("stage7")
    if not s:
        return "<p>（沒有摘要）</p>"
    return table([["判斷", f"{s['decision']}（{s['reason']}）"], ["是否已執行", s["executed"]],
                  ["最弱組別", f"{s['weakest_group']}（缺額比例 {s['group_missing_ratio']}）"],
                  ["最弱角度", f"{s['weakest_angle']}（相似度 − 門檻 {s['angle_margin_vs_threshold']}）"],
                  ["建議補圖", s["suggested_refill"]], ["死背率", s["memorization_rate"]]], ["項目", "值"])


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    rep = Report(rd, pipe)
    builders = {"stage0": lambda: stage0(rep, char), "stage1": lambda: stage1(rep), "stage2": lambda: stage2(rep),
                "stage3": lambda: stage3(rep), "stage4": lambda: stage4(rep), "stage5": lambda: stage5(rep),
                "stage6": lambda: stage6(rep), "stage7": lambda: stage7(rep)}
    for st in STAGES:
        rep.add(st, builders[st]())
    state = read_json(rd / "state.json", {})
    overview = table([[st, STAGE_NAMES[st], (state.get(st) or {}).get("done_at", "未完成"),
                       ((state.get(st) or {}).get("input_hash") or "")[:12]] for st in STAGES],
                     ["階段", "名稱", "完成時間", "輸入雜湊"])
    manifest = read_manifest(rd)
    git = (rd / "git_commit.txt").read_text(encoding="utf-8") if (rd / "git_commit.txt").exists() else ""
    nav = " ".join(f"<a href='#{st}'>{st[-1]} {STAGE_NAMES[st]}</a>" for st in STAGES)
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(rd.name)} run 總報告</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--ok:#1a7f37;--bad:#c62828;--card:#f6f6f7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--muted:#a0a0a8;--line:#3a3a40;--ok:#4cc26a;
--bad:#ff6b6b;--card:#202024}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,"Microsoft JhengHei",sans-serif;margin:0 auto;
max-width:1200px;padding:16px;line-height:1.5}}
a{{color:inherit}} nav a{{margin-right:10px}} h2{{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:32px}}
table{{border-collapse:collapse;margin:8px 0;display:block;overflow-x:auto;max-width:100%}}
td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top;font-size:14px}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}} .card{{background:var(--card);padding:6px;border-radius:6px;
font-size:13px;width:{rep.width}px}} .card img{{display:block;border-radius:4px;max-width:100%;height:auto}}
.ok{{color:var(--ok);font-size:14px}} .bad{{color:var(--bad);font-size:14px}} .note,.missing{{color:var(--muted)}}
code{{white-space:pre-wrap;word-break:break-word}} pre{{white-space:pre-wrap;color:var(--muted)}}
</style>
<h1>{e(rd.name)} run 總報告</h1>
<p class="note">產生於 {e(now_iso())}｜{e(str(rd))}｜manifest {len(manifest)} 列（入選 {sum(r['status'] == 'selected' for r in manifest)}、淘汰 {sum(r['status'] == 'rejected' for r in manifest)}）</p>
<pre>{e(git)}</pre>
<nav>{nav}</nav>
{overview}
{''.join(rep.parts)}
</html>
"""
    out = rd / "eval" / "run_report.html"
    out.write_text(page, encoding="utf-8")
    print(f"總報告：{out}")


if __name__ == "__main__":
    main()
