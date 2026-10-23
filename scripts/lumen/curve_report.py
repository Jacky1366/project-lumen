"""曲線報告（M5 量測基礎設施，docs/m5-infra-plan.md）：內嵌 SVG 折線圖，不需要另外安裝套件。

- write_curve_page：單一次訓練的每個 checkpoint 曲線（eval_lora.py score → eval\\<out>\\curve.html）
- write_compare_page：試點與基準的比較（pilot_queue.py report → pilots\\<佇列>\\report.html）

每個指標一列小圖（整體＋各角度，同一列共用 y 軸）；不掛 LoRA 為灰色虛線參考線。
滑鼠停在點上顯示數值；每列下方可展開表格。
"""
import html

METRICS = {   # 名稱、格式、y 軸範圍（None = 依資料）
    "sim_mean": ("Ref1 相似度平均", "f3", None),
    "sim_median": ("Ref1 相似度中位數", "f3", None),
    "gate_pass_rate": ("品質關卡通過", "pct", (0, 1)),
    "angle_dir_ok_rate": ("角度方向正確", "pct", (0, 1)),
    "identity_pass_rate": ("相似度達門檻", "pct", (0, 1)),
    "age_mean": ("平均估計年齡", "f1", None),
    "ref2_lean_rate": ("偏 Ref2", "pct", (0, 1)),
    "memorized_rate": ("死背", "pct", (0, 1)),
    "loss": ("訓練 loss（前後 window 步平均）", "f4", None),
}
GROUP_NAMES = {"overall": "整體", "front": "正面", "three-quarter left": "3/4 左", "three-quarter right": "3/4 右",
               "profile-left": "側臉左", "profile-right": "側臉右", "looking down": "低頭", "over shoulder": "回眸"}

CSS = """
:root{color-scheme:light;--surface:#fcfcfb;--panel:#f4f3f0;--text:#0b0b0b;--text2:#52514e;--muted:#8a8984;
--grid:#e4e3df;--axis:#b9b8b2;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--ref:#8a8984;--bad:#c62828}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--surface:#1a1a19;--panel:#232322;
--text:#f0efec;--text2:#c3c2b7;--muted:#8f8e88;--grid:#333331;--axis:#55544f;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;
--s5:#d55181;--ref:#8f8e88;--bad:#ef6c6c}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#1a1a19;--panel:#232322;--text:#f0efec;--text2:#c3c2b7;--muted:#8f8e88;
--grid:#333331;--axis:#55544f;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--ref:#8f8e88;--bad:#ef6c6c}
body{background:var(--surface);color:var(--text);font-family:system-ui,"Microsoft JhengHei",sans-serif;margin:0;padding:16px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:24px 0 8px}p.meta{color:var(--text2);margin:0 0 8px;font-size:13px}
.row{display:flex;flex-wrap:wrap;gap:8px}.cell{background:var(--panel);border-radius:6px;padding:6px 6px 2px;width:220px;max-width:100%}
.cell h3{font-size:12px;font-weight:600;margin:0 0 2px;color:var(--text2)}svg{display:block;width:100%;height:auto}
svg text{fill:var(--muted);font-size:10px}.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.pt{stroke:var(--panel);stroke-width:2}
.ref{stroke:var(--ref);stroke-width:1.5;stroke-dasharray:4 3}.hit{fill:transparent}.hit:hover+.pt,.pt:hover{r:6}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text2);margin:4px 0 8px;flex-wrap:wrap}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.legend i.ref{height:0;border-top:2px dashed var(--ref);background:none}
details{margin:6px 0 4px;font-size:12px}summary{cursor:pointer;color:var(--text2)}
table{border-collapse:collapse;font-size:12px;margin-top:4px}td,th{border:1px solid var(--grid);padding:3px 6px;text-align:right}
th{color:var(--text2);font-weight:600}.txt td,.txt th{text-align:left}td:first-child,th:first-child{text-align:left}.bad{color:var(--bad)}
.wrap{overflow-x:auto;max-width:100%}
"""


def fmt(v, kind):
    if v is None:
        return "—"
    return {"pct": f"{v * 100:.0f}%", "f3": f"{v:.3f}", "f1": f"{v:.1f}", "f4": f"{v:.4f}"}[kind]


def fmt_delta(v, kind):
    if v is None:
        return "—"
    s = "+" if v > 0 else ""
    return {"pct": f"{s}{v * 100:.0f} pp", "f3": f"{s}{v:.3f}", "f1": f"{s}{v:.1f}", "f4": f"{s}{v:.4f}"}[kind]


def domain(vals, fixed):
    if fixed:
        return fixed
    vals = [v for v in vals if v is not None]
    if not vals:
        return (0, 1)
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.15 or abs(hi) * 0.05 or 0.05
    return (lo - pad, hi + pad)


def line_svg(series, ref, xs, ydom, kind, w=220, h=150):
    """series：[(名稱, CSS 色票變數, [(x, y)])]；ref：不掛 LoRA 的值（虛線）或 None。"""
    ml, mr, mt, mb = 40, 10, 8, 22
    x0, x1 = min(xs), max(xs)
    y0, y1 = ydom

    def X(x):
        return ml + ((x - x0) / (x1 - x0) if x1 > x0 else 0.5) * (w - ml - mr)

    def Y(y):
        return mt + (1 - (y - y0) / ((y1 - y0) or 1)) * (h - mt - mb)
    e = html.escape
    out = [f"<svg viewBox='0 0 {w} {h}' role='img'>"]
    for i in range(3):
        v = y0 + (y1 - y0) * i / 2
        out.append(f"<line class='grid' x1='{ml}' x2='{w - mr}' y1='{Y(v):.1f}' y2='{Y(v):.1f}'/>"
                   f"<text x='{ml - 4}' y='{Y(v) + 3:.1f}' text-anchor='end'>{e(fmt(v, kind))}</text>")
    out.append(f"<line class='axis' x1='{ml}' x2='{w - mr}' y1='{h - mb}' y2='{h - mb}'/>")
    every = -(-len(xs) // 5)   # 最多約 5 個刻度文字（避免擠在一起）；最後一個一定標
    for i, x in enumerate(xs):
        if i == len(xs) - 1 or (i % every == 0 and len(xs) - 1 - i >= every):
            out.append(f"<text x='{X(x):.1f}' y='{h - 8}' text-anchor='middle'>{x}</text>")
    if ref is not None:
        out.append(f"<line class='ref' x1='{ml}' x2='{w - mr}' y1='{Y(ref):.1f}' y2='{Y(ref):.1f}'>"
                   f"<title>不掛 LoRA：{e(fmt(ref, kind))}</title></line>")
    for name, var, pts in series:
        pts = [(x, y) for x, y in pts if y is not None]
        if len(pts) > 1:
            d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(pts))
            out.append(f"<path class='ln' d='{d}' style='stroke:var({var})'/>")
        for x, y in pts:
            tip = e(f"{name}｜步數 {x}：{fmt(y, kind)}")
            out.append(f"<circle class='hit' cx='{X(x):.1f}' cy='{Y(y):.1f}' r='10'><title>{tip}</title></circle>"
                       f"<circle class='pt' cx='{X(x):.1f}' cy='{Y(y):.1f}' r='4' style='fill:var({var})'>"
                       f"<title>{tip}</title></circle>")
    out.append("</svg>")
    return "".join(out)


def page(title, meta, body):
    e = html.escape
    return (f"<!doctype html><html lang='zh-Hant'><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{e(title)}</title>"
            f"<style>{CSS}</style><h1>{e(title)}</h1>{meta}{body}</html>")


def metric_row(metric, groups, runs, base, steps):
    """runs：[(名稱, 色票變數, {group: {step: 值}})]；base：{group: 值}（不掛 LoRA）或 None。"""
    label, kind, fixed = METRICS[metric]
    allv = [v for _, _, d in runs for g in groups for v in d.get(g, {}).values()]
    if base and metric != "loss":
        allv += [base.get(g) for g in groups]
    ydom = domain(allv, fixed)
    cells = []
    for g in groups:
        series = [(n, var, [(s, d.get(g, {}).get(s)) for s in steps]) for n, var, d in runs]
        ref = base.get(g) if base and metric != "loss" else None
        cells.append(f"<div class='cell'><h3>{html.escape(GROUP_NAMES.get(g, g))}</h3>"
                     f"{line_svg(series, ref, steps, ydom, kind)}</div>")
    head = "".join(f"<th>{html.escape(GROUP_NAMES.get(g, g))}</th>" for g in groups)
    rows = ""
    for n, _, d in runs:
        for s in steps:
            rows += f"<tr><td>{html.escape(n)} {s}</td>" + "".join(
                f"<td>{fmt(d.get(g, {}).get(s), kind)}</td>" for g in groups) + "</tr>"
    if base and metric != "loss":
        rows += "<tr><td>不掛 LoRA</td>" + "".join(f"<td>{fmt(base.get(g), kind)}</td>" for g in groups) + "</tr>"
    return (f"<h2>{html.escape(label)}</h2><div class='row'>{''.join(cells)}</div>"
            f"<details><summary>表格</summary><div class='wrap'><table><tr><th></th>{head}</tr>{rows}</table></div>"
            f"</details>")


def curve_series(curve, metric, groups):
    if metric == "loss":
        return {"overall": {c["step"]: c["loss"] for c in curve["checkpoints"]}}
    return {g: {c["step"]: c[g].get(metric) for c in curve["checkpoints"]} for g in groups}


def base_values(curve, metric, groups):
    return {g: curve["base"][g].get(metric) for g in groups} if curve.get("base") else None


def legend(items, with_ref):
    s = "".join(f"<span><i style='background:var({v})'></i>{html.escape(n)}</span>" for n, v in items)
    if with_ref:
        s += "<span><i class='ref'></i>不掛 LoRA（同 prompt、同 seed）</span>"
    return f"<div class='legend'>{s}</div>"


def write_curve_page(path, curve):
    e = html.escape
    groups, steps = curve["groups"], [c["step"] for c in curve["checkpoints"]]
    if not steps:
        return
    name = curve.get("pilot") or curve["run"]
    meta = (f"<p class='meta'>run {e(curve['run'])}｜試點 {e(str(curve.get('pilot') or '—'))}｜評估組 {e(curve['set'])}｜"
            f"產生於 {e(curve['built_at'])}｜每個點 = 該 checkpoint 該角度的全部評估圖</p>"
            + (f"<p class='meta bad'>問題：{e(str(curve['problems']))}</p>" if curve["problems"] else ""))
    body = [legend([("LoRA（依 checkpoint 步數）", "--s1")], curve.get("base") is not None)]
    for m in curve["metrics"]:
        body.append(metric_row(m, groups, [("LoRA", "--s1", curve_series(curve, m, groups))],
                               base_values(curve, m, groups), steps))
    if any(c["loss"] is not None for c in curve["checkpoints"]):
        body.append(metric_row("loss", ["overall"], [("LoRA", "--s1", curve_series(curve, "loss", groups))],
                               None, steps).replace("window", str(curve["loss_window"])))
    path.write_text(page(f"{name} 每個 checkpoint 的曲線", meta, "".join(body)), encoding="utf-8")


def write_compare_page(path, rep):
    """rep：pilot_queue.py report 的結果（baseline、各試點的 curve 與同步數差）。"""
    e = html.escape
    base = rep["baseline_curve"]
    meta = (f"<p class='meta'>佇列 {e(rep['queue'])}｜run {e(rep['run'])}｜評估組 {e(rep['eval_set'])}｜"
            f"產生於 {e(rep['built_at'])}｜每個試點只比基準多改一項；只列數字，不做選擇</p>")
    body = []
    st_rows = "".join(
        f"<tr><td>{e(p['name'])}</td><td>{e(p['change_text'])}</td><td>{e(p['status'])}</td>"
        f"<td>{e(str(p.get('error') or ''))}</td></tr>" for p in rep["pilots"])
    body.append(f"<h2>試點狀態</h2><div class='wrap'><table class='txt'><tr><th>試點</th><th>改動</th><th>狀態</th><th>錯誤</th></tr>"
                f"{st_rows}</table></div>")
    if not base:
        body.append("<p class='meta bad'>基準沒有曲線（基準失敗或未完成），無法比較</p>")
        path.write_text(page(f"試點比較 {rep['queue']}", meta, "".join(body)), encoding="utf-8")
        return
    groups = base["groups"]
    if rep.get("decision"):
        body.append(decision_section(rep))
    body.append(overlay_section(rep, base))
    for p in rep["pilots"]:
        if p["name"] == rep["baseline"] or not p.get("curve"):
            continue
        cv = p["curve"]
        steps = sorted({c["step"] for c in base["checkpoints"]} | {c["step"] for c in cv["checkpoints"]})
        body.append(f"<h2 style='font-size:18px;margin-top:32px'>{e(p['name'])}（{e(p['change_text'])}）對 "
                    f"{e(rep['baseline'])}</h2>")
        body.append(legend([(rep["baseline"], "--s1"), (p["name"], "--s2")], base.get("base") is not None))
        drows = ""
        for m in base["metrics"]:
            kind = METRICS[m][1]
            for s in [s for s in steps if str(s) in p["delta"].get(m, {})]:   # 只列兩者都有的步數
                d = p["delta"][m][str(s)]
                drows += f"<tr><td>{e(METRICS[m][0])} {s}</td>" + "".join(
                    f"<td>{fmt_delta(d.get(g), kind)}</td>" for g in groups) + "</tr>"
        head = "".join(f"<th>{e(GROUP_NAMES.get(g, g))}</th>" for g in groups)
        body.append(f"<details open><summary>與基準同步數的差（試點 − 基準）</summary><div class='wrap'><table>"
                    f"<tr><th></th>{head}</tr>{drows}</table></div></details>")
        for m in base["metrics"]:
            body.append(metric_row(m, groups, [(rep["baseline"], "--s1", curve_series(base, m, groups)),
                                               (p["name"], "--s2", curve_series(cv, m, groups))],
                                   base_values(base, m, groups), steps))
        if any(c["loss"] is not None for c in cv["checkpoints"]):
            body.append(metric_row("loss", ["overall"], [(rep["baseline"], "--s1", curve_series(base, "loss", groups)),
                                                         (p["name"], "--s2", curve_series(cv, "loss", groups))],
                                   None, steps).replace("window", str(base["loss_window"])))
    path.write_text(page(f"試點比較 {rep['queue']}", meta, "".join(body)), encoding="utf-8")


SERIES_VARS = ["--s1", "--s2", "--s3", "--s4", "--s5"]


def overlay_section(rep, base):
    """所有試點（與 v0 原本的訓練）疊在同一張圖：整體與正面。"""
    runs = [(p["name"], p["curve"]) for p in rep["pilots"] if p.get("curve")]
    if rep.get("reference_curve"):
        runs.append(("v0 原本（2000 步訓練）", rep["reference_curve"]))
    runs = runs[:len(SERIES_VARS)]
    groups = ["overall", "front"]
    steps = sorted({c["step"] for _, cv in runs for c in cv["checkpoints"]})
    out = ["<h2 style='font-size:18px;margin-top:32px'>曲線疊圖（整體與正面）</h2>",
           legend([(n, v) for (n, _), v in zip(runs, SERIES_VARS)], base.get("base") is not None)]
    for m in base["metrics"]:
        out.append(metric_row(m, groups, [(n, v, curve_series(cv, m, groups)) for (n, cv), v in zip(runs, SERIES_VARS)],
                              base_values(base, m, groups), steps))
    return "".join(out)


def decision_section(rep):
    e = html.escape
    d = rep["decision"]
    r = d["rules"]
    nz, im, sel = r["noise"], r["improve"], r["best_checkpoint"]
    rules = (f"<p class='meta'>判定規則（佇列設定 decision，開跑前寫定）：雜訊 = 基準與 v0 原本 checkpoint 在 "
             f"{', '.join(map(str, nz['steps']))} 步的 {e(GROUP_NAMES.get(nz['group'], nz['group']))} "
             f"{e(METRICS[nz['metric']][0])}平均絕對差；最佳 checkpoint = {e(GROUP_NAMES.get(sel['group'], sel['group']))}"
             f"{e(METRICS[sel['metric']][0])}最高（同分取較早）；「有改善」= 最佳 checkpoint 的"
             f"{e(GROUP_NAMES.get(im['group'], im['group']))}{e(METRICS[im['metric']][0])}比基準最佳高至少 "
             f"max({im['min_gain']}, {im['noise_multiplier']} × 雜訊)，且{e(GROUP_NAMES.get(im['age_group'], im['age_group']))}"
             f"{e(METRICS[im['age_metric']][0])}不高於基準。只是自動評分，不做盲測</p>")
    if d.get("error"):
        return f"<h2>判定</h2>{rules}<p class='meta bad'>{e(d['error'])}</p>"
    nrows = "".join(f"<tr><td>{s}</td><td>{fmt(v['overall'], 'f3')}</td><td>{fmt(v['front'], 'f3')}</td></tr>"
                    for s, v in d["noise_diffs"].items())
    nrows += (f"<tr><th>平均</th><th>{fmt(d['noise_by_group']['overall'], 'f3')}</th>"
              f"<th>{fmt(d['noise_by_group']['front'], 'f3')}</th></tr>")
    bb = d["baseline_best"]
    prow = (f"<tr><td>{e(rep['baseline'])}（基準）</td><td>{bb['step']}</td><td>{fmt(bb['sim'], 'f3')}</td><td>—</td>"
            f"<td>{fmt(bb['age'], 'f1')}</td><td>{fmt(bb['age_front'], 'f1')}</td><td>—</td><td>—</td></tr>")
    for n, v in d["pilots"].items():
        if "best_step" not in v:
            prow += f"<tr><td>{e(n)}</td><td colspan='6'>{e(v['reason'])}</td><td>{e(v['verdict'])}</td></tr>"
            continue
        prow += (f"<tr><td>{e(n)}</td><td>{v['best_step']}</td><td>{fmt(v['sim'], 'f3')}</td>"
                 f"<td>{fmt_delta(v['gain'], 'f3')}{'' if v['gain_ok'] else '（未達）'}</td><td>{fmt(v['age'], 'f1')}</td>"
                 f"<td>{fmt(v['age_front'], 'f1')}</td><td>{fmt_delta(v['age_diff'], 'f1')}{'' if v['age_ok'] else '（較高）'}</td>"
                 f"<td>{e(v['verdict'])}</td></tr>")
    return (f"<h2>判定</h2>{rules}<div class='wrap'><table><tr><th>步數</th><th>整體 |差|</th><th>正面 |差|</th></tr>"
            f"{nrows}</table></div><p class='meta'>雜訊（判定用）{fmt(d['noise'], 'f3')}；需要的提升 {fmt(d['required_gain'], 'f3')}</p>"
            f"<div class='wrap'><table><tr><th>試點</th><th>最佳 checkpoint</th>"
            f"<th>{e(GROUP_NAMES.get(im['group'], im['group']))}相似度</th><th>與基準差</th>"
            f"<th>{e(GROUP_NAMES.get(im['age_group'], im['age_group']))}年齡</th><th>正面年齡</th><th>年齡差</th><th>判定</th></tr>"
            f"{prow}</table></div>")
