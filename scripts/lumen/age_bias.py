"""年齡估計偏差分析（M5，Jacky 2026-10-23；只讀檔、CPU；不做結論）。

目的：確認年齡估計器（InsightFace）是否對正面臉系統性地估高。設定：configs\\m5_age_bias.yaml。
1. 依 |yaw| 分組統計平均估計年齡：Pony pool、Pony 大量生成、v0 資料集候選圖（資料集盲測的 130 張）、
   m5_front 48 張、v0 評估各組（依條件）、參考圖（Ref1、ref1_flip、Ref2、canonical）
2. 與盲測 old 標記對照（備註含 old，包括「a bit old」）：依 |yaw| 分組與估計年齡分組，統計被標為 old 的比例
3. 同一張臉的不同角度：同 seed（pony_pool）、同題同 seed（m5_front 各條件、v0 評估各 checkpoint）的圖，
   依 |yaw| 由小到大排，列出 yaw 與估計年齡
已有的評分直接讀（不重新評分）；參考圖用 FaceScorer 評分（不寫入 reference\\）。

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\age_bias.py
"""
import html
import json
import statistics as st
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DIR, load, now_iso, read_json, write_json  # noqa: E402

CONFIG = APP_DIR / "configs" / "m5_age_bias.yaml"


def yaw_bin(yaw, edges):
    a = abs(yaw)
    for lo, hi in zip(edges, edges[1:]):
        if lo <= a < hi:
            return f"{lo}–{hi}°"
    return f"≥{edges[-1]}°"


def age_bin(age, edges):
    if age < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= age < hi:
            return f"{lo}–{hi - 1}"
    return f"≥{edges[-1]}"


def bins_order(edges, kind):
    if kind == "yaw":
        return [f"{lo}–{hi}°" for lo, hi in zip(edges, edges[1:])] + [f"≥{edges[-1]}°"]
    return [f"<{edges[0]}"] + [f"{lo}–{hi - 1}" for lo, hi in zip(edges, edges[1:])] + [f"≥{edges[-1]}"]


def blind_labels(folder, key_file):
    """{image_id: {label, note, old, a_bit_old}}；沒有結果檔回傳 None。"""
    res = read_json(Path(folder) / "results.json", None)
    key = read_json(Path(key_file), None)
    if not res or not key:
        return None
    out = {}
    for bid, r in res["results"].items():
        k = key["key"].get(bid)
        if not k or not r.get("label"):
            continue
        note = (r.get("note") or "").strip().lower()
        out[k["image_id"]] = {"label": r["label"], "note": note, "old": "old" in note,
                              "a_bit_old": "a bit old" in note}
    return out


def rows_from(cfg):
    """各來源的 [{source, image_id, yaw, age, face_key}]（face_key：同一張臉不同角度的配對鍵，沒有就 None）。"""
    s = cfg["sources"]
    out = {}
    pool = read_json(Path(s["pony_pool"]), None)
    if pool:
        out["Pony pool"] = [{"image_id": r["image_id"], "yaw": r["yaw"], "age": r["est_age"],
                             "face_key": f"seed {r['meta']['params'].get('Seed')}" if r.get("meta") else None}
                            for r in pool["images"].values() if r["face"]]
    bulk = read_json(Path(s["pony_bulk"]), None)
    if bulk:
        out["Pony 大量生成"] = [{"image_id": r["image_id"], "yaw": r["yaw"], "age": r["est_age"], "face_key": None,
                              "kind": r["kind"]} for r in bulk["images"].values() if r["face"]]
    gate = read_json(Path(s["v0_candidates"]["gate_scores"]), {})
    key = read_json(Path(s["v0_candidates"]["blind_key"]), {"key": {}})
    ids = [k["image_id"] for k in key["key"].values()]
    out["v0 資料集候選"] = [{"image_id": i, "yaw": gate[i]["face"]["yaw"], "age": gate[i]["face"]["age"], "face_key": None}
                         for i in ids if i in gate and gate[i].get("face")]
    mf = read_json(Path(s["m5_front"]["scores"]), None)
    if mf:
        out["m5_front"] = [{"image_id": r["image_id"], "yaw": r["head_yaw"], "age": r["est_age"], "cond": r["condition"],
                            "face_key": f"{r['instruction_id']} seed {r['seed']}"}
                           for r in mf["images"].values() if r["face"]]
    ve = read_json(Path(s["v0_eval"]["summary"]), None)
    if ve:
        for r in ve["images"].values():
            if not r["face"]:
                continue
            out.setdefault(f"v0 評估 {r['cond']}", []).append(
                {"image_id": r["image_id"], "yaw": r["head_yaw"], "age": r["est_age"], "cond": r["cond"],
                 "face_key": None if r["cond"] == "base" else f"{r['prompt_id']} seed {r['seed']}"})
    return out


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"])
    if not str(out_dir).upper().startswith("L:"):
        sys.exit("out_dir 必須在 L:")
    out_dir.mkdir(parents=True, exist_ok=True)
    ye, ae = cfg["yaw_bins"], cfg["age_bins"]
    yorder, aorder = bins_order(ye, "yaw"), bins_order(ae, "age")
    data = rows_from(cfg)
    # 參考圖
    from scoring import FaceScorer
    char, pipe = load("luna")
    scorer = FaceScorer(char, pipe)
    refs = {}
    for name, p in cfg["references"].items():
        m = scorer.score(p)["face"] or {}
        refs[name] = {"file": p, "yaw": m.get("yaw"), "pitch": m.get("pitch"), "age": m.get("age"),
                      "yaw_bin": yaw_bin(m["yaw"], ye) if m else None}
    # 1. 依 |yaw| 的平均年齡
    t1 = {}
    for src, rows in data.items():
        t1[src] = {"n": len(rows), "age_mean": round(st.mean(r["age"] for r in rows), 1) if rows else None, "bins": {}}
        for b in yorder:
            ages = [r["age"] for r in rows if yaw_bin(r["yaw"], ye) == b]
            t1[src]["bins"][b] = {"n": len(ages), "age_mean": round(st.mean(ages), 1) if ages else None,
                                  "age_min": min(ages, default=None), "age_max": max(ages, default=None)}
    # 2. 盲測 old 標記
    t2 = {}
    for name, b in cfg["blind"].items():
        lab = blind_labels(b["folder"], b["key"])
        if lab is None:
            t2[name] = {"available": False}
            continue
        src_rows = {r["image_id"]: r for src in b["sources"] for r in data.get(src, [])}
        rows = [{**src_rows[i], **v} for i, v in lab.items() if i in src_rows]
        def rate(rs):
            n, o = len(rs), sum(r["old"] for r in rs)
            return {"n": n, "old": o, "a_bit_old": sum(r["a_bit_old"] for r in rs),
                    "old_rate": round(o / n, 3) if n else None,
                    "age_mean": round(st.mean(r["age"] for r in rs), 1) if rs else None}
        t2[name] = {"available": True, "labeled": len(lab), "matched": len(rows), "all": rate(rows),
                    "by_yaw": {bn: rate([r for r in rows if yaw_bin(r["yaw"], ye) == bn]) for bn in yorder},
                    "by_age": {bn: rate([r for r in rows if age_bin(r["age"], ae) == bn]) for bn in aorder},
                    "by_yaw_age": {f"{yb}｜{ab}": rate([r for r in rows if yaw_bin(r["yaw"], ye) == yb
                                                        and age_bin(r["age"], ae) == ab])
                                   for yb in yorder for ab in aorder}}
    # 3. 同一張臉的不同角度
    t3 = {}
    for src_prefix in cfg["same_face_sources"]:
        groups = {}
        for src, rows in data.items():
            if not src.startswith(src_prefix):
                continue
            for r in rows:
                if r.get("face_key"):
                    groups.setdefault(r["face_key"], []).append({**r, "source": src})
        items = []
        for k, rs in sorted(groups.items()):
            bins = {yaw_bin(r["yaw"], ye) for r in rs}
            if len(rs) < 2 or len(bins) < 2:
                continue
            rs = sorted(rs, key=lambda r: abs(r["yaw"]))
            items.append({"face_key": k, "images": [{x: r.get(x) for x in ("image_id", "cond", "yaw", "age")}
                                                    for r in rs],
                          "most_frontal_age": rs[0]["age"], "most_turned_age": rs[-1]["age"],
                          "abs_yaw_span": [round(abs(rs[0]["yaw"]), 1), round(abs(rs[-1]["yaw"]), 1)],
                          "age_diff_frontal_minus_turned": rs[0]["age"] - rs[-1]["age"]})
        diffs = [i["age_diff_frontal_minus_turned"] for i in items]
        t3[src_prefix] = {"groups": len(items), "diff_mean": round(st.mean(diffs), 2) if diffs else None,
                          "frontal_older": sum(d > 0 for d in diffs), "same": sum(d == 0 for d in diffs),
                          "frontal_younger": sum(d < 0 for d in diffs), "items": items}
    out = {"built_at": now_iso(), "config": cfg, "yaw_bins": yorder, "age_bins": aorder, "references": refs,
           "age_by_yaw": t1, "blind_old": t2, "same_face": t3}
    write_json(out_dir / "age_bias.json", out)
    write_page(out_dir / "age_bias.html", out)
    print(json.dumps({"references": refs, "age_by_yaw": t1,
                      "blind_old": {k: {kk: vv for kk, vv in v.items() if kk != "by_yaw_age"} for k, v in t2.items()},
                      "same_face": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in t3.items()}},
                     ensure_ascii=False, indent=1))
    print(f"報告：{out_dir / 'age_bias.html'}")


def write_page(path, out):
    e = html.escape
    yo, ao = out["yaw_bins"], out["age_bins"]
    f = lambda v: "—" if v is None else v  # noqa: E731
    h = [f"<h1>年齡估計偏差分析</h1><p>{e(out['built_at'])}；只讀檔；不做結論。old = 盲測備註含 old（含 a bit old）</p>",
         "<h2>參考圖</h2><table><tr><th>參考圖</th><th>yaw</th><th>pitch</th><th>估計年齡</th><th>|yaw| 組</th></tr>"]
    h += [f"<tr><td>{e(k)}</td><td>{f(v['yaw'])}</td><td>{f(v['pitch'])}</td><td>{f(v['age'])}</td><td>{f(v['yaw_bin'])}</td></tr>"
          for k, v in out["references"].items()]
    h.append("</table><h2>1. 依 |yaw| 的平均估計年齡（張數）</h2><table><tr><th>來源</th><th>全部</th>"
             + "".join(f"<th>{e(b)}</th>" for b in yo) + "</tr>")
    for src, v in out["age_by_yaw"].items():
        h.append(f"<tr><td>{e(src)}</td><td>{f(v['age_mean'])}（{v['n']}）</td>" + "".join(
            f"<td>{f(v['bins'][b]['age_mean'])}（{v['bins'][b]['n']}）</td>" for b in yo) + "</tr>")
    h.append("</table><h2>2. 盲測 old 標記比例（old／已標記）</h2>")
    for name, v in out["blind_old"].items():
        if not v["available"]:
            h.append(f"<p>{e(name)}：沒有盲測結果</p>")
            continue
        a = v["all"]
        h.append(f"<h3>{e(name)}（已標記 {v['labeled']}，對到評分 {v['matched']}；old {a['old']}，其中 a bit old {a['a_bit_old']}）</h3>")
        for title, key, order in (("依 |yaw|", "by_yaw", yo), ("依估計年齡", "by_age", ao)):
            h.append(f"<table><tr><th>{title}</th>" + "".join(f"<th>{e(b)}</th>" for b in order) + "</tr><tr><td>old／n</td>"
                     + "".join(f"<td>{v[key][b]['old']}／{v[key][b]['n']}</td>" for b in order) + "</tr><tr><td>比例</td>"
                     + "".join(f"<td>{f(v[key][b]['old_rate'])}</td>" for b in order) + "</tr></table>")
    h.append("<h2>3. 同一張臉的不同角度（依 |yaw| 由小到大）</h2>")
    for src, v in out["same_face"].items():
        h.append(f"<h3>{e(src)}：{v['groups']} 組；最正面 − 最側的年齡差平均 {f(v['diff_mean'])}"
                 f"（正面較老 {v['frontal_older']}、相同 {v['same']}、正面較年輕 {v['frontal_younger']}）</h3><table>"
                 "<tr><th>配對鍵</th><th>圖（yaw／年齡）</th><th>差</th></tr>")
        for it in v["items"]:
            ims = "；".join(f"{e(str(i['image_id']))} {i['yaw']}°／{i['age']}" for i in it["images"])
            h.append(f"<tr><td>{e(it['face_key'])}</td><td>{ims}</td><td>{it['age_diff_frontal_minus_turned']:+d}</td></tr>")
        h.append("</table>")
    page = ("<!doctype html><meta charset='utf-8'><title>年齡估計偏差</title><style>body{font-family:sans-serif;margin:16px}"
            "table{border-collapse:collapse;margin:4px 0 12px}td,th{border:1px solid #ccc;padding:3px 8px;font-size:13px}"
            "</style>" + "".join(h))
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
