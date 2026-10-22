"""「偏 Ref2」檢查的校正分析（只讀，不改品質關卡）：d = 對 Ref2 相似度 − 對 Ref1 相似度，d > 門檻 → ref2_lean。

資料：m3b CUR 62 張（CUR＋CURF）的分數與品質關卡結果；盲測標記 = 試點 57 張＋m3b CUR 62 張 = 119 個標記。
試點 57 張與 m3b CUR 的同題圖完全相同（同指令、同 seed，分數一致），所以 119 個標記對應 62 張不重複的圖，
其中 57 張標了兩次（兩次標記都計入）。R1 62 張（R1＋R1F）同樣計算，只供參考。

每個門檻輸出：
- 全部圖：被淘汰的圖數、被淘汰與保留圖的「是」比例（以標記計）
- 目前品質關卡通過的圖（產出，定義同 m3b_report：一般通過＋3/4 朝右的姿勢照抄依 copy_quota 補位）：
  多淘汰幾張、保留圖的「是」比例、平均估計年齡、old 比例，各角度產出率
輸出 <m3b run>\\eval\\ref2_lean_analysis.json，並印出 Markdown 表格。"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3b_report import note_kind  # noqa: E402

ANGLES = ["front", "three-quarter left", "three-quarter right", "looking down", "profile"]


def load(p):
    return json.load(open(p, encoding="utf-8"))


def rows_for(conds, gate, blind_m3b, blind_pilot, ins):
    rows = []
    for k, g in gate.items():
        cond, iid = k.split("_")[0], k.split("_")[1]
        if cond not in conds or k not in blind_m3b:
            continue
        labels = [((blind_m3b[k].get("label")), note_kind(blind_m3b[k].get("note")))]
        if cond in ("CUR", "CURF") and iid in blind_pilot:  # 同一張圖的試點標記
            labels.append((blind_pilot[iid]["label"], note_kind(blind_pilot[iid]["note"])))
        rows.append({"id": k, "angle": ins[iid]["angle"], "g": g, "age": g["face"]["age"],
                     "d": round(g["sims"]["ref2.png"] - g["sims"]["ref1.png"], 4),
                     "labels": [(lab, n) for lab, n in labels if lab is not None],
                     "unlabeled": sum(lab is None for lab, _ in labels)})
    return rows


def passing(rows, extra_reject, quota):
    """目前品質關卡（再加上 extra_reject）下入選的圖 id 集合。"""
    ok = [r for r in rows if not r["g"]["reasons"] and r["id"] not in extra_reject]
    plain = {r["id"] for r in ok if not r["g"]["pose_copy"]}
    cand = sorted((r for r in ok if r["g"]["pose_copy"] and r["angle"] in quota["angles"]),
                  key=lambda r: (max(r["g"]["copy_flags"][x]["sim"] for x in r["g"]["pose_copy"]), r["id"]))
    slots = math.floor(quota["ratio"] * len(rows) + 1e-9)
    return plain | {r["id"] for r in cand[:slots]}


def lab_stats(rs):
    labs = [x for r in rs for x in r["labels"]]
    n = len(labs)
    c = Counter(lab for lab, _ in labs)
    return {"images": len(rs), "labels": n, "yes": c["yes"], "yes_rate": round(c["yes"] / n, 3) if n else None,
            "old": sum(nk == "old" for _, nk in labs), "old_rate": round(sum(nk == "old" for _, nk in labs) / n, 3) if n else None,
            "ref2_note": sum(nk == "ref2" for _, nk in labs),
            "age_mean": round(sum(r["age"] for r in rs) / len(rs), 2) if rs else None}


def analyse(rows, thresholds, quota):
    base = passing(rows, set(), quota)
    out = {"n": len(rows), "d_quantiles": {}, "thresholds": {}}
    ds = sorted(r["d"] for r in rows)
    for q in (0, 10, 25, 50, 75, 90, 100):
        out["d_quantiles"][f"p{q}"] = ds[min(len(ds) - 1, round(q / 100 * (len(ds) - 1)))]
    out["ref2_noted"] = sorted(({"id": r["id"], "d": r["d"], "labels": r["labels"]} for r in rows
                                if any(nk == "ref2" for _, nk in r["labels"])), key=lambda x: x["d"])
    for t in [None] + thresholds:
        rej = set() if t is None else {r["id"] for r in rows if r["d"] > t}
        sel = passing(rows, rej, quota)
        by = lambda ids: [r for r in rows if r["id"] in ids]  # noqa: E731
        o = {"all_removed": lab_stats(by(rej)), "all_kept": lab_stats(by({r["id"] for r in rows} - rej)),
             "pass_removed": lab_stats(by(base & rej)), "pass_kept": lab_stats(by(sel)),
             "yield": round(len(sel) / len(rows), 4), "yield_n": len(sel), "by_angle": {}}
        for a in ANGLES:
            ra = [r for r in rows if r["angle"] == a]
            if ra:
                o["by_angle"][a] = {"n": len(ra), "yield_n": len([r for r in ra if r["id"] in sel]),
                                    "yield": round(len([r for r in ra if r["id"] in sel]) / len(ra), 3),
                                    "kept_yes_rate": lab_stats([r for r in ra if r["id"] in sel])["yes_rate"]}
        out["thresholds"]["none" if t is None else f"{t:+.2f}"] = o
    return out


def md(name, res):
    th = res["thresholds"]
    lines = [f"#### {name}（{res['n']} 張）", "",
             "| 門檻（d >） | 淘汰圖數（全部） | 淘汰圖「是」 | 保留圖「是」 | 產出多淘汰 | 產出 | 產出圖「是」 | 產出圖平均年齡 | 產出圖 old |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t, o in th.items():
        ar, ak, pr, pk = o["all_removed"], o["all_kept"], o["pass_removed"], o["pass_kept"]
        f = lambda s: "—" if s["yes_rate"] is None else f"{s['yes_rate']:.3f}（{s['yes']}/{s['labels']}）"  # noqa: E731
        old = "—" if pk["old_rate"] is None else f"{pk['old']}（{pk['old_rate']:.3f}）"
        lines.append(f"| {'不用' if t == 'none' else t} | {ar['images']} | {f(ar)} | {f(ak)} | {pr['images']} | "
                     f"{o['yield_n']}（{o['yield']:.3f}） | {f(pk)} | {pk['age_mean']} | {old} |")
    lines += ["", "各角度產出（張數／題數）：", "",
              "| 門檻 | " + " | ".join(ANGLES) + " |", "|---|" + "---|" * len(ANGLES)]
    for t, o in th.items():
        cells = []
        for a in ANGLES:
            b = o["by_angle"].get(a)
            cells.append("—" if not b else f"{b['yield_n']}/{b['n']}（{b['yield']:.2f}）")
        lines.append(f"| {'不用' if t == 'none' else t} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m3b-run", default=r"L:\LumenData\experiments\m3b\20261021_run001")
    ap.add_argument("--pilot-run", default=r"L:\LumenData\characters\luna\runs\20261021_v0pilot001")
    ap.add_argument("--config", default="configs/m3b/experiment.yaml")
    ap.add_argument("--thresholds", default="-0.40,-0.35,-0.30,-0.25,-0.20,-0.15,-0.10,0")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    ins = {i["id"]: i for i in cfg["instructions"]}
    m3b = Path(a.m3b_run) / "eval"
    scores = load(m3b / "scores.json")["images"]
    gate = {k: v for k, v in load(m3b / "m3b_gate.json").items() if k in scores}
    bm = load(m3b / "blind_summary.json")["images"]
    bp = load(Path(a.pilot_run) / "eval" / "blind_summary.json")["images"]
    d = cfg["decision"]
    quota = {"ratio": d["copy_quota_ratio"], "angles": d["copy_quota_angles"]}
    ths = [float(x) for x in a.thresholds.split(",")]
    out = {}
    for name, conds in (("CUR", ("CUR", "CURF")), ("R1", ("R1", "R1F"))):
        rows = rows_for(conds, gate, bm, bp, ins)
        out[name] = analyse(rows, ths, quota)
        out[name]["unlabeled"] = sum(r["unlabeled"] for r in rows)
        print(md(name + ("（標記：試點＋m3b）" if name == "CUR" else "（只供參考；標記只有 m3b）"), out[name]))
        print()
    json.dump(out, open(m3b / "ref2_lean_analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for name in out:
        print(name, "d 分位數", out[name]["d_quantiles"], "未標記", out[name]["unlabeled"])
        print(name, "Ref 2 備註的圖", out[name]["ref2_noted"])


if __name__ == "__main__":
    main()
