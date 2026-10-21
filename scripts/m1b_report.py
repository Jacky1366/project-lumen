"""M1b 第二步：B（Ref1＋Ref2）與 F（Ref1＋Ref2＋canonical）比較（qc 環境）。

    repro ：B 組可重現性。對 compare.repro_instructions 的題目，比對 M1b 與 M1 的擴寫文字、
            以及 B 組圖片的 SHA-256（需先執行 m1_generate.py）
    report：合併後（m1_blind_page.py merge）輸出比較報告 eval\\m1b_report.json 並印出摘要：
            依類別（正面、側面）的「是」比例、決策用相似度、複製旗標、方向、年齡、暫定門檻篩選，
            M1 對同一批 B 組圖的舊標記，以及判定規則的套用結果（不做選擇）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1b_report.py repro --config configs\\m1b\\experiment.yaml --run 20261021_run001
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\m1b_report.py report --config configs\\m1b\\experiment.yaml --run 20261021_run001
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import add_config_arg, load_config, read_json, run_dir, write_json  # noqa: E402

CONDS = ("B", "F")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repro(cfg, rd):
    m1 = Path(cfg["compare"]["m1_run"])
    up_new = read_json(rd / "plan" / "upsampled.json", {})
    up_old = read_json(m1 / "plan" / "upsampled.json", {})
    out = {"m1_run": str(m1), "upsampled": {}, "images": {}}
    for iid in cfg["compare"]["repro_instructions"]:
        key = f"{iid}|ref1+ref2"
        a, b = up_new.get(key, {}).get("upsampled"), up_old.get(key, {}).get("upsampled")
        out["upsampled"][key] = {"same": a is not None and a == b, "m1b_words": len((a or "").split()),
                                 "m1_words": len((b or "").split())}
        for k in (0, 1):
            img = f"B_{iid}_s{k}"
            pa, pb = rd / "candidates" / "B" / f"{img}.png", m1 / "candidates" / "B" / f"{img}.png"
            if not pa.exists() or not pb.exists():
                out["images"][img] = {"same": None, "missing": [str(p) for p in (pa, pb) if not p.exists()]}
                continue
            ha, hb = sha256(pa), sha256(pb)
            # SHA-256 含 PNG 檔頭裡 ComfyUI 寫入的 prompt（輸出前綴 m1／m1b 不同），所以另外比對像素
            pixels = bool(np.array_equal(np.asarray(Image.open(pa).convert("RGB")),
                                         np.asarray(Image.open(pb).convert("RGB"))))
            out["images"][img] = {"same": ha == hb, "pixels_same": pixels, "m1b_sha256": ha, "m1_sha256": hb}
    out["summary"] = {"upsampled_same": sum(v["same"] for v in out["upsampled"].values()),
                      "upsampled_total": len(out["upsampled"]),
                      "images_same": sum(v["same"] is True for v in out["images"].values()),
                      "images_pixels_same": sum(v.get("pixels_same") is True for v in out["images"].values()),
                      "images_total": len(out["images"])}
    write_json(rd / "eval" / "repro_check.json", out)
    s = out["summary"]
    print(f"擴寫文字相同：{s['upsampled_same']}/{s['upsampled_total']}；圖片 SHA-256 相同：{s['images_same']}/{s['images_total']}；"
          f"像素相同：{s['images_pixels_same']}/{s['images_total']}")
    for k, v in out["upsampled"].items():
        if v["same"] is not True:
            print(f"  擴寫不同：{k} {v}")
    for k, v in out["images"].items():
        if v.get("pixels_same") is not True:
            print(f"  像素不同或缺少：{k} {v}")
    return out


def rate(n, d):
    return round(n / d, 4) if d else None


def report(cfg, rd):
    scores = read_json(rd / "eval" / "scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not scores or not blind:
        sys.exit("缺少 eval\\scores.json 或 eval\\blind_summary.json；請先執行 m1_score.py 與 m1_blind_page.py merge")
    imgs, labels = scores["images"], blind["images"]
    classes = cfg["scoring"]["decision_classes"]
    thr = cfg["scoring"]["identity_thresholds"]
    gap = cfg["compare"]["small_gap"]
    unlabeled = [i for i, b in labels.items() if b["label"] is None]

    res = {"generated_at": datetime.now().isoformat(timespec="seconds"), "unlabeled": unlabeled, "conditions": {}}
    for c in CONDS:
        summ = scores["summary"]["conditions"][c]
        cr = {"overall": blind["conditions"][c], "classes": {},
              "copy": {"reliable": summ["copy_flag_reliable"], "same_pose_info": summ["copy_flag_same_pose_info"],
                       "copy_rate": summ["copy_rate"], "by_ref": {}},
              "direction_ok_rate": summ["direction_ok_rate"], "age_ok_rate": summ["age_ok_rate"],
              "age_mean": summ["age_mean"], "sim_canonical_mean_info": summ.get("sim_canonical_mean_info")}
        rows = {i: r for i, r in imgs.items() if r["condition"] == c}
        for r in rows.values():
            for ref, fl in (r.get("copy_flags") or {}).items():
                d = cr["copy"]["by_ref"].setdefault(ref, {"flag": [], "reliable": []})
                if fl["flag"]:
                    d["flag"].append(r["image_id"])
                if fl["reliable"]:
                    d["reliable"].append(r["image_id"])
        for cls, groups in classes.items():
            cls_rows = [r for r in rows.values() if r["group"] in groups]
            kept = [r for r in cls_rows if not r["copy_flag_reliable"]]
            lab = lambda r: labels[r["image_id"]]["label"]
            yes_kept = sum(lab(r) == "yes" for r in kept)
            t = thr[cls]
            passed = [r for r in kept if r["sim_ref1"] is not None and r["sim_ref1"] >= t]
            p_yes = sum(lab(r) == "yes" for r in passed)
            dc = summ["decision_by_class"][cls]
            cr["classes"][cls] = {
                "images": len(cls_rows), "excluded_copy": len(cls_rows) - len(kept),
                "yes": yes_kept, "unsure": sum(lab(r) == "unsure" for r in kept),
                "no": sum(lab(r) in ("no", "no_face") for r in kept),
                "yes_rate": rate(yes_kept, len(kept)),
                "yes_rate_all_info": rate(sum(lab(r) == "yes" for r in cls_rows), len(cls_rows)),
                "decision_sim": dc["sim_ref1_mean"], "angle_ok": dc["angle_ok"],
                "threshold": {"value": t, "status": thr.get("status"), "passed": len(passed),
                              "pass_rate": rate(len(passed), len(kept)), "passed_yes": p_yes,
                              "precision": rate(p_yes, len(passed)),
                              "yes_per_100_generated": round(100 * p_yes / len(cls_rows), 1) if cls_rows else None}}
            # 參考（不影響判定）：連姿勢相同的旗標圖也排除後的「是」比例與相似度
            nf = [r for r in kept if not r["possible_ref_copy"]]
            nf_ok = [r["sim_ref1"] for r in nf if r["angle_ok"] is True]
            cr["classes"][cls]["excl_same_pose_flag_info"] = {
                "excluded": [r["image_id"] for r in kept if r["possible_ref_copy"]],
                "images": len(nf), "yes": sum(lab(r) == "yes" for r in nf),
                "yes_rate": rate(sum(lab(r) == "yes" for r in nf), len(nf)),
                "decision_sim": round(sum(nf_ok) / len(nf_ok), 4) if nf_ok else None, "angle_ok": len(nf_ok)}
        gen = [json.loads(x) for x in (rd / "plan" / "generation.jsonl").read_text(encoding="utf-8").splitlines() if x]
        gen = [g for g in gen if g["condition"] == c]
        cr["seconds_per_image"] = {"wall": round(sum(g["wall_seconds"] for g in gen) / len(gen), 1) if gen else None,
                                   "exec": round(sum(g["exec_seconds"] for g in gen) / len(gen), 1) if gen else None,
                                   "images": len(gen)}
        res["conditions"][c] = cr

    # M1 對同一批 B 組圖的舊標記（題目 12 已改寫，不比較）
    old = read_json(Path(cfg["compare"]["m1_run"]) / "eval" / "blind_summary.json", {}).get("images", {})
    pairs = {}
    for i, r in imgs.items():
        if r["condition"] == "B" and r["instruction_id"] in cfg["compare"]["repro_instructions"] and i in old:
            pairs[i] = {"m1": old[i]["label"], "m1b": labels[i]["label"]}
    res["m1_labels_for_B"] = {"pairs": pairs, "same": sum(v["m1"] == v["m1b"] for v in pairs.values()),
                              "total": len(pairs)}

    # 判定規則（Jacky 2026-10-20，2026-10-21 確認解讀）：F 在正面與側面的「是」比例與相似度都高於 B 才採用 F，
    # 其餘一律維持 B；兩類差距是否都很小只作參考
    diffs, all_better, all_small = {}, True, True
    for cls in classes:
        b, f = res["conditions"]["B"]["classes"][cls], res["conditions"]["F"]["classes"][cls]
        dy = None if None in (b["yes_rate"], f["yes_rate"]) else round(100 * (f["yes_rate"] - b["yes_rate"]), 1)
        ds = None if None in (b["decision_sim"], f["decision_sim"]) else round(f["decision_sim"] - b["decision_sim"], 4)
        diffs[cls] = {"yes_rate_pp_F_minus_B": dy, "sim_F_minus_B": ds}
        all_better &= dy is not None and ds is not None and dy > 0 and ds > 0
        all_small &= dy is not None and ds is not None and abs(dy) <= gap["yes_rate_pp"] and abs(ds) <= gap["sim"]
    verdict = ("F 在正面與側面的「是」比例與相似度都高於 B（規則：採用 F）" if all_better
               else "F 未在兩類都高於 B（規則：維持 B）")
    res["rule"] = {"diffs": diffs, "all_F_higher": all_better, "all_small_gap_info": all_small, "result": verdict,
                   "note": "每格只有 2 個 seed，差距的不確定性大"}
    if unlabeled:
        res["rule"]["warning"] = f"尚有 {len(unlabeled)} 張未標記"
    write_json(rd / "eval" / "m1b_report.json", res)

    print(f"未標記：{len(unlabeled)} 張 {unlabeled if unlabeled else ''}")
    for c in CONDS:
        cr = res["conditions"][c]
        o = cr["overall"]
        print(f"== {c}：「是」{o['counted_yes']}/{o['counted']}（{o['yes_rate']}；剔除前 {o['yes_rate_all_info']}）"
              f"  複製 可靠 {cr['copy']['reliable']}／姿勢相同 {cr['copy']['same_pose_info']}"
              f"  方向 {cr['direction_ok_rate']}  年齡通過 {cr['age_ok_rate']}（平均 {cr['age_mean']}）"
              f"  對 canonical {cr['sim_canonical_mean_info']}")
        for ref, d in cr["copy"]["by_ref"].items():
            if d["flag"]:
                print(f"   旗標 {ref}：{d['flag']}（可靠 {d['reliable']}）")
        for cls, x in cr["classes"].items():
            t = x["threshold"]
            print(f"   {cls:8s} 是 {x['yes']}/{x['images'] - x['excluded_copy']}（{x['yes_rate']}；剔除前 {x['yes_rate_all_info']}）"
                  f" 不確定 {x['unsure']}  相似度 {x['decision_sim']}（angle_ok {x['angle_ok']}）"
                  f" | 門檻 {t['value']}：通過 {t['passed']}（{t['pass_rate']}）精確率 {t['precision']}"
                  f" 每 100 張得「是」{t['yes_per_100_generated']}")
            e = x["excl_same_pose_flag_info"]
            if e["excluded"]:
                print(f"     （參考）排除姿勢相同旗標 {e['excluded']}：是 {e['yes']}/{e['images']}（{e['yes_rate']}）"
                      f" 相似度 {e['decision_sim']}（angle_ok {e['angle_ok']}）")
        sp = cr["seconds_per_image"]
        print(f"   每張平均：{sp['wall']} 秒（ComfyUI 執行 {sp['exec']} 秒，{sp['images']} 張）")
    m = res["m1_labels_for_B"]
    print(f"B 組與 M1 舊標記相同：{m['same']}/{m['total']}")
    print(f"判定：{diffs} → {verdict}（參考：兩類差距都很小 {all_small}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["repro", "report"])
    ap.add_argument("--run", help="run 資料夾名稱，預設 <YYYYMMDD>_run001")
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = run_dir(cfg, args.run)
    {"repro": repro, "report": report}[args.action](cfg, rd)


if __name__ == "__main__":
    main()
