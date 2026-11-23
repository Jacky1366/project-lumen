"""從 L:\\LumenData 擷取回歸測試資料（issue #2 步驟 7；Jacky 2026-11-22 同意小型 JSON/CSV 進 git，不含圖片）。

只讀 L:，只寫 tests/fixtures/<case>/。重新擷取：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe tests\\fixtures\\make_fixtures.py

每個 case 保存「當時的輸入」與「當時記錄的結果」，測試用 lumen/ 的函式重算後比對（tests/test_regression.py）。
只保留判定需要的欄位：不含檔案路徑、圖片、量測向量。
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(r"L:\LumenData")
RUNS = ROOT / "characters" / "luna" / "runs"
OUT = Path(__file__).resolve().parent

# 盲測 key 保留的欄位（分組與 merge_rows／brate 需要的）
KEY_FIELDS = ("image_id", "cond", "condition", "group", "seen", "face_detected", "version", "generator",
              "orig_expression", "exploratory", "angle", "prompt_id")
RESULT_FIELDS = ("label", "note", "too_young", "reasons", "ms", "at", "mt", "note_free", "n_changes")

# 逐張關卡的輸入與當時的輸出（gate_scores.json）
GATE_INPUT = ("angle", "facing", "scene", "reference", "references", "face", "n_faces", "sims", "scene_check")
GATE_OUTPUT = ("angle_target", "threshold_class", "angle_ok", "measured_facing", "direction_ok", "copy_flags",
               "pose_copy", "reasons", "measured_class", "identity_threshold", "ref2_lean_d")


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def wj(case, name, obj):
    d = OUT / case
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def blind_raw(case, ev, results_rel="blind/results.json"):
    key = rj(ev / "blind_key.json")
    res = rj(ev / results_rel)
    wj(case, "blind_key.json", {"conditions": key.get("conditions"), "exploratory": key.get("exploratory", []),
                                "note_rule": key.get("note_rule"),
                                "key": {b: {k: v[k] for k in KEY_FIELDS if k in v} for b, v in key["key"].items()}})
    wj(case, "results.json", {"results": {b: {k: v[k] for k in RESULT_FIELDS if k in v} for b, v in res["results"].items()}})


def blind_summary(case, ev, image_fields=None):
    b = rj(ev / "blind_summary.json")
    imgs = b.pop("images", {})
    if image_fields:
        b["images"] = {i: {k: v[k] for k in image_fields if k in v} for i, v in imgs.items()}
    wj(case, "blind_summary.json", b)


def eval_summary(case, ev):
    s = rj(ev / "summary.json")
    wj(case, "summary.json", {"conditions": s["conditions"],
                              "images": {i: {k: v.get(k) for k in ("cond", "group", "angle_dir_ok")}
                                         for i, v in s["images"].items()}})


def gate(case, run):
    rd = RUNS / run
    s0 = rj(rd / "eval" / "stage0.json")
    gs = rj(rd / "eval" / "gate_scores.json")
    wj(case, "gate.json", {
        "run": run,
        "frame_left_sign": s0["yaw_calibration"]["frame_left_yaw_sign"],
        "ref_yaw": {r: v["yaw"] for r, v in s0["references"].items() if "yaw" in v},
        "min_age": s0["age_min"]["measured"],
        "images": {i: {"input": {k: v[k] for k in GATE_INPUT if k in v},
                       "output": {k: v[k] for k in GATE_OUTPUT if k in v}} for i, v in gs.items()}})
    for y in ("luna.yaml", "pipeline.yaml"):   # 該 run 的設定快照（當時實際使用）
        shutil.copyfile(rd / y, OUT / case / y)


def main():
    if not ROOT.exists():
        sys.exit("找不到 L:\\LumenData")
    gate("gate_v0", "20261021_v0full001")
    gate("gate_v01", "20261026_v01full001")

    ev = RUNS / "20261021_v0full001" / "eval" / "v0eval"
    eval_summary("eval_v0", ev)
    blind_summary("eval_v0", ev)
    shutil.copyfile(ev / "decision.json", OUT / "eval_v0" / "decision.json")

    ev = RUNS / "20261026_v01full001" / "eval" / "pilot_eval"
    eval_summary("eval_v01", ev)
    blind_summary("eval_v01", ev)
    blind_raw("eval_v01", ev)
    shutil.copyfile(ev / "decision.json", OUT / "eval_v01" / "decision.json")

    ev = RUNS / "20261026_v01full001" / "eval" / "age2x2"
    blind_summary("age2x2", ev)
    blind_raw("age2x2", ev)
    shutil.copyfile(ev / "decision.json", OUT / "age2x2" / "decision.json")

    ev = ROOT / "experiments" / "m6_base" / "20261108_run002" / "eval"
    blind_summary("m6_run002", ev)
    blind_raw("m6_run002", ev)
    shutil.copyfile(ev / "decision.json", OUT / "m6_run002" / "decision.json")

    ev = RUNS / "20261115_v02full001" / "eval" / "v02eval"
    blind_summary("v02", ev, image_fields=("version", "generator", "label", "old", "cond", "group"))
    blind_raw("v02", ev)
    shutil.copyfile(ev / "decision.json", OUT / "v02" / "decision.json")
    # v0.2 第 2 場的成對比較（審核 App 重放驗收用，issue #4）
    pk = rj(ev / "pairwise" / "key.json")
    wj("v02", "pairwise_key.json", {"images": [{k: im[k] for k in ("idx", "blind_id")} for im in pk["images"]],
                                    "sequence": pk["sequence"]})
    wj("v02", "pairwise_answers.json", {n: {k: a.get(k) for k in ("choice", "ms", "answered_at")}
                                        for n, a in rj(ev / "pairwise" / "page" / "results.json")["answers"].items()})
    pa = rj(ev / "pairwise" / "analysis.json")
    wj("v02", "pairwise_analysis.json", {k: pa[k] for k in ("n_pairs", "n_orig", "tie_rate_originals")})

    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.suffix in (".json", ".yaml"))
    print(f"fixtures：{total / 1024:.0f} KB")


if __name__ == "__main__":
    main()
