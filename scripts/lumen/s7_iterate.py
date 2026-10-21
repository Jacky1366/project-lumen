"""階段 7：自動迭代的判斷（qc 環境，CPU）。M2 冒煙只做判斷，不跑第二輪（Jacky 決定 8）。

輸入：eval\\stage3.json（配額）、eval\\stage6.json（評估圖分數）
- 最弱的組別：配額缺額比例最高的組
- 最弱的角度：掛 LoRA 的評估圖中，相似度減門檻最低的角度類別（角度不符也列出）
- 建議補幾張：各組缺額＋最弱角度另加 pipeline.yaml iteration.weak_angle_extra[規模] 張
- 是否停止：全部評估圖通過身份門檻與角度、死背率為 0 → 達標；達到 luna.yaml max_iterations → 停止；
  否則建議回到階段 2 補資料（M2 不執行）
輸出：eval\\iterate.json（＝ eval\\stage7.json 摘要）

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s7_iterate.py --run 20261020_smoke002
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_common_args, load, mark_done, now_iso, read_json, require_done, run_dir, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--iteration", type=int, default=1, help="目前是第幾輪（M2 冒煙為 1）")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    require_done(rd, "stage6")
    s3, s6 = read_json(rd / "eval" / "stage3.json", {}), read_json(rd / "eval" / "stage6.json", {})

    quota = s3["quota"]
    group_gap = {g: round(v["missing"] / v["target"], 3) for g, v in quota.items() if v["target"]}
    weakest_group = max(group_gap, key=lambda g: (group_gap[g], -list(group_gap).index(g))) if group_gap else None

    lora_rows = [r for r in s6["images"].values() if r["with_lora"] and r.get("similarity") is not None]
    margins = {}
    for r in lora_rows:
        cls = r["angle_target"]
        m = round(r["similarity"] - r["identity_threshold"], 4)
        margins[cls] = min(margins.get(cls, m), m)
    weakest_angle = min(margins, key=margins.get) if margins else None
    all_pass = bool(lora_rows) and all(r.get("identity_pass") and r.get("angle_ok") for r in lora_rows)
    memo = s6.get("memorization_rate")

    extra = pipe["iteration"]["weak_angle_extra"][args.scale]
    refill = {g: v["missing"] for g, v in quota.items() if v["missing"]}
    max_iter = char["max_iterations"]
    if all_pass and not memo:
        decision, reason = "stop_target_met", "全部評估圖通過身份門檻與角度，死背率 0"
    elif args.iteration >= max_iter:
        decision, reason = "stop_max_iterations", f"已達迭代上限 {max_iter} 輪"
    else:
        decision, reason = "continue", "評估圖未全部達標；建議補資料後再訓練下一版"
    out = {"decided_at": now_iso(), "iteration": args.iteration, "max_iterations": max_iter,
           "group_missing_ratio": group_gap, "weakest_group": weakest_group,
           "angle_margin_vs_threshold": margins, "weakest_angle": weakest_angle,
           "angle_ok": {r["image_id"]: r.get("angle_ok") for r in lora_rows},
           "memorization_rate": memo, "similarity_delta_lora_minus_base": s6.get("similarity_delta_lora_minus_base"),
           "suggested_refill": {"by_group": refill, "weak_angle": weakest_angle, "weak_angle_extra": extra},
           "decision": decision, "reason": reason, "executed": False,
           "note": "M2 冒煙只做判斷，不跑第二輪；M2 不判斷 LoRA 品質"}
    write_json(rd / "eval" / "iterate.json", out)
    mark_done(rd, "stage7", out)
    print(f"最弱組別 {weakest_group}（缺額比例 {group_gap}）；最弱角度 {weakest_angle}（{margins}）")
    print(f"建議補圖 {refill}＋{weakest_angle} 另加 {extra} 張；判斷：{decision}（{reason}）；未執行第二輪")


if __name__ == "__main__":
    main()
