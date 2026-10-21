"""階段 1：拍攝計畫（qc 環境，CPU）。依 luna.yaml 抽樣產生拍攝清單（不做全排列）。

- 各組張數：scales.<規模>（full = quotas × dataset_size，最大餘數法，同餘數依 rounding_priority）
- 每層在該組可用的值中「打亂後輪流取用」，數量大致平均；profile、over shoulder 的方向平均分配
- 場景先抽；光線從 lighting_by_scene 該場景可用的值輪流取用；服裝從該場景清單中選目前用得最少的一件（全 run 統計）
- 隨機數由本 run 的抽樣種子決定（快照的 shot_plan.seed）；每張的生成 seed = shot_plan.seed × 1000 + 項目序號
- 生成指令：configs\\pipeline\\instruction_templates.yaml 的模板＋固定特徵（禁止服裝只靠清單排除，不寫否定描述）
- 輸出：plan\\shot_list.json、plan\\shot_list.csv；摘要 eval\\stage1.json
- --refill：品質關卡後配額未滿的組，補抽新的拍攝項目（第 N 輪），附加到清單

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s1_plan.py --run 20261021_smoke001 --scale smoke
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (add_common_args, load, mark_done, read_json, require_done, run_dir, run_seed,  # noqa: E402
                    templates, write_json)

LAYERS = ("angle", "framing", "expression", "makeup", "scene", "lighting")
DRAWN = ("angle", "framing", "expression", "makeup", "scene")  # 光線依場景另外抽
DIRECTIONAL = ("profile", "over shoulder")  # 方向另外平均分配
FIXED_FACING = {"three-quarter left": "frame-left", "three-quarter right": "frame-right"}


class Cycler:
    """打亂後輪流取用；用完一輪再重新打亂，讓每個值出現的次數大致平均。"""

    def __init__(self, values, rng):
        self.values, self.rng, self.pool = list(values), rng, []

    def next(self):
        if not self.pool:
            self.pool = self.values[:]
            self.rng.shuffle(self.pool)
        return self.pool.pop()


def group_counts(char, scale):
    sc = char["scales"][scale]
    if sc != "from_quotas":
        return dict(sc)
    n = char["dataset_size"]
    raw = {g: q * n for g, q in char["quotas"].items()}
    out = {g: int(v) for g, v in raw.items()}
    prio = char.get("rounding_priority", list(raw))
    rest = sorted(raw, key=lambda g: (-(raw[g] - int(raw[g])), prio.index(g)))
    for g in rest[: n - sum(out.values())]:
        out[g] += 1
    return out


def build_instruction(shot, char, tpl):
    ph = tpl["instruction_phrases"]
    return tpl["instruction"].format(
        framing=ph["framing"][shot["framing"]],
        angle=ph["angle"][shot["angle"]].format(facing=shot["facing"]),
        outfit=shot["outfit"], expression=ph["expression"][shot["expression"]], makeup=shot["makeup"],
        scene=ph["scene"][shot["scene"]], lighting=ph["lighting"][shot["lighting"]],
        fixed_traits=", ".join(char["fixed_traits"]["text"]))


def sample(char, tpl, counts, rng, start_index, outfit_used, round_no):
    layers = char["variable_layers"]
    shots = []
    idx = start_index
    for g, n in counts.items():
        spec = char["groups"][g]
        cyc = {layer: Cycler(spec.get(layer, layers[layer]), rng) for layer in DRAWN}
        light = {sc: Cycler(v, rng) for sc, v in char["lighting_by_scene"].items()}
        facing = {a: Cycler(["frame-left", "frame-right"], rng) for a in DIRECTIONAL}
        for _ in range(n):
            idx += 1
            s = {layer: cyc[layer].next() for layer in DRAWN}
            s["lighting"] = light[s["scene"]].next()
            s["facing"] = facing[s["angle"]].next() if s["angle"] in DIRECTIONAL else FIXED_FACING.get(s["angle"])
            options = char["outfit_by_scene"][s["scene"]]
            least = min(outfit_used[o] for o in options)
            s["outfit"] = rng.choice([o for o in options if outfit_used[o] == least])
            outfit_used[s["outfit"]] += 1
            s.update({"shot_item": f"{g}{idx:03d}", "group": g, "index": idx, "round": round_no,
                      "seed": char["shot_plan"]["seed"] * 1000 + idx})
            s["instruction"] = build_instruction(s, char, tpl)
            shots.append(s)
    return shots


def write_csv(path, shots):
    cols = ["shot_item", "group", "round", "angle", "facing", "framing", "expression", "makeup", "scene",
            "lighting", "outfit", "seed", "instruction"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(shots)


def summarize(char, shots, scale):
    out = {"scale": scale, "seed": char["shot_plan"]["seed"], "shots": len(shots),
           "by_group": dict(Counter(s["group"] for s in shots)),
           "by_round": dict(Counter(s["round"] for s in shots)), "layers": {}}
    for layer in LAYERS + ("facing", "outfit"):
        out["layers"][layer] = dict(Counter(str(s[layer]) for s in shots))
    return out


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--scale", required=True)
    ap.add_argument("--refill", action="store_true", help="依 eval\\stage3.json 補抽配額未滿的組")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    require_done(rd, "stage0")
    char["shot_plan"]["seed"] = run_seed(rd, args.character)
    tpl = templates(pipe)
    plan_path = rd / "plan" / "shot_list.json"
    shots = read_json(plan_path, [])

    if args.refill:
        gate = read_json(rd / "eval" / "stage3.json", None)
        if not gate:
            sys.exit("缺少 eval\\stage3.json；請先執行階段 3")
        missing = {g: v["missing"] for g, v in gate["quota"].items() if v["missing"] > 0}
        round_no = max(s["round"] for s in shots) + 1
        if round_no > pipe["gate"]["max_refill_rounds"]:
            sys.exit(f"已達補圖輪數上限（{pipe['gate']['max_refill_rounds']}）；配額未滿：{missing}")
        if not missing:
            print("配額已滿，不需補圖")
            return
        rng = random.Random(char["shot_plan"]["seed"] * 100 + round_no)
        used = Counter(s["outfit"] for s in shots)
        new = sample(char, tpl, missing, rng, max(s["index"] for s in shots), used, round_no)
        shots += new
        print(f"第 {round_no} 輪補圖：{[s['shot_item'] for s in new]}")
    elif shots:
        print(f"拍攝清單已存在（{len(shots)} 項），不重新抽樣")
    else:
        counts = group_counts(char, args.scale)
        rng = random.Random(char["shot_plan"]["seed"])
        shots = sample(char, tpl, counts, rng, 0, Counter(), 0)

    write_json(plan_path, shots)
    write_csv(rd / "plan" / "shot_list.csv", shots)
    summary = summarize(char, shots, args.scale)
    mark_done(rd, "stage1", summary)
    for s in shots:
        print(f"{s['shot_item']}  {s['angle']}/{s['facing']}  {s['framing']}  {s['scene']}  {s['outfit']}  "
              f"seed={s['seed']}\n    {s['instruction']}")
    print(f"階段 1 完成：{len(shots)} 項 {summary['by_group']}")


if __name__ == "__main__":
    main()
