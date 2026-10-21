"""階段 0：參考臉準備（qc 環境，CPU）。canonical 已在 M1b 經 Jacky 確認（人工檢查點 1），本階段不生成。

- 驗證設定、建立 run 資料夾、寫快照與 git_commit.txt（--seed：本 run 的抽樣種子，寫進快照；未指定用預設值）
- 新 run 的資料夾日期必須是本地日期（YYYYMMDD_…）
- 檢查參考圖（Ref1、Ref2、canonical、衍生的 ref1_flip）存在且唯讀，記錄 SHA-256、yaw／pitch、估計年齡；
  衍生檔另檢查 SHA-256 與 derived.json 相同、來源仍是目前的原圖、朝向與來源相反（規則 4 例外）
- 年齡下限：Ref1、Ref2 估計年齡較低者；與 luna.yaml 的 expected_min_age 不同就停止回報（不自動改用）
- 身份錨點：Ref1、Ref2 特徵向量平均 → eval\\anchor.npy（另存各參考圖向量 eval\\ref_embeddings.npz）
- 摘要：eval\\stage0.json

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s0_reference.py --run 20261021_smoke001
"""
import argparse
import os
from datetime import datetime
import stat
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (add_common_args, all_references, load, mark_done, read_json, ref_path, run_dir, sha256,  # noqa: E402
                    snapshot, write_json)
from scoring import FaceScorer  # noqa: E402


def angle_class_of(yaw, pipe):
    """參考圖的角度類別（依 angle_targets 的範圍；不在任何範圍時為 None）。"""
    for cls in ("front", "three_quarter", "profile"):
        lo, hi = pipe["scoring"]["angle_targets"][cls]["yaw_abs"]
        if lo <= abs(yaw) <= hi:
            return cls
    return None


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seed", type=int, help="本 run 的抽樣種子（預設 luna.yaml 的 shot_plan.seed）")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    today = datetime.now().strftime("%Y%m%d")
    if not (rd / "git_commit.txt").exists() and not args.run.startswith(today + "_"):
        sys.exit(f"新 run 的資料夾日期必須是本地日期 {today}：{args.run}")
    snapshot(rd, args.character, args.seed)

    refs = char["references"]
    names = all_references(char)
    scorer = FaceScorer(char, pipe)
    out = {"run": str(rd), "references": {}, "problems": []}
    for r in names:
        p = ref_path(char, r)
        read_only = not bool(os.stat(p).st_mode & stat.S_IWRITE)
        m = scorer.refs[r]["metrics"]
        role = ("derived" if r in refs.get("derived", []) else
                "generation" if r in refs["generation_references"] else
                "generation_by_facing" if r != refs["canonical"] else "canonical")
        out["references"][r] = {"path": str(p), "sha256": sha256(p), "read_only": read_only, "yaw": m["yaw"],
                                "pitch": m["pitch"], "est_age": m["age"], "det_score": m["det_score"], "bbox": m["bbox"],
                                "angle_class": angle_class_of(m["yaw"], pipe),
                                "facing": scorer.facing_of(m["yaw"]) if abs(m["yaw"]) >= 5 else None, "role": role}
        if not read_only:
            out["problems"].append(f"{r} 不是唯讀")
    # 衍生檔（規則 4 例外）：SHA-256 與 derived.json 相同、來源仍是目前的原圖；朝向與來源相反
    record = read_json(Path(refs["derived_record"]), {}) if refs.get("derived") else {}
    for d in refs.get("derived", []):
        rec = record.get(d)
        if not rec:
            out["problems"].append(f"{refs['derived_record']} 沒有 {d} 的紀錄")
            continue
        src = Path(rec["source"])
        checks = {"output_sha256": rec["output_sha256"] == out["references"][d]["sha256"],
                  "source_sha256": src.exists() and rec["source_sha256"] == sha256(src),
                  "yaw_sign_flipped": float(np.sign(out["references"][d]["yaw"])) ==
                  -float(np.sign(scorer.refs[src.name]["metrics"]["yaw"])) if src.name in scorer.refs else False}
        out["references"][d].update({"source": str(src), "derived_checks": checks})
        for k, ok in checks.items():
            if not ok:
                out["problems"].append(f"{d} 檢查未通過：{k}")
    sims = {f"{a}~{b}": round(float(scorer.refs[a]["emb"] @ scorer.refs[b]["emb"]), 4)
            for i, a in enumerate(names) for b in names[i + 1:]}
    out["similarities"] = sims
    out["yaw_calibration"] = {"frame_left_yaw_sign": scorer.frame_left_sign, "reliable": scorer.calib_reliable,
                              "primary_flipped_yaw": scorer.flip_metrics["yaw"]}
    if not scorer.calib_reliable:
        out["problems"].append("yaw 方向校正不可靠")

    age = char["thresholds"]["age"]
    min_age = min(scorer.refs[r]["metrics"]["age"] for r in age["reference_images"])
    out["age_min"] = {"measured": min_age, "expected": age["expected_min_age"], "method": age["method"],
                      "status": age["status"]}
    if min_age != age["expected_min_age"]:
        out["problems"].append(f"年齡下限實測 {min_age} 與設定 {age['expected_min_age']} 不同")

    np.save(rd / "eval" / "anchor.npy", scorer.anchor)
    np.savez(rd / "eval" / "ref_embeddings.npz", **{r.replace(".", "_"): v["emb"] for r, v in scorer.refs.items()})
    out["anchor"] = {"members": char["identity_anchor"]["members"], "file": str(rd / "eval" / "anchor.npy"),
                     "sim_to_members": {r: round(float(scorer.anchor @ scorer.refs[r]["emb"]), 4)
                                        for r in char["identity_anchor"]["members"]}}

    for r, v in out["references"].items():
        print(f"{r:14s} 唯讀={v['read_only']} yaw={v['yaw']} pitch={v['pitch']} 年齡={v['est_age']} "
              f"類別={v['angle_class']} 方向={v['facing']} sha256={v['sha256'][:12]}…")
    print(f"相似度：{sims}")
    print(f"年齡下限：實測 {min_age}（設定 {age['expected_min_age']}）")
    if out["problems"]:
        write_json(rd / "eval" / "stage0.json", out)
        sys.exit("階段 0 有問題，停止：\n  " + "\n  ".join(out["problems"]))
    mark_done(rd, "stage0", out)
    print(f"階段 0 完成：{rd / 'eval' / 'stage0.json'}")


if __name__ == "__main__":
    main()
