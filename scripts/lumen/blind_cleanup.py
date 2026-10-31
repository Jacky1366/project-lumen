"""盲測後的資料集整理（qc 環境；預設只列出，加 --apply 才移動檔案）。

依 eval\\blind_summary.json（blind.py merge）：
- 入選圖判為「不是」→ 移出，原因 blind_no（備註 old 另加 blind_old）；只有備註 old → blind_old
  （old：2026-10-31 起備註含 old 即算，common.note_flags）
- --remove-unsure-angles 列出的角度：入選圖判為「不確定」→ 移出，原因 blind_unsure_<角度>
- --remove-copy：指定的入選照抄圖（pose_copy）→ 移出，原因 copy_quota（照抄上限以最終資料集計算時用；Jacky 2026-10-31）
- --fill：指定的 pending 圖遞補入選（必須是 pending、判為「是」、沒有 old 備註，否則停止）；
  標註用階段 4 的同一套模板（s4_caption.caption_for）
移出的圖：candidates\\<組>\\ 的原圖移到 rejected\\<組>\\，dataset\\ 的複本與標註移到 rejected\\dataset_removed\\
（都不刪除、不覆蓋）；gate_scores.json、manifest.csv 同步更新；紀錄 eval\\dataset_cleanup.json

用法（20261021_v0full001，Jacky 2026-10-22 決定）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\blind_cleanup.py --run 20261021_v0full001 ^
        --remove-unsure-angles front --fill A027 A035 B130 [--apply]
"""
import argparse
import json
import shutil
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from captions import check_caption  # noqa: E402
from common import (add_common_args, load, note_flags, now_iso, read_json, read_manifest, run_dir,  # noqa: E402
                    templates, write_json, write_manifest)
from s4_caption import caption_for  # noqa: E402

def is_old(note):
    """2026-10-31 起：備註含 old 即算 old（common.note_flags）。v0（20261021_v0full001）依當時規則（完全等於 old／a bit old）
    已整理完畢，dataset_cleanup.json 已存在，本程式不會重算。"""
    return note_flags(note)["old"]


def move(src, dst):
    if dst.exists():  # 規則 3：不覆蓋
        sys.exit(f"{dst} 已存在，不移動、不覆蓋；停止")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--remove-unsure-angles", nargs="*", default=[])
    ap.add_argument("--fill", nargs="*", default=[])
    # 照抄上限（Jacky 2026-10-31，v0.1：最終資料集合計的 10%）：指定的入選照抄圖（pose_copy）移出，原因 copy_quota
    ap.add_argument("--remove-copy", nargs="*", default=[])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    if (rd / "eval" / "dataset_cleanup.json").exists():
        sys.exit("eval\\dataset_cleanup.json 已存在：本 run 已整理過，停止")
    store = read_json(rd / "eval" / "gate_scores.json", None)
    blind = read_json(rd / "eval" / "blind_summary.json", None)
    if not store or not blind:
        sys.exit("缺少 gate_scores.json 或 blind_summary.json")
    labels = blind["images"]
    if any(v["label"] not in ("yes", "no", "unsure") for v in labels.values()):
        sys.exit("盲測有未標記的圖")

    remove = {}
    for iid, r in sorted(store.items()):
        if r["status"] != "selected":
            continue
        b = labels[iid]
        why = []
        if b["label"] == "no":
            why.append("blind_no")
        if b["label"] == "unsure" and r["angle"] in args.remove_unsure_angles:
            why.append(f"blind_unsure_{r['angle'].replace(' ', '_')}")
        if is_old(b["note"]):
            why.append("blind_old")
        if why:
            remove[iid] = why
    for iid in args.remove_copy:
        r = store.get(iid)
        if not r or r["status"] != "selected" or not r.get("pose_copy"):
            sys.exit(f"{iid} 不能以 copy_quota 移出：必須是入選的照抄圖（{r and r['status']}、{r and r.get('pose_copy')}）")
        if iid in remove:
            sys.exit(f"{iid} 已因盲測移出（{remove[iid]}），不需要 --remove-copy")
        remove[iid] = ["copy_quota"]
    for iid in args.fill:
        r, b = store.get(iid), labels.get(iid)
        if not r or r["status"] != "pending" or b["label"] != "yes" or is_old(b["note"]):
            sys.exit(f"{iid} 不能遞補：必須是 pending、盲測「是」、沒有 old 備註"
                     f"（{r and r['status']}、{b and b['label']}、{b and b['note']!r}）")

    tpl = templates(pipe)
    shots = {s["shot_item"]: s for s in read_json(rd / "plan" / "shot_list.json", [])}
    fill_caps = {}
    for iid in args.fill:
        text = caption_for(store[iid], shots[iid], char, tpl)
        probs = check_caption(text, char)
        if probs:
            sys.exit(f"{iid} 標註檢查未通過：{probs}")
        fill_caps[iid] = text

    final = sorted([i for i, r in store.items() if r["status"] == "selected" and i not in remove] + list(args.fill))

    def stats(ids):
        ages = [store[i]["face"]["age"] for i in ids]
        lab = [labels[i]["label"] for i in ids]
        n, yes, uns = len(ids), lab.count("yes"), lab.count("unsure")
        return {"n": n, "yes": yes, "unsure": uns, "no": lab.count("no"),
                "yes_rate_all": round(yes / n, 4) if n else None,               # 不確定算「非是」
                "yes_rate_excl_unsure": round(yes / (n - uns), 4) if n - uns else None,   # 不確定不計入分母
                "age_mean": round(st.mean(ages), 1) if ages else None,
                "age_min": min(ages) if ages else None, "age_max": max(ages) if ages else None,
                "images": ids}
    angles = sorted({store[i]["angle"] for i in final} | {store[i]["angle"] for i in remove})
    out = {"run": rd.name, "applied_at": None, "remove_unsure_angles": args.remove_unsure_angles,
           "remove_copy": args.remove_copy,
           "removed": {i: {"angle": store[i]["angle"], "reasons": remove[i], "label": labels[i]["label"],
                           "note": labels[i]["note"]} for i in remove},
           "filled": {i: {"angle": store[i]["angle"], "age": store[i]["face"]["age"], "caption": fill_caps[i]}
                      for i in args.fill},
           "final": stats(final),
           "final_by_angle": {a: stats([i for i in final if store[i]["angle"] == a]) for a in angles}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not args.apply:
        print("（只列出；加 --apply 才套用）")
        return

    for iid, why in remove.items():
        r = store[iid]
        src = Path(r["file"])
        dst = rd / "rejected" / r["group"] / src.name
        move(src, dst)
        for ext in (".png", ".txt"):
            ds = rd / "dataset" / f"{iid}{ext}"
            if ds.exists():
                move(ds, rd / "rejected" / "dataset_removed" / ds.name)
        r.update({"status": "rejected", "reasons": r["reasons"] + why, "file": str(dst)})
    for iid, text in fill_caps.items():
        r = store[iid]
        shutil.copyfile(r["file"], rd / "dataset" / f"{iid}.png")
        (rd / "dataset" / f"{iid}.txt").write_text(text, encoding="utf-8")
        r["status"] = "selected"
        r["filled_from"] = r.pop("pending_reason", "pending")
    write_json(rd / "eval" / "gate_scores.json", store)

    rows = read_manifest(rd)
    for row in rows:
        iid = row["image_id"]
        if iid in remove:
            row["status"] = "rejected"
            row["reject_reason"] = ";".join(store[iid]["reasons"])
        elif iid in fill_caps:
            row["status"] = "selected"
            row["reject_reason"] = ""
    write_manifest(rd, rows)

    on_disk = sorted(p.stem for p in (rd / "dataset").glob("*.png"))
    if on_disk != final or sorted(p.stem for p in (rd / "dataset").glob("*.txt")) != final:
        sys.exit(f"dataset\\ 與整理結果不一致：{on_disk}")
    out["applied_at"] = now_iso()
    write_json(rd / "eval" / "dataset_cleanup.json", out)
    print(f"已套用：移出 {len(remove)}、遞補 {len(fill_caps)}，資料集 {len(final)} 張")


if __name__ == "__main__":
    main()
