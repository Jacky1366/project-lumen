"""資料集合併（qc 環境；Jacky 2026-10-31，v0.1：v0.1 整理後的圖＋v0 資料集的指定圖）。設定 configs\\v01_dataset\\merge.yaml。

    apply ：先全部檢查（v0.1 的 blind_cleanup 已套用、dataset\\ 與設定的 ids 相同、來源存在、目標檔名不存在、
            來源圖在其 run 的整理結果中且盲測標記符合 require_label），通過才動檔案：
            v0.1 的 dataset\\<id>.png/.txt → <prefix>_<id>（同資料夾改名）；
            來源 run 的 dataset\\<id>.png/.txt 複製為 <來源 prefix>_<id>（來源 run 唯讀）；
            manifest.csv 加入來源的列（image_id = <來源 prefix>_<id>）；紀錄 eval\\dataset_merge.json（每個檔案的 SHA-256）
    check ：dataset\\ 的圖與標註數 = expect.total、檔名與設定一致、每個檔案的 SHA-256 與紀錄相同、
            來源 run 的檔案仍與紀錄相同（未被修改）、照抄（pose_copy）張數 = expect.copies；不符 exit 1

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\dataset_merge.py apply
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DIR, load, now_iso, read_json, read_manifest, run_dir, sha256, write_json,  # noqa: E402
                    write_manifest)

CONFIG = APP_DIR / "configs" / "v01_dataset" / "merge.yaml"
EXTS = (".png", ".txt")


def src_dir(pipe, cfg, name):
    """來源 run（唯讀）：不用 common.run_dir（它會建立子資料夾）。"""
    d = Path(pipe["paths"]["characters_dir"]) / cfg["character"] / "runs" / name
    if not (d / "dataset").is_dir():
        sys.exit(f"來源 run 不存在：{d}")
    return d


def plan(cfg, pipe):
    """→ [(新檔名 stem, 來源 run 資料夾, 原編號, 是否為本 run, gate 紀錄, 盲測紀錄)]"""
    rd = run_dir(pipe, cfg["character"], cfg["run"])
    out = []
    store = read_json(rd / "eval" / "gate_scores.json", {})
    blind = read_json(rd / "eval" / "blind_summary.json", {}).get("images", {})
    for i in cfg["ids"]:
        out.append((f"{cfg['prefix']}_{i}", rd, i, True, store[i], blind.get(i, {})))
    for src in cfg["sources"]:
        sd = src_dir(pipe, cfg, src["run"])
        ss = read_json(sd / "eval" / "gate_scores.json", {})
        sb = read_json(sd / "eval" / "blind_summary.json", {}).get("images", {})
        for i in src["ids"]:
            out.append((f"{src['prefix']}_{i}", sd, i, False, ss[i], sb.get(i, {})))
    return rd, out


def do_apply(cfg, pipe):
    rd, items = plan(cfg, pipe)
    ds = rd / "dataset"
    if (rd / "eval" / "dataset_merge.json").exists():
        sys.exit("eval\\dataset_merge.json 已存在：已合併過，停止")
    dc = read_json(rd / "eval" / "dataset_cleanup.json", None)
    if not dc or not dc.get("applied_at"):
        sys.exit("v0.1 尚未套用 blind_cleanup（eval\\dataset_cleanup.json 沒有 applied_at）")
    if sorted(dc["final"]["images"]) != sorted(cfg["ids"]):
        sys.exit(f"blind_cleanup 的 final 與設定的 ids 不同：多 {sorted(set(dc['final']['images']) - set(cfg['ids']))}、"
                 f"少 {sorted(set(cfg['ids']) - set(dc['final']['images']))}")
    for ext in EXTS:
        if sorted(p.stem for p in ds.glob(f"*{ext}")) != sorted(cfg["ids"]):
            sys.exit(f"dataset\\ 的 {ext} 與設定的 ids 不同")
    names = [n for n, *_ in items]
    if len(set(names)) != len(names) or len(names) != cfg["expect"]["total"]:
        sys.exit(f"新檔名重複或總數不是 {cfg['expect']['total']}：{len(names)}")
    for src in cfg["sources"]:
        sd = src_dir(pipe, cfg, src["run"])
        sdc = read_json(sd / "eval" / "dataset_cleanup.json", {})
        sb = read_json(sd / "eval" / "blind_summary.json", {}).get("images", {})
        for i in src["ids"]:
            if i not in (sdc.get("final") or {}).get("images", []):
                sys.exit(f"{src['run']} {i} 不在該 run 整理後的資料集")
            if src.get("require_label") and sb.get(i, {}).get("label") != src["require_label"]:
                sys.exit(f"{src['run']} {i} 盲測標記不是 {src['require_label']}（{sb.get(i, {}).get('label')}）")
    for n, sdir, i, own, *_ in items:
        for ext in EXTS:
            if not (sdir / "dataset" / f"{i}{ext}").exists():
                sys.exit(f"缺少來源 {sdir / 'dataset' / f'{i}{ext}'}")
            if (ds / f"{n}{ext}").exists():
                sys.exit(f"目標已存在：{ds / f'{n}{ext}'}（不覆蓋）")
    src_rows = {}
    for src in cfg["sources"]:
        sd = src_dir(pipe, cfg, src["run"])
        rows = {r["image_id"]: r for r in read_manifest(sd)}
        for i in src["ids"]:
            if i not in rows:
                sys.exit(f"{src['run']} 的 manifest 沒有 {i}")
            src_rows[f"{src['prefix']}_{i}"] = {**rows[i], "image_id": f"{src['prefix']}_{i}", "status": "selected",
                                                "reject_reason": ""}
    manifest = read_manifest(rd)
    if any(r["image_id"] in src_rows for r in manifest):
        sys.exit("manifest 已有合併的列")

    files = {}
    for n, sdir, i, own, g, b in items:
        rec = {"source_run": sdir.name, "source_id": i, "angle": g["angle"], "group": g["group"],
               "blind_label": b.get("label"), "blind_note": b.get("note"), "similarity": g["similarity"],
               "est_age": (g.get("face") or {}).get("age"), "pose_copy": g.get("pose_copy") or [],
               "mode": "rename" if own else "copy", "files": {}}
        for ext in EXTS:
            s, d = sdir / "dataset" / f"{i}{ext}", ds / f"{n}{ext}"
            h = sha256(s)
            if own:
                s.rename(d)
            else:
                shutil.copyfile(s, d)
            if sha256(d) != h:
                sys.exit(f"{d} 的 SHA-256 與來源不同")
            rec["files"][ext] = {"source": str(s), "file": str(d), "sha256": h}
        files[n] = rec
    write_manifest(rd, manifest + [src_rows[n] for n in sorted(src_rows)])
    write_json(rd / "eval" / "dataset_merge.json", {
        "merged_at": now_iso(), "config": str(CONFIG.relative_to(APP_DIR)), "settings": cfg, "total": len(files),
        "by_angle": {a: sum(f["angle"] == a for f in files.values()) for a in sorted({f["angle"] for f in files.values()})},
        "by_source": {r: sum(f["source_run"] == r for f in files.values()) for r in sorted({f["source_run"] for f in files.values()})},
        "copies": sorted(n for n, f in files.items() if f["pose_copy"]), "files": files})
    print(f"合併完成：{len(files)} 張 → {ds}")


def do_check(cfg, pipe):
    rd, items = plan(cfg, pipe)
    ds = rd / "dataset"
    rec = read_json(rd / "eval" / "dataset_merge.json", None)
    if not rec:
        sys.exit("缺少 eval\\dataset_merge.json")
    want = sorted(n for n, *_ in items)
    probs = []
    for ext in EXTS:
        got = sorted(p.stem for p in ds.glob(f"*{ext}"))
        if len(got) != cfg["expect"]["total"]:
            probs.append(f"{ext} 有 {len(got)} 個，應為 {cfg['expect']['total']}")
        if got != want:
            probs.append(f"{ext} 檔名與設定不同：多 {sorted(set(got) - set(want))}、少 {sorted(set(want) - set(got))}")
    if sorted(rec["files"]) != want:
        probs.append("dataset_merge.json 的檔名與設定不同")
    bad_sha, src_changed = [], []
    for n, f in rec["files"].items():
        for ext, x in f["files"].items():
            if not Path(x["file"]).exists() or sha256(x["file"]) != x["sha256"]:
                bad_sha.append(f"{n}{ext}")
            if f["mode"] == "copy" and sha256(x["source"]) != x["sha256"]:
                src_changed.append(x["source"])
    if bad_sha:
        probs.append(f"SHA-256 不符：{bad_sha}")
    if src_changed:
        probs.append(f"來源 run 的檔案被修改：{src_changed}")
    copies = sorted(n for n, f in rec["files"].items() if f["pose_copy"])
    if len(copies) != cfg["expect"]["copies"]:
        probs.append(f"照抄 {len(copies)} 張，應為 {cfg['expect']['copies']}：{copies}")
    names = {r["image_id"] for r in read_manifest(rd)}
    missing = [n for n, f in rec["files"].items() if f["mode"] == "copy" and n not in names]
    if missing:
        probs.append(f"manifest 缺少 {missing}")
    print(json.dumps({"total": rec["total"], "by_angle": rec["by_angle"], "by_source": rec["by_source"],
                      "copies": copies, "png": len(list(ds.glob("*.png"))), "txt": len(list(ds.glob("*.txt"))),
                      "sha256_checked": sum(len(f["files"]) for f in rec["files"].values()), "problems": probs},
                     ensure_ascii=False, indent=1))
    if probs:
        sys.exit(1)
    print("檢查通過")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["apply", "check"])
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    _, pipe = load(cfg["character"])
    {"apply": do_apply, "check": do_check}[args.mode](cfg, pipe)


if __name__ == "__main__":
    main()
