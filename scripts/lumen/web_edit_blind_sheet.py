"""web_edit_blind_sheet：第 3 輪的盲測對照圖（Jacky 2026-11-10；只讀現有檔案，不呼叫 API，不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_blind_sheet.py --run 20261110_run001
先跑 web_edit_measure.py（規則 11 判定在那裡）。
- 欄名只標「Ref1、原圖、A、B」：每一列的 seedream_api、chatgpt_api 輸出各自隨機指定成 A、B（每列獨立，SystemRandom）
- 隨機對照表 → <run>\\blind_key\\ab_key.json（獨立資料夾，不放在對照圖旁）；已存在就沿用（不重抽），本程式不印出對照內容
- 規則 11 淘汰的輸出不放進對照圖（格子灰底標「規則 11 淘汰」，不顯示圖）；名單 → blind\\rule11_rejected.csv（只寫 A/B，不寫工具）
- 笑臉組與 calm 組分成兩張：blind\\sheet_{full,face}_smile.png、blind\\sheet_{full,face}_calm.png
  （full：整張縮成同高；face：與 web_edit_sheet.py 同一條裁切規則 FACE_RULE）
- 對照圖上只標欄名與「no image_id」，不畫數字
注意：eval\\ 與 compare\\<工具>\\ 是量測腳本的輸出，含工具名稱；盲測時只看 blind\\。
"""
import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, ref_path  # noqa: E402
from web_edit_sheet import EXTS, FACE_SIZE, FULL_H, FACE_RULE, GRAY, assemble, crop_pad, face_box  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

BASE = Path(r"L:\LumenData\experiments\web_edit_test")
TOOLS = ["seedream_api", "chatgpt_api"]
ROLES = {"smile": "笑容明顯", "calm": "calm"}


def find_output(run, group, i):
    for e in EXTS:
        p = run / group / f"{i}{e}"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261110_run001")
    args = ap.parse_args()
    run = BASE / args.run
    items = json.loads((run / "input" / "inputs.json").read_text(encoding="utf-8"))["items"]
    meas = json.loads((run / "eval" / "measure.json").read_text(encoding="utf-8"))
    if not meas.get("rule11_hard"):
        sys.exit("measure.json 不是規則 11 硬規則的量測，停止")
    status = {(r["group"], r["image_id"]): r["status"] for r in meas["rows"]}
    rejected = {(r["group"], r["image_id"]) for r in meas["rule11_rejected"]}

    key_dir, out = run / "blind_key", run / "blind"
    key_dir.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    kp = key_dir / "ab_key.json"
    if kp.exists():
        key = json.loads(kp.read_text(encoding="utf-8"))
    else:
        rng = random.SystemRandom()
        rows = {}
        for it in items:
            t = TOOLS[:]
            rng.shuffle(t)
            rows[it["id"]] = {"A": t[0], "B": t[1]}
        key = {"made_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
               "method": "random.SystemRandom().shuffle，每列獨立", "rows": rows}
        kp.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

    from scoring import FaceScorer
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    ref_file = ref_path(char, char["references"]["primary_reference"])

    def cells(path):
        img = read_image(path)
        f = main_face(sc.app.get(img))
        full = cv2.resize(img, (int(round(img.shape[1] * FULL_H / img.shape[0])), FULL_H), interpolation=cv2.INTER_AREA)
        if f is None:
            return full, (np.full((FACE_SIZE[1], FACE_SIZE[0], 3), GRAY, np.uint8), "偵測不到臉")
        box = face_box(f.landmark_2d_106.astype(float))
        return full, cv2.resize(crop_pad(img, box), FACE_SIZE, interpolation=cv2.INTER_AREA)

    ref_cells = cells(ref_file)
    rej_rows, sheet_rule = [], {"columns": ["Ref1", "原圖", "A", "B"], "full_height": FULL_H, "face_size_wh": FACE_SIZE,
                                "face_rule": FACE_RULE, "groups": {}}
    for tag, role in ROLES.items():
        full_rows, face_rows, ids = [], [], []
        for it in [x for x in items if x["role"] == role]:
            i, lab = it["id"], f"{it['no']}  {it['id']}"
            row_full, row_face = list(ref_cells[:1]), list(ref_cells[1:])
            f0, c0 = cells(run / "original" / f"{i}.png")
            row_full.append(f0)
            row_face.append(c0)
            shown = 0
            for ab in ("A", "B"):
                g = key["rows"][i][ab]
                p = find_output(run, g, i)
                if (g, i) in rejected:
                    note = "規則 11 淘汰"
                    rej_rows.append({"no": it["no"], "image_id": i, "column": ab, "role": role})
                elif p is None or status.get((g, i)) != "成功":
                    note = "無輸出" if p is None else "未通過量測"
                else:
                    note = None
                if note:
                    w = int(round(832 * FULL_H / 1216))
                    row_full.append((np.full((FULL_H, w, 3), GRAY, np.uint8), note))
                    row_face.append((np.full((FACE_SIZE[1], FACE_SIZE[0], 3), GRAY, np.uint8), note))
                    continue
                fa, fc = cells(p)
                row_full.append(fa)
                row_face.append(fc)
                shown += 1
            if shown == 0:      # 兩個輸出都沒有可顯示的圖：這一列不產生對照圖
                continue
            ids.append(i)
            full_rows.append((lab, row_full))
            face_rows.append((lab, row_face))
        fw = []
        for k in range(4):
            ws = [(c[0] if isinstance(c, tuple) else c).shape[1] for _, r in full_rows for c in r[k:k + 1]]
            fw.append(max(ws) if ws else int(round(832 * FULL_H / 1216)))
        full_rows = [(lab, [(cv2.copyMakeBorder(c[0], 0, 0, 0, fw[k] - c[0].shape[1], cv2.BORDER_CONSTANT, value=GRAY), c[1])
                            if isinstance(c, tuple) else c for k, c in enumerate(r)]) for lab, r in full_rows]
        names = sheet_rule["columns"]
        assemble(full_rows, names, [(w, FULL_H) for w in fw], out / f"sheet_full_{tag}.png")
        assemble(face_rows, names, [FACE_SIZE] * 4, out / f"sheet_face_{tag}.png")
        sheet_rule["groups"][tag] = ids
    with open(out / "rule11_rejected.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["no", "image_id", "role", "column"])
        w.writeheader()
        w.writerows(rej_rows)
    (out / "sheet_rule.json").write_text(json.dumps(sheet_rule, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完成：", out, "（對照表另存於 blind_key\\，未印出）")
    print("規則 11 淘汰（A/B 標示）：", [f"{r['no']} {r['image_id']} {r['column']}" for r in rej_rows])


if __name__ == "__main__":
    main()
