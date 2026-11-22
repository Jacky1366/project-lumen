"""web_edit_measure：網頁／API 圖片編輯結果的量測（Jacky 2026-11-09；只量測，不評審、不判定）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_measure.py [--groups chatgpt_api seedream_api gemini chatgpt]
每組 × 每張一列，欄位固定（之後加組別直接併入同一張表）→ eval\\measure.csv、measure.json、report.md；
對照圖 → compare\\<group>\\<id>_side.png（全解析度並排）、<id>_zoom2x.png（嘴角到臉頰 2 倍放大並排）。
  - 狀態：成功／被拒絕（<group>\\calls.jsonl 的紀錄）／未提供（沒有檔案）／偵測不到臉
  - 尺寸不同時先對齊回原圖尺寸再算：同長寬比 → 等比例縮放（INTER_AREA）；不同長寬比 → 縮放寬度後以 ECC 仿射對齊（灰階）
  - 臉部以外（背景、頭髮、頸部與衣服）：原圖 106 點的凸包＋眉毛往上 0.35×臉寬（額頭），外擴 0.03×臉寬，取補集
  - 唇色／腮紅／眉毛：各自用「該張圖自己的」106 點取區域，比較 Lab 平均（ΔE76、Δa*、ΔL*）；眉形 = 眉毛點相對兩眼中心的位移
    （以兩眼距離為單位，%）。只列數字，不判定「明顯」與否
規則 11：處理後估計年齡低於 Ref1 估計年齡 → 標示（第 1～2 輪）。
規則 11 硬規則（第 3 輪起，Jacky 2026-11-10）：處理後估計年齡 < Ref1 的 24 歲 → 狀態一律「淘汰（規則 11）」，
  eligible = 否，不進任何後續（對照表、選圖、資料集），不論目視結果；被淘汰的圖只記錄數字，不產生對照圖。
  Ref1 實測年齡必須等於 24，否則停止（不自行改基準）。
第 3 輪另記錄眼睛開合比（106 點，高 ÷ 寬）與頭部角度（yaw／pitch／roll），原圖與處理後各一組，之後選資料集用。
    python -X utf8 scripts\\lumen\\web_edit_measure.py --run 20261110_run001 [--groups seedream_api chatgpt_api]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, now_iso, write_json  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

BASE = Path(r"L:\LumenData\experiments\web_edit_test")
RUN = BASE / "20261109_run001"
IDS = ["a2_D_N04orig_s1", "a2_B_N02orig_s1", "r2_cu_s5", "r2_ms_s6", "a2_D_E01orig_s1"]
HARD_RULE11_RUNS = {"20261110_run001"}     # 規則 11 硬規則適用的 run
RULE11_MIN_AGE = 24                        # Ref1 估計年齡（CLAUDE.md 第 10 節）；實測不同就停止
PROMPTS = {
    "20261109_run001": "Remove the smile lines around her mouth. Make her look about 5 years younger. Keep her the same person.",
    "20261110_run001": ("Remove the smile lines around her mouth. Keep her natural skin texture, freckles and pores. "
                        "Keep the same smile and the same face."),
}
LEFT_EYE, RIGHT_EYE = list(range(33, 43)), list(range(87, 97))
EXTRA_FIELDS = ["eligible", "eye_ratio_left_before", "eye_ratio_right_before", "eye_ratio_left_after",
                "eye_ratio_right_after", "yaw_before", "pitch_before", "roll_before", "yaw_after", "pitch_after", "roll_after"]
GROUPS = {
    "chatgpt_api": "ChatGPT API（gpt-image-2-2026-04-21，high）",
    "seedream_api": "Seedream API（WaveSpeed seedream-v5.5/edit，2k）",
    "gemini": "Gemini（網頁版，Jacky 手動）",
    "chatgpt": "ChatGPT（網頁版，Jacky 手動）",
}
EXTS = (".png", ".jpg", ".jpeg", ".webp")
BROWS = list(range(43, 52)) + list(range(97, 106))
LIPS = list(range(52, 72))
FIELDS = ["group", "image_id", "status", "detail", "output_size", "align", "coverage", "sim_before", "sim_after", "sim_change",
          "age_before", "age_after", "age_change", "rule11_below_ref1", "outside_face_mean_absdiff",
          "outside_face_changed_frac", "face_mean_absdiff", "lip_dE", "lip_da", "lip_dL", "blush_dE_left",
          "blush_dE_right", "blush_da_mean", "brow_dL", "brow_shape_shift_pct", "side_png", "zoom_png"]


def find_output(group, i):
    for e in EXTS:
        p = RUN / group / f"{i}{e}"
        if p.exists():
            return p
    return None


def call_record(group, i):
    p = RUN / group / "calls.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = [r for r in recs if r["id"] == i]
    return recs[-1] if recs else None


def align(out, orig):
    """回傳 (對齊後的圖, 說明, valid)；valid = 輸出圖實際覆蓋到的原圖像素（對齊後的黑邊不算）。"""
    h, w = orig.shape[:2]
    oh, ow = out.shape[:2]
    full = np.ones((h, w), bool)
    if (oh, ow) == (h, w):
        return out, "無（尺寸相同）", full
    if abs(ow / oh - w / h) < 0.01:
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA), f"等比例縮放 {ow}×{oh} → {w}×{h}（INTER_AREA）", full
    s = w / ow
    tmp = cv2.resize(out, (w, int(round(oh * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros_like(orig)
    cover = np.zeros((h, w), np.uint8)
    hh = min(h, tmp.shape[0])
    canvas[:hh] = tmp[:hh]
    cover[:hh] = 255
    g0 = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(g0, g1, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return None, f"無法對齊（{ow}×{oh}，長寬比不同，ECC 失敗）", None
    al = cv2.warpAffine(canvas, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(cover, warp, (w, h), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # 邊緣插值像素不算
    a = warp[:, :2]
    return al, (f"縮放寬度 {ow}×{oh} → {w}×{tmp.shape[0]}，再以 ECC 仿射對齊"
                f"（縮放 {np.sqrt(abs(np.linalg.det(a))):.3f}、位移 {warp[0, 2]:+.1f}, {warp[1, 2]:+.1f} px）"), valid


def face_region(shape, lm):
    fw = float(lm[:33, 0].max() - lm[:33, 0].min())
    pts = np.vstack([lm, lm[BROWS] - np.array([0, 0.35 * fw])]).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(pts), 255)
    k = max(1, int(0.03 * fw))
    return cv2.dilate(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0, fw


def lab_mean(img, mask):
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return lab[mask].mean(0) if mask.any() else None


def poly_mask(shape, pts):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(pts.astype(np.int32)), 255)
    return m > 0


def cheek_masks(shape, lm, fw):
    r = int(0.08 * fw)
    out = []
    for a, b in ((12, 76), (27, 82)):
        c = ((lm[a] + lm[b]) / 2).astype(int)
        m = np.zeros(shape[:2], np.uint8)
        cv2.circle(m, tuple(int(v) for v in c), r, 255, -1)
        out.append(m > 0)
    return out


def brows_mask(shape, lm):
    return poly_mask(shape, lm[43:52]) | poly_mask(shape, lm[97:106])


def brow_shape(lm):
    le, re_ = lm[33:43].mean(0), lm[87:97].mean(0)
    io = np.linalg.norm(re_ - le)
    return (lm[BROWS] - (le + re_) / 2) / io


def label(im, txt):
    cv2.putText(im, txt, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
    cv2.putText(im, txt, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return im


def de(a, b):
    return round(float(np.linalg.norm(a - b)), 2)


def eye_ratio(lm, idx):
    p = lm[idx]
    w = p[:, 0].max() - p[:, 0].min()
    return round(float((p[:, 1].max() - p[:, 1].min()) / w), 3) if w > 0 else ""


def main():
    global RUN, IDS, FIELDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(PROMPTS), default="20261109_run001")
    ap.add_argument("--groups", nargs="+", default=None)
    args = ap.parse_args()
    RUN = BASE / args.run
    hard = args.run in HARD_RULE11_RUNS
    if hard:
        IDS = [x["id"] for x in json.loads((RUN / "input" / "inputs.json").read_text(encoding="utf-8"))["items"]]
        FIELDS = FIELDS + EXTRA_FIELDS
        groups = args.groups or ["seedream_api", "chatgpt_api"]
    else:
        groups = args.groups or list(GROUPS)
    from scoring import FaceScorer
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    ref_age = sc.refs[primary]["metrics"]["age"]
    if hard and ref_age != RULE11_MIN_AGE:
        sys.exit(f"Ref1 實測估計年齡 {ref_age} ≠ {RULE11_MIN_AGE}：規則 11 基準不符，停止（不自行改基準）")
    pad = lambda im: np.pad(im, ((4, 4), (4, 4), (0, 0)), constant_values=255)  # noqa: E731
    base = {}
    for i in IDS:
        p = RUN / "original" / f"{i}.png"
        img = read_image(p)
        f = main_face(sc.app.get(img))
        s = sc.score(str(p))
        base[i] = {"img": img, "lm": f.landmark_2d_106.astype(float), "sim": s["sim"][primary], "age": s["face"]["age"],
                   "pose": [s["face"][k] for k in ("yaw", "pitch", "roll")]}
    rows = []
    for g in groups:
        (RUN / "compare" / g).mkdir(parents=True, exist_ok=True)
        for i in IDS:
            row = {k: "" for k in FIELDS}
            row.update({"group": g, "image_id": i, "sim_before": base[i]["sim"], "age_before": base[i]["age"]})
            if hard:
                lm0 = base[i]["lm"]
                row.update({"eligible": "否", "eye_ratio_left_before": eye_ratio(lm0, LEFT_EYE),
                            "eye_ratio_right_before": eye_ratio(lm0, RIGHT_EYE)})
                row.update(dict(zip(("yaw_before", "pitch_before", "roll_before"), base[i]["pose"])))
            rec, p = call_record(g, i), find_output(g, i)
            if rec and rec.get("status") != "ok":
                e = rec.get("error") or {}
                md = e.get("moderation_details") or {} if isinstance(e, dict) else {}
                row["status"] = "被拒絕" if rec["status"] == "rejected" else "技術失敗"
                rid = (e.get("message", "").split("request ID ")[-1].split(" ")[0].rstrip(".") if isinstance(e, dict) else "")
                row["detail"] = (f"{e.get('code')}；stage {md.get('moderation_stage')}；{md.get('categories')}；{rid}"
                                 if isinstance(e, dict) else str(e))
                rows.append(row)
                continue
            if p is None:
                row["status"] = "未提供"
                rows.append(row)
                continue
            orig, lm0 = base[i]["img"], base[i]["lm"]
            out = read_image(p)
            row["output_size"] = f"{out.shape[1]}×{out.shape[0]}"
            al, how, valid = align(out, orig)
            row["align"] = how
            row["coverage"] = round(float(valid.mean()), 4) if valid is not None else ""
            if al is None:
                row["status"] = "無法對齊"
                rows.append(row)
                continue
            tmp = RUN / "compare" / g / f"_{i}_aligned.png"
            cv2.imwrite(str(tmp), al)
            s = sc.score(str(tmp))
            f1 = main_face(sc.app.get(al))
            if not s["face"] or f1 is None:
                row["status"] = "偵測不到臉"
                rows.append(row)
                continue
            lm1 = f1.landmark_2d_106.astype(float)
            row["status"] = "成功"
            row["sim_after"] = s["sim"][primary]
            row["sim_change"] = round(row["sim_after"] - row["sim_before"], 4)
            row["age_after"] = s["face"]["age"]
            row["age_change"] = row["age_after"] - row["age_before"]
            row["rule11_below_ref1"] = "低於 Ref1" if row["age_after"] < ref_age else ""
            if hard:
                row.update({"eye_ratio_left_after": eye_ratio(lm1, LEFT_EYE), "eye_ratio_right_after": eye_ratio(lm1, RIGHT_EYE)})
                row.update(dict(zip(("yaw_after", "pitch_after", "roll_after"),
                                    [s["face"][k] for k in ("yaw", "pitch", "roll")])))
                if row["age_after"] < RULE11_MIN_AGE:
                    # 硬規則：一律淘汰、不進任何後續，不產生對照圖（不論目視結果）
                    row["status"] = "淘汰（規則 11）"
                    row["rule11_below_ref1"] = f"淘汰：{row['age_after']} < {RULE11_MIN_AGE}"
                    tmp.unlink(missing_ok=True)
                    rows.append(row)
                    print(g, i, row["status"], row["age_after"], flush=True)
                    continue
                row["eligible"] = "是"
            fr, fw = face_region(orig.shape, lm0)
            d = np.abs(al.astype(np.int16) - orig.astype(np.int16))
            out_m, face_m = ~fr & valid, fr & valid
            row["outside_face_mean_absdiff"] = round(float(d[out_m].mean()), 2)
            row["outside_face_changed_frac"] = round(float((d.sum(2)[out_m] > 30).mean()), 4)
            row["face_mean_absdiff"] = round(float(d[face_m].mean()), 2)
            l0, l1 = lab_mean(orig, poly_mask(orig.shape, lm0[LIPS])), lab_mean(al, poly_mask(al.shape, lm1[LIPS]))
            row.update({"lip_dE": de(l0, l1), "lip_da": round(float(l1[1] - l0[1]), 2), "lip_dL": round(float(l1[0] - l0[0]), 2)})
            c0, c1 = cheek_masks(orig.shape, lm0, fw), cheek_masks(al.shape, lm1, fw)
            m0 = [lab_mean(orig, m) for m in c0]
            m1 = [lab_mean(al, m) for m in c1]
            row.update({"blush_dE_left": de(m0[0], m1[0]), "blush_dE_right": de(m0[1], m1[1]),
                        "blush_da_mean": round(float(np.mean([m1[k][1] - m0[k][1] for k in (0, 1)])), 2)})
            b0, b1 = lab_mean(orig, brows_mask(orig.shape, lm0)), lab_mean(al, brows_mask(al.shape, lm1))
            row["brow_dL"] = round(float(b1[0] - b0[0]), 2)
            row["brow_shape_shift_pct"] = round(float(np.linalg.norm(brow_shape(lm1) - brow_shape(lm0), axis=1).mean() * 100), 2)
            # 對照圖
            sp = RUN / "compare" / g / f"{i}_side.png"
            cv2.imwrite(str(sp), np.hstack([pad(label(orig.copy(), "original")), pad(label(al.copy(), g))]))
            x0, x1 = int(lm0[[10, 11, 12]][:, 0].min()), int(lm0[[26, 27, 28]][:, 0].max())
            y0, y1 = int(lm0[73, 1]), int(lm0[0, 1] + 0.03 * fw)
            y0, y1, x0, x1 = max(0, y0), min(orig.shape[0], y1), max(0, x0), min(orig.shape[1], x1)
            z = lambda im: cv2.resize(im[y0:y1, x0:x1], ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_CUBIC)  # noqa
            zp = RUN / "compare" / g / f"{i}_zoom2x.png"
            cv2.imwrite(str(zp), np.hstack([pad(label(z(orig), "original 2x")), pad(label(z(al), f"{g} 2x"))]))
            row["side_png"], row["zoom_png"] = str(sp), str(zp)
            tmp.unlink(missing_ok=True)
            rows.append(row)
            print(g, i, {k: row[k] for k in ("status", "sim_change", "age_before", "age_after", "outside_face_mean_absdiff")},
                  flush=True)
    (RUN / "eval").mkdir(exist_ok=True)
    with open(RUN / "eval" / "measure.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = {"made_at": now_iso(), "run": args.run, "prompt": PROMPTS[args.run], "ref1_est_age": ref_age, "groups": GROUPS,
            "rule11_hard": hard, "rows": rows}
    if hard:
        meta["rule11_rejected"] = [{"group": r["group"], "image_id": r["image_id"], "age_after": r["age_after"]}
                                   for r in rows if r["status"] == "淘汰（規則 11）"]
        meta["eligible"] = [{"group": r["group"], "image_id": r["image_id"]} for r in rows if r["eligible"] == "是"]
    write_json(RUN / "eval" / "measure.json", meta)
    write_report(rows, ref_age, args.run, hard)


def fmt(v, nd=None, sign=False):
    if v == "" or v is None:
        return "—"
    if nd is not None:
        return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return f"{v:+d}" if sign and isinstance(v, int) else str(v)


def write_report(rows, ref_age, run="20261109_run001", hard=False):
    rej = [r for r in rows if r["status"] == "淘汰（規則 11）"]
    L = [f"# 網頁／API 圖片編輯量測（web_edit_test {run}）", "",
         f"產生時間 {now_iso()}。只量測，不評審、不判定；判定由 Jacky 看圖。Ref1 估計年齡 **{ref_age}**（規則 11 的比較基準）。",
         f"指令（各工具相同）：`{PROMPTS[run]}`", ""]
    if hard:
        L += [f"**規則 11 硬規則**：處理後估計年齡 < {RULE11_MIN_AGE} → 淘汰，不進任何後續（不論目視結果）。"
              f"本輪淘汰 {len(rej)} 張：" + ("、".join(f"{r['group']} {r['image_id']}（{r['age_after']}）" for r in rej) or "無"), ""]
    L += [
         "## 1. 主表", "",
         "| 組別 | 圖 | 狀態 | 輸出解析度 | 對齊 | 覆蓋原圖 | 對 Ref1 前 → 後（變化） | 估計年齡 前 → 後 | 規則 11 | 臉部以外 平均差／變動比例 | 臉部 平均差 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "成功":
            L.append(f"| {r['group']} | {r['image_id']} | **{r['status']}**{('（' + r['detail'] + '）') if r['detail'] else ''} "
                     f"| {r['output_size'] or '—'} | {r['align'] or '—'} | — | {fmt(r['sim_before'], 4)} → — | {r['age_before']} → {r['age_after'] if r['age_after'] != '' else '—'} "
                     f"| {r['rule11_below_ref1'] or '—'} | — | — |")
            continue
        L.append(f"| {r['group']} | {r['image_id']} | 成功 | {r['output_size']} | {r['align']} | {r['coverage']:.1%} | "
                 f"{r['sim_before']:.4f} → {r['sim_after']:.4f}（{r['sim_change']:+.4f}） | {r['age_before']} → {r['age_after']} | "
                 f"{r['rule11_below_ref1'] or '—'} | {r['outside_face_mean_absdiff']:.2f}／{r['outside_face_changed_frac']:.2%} | "
                 f"{r['face_mean_absdiff']:.2f} |")
    L += ["", "## 2. 唇色、腮紅、眉毛（只列數字）", "",
          "| 組別 | 圖 | 唇 ΔE／Δa*／ΔL* | 腮紅 ΔE 左／右、Δa* 平均 | 眉毛 ΔL*、眉形位移（% 兩眼距離） |", "|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "成功":
            L.append(f"| {r['group']} | {r['image_id']} | {r['status']} | — | — |")
            continue
        L.append(f"| {r['group']} | {r['image_id']} | {r['lip_dE']:.2f}／{r['lip_da']:+.2f}／{r['lip_dL']:+.2f} | "
                 f"{r['blush_dE_left']:.2f}／{r['blush_dE_right']:.2f}、{r['blush_da_mean']:+.2f} | "
                 f"{r['brow_dL']:+.2f}、{r['brow_shape_shift_pct']:.2f} |")
    L += ["", "## 3. 欄位說明", "",
          "- 臉部以外 = 背景、頭髮、頸部與衣服（原圖 106 點凸包＋額頭，外擴 0.03×臉寬，取補集）。平均差 = 每像素每通道 |差| 的平均（0～255）；"
          "變動比例 = RGB 差總和 > 30 的像素比例。只算輸出圖實際覆蓋到的範圍（覆蓋原圖 = 對齊後非黑邊的比例；尺寸或比例相同時為 100%）",
          "- ΔE = CIE76（Lab 平均色差）。常見參考：約 2～3 開始可察覺、5 以上明顯；此處只列數字、不判定。Δa* > 0 = 更紅；ΔL* > 0 = 更亮（眉毛 ΔL* > 0 = 變淡）",
          "- 唇、眉、腮紅區域用各自圖片的 106 點；腮紅 = 兩頰圓形區（半徑 0.08×臉寬）",
          "- 對照圖：compare\\<組別>\\<圖>_side.png（全解析度並排）、_zoom2x.png（嘴角到臉頰 2 倍放大並排）"]
    (RUN / "eval" / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
