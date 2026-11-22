"""web_edit_round3_list：第 3 輪去笑紋測試的候選名單（Jacky 2026-11-10；只讀原圖、不呼叫 API、不修改任何圖）。qc 環境。
    python -X utf8 scripts\\lumen\\web_edit_round3_list.py
→ L:\\LumenData\\experiments\\web_edit_test\\candidates_round3.csv（不覆蓋 candidates_round2.csv）
選圖規則（Jacky）：腰部以上、衣著保守（排除低胸、露腰、一字肩、深 V 等）；笑容明顯 10 張＋calm 5 張（對照）。
笑容描述、眼睛狀態（目視）是 Claude 看圖的結果，不是生成指令。數字欄（相似度、年齡、頭部角度、眼睛開合比）
由本程式以 FaceScorer（同品質關卡）重新量測原圖。
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import main_face, read_image  # noqa: E402

OUT = Path(r"L:\LumenData\experiments\web_edit_test\candidates_round3.csv")
R = r"L:\LumenData\characters\luna\runs"
M6 = r"L:\LumenData\experiments\m6_base\20261105_run001\candidates"
# (role, image_id, source_run, file, angle（拍攝清單）, framing, scene, prompt_expression, outfit, jacky_note,
#  smile_desc（目視）, eye_state（目視）, change_vs_round2)
ITEMS = [
    ("笑容明顯", "D052", "20261021_v0pilot001", rf"{R}\20261021_v0pilot001\candidates\D\D052.png", "front", "close-up",
     "home_living_room", "laughing", "an oversized white button-up", "",
     "張嘴大笑、露上排牙齒，嘴角高揚，蘋果肌明顯鼓起", "睜眼（笑瞇）", "保留（round2 #1）"),
    ("笑容明顯", "B032", "20261021_v0pilot001", rf"{R}\20261021_v0pilot001\candidates\B\B032.png", "looking down", "half body",
     "home_living_room", "laughing", "an oversized sweatshirt with bike shorts", "",
     "低頭笑、露牙齒，嘴角上揚，臉頰鼓起", "閉眼", "新增（腰部以上收回）"),
    ("笑容明顯", "B074", "20261021_v0full001", rf"{R}\20261021_v0full001\candidates\B\B074.png", "looking down", "half body",
     "cafe", "laughing", "a cream knit sweater", "",
     "張嘴大笑、上下牙都露出，臉頰明顯鼓起", "閉眼", "新增（腰部以上收回）"),
    ("笑容明顯", "B057", "20261026_v01full001", rf"{R}\20261026_v01full001\candidates\B\B057.png", "looking down", "half body",
     "home_living_room", "laughing", "a soft grey loungewear set", "",
     "低頭笑、露上排牙齒，嘴角高揚，臉頰鼓起", "閉眼", "新增（腰部以上收回）"),
    ("笑容明顯", "B_B078_s0", "experiments/m6_base/20261105_run001 cond B", rf"{M6}\B\B_B078_s0.png", "profile", "half body",
     "park", "laughing", "", "",
     "仰頭大笑、張嘴露牙，側面可見臉頰隆起", "睜眼（笑瞇）", "新增（腰部以上收回）"),
    ("笑容明顯", "E01orig_s2_ck1750", "20261026_v01full001 eval/age2x2",
     rf"{R}\20261026_v01full001\eval\age2x2_d\E01orig_s2_ck1750.png", "front", "close-up", "cafe", "soft smile",
     "a cream knit sweater", "old、紋路",
     "閉嘴寬笑，嘴角明顯上揚，臉頰鼓起，法令紋清楚", "睜眼", "保留（round2 #4）"),
    ("笑容明顯", "N07orig_s1_ck1750", "20261026_v01full001 eval/age2x2",
     rf"{R}\20261026_v01full001\eval\age2x2_d\N07orig_s1_ck1750.png", "three-quarter right", "close-up", "bookstore",
     "soft smile", "a cream knit sweater", "紋路",
     "閉嘴笑，嘴角上揚，臉頰鼓起，嘴角外側有紋路", "睜眼（視線看旁邊）", "保留（round2 #3）"),
    ("笑容明顯", "A002", "20261021_v0pilot001", rf"{R}\20261021_v0pilot001\candidates\A\A002.png", "front", "half body",
     "home_living_room", "soft smile", "a soft grey loungewear set", "",
     "閉嘴微笑，嘴角上揚，蘋果肌鼓起，嘴角有淺凹痕", "睜眼", "新增（腰部以上收回）"),
    ("笑容明顯", "A047", "20261026_v01full001", rf"{R}\20261026_v01full001\candidates\A\A047.png", "three-quarter right",
     "half body", "bookstore", "soft smile", "an oversized graphic tee with denim shorts", "",
     "閉嘴笑，嘴角上揚，臉頰鼓起，嘴角外側有短紋", "睜眼", "新增（腰部以上收回）"),
    ("笑容明顯", "A036", "20261026_v01full001", rf"{R}\20261026_v01full001\candidates\A\A036.png", "three-quarter right",
     "half body", "park", "soft smile", "a white t-shirt with a cardigan", "",
     "閉嘴笑，嘴角上揚，嘴角外側有可見褶痕、法令紋淺", "睜眼", "新增（取代 B_B094_s0，Jacky 2026-11-10）"),
    ("calm", "A019", "20261021_v0pilot001", rf"{R}\20261021_v0pilot001\candidates\A\A019.png", "three-quarter left",
     "close-up", "home_living_room", "calm", "an oversized sweatshirt with bike shorts", "",
     "閉嘴，嘴角平，沒有笑", "睜眼", "保留（round2 #10）"),
    ("calm", "A149", "20261026_v01full001", rf"{R}\20261026_v01full001\candidates\A\A149.png", "three-quarter right",
     "close-up", "bookstore", "calm", "a plaid button-up shirt", "",
     "閉嘴，嘴角平", "睜眼", "保留（round2 #12）"),
    ("calm", "D_A007_s0", "experiments/m6_base/20261105_run001 cond D", rf"{M6}\D\D_A007_s0.png", "three-quarter left",
     "half body", "home_living_room", "calm", "", "",
     "雙唇微開，沒有笑", "睜眼", "保留（round2 #14）"),
    ("calm", "A143", "20261026_v01full001", rf"{R}\20261026_v01full001\candidates\A\A143.png", "three-quarter left",
     "close-up", "city_street", "calm", "a leather jacket", "",
     "閉嘴，嘴角幾乎平（極輕微上揚）", "睜眼", "保留（round2 #11）"),
    ("calm", "A018", "20261021_v0full001", rf"{R}\20261021_v0full001\candidates\A\A018.png", "front", "close-up",
     "city_street", "calm", "white sneakers with a pleated mini skirt and a fitted tee", "",
     "閉嘴，嘴角極輕微上揚，臉頰沒有鼓起", "睜眼", "保留（round2 #8）"),
]
FIELDS = ["no", "role", "image_id", "source_run", "file", "angle", "framing", "scene", "prompt_expression", "outfit",
          "jacky_note", "smile_desc", "eye_state", "eye_open_ratio_left", "eye_open_ratio_right", "yaw", "pitch", "roll",
          "sim_ref1", "est_age", "age_below_27", "blur", "width", "height", "change_vs_round2", "sha256"]
LEFT_EYE, RIGHT_EYE = list(range(33, 43)), list(range(87, 97))   # insightface 106 點


def eye_ratio(lm, idx):
    """眼睛開合比 = 眼睛輪廓點的高 ÷ 寬（只記錄，不判定；目視欄為準）。"""
    p = lm[idx]
    w = p[:, 0].max() - p[:, 0].min()
    return round(float((p[:, 1].max() - p[:, 1].min()) / w), 3) if w > 0 else ""


def main():
    from scoring import FaceScorer
    char, pipe = load("luna")
    sc = FaceScorer(char, pipe)
    primary = char["references"]["primary_reference"]
    rows = []
    for n, it in enumerate(ITEMS, 1):
        role, iid, src, f, angle, framing, scene, expr, outfit, note, smile, eye, change = it
        p = Path(f)
        b = p.read_bytes()
        img = read_image(p)
        s = sc.score(str(p))
        fc = main_face(sc.app.get(img))
        if not s["face"] or fc is None:
            sys.exit(f"{iid}：偵測不到臉")
        lm = fc.landmark_2d_106.astype(float)
        fm = s["face"]
        rows.append({"no": n, "role": role, "image_id": iid, "source_run": src, "file": f, "angle": angle, "framing": framing,
                     "scene": scene, "prompt_expression": expr, "outfit": outfit, "jacky_note": note, "smile_desc": smile,
                     "eye_state": eye, "eye_open_ratio_left": eye_ratio(lm, LEFT_EYE),
                     "eye_open_ratio_right": eye_ratio(lm, RIGHT_EYE), "yaw": fm["yaw"], "pitch": fm["pitch"],
                     "roll": fm["roll"], "sim_ref1": s["sim"][primary], "est_age": fm["age"],
                     "age_below_27": "是" if fm["age"] < 27 else "", "blur": fm["blur"], "width": img.shape[1],
                     "height": img.shape[0], "change_vs_round2": change, "sha256": hashlib.sha256(b).hexdigest()})
        print(n, iid, fm["age"], fm["yaw"], fm["pitch"], flush=True)
    if OUT.exists():
        sys.exit(f"{OUT} 已存在，不覆蓋")
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"→ {OUT}（{len(rows)} 張）")


if __name__ == "__main__":
    main()
