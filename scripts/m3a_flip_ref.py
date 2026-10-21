"""m3a：由 Ref1 產生水平翻轉的參考圖 ref1_flip.png（qc 環境；CLAUDE.md 規則 4 的例外）。

- 以唯讀方式讀 reference\\ref1.png，只做水平翻轉（像素無損，不做其他處理），存 PNG 到 reference_derived\\
- 只產生一次：已存在時不覆蓋，只比對 SHA-256 與像素；產生後設為唯讀
- 確認：輸出像素 = 原圖左右翻轉；實測 yaw 正負號與 Ref1 相反
- 紀錄 reference_derived\\derived.json：來源與 SHA-256、方法、輸出 SHA-256、產生時間、commit、實測 yaw／pitch、估計年齡

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\m3a_flip_ref.py
"""
import argparse
import hashlib
import os
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import APP_DIR, add_config_arg, load_config, read_json, write_json  # noqa: E402
from m1_score import face_metrics, main_face, read_image  # noqa: E402


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def measure(app, path):
    img = read_image(path)
    f = main_face(app.get(img))
    if f is None:
        sys.exit(f"{path} 偵測不到臉")
    m = face_metrics(f, img)
    return {"yaw": m["yaw"], "pitch": m["pitch"], "age": m["age"], "det_score": m["det_score"]}, f.normed_embedding


def main():
    ap = argparse.ArgumentParser()
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config or "configs/m3a/experiment.yaml")
    refs = cfg["references"]
    src = Path(refs["dir"]) / refs["ref1"]
    dst = Path(refs["paths"]["ref1_flip"])
    record = Path(refs["derived_record"])
    if not str(dst).upper().startswith("L:") or dst.parent == src.parent:
        sys.exit(f"ref1_flip 必須在 L: 且不在 reference\\：{dst}")
    with Image.open(src) as im:
        im.load()
        flipped = ImageOps.mirror(im)
        src_px = np.asarray(im)
        icc = im.info.get("icc_profile")  # 保留色彩描述檔（有的話）
    created = False
    if dst.exists():
        print(f"{dst} 已存在，不覆蓋；比對紀錄")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        flipped.save(dst, format="PNG", **({"icc_profile": icc} if icc else {}))
        os.chmod(dst, stat.S_IREAD)  # 唯讀
        created = True
    with Image.open(dst) as im:
        dst_px = np.asarray(im)
    pixel_ok = dst_px.shape == src_px.shape and bool(np.array_equal(dst_px, src_px[:, ::-1]))
    read_only = not bool(os.stat(dst).st_mode & stat.S_IWRITE)

    from insightface.app import FaceAnalysis
    sc = cfg["scoring"]
    app = FaceAnalysis(name=sc["insightface_model"], root=sc["insightface_root"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
    m_src, e_src = measure(app, src)
    m_dst, e_dst = measure(app, dst)
    yaw_sign_flipped = bool(abs(m_src["yaw"]) >= 5 and np.sign(m_dst["yaw"]) == -np.sign(m_src["yaw"]))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP_DIR, capture_output=True, text=True).stdout.strip()

    rec = read_json(record, {})
    entry = rec.get(dst.name)
    now = {"source": str(src), "source_sha256": sha256(src), "output": str(dst), "output_sha256": sha256(dst),
           "method": "PIL ImageOps.mirror（水平翻轉，PNG 無損，模式與 alpha 不變，不做其他處理；PNG 文字欄位不複製）",
           "pixel_equal_to_mirrored_source": pixel_ok, "read_only": read_only,
           "measured": {"source": m_src, "output": m_dst, "yaw_sign_flipped": yaw_sign_flipped,
                        "arcface_sim_source_output": round(float(e_src @ e_dst), 4)}}
    if entry:
        for k in ("source_sha256", "output_sha256"):
            if entry[k] != now[k]:
                sys.exit(f"{k} 與紀錄不同：紀錄 {entry[k]}，現在 {now[k]}；停止")
        print("SHA-256 與紀錄相同")
    else:
        if not created:
            sys.exit(f"{dst} 已存在但 {record.name} 沒有紀錄；停止（不覆蓋）")
        rec[dst.name] = {**now, "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                         "git_commit": commit}
        write_json(record, rec)
    print(f"來源 {src}  sha256={now['source_sha256'][:16]}…  yaw={m_src['yaw']} pitch={m_src['pitch']} 年齡={m_src['age']}")
    print(f"輸出 {dst}  sha256={now['output_sha256'][:16]}…  yaw={m_dst['yaw']} pitch={m_dst['pitch']} 年齡={m_dst['age']}")
    print(f"像素 = 原圖左右翻轉：{pixel_ok}；唯讀：{read_only}；yaw 正負號相反：{yaw_sign_flipped}；"
          f"ArcFace 相似度（原圖↔翻轉）{now['measured']['arcface_sim_source_output']}")
    if not (pixel_ok and read_only and yaw_sign_flipped):
        sys.exit("ref1_flip 檢查未通過；停止")


if __name__ == "__main__":
    main()
