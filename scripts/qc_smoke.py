"""M0 冒煙測試：InsightFace 對參考圖做臉部偵測並取得特徵向量（只讀取，不寫入 reference\\）。

用法（qc 環境）：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe scripts\\qc_smoke.py L:\\LumenData\\characters\\luna\\reference\\ref1.png
"""
import argparse
import time

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

MODEL_ROOT = r"L:\LumenData\models\insightface"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="buffalo_l")
    args = ap.parse_args()

    print(f"onnxruntime {ort.__version__}，可用 providers：{ort.get_available_providers()}")

    t0 = time.perf_counter()
    app = FaceAnalysis(name=args.model, root=MODEL_ROOT,
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    t_load = time.perf_counter() - t0
    for name, m in app.models.items():
        print(f"  {name:12s} providers={m.session.get_providers()}")

    # cv2.imread 不支援非 ASCII 路徑，改用 imdecode；以唯讀方式讀檔
    img = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    print(f"圖片：{args.image}  尺寸 {img.shape[1]}x{img.shape[0]}")

    t0 = time.perf_counter()
    faces = app.get(img)
    t_infer = time.perf_counter() - t0

    print(f"模型載入 {t_load:.2f}s，偵測＋特徵 {t_infer:.2f}s，偵測到 {len(faces)} 張臉")
    for i, f in enumerate(faces):
        emb = f.normed_embedding
        x1, y1, x2, y2 = f.bbox.astype(int)
        print(f"  臉 {i}: det_score={f.det_score:.3f} bbox=({x1},{y1},{x2},{y2}) "
              f"embedding shape={emb.shape} L2={np.linalg.norm(emb):.3f} "
              f"age={getattr(f, 'age', None)} sex={getattr(f, 'sex', None)}")
        print(f"         前 5 維：{np.round(emb[:5], 4).tolist()}")


if __name__ == "__main__":
    main()
