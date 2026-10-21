"""評分共用（qc 環境）：InsightFace（ArcFace、頭部角度、年齡）與 CLIP 場景分類。
臉部量測、方向判斷、CLIP 沿用 m1_score.py 的實作（M1／M1b 用同一套計算）。參考圖只讀取。"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m1_score import ClipScorer, area, direction_check, face_metrics, main_face, read_image  # noqa: E402,F401


class ClipImageScorer(ClipScorer):
    """場景分類（同 m1_score.ClipScorer）並回傳整張圖的 CLIP 影像向量（品質關卡的重複檢查用）。"""

    def score(self, path, target):
        from PIL import Image
        with open(path, "rb") as fh:
            img = self.preprocess(Image.open(fh).convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            f = self.model.encode_image(img)
            f = f / f.norm(dim=-1, keepdim=True)
            probs = (100 * f @ self.text.T).softmax(dim=-1)[0].tolist()
        ranked = sorted(zip(self.scenes, probs), key=lambda x: -x[1])
        p = dict(ranked)
        best_other = max(v for k, v in p.items() if k != target)
        scene = {"scene_top1": ranked[0][0], "scene_ok": ranked[0][0] == target,
                 "scene_prob": round(p[target], 3), "scene_margin": round(p[target] - best_other, 3)}
        return scene, f[0].float().cpu().numpy()


class FaceScorer:
    def __init__(self, char, pipe):
        from insightface.app import FaceAnalysis
        sc = pipe["scoring"]["insightface"]
        self.min_det = sc["min_det_score"]
        self.secondary_ratio = sc["secondary_face_min_ratio"]
        self.app = FaceAnalysis(name=sc["model"], root=sc["root"], providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(sc["det_size"], sc["det_size"]))
        from common import all_references, ref_path
        refs = char["references"]
        ref_dir = Path(refs["dir"])
        self.refs = {}
        for r in all_references(char):  # 生成用、依方向（ref1_flip）、canonical
            img = read_image(ref_path(char, r))
            f = main_face(self.app.get(img))
            if f is None:
                raise SystemExit(f"參考圖 {r} 偵測不到臉")
            self.refs[r] = {"emb": f.normed_embedding, "metrics": face_metrics(f, img)}
        members = char["identity_anchor"]["members"]
        a = sum(self.refs[r]["emb"] for r in members)
        self.anchor = a / np.linalg.norm(a)
        # yaw 方向校正：Ref1 與水平翻轉的 Ref1（同 M1）
        primary = refs["primary_reference"]
        p_img = read_image(ref_dir / primary)
        flip = cv2.flip(p_img, 1)
        self.flip_metrics = face_metrics(main_face(self.app.get(flip)), flip)
        sign = float(np.sign(self.refs[primary]["metrics"]["yaw"]))
        self.frame_left_sign = sign if refs["ref1_facing"] == "frame-left" else -sign
        self.calib_reliable = bool(abs(self.refs[primary]["metrics"]["yaw"]) >= 5
                                   and float(np.sign(self.flip_metrics["yaw"])) == -sign)
        self.primary = primary

    def facing_of(self, yaw):
        """實測 yaw 的畫面方向（frame-left／frame-right）。"""
        return "frame-left" if float(np.sign(yaw)) == self.frame_left_sign else "frame-right"

    def score(self, path):
        """回傳臉部量測：主臉、臉數、各參考圖與錨點相似度；偵測不到臉時 face 為 None。"""
        img = read_image(path)
        faces = [f for f in self.app.get(img) if f.det_score >= self.min_det * 0.5]
        f = main_face(faces)
        main_area = area(f) if f is not None else 0
        big = [x for x in faces if x.det_score >= self.min_det and area(x) >= self.secondary_ratio * main_area]
        out = {"n_faces": len(big), "n_faces_all": len(faces), "face": None, "embedding": None}
        if f is None:
            return out
        e = f.normed_embedding
        out.update({"face": face_metrics(f, img), "embedding": e,
                    "sim": {r: round(float(e @ v["emb"]), 4) for r, v in self.refs.items()},
                    "anchor_similarity": round(float(e @ self.anchor), 4)})
        return out
