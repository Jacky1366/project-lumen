"""bench 題目的產生（#6）：依規格檔決定每題的格子、服裝、場景、光線、景框、seed 與全文。

純函式、不讀檔；同一份規格與種子永遠產生同一份題目（凍結前後可重現比對）。
"""
from __future__ import annotations

import hashlib
import json
import random


def _cycle(xs: list, start: int, n: int) -> list:
    return [xs[(start + i) % len(xs)] for i in range(n)]


def build_questions(spec: dict, trigger: str, canon_combos: set[tuple[str, str, str]] | None = None) -> list[dict]:
    """回傳 [{id, n, cell, angle, expression, framing, outfit, scene, lighting, place, seed, text}]，依格子順序。

    - 服裝：洗牌後循環，每格連續 per_cell 種（不重複）
    - 場景：室內、戶外各自洗牌後循環，每格各取 per_cell/2 個（格內不重複）
    - 光線：室內場景配室內光線、戶外配戶外光線，每格依亂數配對（格內不重複）；
      撞到正典的（服裝、場景、光線）組合就重排該格的光線，最多 50 次
    - 景框：每格依 framing 的張數洗牌
    """
    rng = random.Random(spec["build_seed"])
    per = spec["per_cell"]
    half = per // 2
    if half * 2 != per:
        raise ValueError("per_cell 必須是偶數（室內、戶外各半）")
    outfits = list(spec["outfits"])
    rng.shuffle(outfits)
    ind = {k: list(v) for k, v in spec["indoor"].items()}
    out = {k: list(v) for k, v in spec["outdoor"].items()}
    for d in (ind, out):
        rng.shuffle(d["scenes"])
    for d in (ind, out):
        if len(d["lighting"]) < half:
            raise ValueError("光線種類少於每格室內／戶外的題數")
    frames = [f for f, k in spec["framing"].items() for _ in range(k)]
    if len(frames) != per:
        raise ValueError("framing 張數合計不等於 per_cell")
    combos = canon_combos or set()
    qs: list[dict] = []
    cell_i = 0
    for angle in spec["angles"]:
        for expr in spec["expressions"]:
            o = _cycle(outfits, cell_i * per, per)
            s_in = _cycle(ind["scenes"], cell_i * half, half)
            s_out = _cycle(out["scenes"], cell_i * half, half)
            fr = frames[:]
            rng.shuffle(fr)
            for _ in range(50):
                l_in = rng.sample(ind["lighting"], half)
                l_out = rng.sample(out["lighting"], half)
                rows = [(s, l, "indoor") for s, l in zip(s_in, l_in)] + [(s, l, "outdoor") for s, l in zip(s_out, l_out)]
                if not any((o[j], rows[j][0], rows[j][1]) in combos for j in range(per)):
                    break
            else:
                raise ValueError(f"{angle}/{expr}：50 次都撞到正典的組合")
            for j in range(per):
                n = len(qs) + 1
                scene, light, place = rows[j]
                text = spec["template"].format(trigger=trigger, expression=spec["expression_words"][expr],
                                               angle=spec["angle_words"][angle], framing=fr[j], outfit=o[j],
                                               scene=scene, lighting=light)
                qs.append({"id": f"b{n:03d}", "n": n, "cell": f"{angle}/{expr}", "angle": angle, "expression": expr,
                           "framing": fr[j], "outfit": o[j], "scene": scene, "lighting": light, "place": place,
                           "seed": spec["seed_base"] + n, "text": text})
            cell_i += 1
    return qs


def smoke_ids(spec: dict, qs: list[dict]) -> list[str]:
    """冒煙：每個指定格子的第 1 題。"""
    out = []
    for angle, expr in spec["smoke"]:
        out.append(next(q["id"] for q in qs if q["angle"] == angle and q["expression"] == expr))
    return out


def questions_sha(qs: list[dict]) -> str:
    """題目內容（不含檔案格式）的 SHA-256：id、seed、全文與格子欄位。"""
    key = [[q["id"], q["seed"], q["angle"], q["expression"], q["text"]] for q in qs]
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
