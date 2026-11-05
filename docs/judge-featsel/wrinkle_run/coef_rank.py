"""Full coefficient ranking for hand+wrinkle (same fit as judge_featsel top10, n = all). Read-only; prints JSON."""
import json
import os
import sys

os.environ.setdefault("LUMEN_JUDGE_STAGE", "stage3_v3")
sys.path.insert(0, r"C:\Lumen\app\scripts\lumen")
sys.argv = ["x"]
import numpy as np  # noqa: E402
import judge_featsel as F  # noqa: E402

jt = F.jt
F.EXTRA["wrinkle"] = F.load_candidate("wrinkle")
out = {}
for judge, key, yf in (("yes", "train_yes", lambda r: 1.0 if r["label"] == "yes" else 0.0),
                       ("old", "train_old", lambda r: float(r["old"]))):
    rows = [r for r in jt.LABELS if r[key] == "1"]
    y = np.array([yf(r) for r in rows])
    t = jt.top_features("hand+wrinkle", rows, y, np.ones(len(rows)), np.ones(len(rows), bool), n=10**6)
    allf = t["top"]
    out[judge] = {"C": t["C"], "n_features": len(allf),
                  "wrinkle": [{"rank": i + 1, **x} for i, x in enumerate(allf) if x["feature"].startswith("wrinkle_")],
                  "top10": allf[:10]}
print(json.dumps(out, ensure_ascii=False, indent=1))
