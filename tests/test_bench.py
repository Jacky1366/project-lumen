"""評估基準 bench_v1（#6）：題目產生（可重現、平衡、避開正典組合、凍結 SHA-256）、判定規則（Wilson、R1～R3）、
審核 App A 場的固定正典圖。不需要 L:。"""
import hashlib
import urllib.request
from collections import Counter

import pytest
import yaml

from lumen.bench.build import build_questions, questions_sha, smoke_ids
from lumen.bench.rules import judge, pair_stat, wilson
from lumen.db import REPO, connect
from lumen.review.app import store
from lumen.review.app.replay import Running

SPEC = yaml.safe_load((REPO / "configs" / "bench" / "bench_v1_spec.yaml").read_text(encoding="utf-8"))
RULES = yaml.safe_load((REPO / "configs" / "bench" / "rules_v1.yaml").read_text(encoding="utf-8"))
RCFG = yaml.safe_load((REPO / "configs" / "review.yaml").read_text(encoding="utf-8"))
NOW = "2026-11-29T00:00:00-08:00"


# ---------------------------------------------------------------- 題目

def test_questions_deterministic_and_balanced():
    a = build_questions(SPEC, "lnaxv")
    b = build_questions(SPEC, "lnaxv")
    assert a == b and len(a) == 108 and questions_sha(a) == questions_sha(b)
    assert len({q["seed"] for q in a}) == 108
    cells = Counter(q["cell"] for q in a)
    assert len(cells) == 18 and set(cells.values()) == {6}
    for cell in cells:
        rs = [q for q in a if q["cell"] == cell]
        for k in ("outfit", "scene", "lighting"):
            assert len({q[k] for q in rs}) == 6, (cell, k)
        assert Counter(q["place"] for q in rs) == {"indoor": 3, "outdoor": 3}
        assert Counter(q["framing"] for q in rs) == {"close-up": 4, "half-body shot": 2}
        for q in rs:   # 室內場景配室內光線
            side = SPEC[q["place"]]
            assert q["scene"] in side["scenes"] and q["lighting"] in side["lighting"]
    assert set(Counter(q["outfit"] for q in a).values()) == {9}
    assert all(q["text"].count("lnaxv") == 1 and not q["text"].startswith("lnaxv") for q in a)
    assert not any("hoodie" in q["outfit"] for q in a)


def test_canon_combos_avoided():
    base = build_questions(SPEC, "lnaxv")
    hit = {(base[0]["outfit"], base[0]["scene"], base[0]["lighting"])}
    qs = build_questions(SPEC, "lnaxv", hit)
    assert not any((q["outfit"], q["scene"], q["lighting"]) in hit for q in qs)
    assert len(qs) == 108


def test_smoke_one_per_angle():
    qs = build_questions(SPEC, "lnaxv")
    ids = smoke_ids(SPEC, qs)
    got = [next(q for q in qs if q["id"] == i) for i in ids]
    assert [q["angle"] for q in got] == SPEC["angles"] and len(ids) == 6


def test_frozen_file_matches_sha_and_spec():
    """凍結的 bench_v1.yaml：SHA-256 與 .sha256 相符（換行以 LF 計），冒煙題與規格一致。"""
    qp = REPO / "configs" / "bench" / "bench_v1.yaml"
    sp = REPO / "configs" / "bench" / "bench_v1.sha256"
    got = hashlib.sha256(qp.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert got == sp.read_text(encoding="utf-8").split()[0]
    d = yaml.safe_load(qp.read_text(encoding="utf-8"))
    assert d["n"] == 108 and questions_sha(d["questions"]) == d["content_sha256"]
    assert d["smoke"] == smoke_ids(SPEC, d["questions"])


# ---------------------------------------------------------------- 判定規則

def test_wilson_known_values():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.69 < lo < 0.73


def test_pair_stat_excludes_ties():
    rows = [{"prompt_id": i, "winner": w} for i, w in enumerate(["new"] * 6 + ["old"] * 2 + ["tie"] * 2)]
    st = pair_stat(rows)
    assert st["k"] == 6 and st["n"] == 8 and st["ties"] == 2 and st["rate"] == 0.75


def a_rows(n_front_yes, n_other_yes, k_on_yes=0):
    rows = []
    for i in range(108):
        angle = "front" if i < 18 else "profile_left"
        yes = i < n_front_yes if i < 18 else (i - 18) < n_other_yes
        reasons = ["old"] if yes and i < k_on_yes else []
        rows.append({"prompt_id": f"b{i + 1:03d}", "angle": angle, "expression": "calm",
                     "label": "yes" if yes else "no", "reasons": reasons})
    return rows


def pairs(new, old, tie=0):
    return [{"prompt_id": i, "winner": "new"} for i in range(new)] + \
           [{"prompt_id": 1000 + i, "winner": "old"} for i in range(old)] + \
           [{"prompt_id": 2000 + i, "winner": "tie"} for i in range(tie)]


def test_judge_success_and_each_failure():
    ok = {"A": a_rows(12, 50), "B": pairs(80, 25), "C": pairs(50, 50)}
    r = judge(RULES, ok)
    assert r["success"] is True and r["failed"] == []
    # R1：勝率 55/100，下緣 < 50% → 失敗
    r = judge(RULES, {**ok, "B": pairs(55, 45)})
    assert r["success"] is False and r["failed"] == ["R1"]
    # R2：新版顯著較老（下緣 > 50%）→ 失敗
    r = judge(RULES, {**ok, "C": pairs(80, 20)})
    assert r["failed"] == ["R2"]
    # R3 整體：「是且沒 K」53/108 < 50% → 失敗；正面 12/18 仍過
    r = judge(RULES, {**ok, "A": a_rows(12, 41)})
    assert r["failed"] == ["R3_all"] and r["rules"]["R3_front"]["passed"] is True
    # R3 正面：正面「是」9 題但 1 題標 K → 8/18 < 50% → 失敗（整體仍 ≥ 50%）
    r = judge(RULES, {**ok, "A": a_rows(9, 60, k_on_yes=1)})
    assert r["failed"] == ["R3_front"] and r["rules"]["R3_front"]["k"] == 8 and r["rules"]["R3_front"]["n"] == 18


def test_judge_missing_session_is_undecided():
    r = judge(RULES, {"A": a_rows(12, 50)})
    assert r["success"] is None and set(r["missing"]) == {"R1", "R2"}


def test_rules_fixed_values():
    rr = RULES["rules"]
    assert RULES["status"] == "fixed" and RULES["success"] == ["R1", "R2", "R3_all", "R3_front"]
    assert (rr["R3_all"]["value"], rr["R3_front"]["value"], rr["R3_front"]["angle"]) == (0.5, 0.5, "front")
    assert rr["R1"]["test"] == "ci_low_gt" and rr["R2"]["test"] == "ci_low_le"


# ---------------------------------------------------------------- 審核 App：A 場的固定正典圖

def test_bench_a_task_shows_fixed_canon_ref(tmp_path):
    t = RCFG["tasks"]["bench_yes_no_canon_v1"]
    assert t["ref"]["path"].endswith("fb3_F_C_12.png") and t["question"] != RCFG["tasks"]["yes_no"]["question"]
    p = tmp_path / "t.db"
    con = connect(p, create=True)
    sha = hashlib.sha256(b"x").hexdigest()
    con.execute("INSERT INTO images (sha, path, imported_at) VALUES (?, 'x.png', ?)", (sha, NOW))
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "x.png").write_bytes(b"\x89PNG item")
    ref = tmp_path / t["ref"]["path"]
    ref.parent.mkdir(parents=True)
    ref.write_bytes(b"\x89PNG canon")
    store.create_session(con, "sa", "bench_yes_no_canon_v1", [{"item_id": "r1", "position": 1, "image_sha": sha,
                                                              "crop": "c/x.png"}], "sa", t)
    store.create_session(con, "sy", "yes_no", [{"item_id": "r1", "position": 1, "image_sha": sha, "crop": "c/x.png"}],
                         "sy", RCFG["tasks"]["yes_no"])
    con.close()
    with Running(p, tmp_path, RCFG) as run:
        with urllib.request.urlopen(run.base + "/s/sa/") as r:
            page = r.read().decode("utf-8")
        assert 'src="ref.png"' in page and "正典 v1.0 正面" in page and "__REF__" not in page
        with urllib.request.urlopen(run.base + "/s/sa/ref.png") as r:
            assert r.read() == b"\x89PNG canon"
        with urllib.request.urlopen(run.base + "/s/sy/") as r:   # 一般「是不是她」不顯示
            page = r.read().decode("utf-8")
        assert 'src="ref.png"' not in page and "__REF__" not in page
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(run.base + "/s/sy/ref.png")


# ---------------------------------------------------------------- 計分板

def test_scoreboard_mean_ci_and_cells():
    import sys
    sys.path.insert(0, str(REPO / "scripts" / "lumen"))
    import scoreboard as sb
    m = sb.mean_ci([1.0, 2.0, 3.0, None])
    assert m["n"] == 3 and m["mean"] == 2.0 and m["ci_low"] < 2.0 < m["ci_high"]
    assert sb.mean_ci([]) == {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    assert sb.mean_ci([0.5])["ci_low"] is None
    from lumen.bench.rules import rate
    cell = sb.ci_cell(rate(7, 40), True)
    assert cell.startswith("18%") and "(7/40)" in cell
    assert sb.ci_cell(None) == "—"


def test_pair_base_balanced_and_skips_missing():
    import sys
    sys.path.insert(0, str(REPO / "scripts" / "lumen"))
    import bench as bp
    d = {"questions": build_questions(SPEC, "lnaxv"), "smoke": []}
    ids = [q["id"] for q in d["questions"]]
    new = {"name": "v10", "crops": {i: f"n/{i}.png" for i in ids}, "sha": {i: "n" + i for i in ids}}
    old = {"name": "v02", "crops": {i: f"o/{i}.png" for i in ids if i != "b007"}, "sha": {i: "o" + i for i in ids}}
    base, miss = bp.pair_base(d, "full", new, old, 1)
    assert miss == ["b007"] and len(base) == 107
    left_new = [b for b in base if "|L=v10|" in b["source_ref"]]
    assert abs(len(left_new) - len(base) / 2) <= 1
    for b in base:
        q = b["source_ref"].split("|")[0]
        assert {b["left_crop"], b["right_crop"]} == {f"n/{q}.png", f"o/{q}.png"}
    assert bp.pair_base(d, "full", new, old, 1) == (base, miss)
