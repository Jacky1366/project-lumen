"""回歸測試（issue #2 步驟 7）：用過去的真實結果重算，必須和當初記錄的完全一致。

資料在 tests/fixtures/（由 make_fixtures.py 從 L:\\LumenData 擷取；不含圖片）。不需要 L:、GPU。

| case | 重算什麼 | 對照 |
| --- | --- | --- |
| gate_v0、gate_v01 | 逐張關卡 evaluate（130＋N 張）：角度、相似度門檻、ref2_lean、年齡下限、照抄旗標 | 當時的 gate_scores.json |
| eval_v0、eval_v01 | 規則 a（選 checkpoint）、規則 b（能否自舉） | 當時的 decision.json |
| eval_v01、age2x2、m6_run002、v02 | 盲測合併（note_flags 的 old／紋路／same）與各組比例 | 當時的 blind_summary.json |
| age2x2 | 各條件 old／no 判定 | decision.json |
| m6_run002 | (1) B' 的「是」、判定文字 | decision.json |
| v02 | old 比例、「是」比例（全部、只 Distilled、只 Base） | decision.json |
"""
import json
from pathlib import Path

import pytest
import yaml

from lumen.gate.checks import evaluate
from lumen.review.blind import blind_rate, brate, merge_rows
from lumen.review.decisions import (age2x2_conditions, eval_rule_ab, m6_run002_c1, m6_run002_verdict,
                                    v02_criteria)

FX = Path(__file__).resolve().parent / "fixtures"
# evaluate 本身產生的原因（copy_quota、duplicate、blind_* 是之後的步驟加的，不在這裡比）
EVAL_REASONS = {"no_face", "low_det_score", "multi_face", "angle_mismatch", "low_similarity", "ref2_lean",
                "age_below_min", "copy_flag", "scene_mismatch", "blur", "face_too_small"}


def rj(case, name):
    return json.loads((FX / case / name).read_text(encoding="utf-8"))


def ry(case, name):
    return yaml.safe_load((FX / case / name).read_text(encoding="utf-8"))


class FakeScorer:
    """evaluate 只用到 facing_of 與 refs[r]["metrics"]["yaw"]；值取自當時的 stage0.json。"""

    def __init__(self, frame_left_sign, ref_yaw):
        self.frame_left_sign = frame_left_sign
        self.refs = {r: {"metrics": {"yaw": y}} for r, y in ref_yaw.items()}

    def facing_of(self, yaw):
        sign = 1.0 if yaw > 0 else (-1.0 if yaw < 0 else 0.0)   # 同 scoring.FaceScorer（np.sign）
        return "frame-left" if sign == self.frame_left_sign else "frame-right"


# ---------------------------------------------------------------- 逐張關卡

@pytest.mark.parametrize("case", ["gate_v0", "gate_v01"])
def test_gate_evaluate_matches_recorded(case):
    gd = rj(case, "gate.json")
    char, pipe = ry(case, "luna.yaml"), ry(case, "pipeline.yaml")
    scorer = FakeScorer(gd["frame_left_sign"], gd["ref_yaw"])
    assert gd["min_age"] == 24
    mismatches = []
    for iid, rec in gd["images"].items():
        g = rec["input"]
        sc = {"face": g.get("face"), "n_faces": g.get("n_faces"), "sim": g.get("sims")}
        row = evaluate(g, sc, g["scene_check"], char, pipe, scorer, gd["min_age"])
        exp = rec["output"]
        want_reasons = [r for r in exp["reasons"] if r in EVAL_REASONS]
        if row["reasons"] != want_reasons:
            mismatches.append((iid, "reasons", row["reasons"], want_reasons))
        for k, v in exp.items():
            if k != "reasons" and row.get(k) != v:
                mismatches.append((iid, k, row.get(k), v))
    assert not mismatches, mismatches[:10]
    assert len(gd["images"]) >= 130


def test_gate_fixture_covers_age_and_copy_paths():
    """確認回歸資料真的走過關鍵分支（否則上面的比對可能只是空轉）。"""
    seen = set()
    for case in ("gate_v0", "gate_v01"):
        for rec in rj(case, "gate.json")["images"].values():
            seen.update(rec["output"]["reasons"])
    assert {"angle_mismatch", "low_similarity", "ref2_lean", "copy_flag"} <= seen


# ---------------------------------------------------------------- v0、v0.1 評估：規則 a、b

@pytest.mark.parametrize("case", ["eval_v0", "eval_v01"])
def test_eval_rule_ab_matches_recorded(case):
    rec = rj(case, "decision.json")
    out = eval_rule_ab(rj(case, "summary.json"), rj(case, "blind_summary.json"), rec["rules"])
    rec.pop("decided_at")
    if "excluded_exploratory" not in rec:   # v0 當時還沒有探索性條件欄位
        out.pop("excluded_exploratory")
    assert out == rec


def test_eval_v0_v01_outcomes():
    """當時的結論：v0 規則 a、b 都不成立；v0.1 選 ck1750。"""
    v0 = rj("eval_v0", "decision.json")
    assert v0["rule_a"]["gain_ok"] is False and v0["rule_b"]["start_bootstrap"] is False
    v01 = rj("eval_v01", "decision.json")
    assert "1750" in str(v01["rule_a"]["selected"])


# ---------------------------------------------------------------- 盲測合併（note_flags）與比例

def _merged(case, page_fields=False):
    return merge_rows(rj(case, "blind_key.json"), rj(case, "results.json"), page_fields=page_fields)


def _strip(d, prefixes=("by_",), keys=()):
    return {k: v for k, v in d.items() if not k.startswith(prefixes) and k not in keys}


def test_eval_v01_blind_rates():
    rows = _merged("eval_v01")
    stored = rj("eval_v01", "blind_summary.json")["by_cond"]
    for c, s in stored.items():
        rs = [r for r in rows if r["cond"] == c]
        assert blind_rate(rs) == _strip(s, keys=("exploratory", "seen", "unseen")), c
        for g, sg in s["by_group"].items():
            assert blind_rate([r for r in rs if r["group"] == g]) == sg, (c, g)
        assert blind_rate([r for r in rs if r["seen"]]) == s["seen"]
        assert blind_rate([r for r in rs if not r["seen"]]) == s["unseen"]


@pytest.mark.parametrize("case,field", [("age2x2", "condition"), ("m6_run002", "condition"), ("v02", "cond")])
def test_brate_by_condition(case, field):
    rows = _merged(case, page_fields=(case == "v02"))
    stored = rj(case, "blind_summary.json")["by_cond"]
    for c, s in stored.items():
        got = brate([r for r in rows if r[field] == c])
        want = {k: v for k, v in s.items() if k in got}
        assert got == want, c


def test_v02_brate_by_version():
    rows = _merged("v02", page_fields=True)
    stored = rj("v02", "blind_summary.json")["by_version"]
    for v, s in stored.items():
        got = brate([r for r in rows if r["version"] == v])
        assert got == {k: s.get(k) for k in got}, v


def test_old_counts_follow_note_rule():
    """old = 備註含 old（Jacky 2026-10-31）：重算的 old 數必須等於當時記錄的。"""
    rows = _merged("v02", page_fields=True)
    stored = rj("v02", "blind_summary.json")["by_version"]
    for v in stored:
        assert sum(r["old"] for r in rows if r["version"] == v) == stored[v]["old"]


# ---------------------------------------------------------------- 各實驗的判定

def test_age2x2_decision():
    rec = rj("age2x2", "decision.json")
    bc = rj("age2x2", "blind_summary.json")["by_cond"]
    got = age2x2_conditions(bc, rec["control"], rec["rules"])
    want = {c: {k: v for k, v in d.items() if k != "record_only"} for c, d in rec["conditions"].items()}
    assert got == want


def test_m6_run002_decision():
    rec = rj("m6_run002", "decision.json")
    yes = {c: rj("m6_run002", "blind_summary.json")["by_cond"][c]["yes"] for c in ("D", "B", "Bp")}
    c1 = m6_run002_c1(yes, rec["rule"])
    assert c1 == rec["criteria"]["1_Bp_yes_ge_B_yes_plus_3"]
    valid, verdict = m6_run002_verdict(c1, rec["criteria"]["2_Bp_younger_than_D_pairwise"],
                                       rec["criteria"]["2_skipped"])
    assert valid == rec["Bp_valid"] and verdict == rec["verdict"]


def test_v02_decision():
    rec = rj("v02", "decision.json")
    imgs = list(rj("v02", "blind_summary.json")["images"].values())
    assert v02_criteria(imgs, rec["rule"]) == rec["combined"]
    assert v02_criteria(imgs, rec["rule"], lambda r: r["generator"] == "D") == rec["record_only"]["distilled_only"]
    assert v02_criteria(imgs, rec["rule"], lambda r: r["generator"] == "B") == rec["record_only"]["base_only"]
    assert rec["v02_valid"] is False   # 當時的結論：v0.2 無效
