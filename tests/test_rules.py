"""關鍵規則的單元測試（issue #2 步驟 7）：關卡、年齡下限 24、note_flags、閉眼與低頭例外、預算上限、判定規則。"""
import copy
import json
from pathlib import Path

import pytest
import yaml

from lumen.external.budget import over_budget
from lumen.gate.checks import age_stats, class_by_yaw, evaluate
from lumen.gate.eyes import eye_closed_reason
from lumen.review.blind import brate, merge_rows
from lumen.review.decisions import compare, m6_run002_verdict, rank, v02_criteria
from lumen.review.notes import note_flags

REPO = Path(__file__).resolve().parents[1]
FX = REPO / "tests" / "fixtures"


# ---------------------------------------------------------------- note_flags

@pytest.mark.parametrize("note,old,lines,same", [
    ("", False, False, False),
    (None, False, False, False),
    ("old", True, False, False),
    ("a bit OLD", True, False, False),          # 大小寫不分；含 old 即算（2026-10-31 起）
    ("old 紋路", True, True, False),
    ("smile lines", False, True, False),
    ("法令紋", False, True, False),
    ("same", False, False, True),
    ("sane", False, False, True),                # 常見打字錯誤，當時就算 same
    ("same as ref", False, False, False),        # same 必須完全相等
    ("[same] looks good", False, False, True),   # 加速頁的標籤（2026-11-14 起）
    ("bold look", True, False, False),           # 規則是「含 old」：bold 也算（記錄現行行為）
])
def test_note_flags(note, old, lines, same):
    assert note_flags(note) == {"old": old, "lines": lines, "same": same}


# ---------------------------------------------------------------- 年齡下限 24（規則 11）

def _cfg():
    char = yaml.safe_load((REPO / "characters" / "luna" / "luna.yaml").read_text(encoding="utf-8"))
    pipe = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    return char, pipe


def _find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                yield v
            yield from _find(v, key)


def test_age_floor_is_24_in_current_config():
    char, _ = _cfg()
    assert list(_find(char, "expected_min_age")) == [24]


class _Scorer:
    frame_left_sign = -1.0
    refs = {"ref1.png": {"metrics": {"yaw": -27.3}}, "ref2.png": {"metrics": {"yaw": -10.0}},
            "ref1_flip.png": {"metrics": {"yaw": 27.3}}, "canonical.png": {"metrics": {"yaw": 0.0}}}

    def facing_of(self, yaw):
        return "frame-left" if (yaw > 0) - (yaw < 0) == self.frame_left_sign else "frame-right"


def _one_gate_image():
    """gate_v01 的一張通過所有逐張檢查的圖（當時的設定）。"""
    gd = json.loads((FX / "gate_v01" / "gate.json").read_text(encoding="utf-8"))
    char = yaml.safe_load((FX / "gate_v01" / "luna.yaml").read_text(encoding="utf-8"))
    pipe = yaml.safe_load((FX / "gate_v01" / "pipeline.yaml").read_text(encoding="utf-8"))
    for rec in gd["images"].values():
        if rec["output"]["reasons"] == [] and rec["input"].get("face"):
            return rec["input"], char, pipe, gd
    raise AssertionError("fixture 沒有全通過的圖")


@pytest.mark.parametrize("age,below", [(23, True), (24, False), (25, False)])
def test_age_below_min_boundary(age, below):
    g, char, pipe, gd = _one_gate_image()
    g = copy.deepcopy(g)
    g["face"]["age"] = age
    sc = {"face": g["face"], "n_faces": g["n_faces"], "sim": g["sims"]}
    scorer = _Scorer()
    scorer.frame_left_sign = gd["frame_left_sign"]
    scorer.refs = {r: {"metrics": {"yaw": y}} for r, y in gd["ref_yaw"].items()}
    row = evaluate(g, sc, g["scene_check"], char, pipe, scorer, 24)
    assert ("age_below_min" in row["reasons"]) is below


def test_age_stats_overage_flag():
    rows = [{"face": {"age": a}} for a in (29, 29, 29)]
    s = age_stats(rows, ref_age=24, flag_years=5)
    assert s["mean_est_age"] == 29.0 and s["overage_flag"] is True      # 高 5 歲以上標示（規則 14d）
    s = age_stats([{"face": {"age": 28}}], ref_age=24, flag_years=5)
    assert s["overage_flag"] is False
    assert age_stats([{"face": None}], 24, 5) is None


def test_class_by_yaw_bands():
    table = {"front": [0, 15], "three_quarter": [15, 60], "profile": [60, None]}
    assert class_by_yaw(-14.9, table) == "front"
    assert class_by_yaw(15, table) == "three_quarter"
    assert class_by_yaw(-60, table) == "profile"


def test_no_face_short_circuits():
    g, char, pipe, gd = _one_gate_image()
    row = evaluate(g, {"face": None, "n_faces": 0, "sim": {}}, g["scene_check"], char, pipe, _Scorer(), 24)
    assert row["reasons"] == ["no_face"]


# ---------------------------------------------------------------- 閉眼與低頭例外（v0.2）

DEX = {"pitch_abs_min": 15, "closed_label": "closed", "labels": {"d1": "closed", "d2": "open"}}


@pytest.mark.parametrize("r,dex,want", [
    ({"name": "a", "ear_mean": 0.20, "down": False}, DEX, None),
    ({"name": "a", "ear_mean": 0.17, "down": False}, DEX, "eye_closed"),        # < 0.175
    ({"name": "a", "ear_mean": 0.175, "down": False}, DEX, None),               # 等於門檻算睜眼
    ({"name": "a", "ear_mean": None, "down": False}, DEX, "eye_closed"),        # 量不到 → 排除
    ({"name": "d1", "ear_mean": 0.30, "down": True, "head_pitch": -20}, DEX, "eye_closed_visual"),
    ({"name": "d2", "ear_mean": 0.10, "down": True, "head_pitch": -20}, DEX, None),   # 低頭：目視睜眼優先
    ({"name": "d2", "ear_mean": 0.10, "down": True, "head_pitch": -20}, None, "eye_closed"),  # 沒有例外設定
])
def test_eye_closed_reason(r, dex, want):
    log = []
    assert eye_closed_reason(r, 0.175, dex, log) == want


def test_eye_exception_logs_changed_results():
    log = []
    eye_closed_reason({"name": "d2", "ear_mean": 0.10, "down": True, "head_pitch": -20}, 0.175, DEX, log)
    assert log and log[0]["by_ear"] == "eye_closed" and log[0]["by_rule"] == "open"


def test_eye_exception_missing_label_stops():
    with pytest.raises(SystemExit):
        eye_closed_reason({"name": "zz", "ear_mean": 0.3, "down": True, "head_pitch": -20}, 0.175, DEX, [])


# ---------------------------------------------------------------- 預算上限

@pytest.mark.parametrize("t_cum,t_all,t_tool,unit,tool_cap,blocked_by", [
    (0.0, 0.0, 0.0, 0.15, 1.0, None),
    (4.90, 0.0, 0.0, 0.15, 1.0, "web_edit_test 累計"),     # 累計上限 $5
    (1.0, 2.90, 0.0, 0.15, 1.0, "此 run 累計"),            # 此 run 上限 $3
    (1.0, 1.0, 0.90, 0.15, 1.0, "seedream 此 run 累計"),   # 單一工具上限 $1
    (1.0, 1.0, 0.90, 0.15, None, None),                    # 沒有工具上限就不檢查
    (4.85, 2.85, 0.85, 0.15, 1.0, None),                   # 剛好等於上限：允許（> 才停）
])
def test_over_budget(t_cum, t_all, t_tool, unit, tool_cap, blocked_by):
    msg = over_budget(t_cum, t_all, t_tool, unit, 5.0, 3.0, tool_cap, "seedream")
    if blocked_by is None:
        assert msg is None
    else:
        assert msg is not None and msg.startswith(blocked_by)


# ---------------------------------------------------------------- 判定規則

RULE = {"tie_if_diff_below": 0.05, "sim_tie_below": 0.01, "exclude_memorized_rate_above": 0.3}


def _c(cond, yes, sim, step, mem=0.0):
    return {"cond": cond, "blind_yes_rate": yes, "sim_mean": sim, "step": step, "memorized_rate": mem}


def test_rank_tie_breaks_and_memorized_exclusion():
    cs = [_c("base", 0.9, 0.9, 0), _c("ck500", 0.30, 0.50, 500), _c("ck1000", 0.32, 0.55, 1000),
          _c("ck2000", 0.50, 0.40, 2000, mem=0.5)]
    r = rank(cs, RULE, "blind_yes_rate")
    assert r["excluded_memorized"] == ["ck2000"]             # 死背率過高排除
    assert r["order"] == ["ck1000", "ck500"]                 # 「是」差 < 0.05 → 看相似度
    cs = [_c("ck500", 0.30, 0.500, 500), _c("ck1000", 0.30, 0.505, 1000)]
    assert rank(cs, RULE, "blind_yes_rate")["order"] == ["ck500", "ck1000"]   # 再平手 → 步數少的
    assert compare(_c("a", 0.40, 0, 1), _c("b", 0.30, 0, 1), RULE, "blind_yes_rate") < 0


def test_m6_verdict_strings():
    assert m6_run002_verdict(True, True, False) == (True, "B' 有效")
    assert m6_run002_verdict(False, None, True) == (False, "B' 無效（依 (1)；(2) 未評估）")
    assert m6_run002_verdict(True, None, False) == (False, "B' 無效（(2) 樣本不足）")
    assert m6_run002_verdict(True, False, False) == (False, "B' 無效")


def test_v02_criteria_exact_fractions():
    """比例用分數比較，邊界不受浮點誤差影響：old 從 30% 降到剛好 10%（−20pp）算成立。"""
    dc = {"criteria": {"old_rate_max_vs_v01": -0.2, "yes_rate_min_vs_v01": 0.0}}
    imgs = ([{"version": "v01", "label": "yes", "old": i < 3} for i in range(10)]
            + [{"version": "v02", "label": "yes", "old": i < 1} for i in range(10)])
    out = v02_criteria(imgs, dc)
    assert out["1_old_rate_v02_le_v01_minus_20pp"] is True and out["valid"] is True
    imgs[-9]["old"] = True   # v0.2 old 變 2/10 → 20% > 10%
    assert v02_criteria(imgs, dc)["1_old_rate_v02_le_v01_minus_20pp"] is False


def test_merge_rows_and_brate():
    key = {"key": {"b1": {"image_id": "i1", "face_detected": True, "c": "x"},
                   "b2": {"image_id": "i2", "face_detected": False, "c": "x"},
                   "b3": {"image_id": "i3", "face_detected": True, "c": "x"}}}
    res = {"results": {"b1": {"label": "yes", "note": "a bit old"}, "b2": {"label": "yes"},
                       "b3": {"label": "no", "too_young": True}}}
    rows = merge_rows(key, res)
    assert [r["label"] for r in rows] == ["yes", None, "no"]          # 沒偵測到臉：標記不算
    b = brate(rows)
    assert (b["n"], b["yes"], b["no"], b["no_face"], b["old"], b["too_young"]) == (3, 1, 1, 1, 1, 1)
    assert b["yes_rate"] == round(1 / 3, 4)
