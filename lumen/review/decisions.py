"""每輪判定規則（2026-11-22 搬入；計算與原程式逐字相同，讀檔、寫檔、結束程式仍留在原腳本）。

| 函式 | 原位置 | 用在 |
| --- | --- | --- |
| compare、rank、rate、eval_rule_ab | eval_lora.py（compare、rank、rate、do_decide） | v0、v0.1 評估：規則 a（選 checkpoint）→ 規則 b（能否自舉） |
| age2x2_conditions | v01_age2x2.py do_decide | v0.1 年齡 2×2：各條件對照組的 old／no 判定 |
| m6_run002_c1、m6_run002_verdict | m6_base.py do_decide_run002 | m6_base run002：B' 是否有效 |
| v02_criteria | v02.py do_decide 內的 criteria | v0.2：old 比例與「是」比例對 v0.1 |
"""
from fractions import Fraction
from functools import cmp_to_key

# ---------------------------------------------------------------- v0、v0.1 評估（eval_lora）


def rate(rows, key):
    return round(sum(bool(r.get(key)) for r in rows) / len(rows), 4) if rows else None


def compare(a, b, rule, key):
    """a、b 為條件摘要；回傳 <0 表示 a 較好。平手看相似度，再平手選步數較少的。"""
    d = round(a[key] - b[key], 4)
    tie = (abs(d) <= rule["tie_if_diff_at_most"]) if "tie_if_diff_at_most" in rule else (abs(d) < rule["tie_if_diff_below"])
    if not tie:
        return -1 if d > 0 else 1
    ds = round((a["sim_mean"] or 0) - (b["sim_mean"] or 0), 4)
    if abs(ds) >= rule["sim_tie_below"]:
        return -1 if ds > 0 else 1
    return -1 if a["step"] < b["step"] else 1


def rank(summ, rule, key, base="base"):
    cands = [c for c in summ if c["cond"] != base]
    excluded = [c["cond"] for c in cands if c["memorized_rate"] > rule["exclude_memorized_rate_above"]]
    ok = sorted([c for c in cands if c["cond"] not in excluded], key=cmp_to_key(lambda a, b: compare(a, b, rule, key)))
    return {"order": [c["cond"] for c in ok], "excluded_memorized": excluded}


def eval_rule_ab(summ, blind, dec, base="base"):
    """summ = summary.json、blind = blind_summary.json、dec = evaluation.decision。
    回傳判定內容（不含 decided_at）；沒有可選的 checkpoint 時 rule_a.result = "no_candidate"、沒有 rule_b。"""
    ra, rb = dec["rule_a"], dec["rule_b"]
    auto = {c["cond"]: c for c in summ["conditions"]}
    expl = blind.get("exploratory", [])   # 探索性條件只記錄，判定時排除
    cands = [{**auto[c], "blind_yes_rate": blind["by_cond"][c]["yes_rate"]} for c in blind["by_cond"]
             if c != base and c not in expl]
    rk = rank(cands, ra, "blind_yes_rate", base)
    out = {"rules": dec, "excluded_exploratory": expl, "rule_a": {"order": rk["order"],
                                                                  "excluded_memorized": rk["excluded_memorized"]}}
    if not rk["order"]:
        out["rule_a"]["result"] = "no_candidate"
        return out
    best = rk["order"][0]
    base_yes = blind["by_cond"][base]["yes_rate"]
    gain = round(blind["by_cond"][best]["yes_rate"] - base_yes, 4)
    out["rule_a"].update({"selected": best, "yes_rate": blind["by_cond"][best]["yes_rate"], "base_yes_rate": base_yes,
                          "gain_over_base": gain, "gain_ok": gain >= ra["min_gain_over_base"]})
    a = auto[best]
    front_yes = blind["by_cond"][best]["by_group"]["front"]["yes_rate"]
    trained = [r for r in summ["images"].values() if r["cond"] == best and r["group"] in rb["trained_angles"]]
    checks = {
        "front_blind_yes": {"value": front_yes, "min": rb["front_blind_yes_min"]},
        "front_angle_ok": {"value": a["by_group"]["front"]["angle_dir_ok_rate"], "min": rb["front_angle_ok_min"]},
        "trained_angle_ok": {"value": rate(trained, "angle_dir_ok"), "min": rb["trained_angle_ok_min"],
                             "n": len(trained)},
        "memorized_rate": {"value": a["memorized_rate"], "max": rb["memorized_rate_max"]}}
    for k, c in checks.items():
        c["ok"] = c["value"] >= c["min"] if "min" in c else c["value"] <= c["max"]
        c["gap"] = round(c["value"] - (c["min"] if "min" in c else c["max"]), 4)
    out["rule_b"] = {"checks": checks, "record_only": {g: a["by_group"].get(g) for g in rb["record_only_angles"]},
                     "start_bootstrap": out["rule_a"]["gain_ok"] and all(c["ok"] for c in checks.values())}
    return out


# ---------------------------------------------------------------- v0.1 年齡 2×2（v01_age2x2）


def age2x2_conditions(bc, ctl, dec):
    """bc = blind_summary.by_cond、ctl = 對照組名稱、dec = decision 規則。回傳各條件的判定（不含 record_only）。"""
    eff, flag = dec["effective"], dec["flag_yes_drop"]
    res = {}
    for c in bc:
        if c == ctl:
            continue
        x, k = bc[c], bc[ctl]
        old_ok = x["old_rate"] <= round(k["old_rate"] - eff["old_rate_drop_min"], 4)
        no_ok = x["no_rate"] <= round(k["no_rate"] + eff["no_rate_max_vs_control"], 4)
        res[c] = {"old_rate": x["old_rate"], "control_old_rate": k["old_rate"], "old_ok": old_ok,
                  "no_rate": x["no_rate"], "control_no_rate": k["no_rate"], "no_ok": no_ok, "effective": old_ok and no_ok,
                  "flag_yes_drop": x["yes_rate"] <= round(k["yes_rate"] - flag["yes_rate_drop_min"], 4)
                  and x["old_rate"] < k["old_rate"]}
    return res


# ---------------------------------------------------------------- m6_base run002


def m6_run002_c1(yes, dc):
    """(1) B' 的「是」張數 ≥ B ＋ min_yes_gain_vs_B。"""
    return yes["Bp"] >= yes["B"] + dc["min_yes_gain_vs_B"]


def m6_run002_verdict(c1, c2, skipped):
    """c2：True／False，或 None（樣本不足或略過）。回傳 (valid, verdict)。"""
    valid = bool(c1 and c2)
    verdict = ("B' 有效" if valid else ("B' 無效（依 (1)；(2) 未評估）" if skipped
               else ("B' 無效（(2) 樣本不足）" if c2 is None else "B' 無效")))
    return valid, verdict


# ---------------------------------------------------------------- v0.2


def v02_criteria(imgs, dc, gen_sel=lambda r: True):
    """imgs = blind_summary.images 的值；dc = decision.yaml。gen_sel 篩選生成器（正式判定用全部）。"""
    def stats(sel):
        rs = [r for r in imgs if sel(r)]
        n = len(rs)
        return {"n": n, "yes": sum(r["label"] == "yes" for r in rs), "old": sum(bool(r["old"]) for r in rs)}

    v2, v1 = stats(lambda r: r["version"] == "v02" and gen_sel(r)), stats(lambda r: r["version"] == "v01" and gen_sel(r))
    old2, old1 = Fraction(v2["old"], v2["n"]), Fraction(v1["old"], v1["n"])
    yes2, yes1 = Fraction(v2["yes"], v2["n"]), Fraction(v1["yes"], v1["n"])
    c1 = old2 <= old1 + Fraction(dc["criteria"]["old_rate_max_vs_v01"]).limit_denominator(1000)
    c2 = yes2 >= yes1 + Fraction(dc["criteria"]["yes_rate_min_vs_v01"]).limit_denominator(1000)
    return {"v02": {**v2, "old_rate": round(float(old2), 4), "yes_rate": round(float(yes2), 4)},
            "v01": {**v1, "old_rate": round(float(old1), 4), "yes_rate": round(float(yes1), 4)},
            "1_old_rate_v02_le_v01_minus_20pp": bool(c1), "2_yes_rate_v02_ge_v01": bool(c2),
            "1_possible": old1 >= Fraction(1, 5), "valid": bool(c1 and c2)}
