"""評審特徵篩選實驗（train 環境，只用 CPU；configs\\judge\\featsel.yaml、docs/judge-featsel-plan.md）。

兩種考試（同一套模型方法，沿用 judge_train.py：補值 → 標準化 → L2 logistic；C 由訓練折內的分組內層交叉驗證選）：
- E1：依原圖分組 5 折（同 stage3 的切分與種子）。
- E2：留一場次（場次 = labels.csv 的 source）。每次一整場當測試集；訓練排除該場，以及與該場同組的列（同像素圖跨場次）。
  各場的測試預測合併後算指標（判定用），另列每一場。
P(是)：只用是／不是（不確定排除，同 stage3 的 A）。P(old)：train_old 列（備註含 old = 1）。
P(old) 另報「同一場次內 AUC」（每場只拿自己的圖算 AUC，正負例都 ≥ 3 的場次，以 n 加權平均）與「跨場次 AUC」（E2 合併）。
比較組：dumb（參考）、hand（基準）、hand+<candidate>（featsel.yaml 的 candidates，每次只加一項）。
判定（featsel.yaml decision，事先定好）：E2 中 hand+X 的合併 AUC − hand 的合併 AUC ≥ 0.030 才採用；P(是)、P(old) 分開。
只讀 <out_dir>\\v3\\ 的 labels.csv、features.csv 與候選特徵檔；不讀任何圖片。輸出 <out_dir>\\v3\\featsel\\<名稱>\\。

用法（run_judge.ps1 -Mode featsel 會設定 LUMEN_JUDGE_STAGE）：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge_featsel.py --sets dumb hand --name baseline
    ... --sets dumb hand hand+dreamsim --name dreamsim
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[2]
FCFG = yaml.safe_load((APP / "configs" / "judge" / "featsel.yaml").read_text(encoding="utf-8"))
os.environ.setdefault("LUMEN_JUDGE_STAGE", FCFG["stage"])
if os.environ["LUMEN_JUDGE_STAGE"] != FCFG["stage"]:
    sys.exit(f"LUMEN_JUDGE_STAGE={os.environ['LUMEN_JUDGE_STAGE']} 與 featsel.yaml 的 stage {FCFG['stage']} 不同")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_train as jt  # noqa: E402  （載入時依 LUMEN_JUDGE_STAGE 讀 v3 的資料表與特徵）

S3 = jt.S3
DST = jt.OUT / FCFG["out_subdir"]


# ---------- 候選特徵：hand+X ----------
def load_candidate(name):
    c = FCFG["candidates"][name]
    p = jt.OUT / c["file"]
    if not p.exists():
        sys.exit(f"缺少候選特徵檔 {p}")
    rows = {r["sha256"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}
    return c["columns"], rows


EXTRA = {}   # 候選名稱 → (欄位, {sha256: row})


class FDesign(jt.Design):
    """在 judge_train.Design 上加 hand+<候選>：hand 的欄位＋候選欄位（缺值同樣補訓練折中位數）。"""

    def names(self):
        if self.fset.startswith("hand+"):
            return list(jt.HAND) + list(EXTRA[self.fset[5:]][0])
        return super().names()

    def raw(self, rows):
        if self.fset.startswith("hand+"):
            cols, feats = EXTRA[self.fset[5:]]
            base = np.array([[jt.fnum(jt.FEATS[r["sha256"]].get(k)) for k in jt.HAND] for r in rows])
            add = np.array([[jt.fnum((feats.get(r["sha256"]) or {}).get(k)) for k in cols] for r in rows])
            return np.hstack([base, add])
        return super().raw(rows)


jt.Design = FDesign   # judge_train.fit() 以模組全域名稱建立 Design


# ---------- 考試 ----------
def e1(fs, rows, y, fold):
    p, Cs, _ = jt.cv_run(fs, rows, y, np.ones(len(rows)), np.ones(len(rows), bool), fold)
    return p, Cs


def e2(fs, rows, y):
    """留一場次：回傳合併預測（rows 順序）與每場的 C、訓練列數、排除的同組列數。"""
    p = np.full(len(rows), np.nan)
    info = {}
    for s in sorted({r["source"] for r in rows}):
        te = [i for i, r in enumerate(rows) if r["source"] == s]
        g_te = {rows[i]["group"] for i in te}
        tr = [i for i, r in enumerate(rows) if r["source"] != s and r["group"] not in g_te]
        n_drop = sum(1 for r in rows if r["source"] != s and r["group"] in g_te)
        ytr = y[tr]
        if len(set(ytr.tolist())) < 2:
            sys.exit(f"E2 {s}：訓練列只有一類")
        pp, C = jt.train_predict(fs, [rows[i] for i in tr], ytr, np.ones(len(tr)), np.ones(len(tr), bool),
                                 [rows[i] for i in te])
        p[te] = pp
        info[s] = {"C": C, "train_n": len(tr), "dropped_same_group": n_drop}
    return p, info


def within_session(rows, y, p):
    ws = FCFG["within_session"]
    per, num, den = {}, 0.0, 0
    for s in sorted({r["source"] for r in rows}):
        sel = np.array([r["source"] == s for r in rows])
        pos, neg = int(y[sel].sum()), int((1 - y[sel]).sum())
        a = jt.safe_auc(y[sel], p[sel]) if pos >= ws["min_pos"] and neg >= ws["min_neg"] else None
        per[s] = {"n": int(sel.sum()), "pos": pos, "auc": None if a is None else round(a, 3)}
        if a is not None:
            num += a * sel.sum()
            den += int(sel.sum())
    return {"weighted_mean_auc": round(num / den, 3) if den else None, "sessions_used": sum(v["auc"] is not None for v in per.values()),
            "per_session": per}


def boot_delta(rows, y, pa, pb):
    """AUC(pb) − AUC(pa) 的 bootstrap 95% 區間（以組為單位重抽；只記錄）。"""
    b = FCFG["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    groups = np.array([r["group"] for r in rows])
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(b["n"]):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        a1, a2 = jt.safe_auc(y[sel], pa[sel]), jt.safe_auc(y[sel], pb[sel])
        if a1 is not None and a2 is not None:
            d.append(a2 - a1)
    return [round(float(q), 3) for q in np.quantile(d, [0.025, 0.975])]


def run_judge(judge, rows, y, sets):
    ycls = y.astype(int)
    fold = jt.outer_folds(rows, ycls, np.array([r["group"] for r in rows]))
    out, preds, dumb = {}, {}, {}
    for fs in sets:
        t = time.time()
        p1, Cs1 = e1(fs, rows, y, fold)
        p2, info2 = e2(fs, rows, y)
        preds[fs] = (p1, p2)
        r = {}
        for ex, p in (("E1", p1), ("E2", p2)):
            ov = jt.metrics(y, p)
            grp = jt.by_group(rows, y, p)
            r[ex] = {"overall": ov, "groups": grp, "within_session": within_session(rows, y, p)}
            if fs == "dumb":
                dumb[ex] = ov["auc"]
            else:
                r[ex]["pass"] = jt.pass_checks(judge, ov, dumb[ex], grp)
                r[ex]["all_pass"] = all(c["met"] for c in r[ex]["pass"])
                r[ex]["dumb_gap"] = round(ov["auc"] - dumb[ex], 3)
        r["E1"]["C_per_fold"] = Cs1
        r["E2"]["per_session_fit"] = info2
        r["top10"] = jt.top_features(fs, rows, y, np.ones(len(rows)), np.ones(len(rows), bool))
        r["seconds"] = round(time.time() - t, 1)
        out[fs] = r
        print(f"  {judge} {fs}: E1 AUC {r['E1']['overall']['auc']}、E2 AUC {r['E2']['overall']['auc']}（{r['seconds']} 秒）",
              flush=True)
    # 候選 vs hand
    dec = FCFG["decision"]
    for fs in sets:
        if not fs.startswith("hand+"):
            continue
        cmp = {}
        for k, ex in enumerate(("E1", "E2")):
            a0, a1 = out["hand"][ex]["overall"]["auc"], out[fs][ex]["overall"]["auc"]
            cmp[ex] = {"hand_auc": a0, "cand_auc": a1, "delta": round(a1 - a0, 3),
                       "bootstrap_95": boot_delta(rows, y, preds["hand"][k], preds[fs][k])}
            cmp[ex]["within_session_delta"] = (
                None if out[fs][ex]["within_session"]["weighted_mean_auc"] is None else
                round(out[fs][ex]["within_session"]["weighted_mean_auc"] - out["hand"][ex]["within_session"]["weighted_mean_auc"], 3))
        cmp["adopt"] = cmp[dec["exam"]]["delta"] >= dec["min_delta_auc"] - 1e-9
        out[fs]["vs_hand"] = cmp
    return out, preds


def git_head():
    try:
        h = subprocess.run(["git", "-C", str(APP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(APP), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return h + (" (dirty)" if dirty else "")
    except OSError:
        return None


def report(res, name):
    L = [f"# 評審特徵篩選：{name}（自動產生，不做結論）", "",
         f"資料：{jt.OUT}（stage {os.environ['LUMEN_JUDGE_STAGE']}）；git {res['git_commit']}；門檻 {S3['threshold']}", "",
         "E1 = 依原圖分組 5 折；E2 = 留一場次（合併預測）。判定只看 E2 的 AUC 差（≥ 0.030），其餘只記錄。", ""]
    for judge, title in (("yes", "P(是)"), ("old", "P(old)")):
        d = res[judge]
        L += [f"## {title}（{d['data']['rows']} 列，正例 {d['data']['pos']}，{d['data']['sessions']} 場，{d['data']['groups']} 組）", "",
              "| 比較組 | E1 一致率 | E1 AUC | E1 場內 AUC | E2 一致率 | E2 AUC（跨場次） | E2 場內 AUC | E1 及格 | E2 及格 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for fs, r in d["sets"].items():
            def ok(ex):
                return "—" if "pass" not in r[ex] else ("全部符合" if r[ex]["all_pass"] else
                       "不符合：" + "；".join(c["criterion"] for c in r[ex]["pass"] if not c["met"]))
            L.append(f"| {fs} | {r['E1']['overall']['agree']} | {r['E1']['overall']['auc']} | "
                     f"{r['E1']['within_session']['weighted_mean_auc']} | {r['E2']['overall']['agree']} | "
                     f"{r['E2']['overall']['auc']} | {r['E2']['within_session']['weighted_mean_auc']} | {ok('E1')} | {ok('E2')} |")
        if judge == "old":
            L += ["", "old 召回率：" + "、".join(f"{fs} E1 {r['E1']['overall'].get('recall')}／E2 {r['E2']['overall'].get('recall')}"
                                               for fs, r in d["sets"].items())]
        for fs, r in d["sets"].items():
            if "vs_hand" in r:
                v = r["vs_hand"]
                L += ["", f"**{fs} vs hand**：E2 差 {v['E2']['delta']}（bootstrap {v['E2']['bootstrap_95']}）→ "
                          f"{'採用' if v['adopt'] else '不採用'}；E1 差 {v['E1']['delta']}（只記錄）"]
        L += ["", "### 每一場（E2：該場當測試集）", "", "| 場次 | n | 正例 | " + " | ".join(f"{fs} AUC" for fs in d["sets"]) + " |",
              "|---|---|---|" + "---|" * len(d["sets"])]
        for s, m in next(iter(d["sets"].values()))["E2"]["groups"]["source"].items():
            L.append(f"| {s} | {m['n']} | {m['pos']} | " + " | ".join(str(r["E2"]["groups"]["source"][s]["auc"]) for r in d["sets"].values()) + " |")
        L += ["", "### 依圖片類型、表情（E1 一致率／E2 一致率，n）", ""]
        for key in ("type", "expression", "angle"):
            sets = list(d["sets"])
            L += [f"| {key} | n | " + " | ".join(sets) + " |", "|---|---|" + "---|" * len(sets)]
            for v, m in d["sets"][sets[0]]["E1"]["groups"][key].items():
                L.append(f"| {v} | {m['n']} | " + " | ".join(
                    f"{d['sets'][fs]['E1']['groups'][key][v]['agree']}／{d['sets'][fs]['E2']['groups'][key][v]['agree']}" for fs in sets) + " |")
            L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="dumb hand [hand+<candidate> ...]")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.sets[:2] != ["dumb", "hand"]:
        sys.exit("--sets 必須以 dumb hand 開頭（笨模型與基準）")
    for fs in args.sets[2:]:
        if not fs.startswith("hand+") or fs[5:] not in FCFG["candidates"]:
            sys.exit(f"未知比較組 {fs}")
        if len(fs[5:].split("+")) != 1:
            sys.exit("每次只加一項")
        EXTRA[fs[5:]] = load_candidate(fs[5:])
    t0 = time.time()
    dst = DST / args.name
    dst.mkdir(parents=True, exist_ok=True)
    res = {"name": args.name, "sets": args.sets, "stage": os.environ["LUMEN_JUDGE_STAGE"], "data_dir": str(jt.OUT),
           "featsel_config": FCFG, "stage_config": S3, "git_commit": git_head(),
           "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Y_rows = [r for r in jt.LABELS if r["train_yes"] == "1"]
    Y_y = np.array([1.0 if r["label"] == "yes" else 0.0 for r in Y_rows])
    O_rows = [r for r in jt.LABELS if r["train_old"] == "1"]
    O_y = np.array([float(r["old"]) for r in O_rows])
    oof = []
    for judge, rows, y in (("yes", Y_rows, Y_y), ("old", O_rows, O_y)):
        print(f"[{time.time() - t0:.0f}s] {judge}：{len(rows)} 列", flush=True)
        sets, preds = run_judge(judge, rows, y, args.sets)
        res[judge] = {"data": {"rows": len(rows), "pos": int(y.sum()), "groups": len({r['group'] for r in rows}),
                               "sessions": len({r['source'] for r in rows})}, "sets": sets}
        for i, r in enumerate(rows):
            oof.append({"judge": judge, "source": r["source"], "blind_id": r["blind_id"], "sha256": r["sha256"],
                        "group": r["group"], "type": r["type"], "y": y[i],
                        **{f"{fs}_{ex}": round(float(preds[fs][k][i]), 4) for fs in args.sets for k, ex in enumerate(("E1", "E2"))}})
    res["seconds"] = round(time.time() - t0, 1)
    (dst / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(dst / "oof.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(oof[0]))
        w.writeheader()
        w.writerows(oof)
    (dst / "report.md").write_text(report(res, args.name), encoding="utf-8")
    print(f"[{res['seconds']}s] 完成 → {dst}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
