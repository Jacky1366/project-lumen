"""Lumen Judge 階段 3：離線訓練與驗證（train 環境：numpy、scikit-learn；docs/judge-plan.md 第 4、5、9、11 節）。
唯讀 <out_dir> 的 labels.csv、features.csv、clip.npz；不生成、不讀任何圖片。輸出 <out_dir>\\stage3\\：
results.json（全部數字）、oof.csv（每個標記的測試折預測）、report.md（人看的表）。

兩個評審分開：P(是)（train_yes 列；是=1、不是=0）、P(old)（train_old 列；備註含 old=1）。
比較組（同一切分）：dumb（只有圖片類型＋角度的 one-hot）、arcface（對 Ref1／Ref2／錨點相似度、d）、
hand（features.csv 全部數值特徵，含 arcface）、clip（hand ＋ CLIP 緊密／寬裁切各 16 個主成分）。
模型：缺值補訓練折中位數 → 標準化 → L2 logistic regression；C 由訓練折內的分組內層交叉驗證（AUC）選。
驗證：
- 分組 5 折（StratifiedGroupKFold，組 = 原圖群組，同組不跨折）；指標取測試折。
- 留一來源：整個來源當測試，訓練時另外排除與測試來源同組的列（同像素重複圖跨來源，例如 m3b／v0 試點）。
- P(是) 的「不確定」：A（排除；正式）與 B（不確定 = 一筆是＋一筆不是，各權重 0.5；對照）；兩者都在 A 的測試列上評分。
  A 的模型另對不確定的圖給機率（同組所在的測試折），列出分布。
- FLUX.2 的 77 個是／不是標記（96 張扣掉不確定）：以全部 train_yes 訓練後預測；另報「排除與 FLUX.2 同組的訓練列」。
- P(old)：另報每個來源內部的 AUC（測試折預測限制在該來源內）、以及排除不掛 LoRA 的圖（訓練與測試都排除）。
- 重要特徵：以全部訓練列擬合，列標準化係數絕對值前 10 名（正 = 越大越偏向是／old）。

用法：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe -X utf8 scripts\\lumen\\judge_train.py
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

APP = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((APP / "configs" / "judge" / "judge.yaml").read_text(encoding="utf-8"))
STAGE = os.environ.get("LUMEN_JUDGE_STAGE", "stage3")   # stage3（v1）或 stage3_v2（docs/judge-plan.md 15.3）
S3 = CFG[STAGE]
OUT = Path(CFG["out_dir"]) / S3.get("data_subdir", "")   # v1：<out_dir>；v2：<out_dir>\v2
DST = OUT / S3["out_subdir"]
ARCFACE = ["sim_ref1", "sim_ref2", "d_ref2_minus_ref1", "sim_anchor"]
NONFEAT = {"sha256", "face", "n_faces", "bbox"}
FSETS = ["dumb", "arcface", "hand", "clip"]
GROUP_KEYS = ["angle", "expression", "type", "source"]

# ---------- 資料 ----------
LABELS = list(csv.DictReader(open(OUT / "labels.csv", encoding="utf-8")))
FEATS = {r["sha256"]: r for r in csv.DictReader(open(OUT / "features.csv", encoding="utf-8"))}
HAND = [k for k in next(iter(FEATS.values())) if k not in NONFEAT]
_clip = np.load(OUT / "clip.npz")
CLIP_IDX = {s: i for i, s in enumerate(_clip["sha256"])}
CLIP = {k: _clip[k].astype(np.float64) for k in ("tight", "wide")}
TYPES = sorted({r["type"] for r in LABELS})
ANGLES = sorted({r["angle"] for r in LABELS})


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


class Design:
    """把列轉成特徵矩陣；需要擬合的步驟（CLIP PCA、補值、標準化）只用訓練列。"""

    def __init__(self, fset, train_rows):
        self.fset = fset
        self.pca = {}
        if fset == "clip":
            shas = sorted({r["sha256"] for r in train_rows})
            for k in ("tight", "wide"):
                X = CLIP[k][[CLIP_IDX[s] for s in shas]]
                self.pca[k] = PCA(S3["clip_pca"], random_state=S3["seed"]).fit(X)
        Xtr = self.raw(train_rows)
        self.med = np.nanmedian(Xtr, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        Xf = self._fill(Xtr)
        self.mu, self.sd = Xf.mean(0), Xf.std(0)
        self.sd[self.sd == 0] = 1.0

    def names(self):
        if self.fset == "dumb":
            return [f"type={t}" for t in TYPES] + [f"angle={a}" for a in ANGLES]
        if self.fset == "arcface":
            return list(ARCFACE)
        n = list(HAND)
        if self.fset == "clip":
            n += [f"clip_{k}_pc{i + 1}" for k in ("tight", "wide") for i in range(S3["clip_pca"])]
        return n

    def raw(self, rows):
        if self.fset == "dumb":
            return np.array([[float(r["type"] == t) for t in TYPES] + [float(r["angle"] == a) for a in ANGLES]
                             for r in rows])
        cols = ARCFACE if self.fset == "arcface" else HAND
        X = np.array([[fnum(FEATS[r["sha256"]].get(k)) for k in cols] for r in rows])
        if self.fset == "clip":
            idx = [CLIP_IDX[r["sha256"]] for r in rows]
            X = np.hstack([X] + [self.pca[k].transform(CLIP[k][idx]) for k in ("tight", "wide")])
        return X

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def __call__(self, rows):
        return (self._fill(self.raw(rows)) - self.mu) / self.sd


def logreg(C):
    return LogisticRegression(C=C, max_iter=5000)


def safe_auc(y, p, w=None):
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return None
    return float(roc_auc_score(y, p, sample_weight=w))


def fit(fset, rows, y, w, groups, hard):
    """內層分組交叉驗證選 C（AUC 只在 hard 列上算），再以全部訓練列擬合。回傳 (design, model, C)。"""
    best, bestC = -1.0, None
    ycls = np.where(hard, y, 2).astype(int)
    inner = StratifiedGroupKFold(S3["inner_splits"], shuffle=True, random_state=S3["seed"])
    splits = list(inner.split(np.zeros(len(rows)), ycls, groups))
    for C in S3["c_grid"]:
        ps, ys = [], []
        for tr, te in splits:
            tr_rows = [rows[i] for i in tr]
            d = Design(fset, tr_rows)
            m = logreg(C).fit(d(tr_rows), y[tr], sample_weight=w[tr])
            te = te[hard[te]]
            ps.append(m.predict_proba(d([rows[i] for i in te]))[:, 1])
            ys.append(y[te])
        a = safe_auc(np.concatenate(ys), np.concatenate(ps))
        if a is not None and a > best:
            best, bestC = a, C
    d = Design(fset, rows)
    return d, logreg(bestC).fit(d(rows), y, sample_weight=w), bestC


def metrics(y, p, thr=None):
    thr = S3["threshold"] if thr is None else thr
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return {"n": 0}
    pred = p >= thr
    pos = y == 1
    m = {"n": int(len(y)), "pos": int(pos.sum()), "agree": round(float((pred == pos).mean()), 3),
         "auc": None, "majority_agree": round(float(max(pos.mean(), 1 - pos.mean())), 3),
         "mean_p": round(float(p.mean()), 3)}
    a = safe_auc(y, p)
    m["auc"] = round(a, 3) if a is not None else None
    if pos.any():
        m["recall"] = round(float(pred[pos].mean()), 3)
    if pred.any():
        m["precision"] = round(float(pos[pred].mean()), 3)
    return m


def calib(y, p, bins=10):
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = (p >= lo) & ((p < hi) if b < bins - 1 else (p <= hi))
        if sel.any():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(sel.sum()), "mean_p": round(float(p[sel].mean()), 3),
                        "obs": round(float(np.asarray(y)[sel].mean()), 3)})
    return out


def by_group(rows, y, p):
    res = {}
    for key in GROUP_KEYS:
        vals = sorted({r[key] for r in rows})
        res[key] = {}
        for v in vals:
            sel = np.array([r[key] == v for r in rows])
            res[key][v] = metrics(y[sel], p[sel])
    return res


# ---------- 交叉驗證 ----------
def outer_folds(rows, ycls, groups):
    sgk = StratifiedGroupKFold(S3["n_splits"], shuffle=True, random_state=S3["seed"])
    fold = np.full(len(rows), -1)
    for k, (_, te) in enumerate(sgk.split(np.zeros(len(rows)), ycls, groups)):
        fold[te] = k
    return fold


def cv_run(fset, rows, y, w, hard, fold, extra_rows=None, extra_fold=None):
    """回傳 hard 列的測試折預測（rows 順序；非 hard 為 nan）、各折 C、extra_rows 的預測。"""
    groups = np.array([r["group"] for r in rows])
    p = np.full(len(rows), np.nan)
    pe = np.full(len(extra_rows or []), np.nan)
    Cs = []
    for k in range(S3["n_splits"]):
        tr, te = np.where(fold != k)[0], np.where((fold == k) & hard)[0]
        tr_rows = [rows[i] for i in tr]
        d, m, C = fit(fset, tr_rows, y[tr], w[tr], groups[tr], hard[tr])
        Cs.append(C)
        p[te] = m.predict_proba(d([rows[i] for i in te]))[:, 1]
        if extra_rows:
            sel = np.where(extra_fold == k)[0]
            if len(sel):
                pe[sel] = m.predict_proba(d([extra_rows[i] for i in sel]))[:, 1]
    return p, Cs, pe


def top_features(fset, rows, y, w, hard, n=10):
    groups = np.array([r["group"] for r in rows])
    d, m, C = fit(fset, rows, y, w, groups, hard)
    coef = m.coef_[0]
    order = np.argsort(-np.abs(coef))[:n]
    return {"C": C, "top": [{"feature": d.names()[i], "coef": round(float(coef[i]), 3)} for i in order]}


def train_predict(fset, tr_rows, y, w, hard, te_rows):
    groups = np.array([r["group"] for r in tr_rows])
    d, m, C = fit(fset, tr_rows, y, w, groups, hard)
    return m.predict_proba(d(te_rows))[:, 1], C


def loso(fset, rows, y, sources):
    """留一來源：訓練排除該來源，以及與該來源同組的列。"""
    res = {}
    for s in sources:
        te = [i for i, r in enumerate(rows) if r["source"] == s]
        g_te = {rows[i]["group"] for i in te}
        tr = [i for i, r in enumerate(rows) if r["source"] != s and r["group"] not in g_te]
        n_drop = sum(1 for r in rows if r["source"] != s and r["group"] in g_te)
        p, C = train_predict(fset, [rows[i] for i in tr], y[tr], np.ones(len(tr)), np.ones(len(tr), bool),
                             [rows[i] for i in te])
        res[s] = dict(metrics(y[te], p), C=C, train_n=len(tr), dropped_same_group=n_drop)
    return res


def pass_checks(judge, overall, dumb_auc, groups):
    t = S3["min_group_n"]
    chk = []
    if judge == "yes":
        chk.append(("一致率 ≥ 0.64", overall["agree"], overall["agree"] >= 0.64))
        chk.append(("AUC ≥ 0.75", overall["auc"], overall["auc"] >= 0.75))
    else:
        chk.append(("AUC ≥ 0.75", overall["auc"], overall["auc"] >= 0.75))
        chk.append(("old 召回率 ≥ 0.6", overall.get("recall"), (overall.get("recall") or 0) >= 0.6))
    chk.append((f"AUC ≥ 笨模型 {dumb_auc} ＋ 0.05", overall["auc"], overall["auc"] >= round(dumb_auc + 0.05, 3)))
    low = [(f"{k}={v}", m["agree"]) for k in ("type", "expression") for v, m in groups[k].items()
           if m["n"] >= t and m["agree"] < 0.55]
    chk.append((f"圖片類型、表情組（n ≥ {t}）一致率都 ≥ 0.55", low or "全部 ≥ 0.55", not low))
    return [{"criterion": c, "value": v, "met": bool(ok)} for c, v, ok in chk]


def main():
    t0 = time.time()
    DST.mkdir(parents=True, exist_ok=True)
    res = {"config": S3, "feature_sets": {}, "yes": {}, "old": {}}
    oof_cols = {}

    # ---------- P(是) ----------
    soft = [r for r in LABELS if r["train_yes_soft"] == "1"]
    lab = np.array([r["label"] for r in soft])
    hard = lab != "unsure"
    ycls = np.select([lab == "yes", lab == "no"], [1, 0], 2)
    groups = np.array([r["group"] for r in soft])
    fold = outer_folds(soft, ycls, groups)
    # A：只用 hard 列訓練；不確定的列在所屬折上預測
    A_rows = [r for r, h in zip(soft, hard) if h]
    A_y = (lab[hard] == "yes").astype(float)
    A_fold = fold[hard]
    U_rows = [r for r, h in zip(soft, hard) if not h]
    U_fold = fold[~hard]
    # B：不確定 = 兩筆（是、不是）各權重 0.5
    B_rows = A_rows + U_rows + U_rows
    B_y = np.concatenate([A_y, np.ones(len(U_rows)), np.zeros(len(U_rows))])
    B_w = np.concatenate([np.ones(len(A_rows)), np.full(2 * len(U_rows), 0.5)])
    B_hard = np.concatenate([np.ones(len(A_rows), bool), np.zeros(2 * len(U_rows), bool)])
    B_fold = np.concatenate([A_fold, U_fold, U_fold])
    flux2 = [r for r in LABELS if r["extra_test_flux2"] == "1"]
    f2y = np.array([1.0 if r["label"] == "yes" else 0.0 for r in flux2])
    f2g = {r["group"] for r in flux2}
    yes_sources = sorted({r["source"] for r in A_rows})
    res["yes"]["data"] = {"rows_A": len(A_rows), "pos": int(A_y.sum()), "unsure_rows": len(U_rows),
                          "flux2_rows": len(flux2), "groups": len(set(groups)),
                          "fold_sizes": [int((A_fold == k).sum()) for k in range(S3["n_splits"])]}
    dumb_auc = {}
    for fs in FSETS:
        print(f"[{time.time() - t0:.0f}s] 是：{fs}", flush=True)
        pA, CsA, pU = cv_run(fs, A_rows, A_y, np.ones(len(A_rows)), np.ones(len(A_rows), bool), A_fold,
                             U_rows, U_fold)
        pB, CsB, _ = cv_run(fs, B_rows, B_y, B_w, B_hard, B_fold)
        pB = pB[:len(A_rows)]
        ov = metrics(A_y, pA)
        grp = by_group(A_rows, A_y, pA)
        if fs == "dumb":
            dumb_auc["yes"] = ov["auc"]
        tr_ok = [i for i, r in enumerate(A_rows) if r["group"] not in f2g]
        pf_all, _ = train_predict(fs, A_rows, A_y, np.ones(len(A_rows)), np.ones(len(A_rows), bool), flux2)
        pf_ex, _ = train_predict(fs, [A_rows[i] for i in tr_ok], A_y[tr_ok], np.ones(len(tr_ok)),
                                 np.ones(len(tr_ok), bool), flux2)
        res["yes"][fs] = {
            "A": {"overall": ov, "C_per_fold": CsA, "calibration": calib(A_y, pA), "groups": grp},
            "B": {"overall": metrics(A_y, pB), "C_per_fold": CsB, "groups": by_group(A_rows, A_y, pB)},
            "unsure_pred": {"n": len(pU), "quantiles": [round(float(q), 3) for q in np.quantile(pU, [.1, .25, .5, .75, .9])],
                            "frac_0.3_0.7": round(float(((pU >= .3) & (pU <= .7)).mean()), 3),
                            "yes_rows_median": round(float(np.median(pA[A_y == 1])), 3),
                            "no_rows_median": round(float(np.median(pA[A_y == 0])), 3)},
            "flux2": {"train_all": metrics(f2y, pf_all),
                      "train_excl_same_group": dict(metrics(f2y, pf_ex), train_n=len(tr_ok))},
            "loso": loso(fs, A_rows, A_y, yes_sources),
        }
        if fs != "dumb":
            res["yes"][fs]["pass"] = pass_checks("yes", ov, dumb_auc["yes"], grp)
            res["yes"][fs]["dumb_gap"] = round(ov["auc"] - dumb_auc["yes"], 3)
        res["yes"][fs]["top10"] = top_features(fs, A_rows, A_y, np.ones(len(A_rows)), np.ones(len(A_rows), bool))
        oof_cols[("yes", fs)] = {id(r): v for r, v in zip(A_rows, pA)}
        oof_cols[("yes_unsure", fs)] = {id(r): v for r, v in zip(U_rows, pU)}

    # ---------- P(old) ----------
    O_rows = [r for r in LABELS if r["train_old"] == "1"]
    O_y = np.array([float(r["old"]) for r in O_rows])
    O_g = np.array([r["group"] for r in O_rows])
    O_fold = outer_folds(O_rows, O_y.astype(int), O_g)
    old_sources = sorted({r["source"] for r in O_rows})
    X_keep = np.array([r["type"] != "no_lora" for r in O_rows])
    res["old"]["data"] = {"rows": len(O_rows), "pos": int(O_y.sum()), "groups": len(set(O_g)),
                          "fold_sizes": [int((O_fold == k).sum()) for k in range(S3["n_splits"])],
                          "rows_excl_no_lora": int(X_keep.sum()), "pos_excl_no_lora": int(O_y[X_keep].sum())}
    ones = np.ones(len(O_rows))
    for fs in FSETS:
        print(f"[{time.time() - t0:.0f}s] old：{fs}", flush=True)
        p, Cs, _ = cv_run(fs, O_rows, O_y, ones, ones.astype(bool), O_fold)
        ov = metrics(O_y, p)
        grp = by_group(O_rows, O_y, p)
        if fs == "dumb":
            dumb_auc["old"] = ov["auc"]
        Xr = [r for r, k in zip(O_rows, X_keep) if k]
        px, Csx, _ = cv_run(fs, Xr, O_y[X_keep], ones[X_keep], X_keep[X_keep], O_fold[X_keep])
        res["old"][fs] = {
            "overall": ov, "C_per_fold": Cs, "calibration": calib(O_y, p), "groups": grp,
            "within_source_auc": {s: grp["source"][s].get("auc") for s in old_sources},
            "excl_no_lora": {"overall": metrics(O_y[X_keep], px), "C_per_fold": Csx},
            "loso": loso(fs, O_rows, O_y, old_sources),
        }
        if fs != "dumb":
            res["old"][fs]["pass"] = pass_checks("old", ov, dumb_auc["old"], grp)
            res["old"][fs]["dumb_gap"] = round(ov["auc"] - dumb_auc["old"], 3)
        res["old"][fs]["top10"] = top_features(fs, O_rows, O_y, ones, ones.astype(bool))
        oof_cols[("old", fs)] = {id(r): v for r, v in zip(O_rows, p)}

    res["dumb_auc"] = dumb_auc
    res["seconds"] = round(time.time() - t0, 1)
    (DST / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = list(oof_cols)
    with open(DST / "oof.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "blind_id", "image_id", "sha256", "group", "type", "angle", "expression", "label", "old"]
                   + [f"p_{a}_{b}" for a, b in cols])
        for r in LABELS:
            vals = [oof_cols[c].get(id(r), "") for c in cols]
            if any(v != "" for v in vals):
                w.writerow([r[k] for k in ("source", "blind_id", "image_id", "sha256", "group", "type", "angle",
                                           "expression", "label", "old")]
                           + [("" if v == "" or np.isnan(v) else round(float(v), 4)) for v in vals])
    (DST / "report.md").write_text(report(res), encoding="utf-8")
    print(f"完成 {res['seconds']} 秒 → {DST}", flush=True)


def report(res):
    L = [f"# Lumen Judge 階段 3 結果（自動產生；不做結論）\n", f"耗時 {res['seconds']} 秒。設定：`{json.dumps(res['config'])}`\n"]
    for judge in ("yes", "old"):
        R = res[judge]
        L.append(f"\n## P({'是' if judge == 'yes' else 'old'})\n\n資料：`{json.dumps(R['data'], ensure_ascii=False)}`\n")
        L.append("| 比較組 | n | 一致率 | 多數類一致率 | AUC | 與笨模型差 | 召回率 | 精確率 | 各折 C |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for fs in FSETS:
            o = R[fs]["A"]["overall"] if judge == "yes" else R[fs]["overall"]
            Cs = R[fs]["A"]["C_per_fold"] if judge == "yes" else R[fs]["C_per_fold"]
            L.append(f"| {fs} | {o['n']} | {o['agree']} | {o['majority_agree']} | {o['auc']} | {R[fs].get('dumb_gap', '—')} | "
                     f"{o.get('recall')} | {o.get('precision')} | {Cs} |")
        L.append("\n### 及格標準逐項\n")
        for fs in FSETS[1:]:
            L.append(f"- **{fs}**：" + "；".join(f"{c['criterion']}：{c['value']} → {'符合' if c['met'] else '不符合'}"
                                              for c in R[fs]["pass"]))
        if judge == "yes":
            L.append("\n### B（不確定當中間值）對照、FLUX.2 額外測試、不確定圖的機率\n")
            L.append("| 比較組 | B 一致率 | B AUC | FLUX.2（全部訓練）一致率／AUC | FLUX.2（排除同組）一致率／AUC（訓練 n） | 不確定圖 P 四分位 | 不確定落在 0.3～0.7 | 是／不是列 P 中位數 |")
            L.append("|---|---|---|---|---|---|---|---|")
            for fs in FSETS:
                b, f, u = R[fs]["B"]["overall"], R[fs]["flux2"], R[fs]["unsure_pred"]
                L.append(f"| {fs} | {b['agree']} | {b['auc']} | {f['train_all']['agree']}／{f['train_all']['auc']} | "
                         f"{f['train_excl_same_group']['agree']}／{f['train_excl_same_group']['auc']}（{f['train_excl_same_group']['train_n']}） | "
                         f"{u['quantiles'][1]}／{u['quantiles'][2]}／{u['quantiles'][3]} | {u['frac_0.3_0.7']} | {u['yes_rows_median']}／{u['no_rows_median']} |")
        else:
            L.append("\n### 排除不掛 LoRA 的圖（訓練與測試都排除）\n")
            for fs in FSETS:
                o = R[fs]["excl_no_lora"]["overall"]
                L.append(f"- {fs}：n {o['n']}、AUC {o['auc']}、一致率 {o['agree']}、召回率 {o.get('recall')}")
        for key in GROUP_KEYS:
            L.append(f"\n### 依 {key}（一致率／AUC；dumb、arcface、hand、clip）\n")
            L.append("| 組 | n | 正類 | dumb | arcface | hand | clip |")
            L.append("|---|---|---|---|---|---|---|")
            g0 = (R["clip"]["A"] if judge == "yes" else R["clip"])["groups"][key]
            for v in g0:
                cells = []
                for fs in FSETS:
                    m = (R[fs]["A"] if judge == "yes" else R[fs])["groups"][key][v]
                    cells.append(f"{m['agree']}／{m['auc']}")
                L.append(f"| {v} | {g0[v]['n']} | {g0[v]['pos']} | " + " | ".join(cells) + " |")
        L.append("\n### 留一來源（一致率／AUC；訓練 n、排除同組列數）\n")
        L.append("| 測試來源 | n | 正類 | dumb | arcface | hand | clip | 訓練 n（clip） | 排除同組 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for s, m0 in R["clip"]["loso"].items():
            cells = [f"{R[fs]['loso'][s]['agree']}／{R[fs]['loso'][s]['auc']}" for fs in FSETS]
            L.append(f"| {s} | {m0['n']} | {m0['pos']} | " + " | ".join(cells) + f" | {m0['train_n']} | {m0['dropped_same_group']} |")
        L.append("\n### 前 10 個特徵（全部訓練列擬合；標準化係數，正 = 越大越偏向正類）\n")
        for fs in FSETS:
            t = R[fs]["top10"]
            L.append(f"- **{fs}**（C {t['C']}）：" + "、".join(f"{x['feature']} {x['coef']:+}" for x in t["top"]))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
