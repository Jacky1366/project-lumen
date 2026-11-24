"""審核 App（issue #4）：建場次（錨點、重複題、拆段）、存檔 API（只新增、409、400）、勾選規則、報告、
前端暫存補存邏輯（Node），以及用 v0.2 第 2 場的 fixtures 重放（盲測＋成對比較）。不需要 L:。"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from lumen.db import REPO, connect
from lumen.review.app import store
from lumen.review.app.replay import Running, build_pair_replay, build_single_replay, post, replay_pairs, replay_single
from lumen.review.blind import brate, merge_rows
from lumen.review.decisions import v02_criteria

FX = REPO / "tests" / "fixtures" / "v02"
RCFG = yaml.safe_load((REPO / "configs" / "review.yaml").read_text(encoding="utf-8"))
NOW = "2026-11-22T00:00:00-08:00"


def rj(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


def fake_sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.db"
    con = connect(p, create=True)
    yield p, con
    con.close()


def add_images(con, keys):
    for k in keys:
        con.execute("INSERT OR IGNORE INTO images (sha, path, imported_at) VALUES (?, ?, ?)", (fake_sha(k), f"x/{k}.png", NOW))
    con.commit()


def history(con, n_sessions=2, per=6, label_of=lambda i: "yes" if i % 2 == 0 else "no", seconds=4.0):
    """過去的「是不是她」場次（錨點候選與估時用）：每張圖在每場都標同樣的答案。"""
    add_images(con, [f"h{i}" for i in range(per)])
    for s in range(n_sessions):
        sid = f"old{s}"
        con.execute("INSERT INTO sessions (id, kind, question, status, imported_at) VALUES (?, 'yes_no', '是不是她', 'labeled', ?)",
                    (sid, NOW))
        for i in range(per):
            con.execute("""INSERT INTO labels (session_id, blind_id, image_sha, label, face_detected, seconds, imported_at)
                           VALUES (?, ?, ?, ?, 1, ?, ?)""", (sid, f"b{i}", fake_sha(f"h{i}"), label_of(i), seconds, NOW))
            con.execute("INSERT OR IGNORE INTO image_files (path, image_sha, role, imported_at) VALUES (?, ?, 'crop', ?)",
                        (f"crops/h{i}.png", fake_sha(f"h{i}"), NOW))
    con.commit()


# ---------------------------------------------------------------- 設定

def test_config_values_are_strings():
    """YAML 會把裸的 yes／no 讀成布林：按鈕值、錨點鍵、理由鍵都必須是字串。"""
    for name, t in RCFG["tasks"].items():
        for v, text, key in t.get("buttons", []):
            assert v in ("yes", "no", "unsure") and isinstance(key, str), (name, v)
    assert set(RCFG["build"]["anchors_per_part"]) == {"yes", "no"}
    assert all(isinstance(r[f], str) for r in RCFG["reasons"] for f in ("k", "t", "key"))
    assert len({r["key"] for r in RCFG["reasons"]}) == len(RCFG["reasons"])
    assert not {r["key"] for r in RCFG["reasons"]} & {"1", "2", "3"}


def test_canon_reasons_and_info(db):
    """#5：正典候選的理由（濃妝、衣著、眼神、閉眼、不清楚、＋眼神溫柔）；核准頁的生成器與翻轉圖標示。"""
    ks = {r["k"]: r for r in RCFG["reasons"]}
    assert {"makeup", "outfit", "gaze", "closed_eyes", "unclear", "gentle_gaze"} <= set(ks)
    assert [k for k, r in ks.items() if r.get("positive")] == ["gentle_gaze"]
    assert RCFG["tasks"]["canon_approve"].get("show_info") and not RCFG["tasks"]["yes_no"].get("show_info")
    _, con = db
    con.execute("INSERT INTO images (sha, path, generator, params, imported_at) VALUES (?, 'a.png', 'FLUX.2 klein 4B', NULL, ?)",
                (fake_sha("a"), NOW))
    con.execute("""INSERT INTO images (sha, path, generator, params, imported_at)
                   VALUES (?, 'b.png', 'FLUX 3 Klein Distilled', '{"derived": "hflip", "from": "x"}', ?)""", (fake_sha("b"), NOW))
    assert store.item_info(con, fake_sha("a")) == {"generator": "FLUX.2 klein 4B", "flip": False}
    assert store.item_info(con, fake_sha("b")) == {"generator": "FLUX 3 Klein Distilled", "flip": True}
    assert store.item_info(con, None) == {"generator": None, "flip": False}


# ---------------------------------------------------------------- 建場次

def test_schema_v2_tables(db):
    _, con = db
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"session_items", "session_events"} <= names
    assert [r[0] for r in con.execute("SELECT version FROM schema_version ORDER BY version")] == [1, 2]
    assert "batch" in {r[1] for r in con.execute("PRAGMA table_info(sessions)")}


def test_build_anchors_repeats_and_ids(db):
    _, con = db
    history(con)
    add_images(con, [f"i{i}" for i in range(30)])
    base = [{"image_sha": fake_sha(f"i{i}"), "crop": f"c/i{i}.png"} for i in range(30)]
    sids = store.build_batch(con, RCFG, "yes_no", base, "t1", seed=1)
    assert sids == ["t1"]
    items = store.items_of(con, "t1")
    anchors = [r for r in items if r["is_anchor"]]
    repeats = [r for r in items if r["is_repeat"]]
    assert len(anchors) == 4 and sorted(r["anchor_expected"] for r in anchors) == ["no", "no", "yes", "yes"]
    assert {r["image_sha"] for r in anchors}.isdisjoint({b["image_sha"] for b in base})   # 錨點不是正式題
    assert len(repeats) == 3                                                            # 30 × 10%
    pos = {r["item_id"]: r["position"] for r in items}
    for r in repeats:
        assert pos[r["item_id"]] - pos[r["repeat_of"]] > RCFG["build"]["repeat_min_gap"]
    assert len(items) == 37 and all(r["item_id"].startswith("r") for r in items)        # 亂數 ID，看不出條件
    assert store.session_row(con, "t1")["page_id"] == store.build_id([dict(r) for r in items])


def test_anchor_prefers_consistent_and_skips_inconsistent(db):
    _, con = db
    history(con, n_sessions=1, per=4)                      # 只標過一次
    # h0 在另一場被標成相反答案 → 前後不一致，不能當錨點
    con.execute("INSERT INTO sessions (id, kind, question, status, imported_at) VALUES ('x', 'yes_no', '是不是她', 'labeled', ?)", (NOW,))
    con.execute("INSERT INTO labels (session_id, blind_id, image_sha, label, face_detected, imported_at) VALUES ('x', 'b', ?, 'no', 1, ?)",
                (fake_sha("h0"), NOW))
    c = store.anchor_candidates(con, set(), 2)
    assert fake_sha("h0") not in {s for s, _ in c["yes"] + c["no"]}
    assert len(c["no"]) == 2 and len(c["yes"]) == 1          # 退而用標過一次的


def test_split_by_minutes_and_120_cap(db):
    _, con = db
    history(con, n_sessions=4, per=6, seconds=30.0)        # 每張約 30 秒 → 15 分鐘約 30 題
    add_images(con, [f"i{i}" for i in range(100)])
    base = [{"image_sha": fake_sha(f"i{i}"), "crop": "c.png"} for i in range(100)]
    sids = store.build_batch(con, RCFG, "yes_no", base, "big", seed=2)
    assert len(sids) > 1 and all(s.startswith("big_p") for s in sids)
    for s in sids:
        n = len(store.items_of(con, s))
        assert n * 30 / 60 <= RCFG["build"]["part_minutes"] + 0.5
    assert sum(1 for s in sids for r in store.items_of(con, s) if not r["is_anchor"] and not r["is_repeat"]) == 100
    # 估時很快時，仍受每段 120 張上限
    cfg = {**RCFG, "build": {**RCFG["build"], "time_min_samples": 10 ** 9, "default_seconds": 0.1}}
    add_images(con, [f"j{i}" for i in range(300)])
    sids = store.build_batch(con, cfg, "yes_no", [{"image_sha": fake_sha(f"j{i}"), "crop": "c.png"} for i in range(300)],
                             "cap", seed=3, anchors=False)
    assert len(sids) >= 3 and all(len(store.items_of(con, s)) <= 120 for s in sids)


# ---------------------------------------------------------------- 存檔 API

@pytest.fixture
def served(db, tmp_path):
    p, con = db
    add_images(con, ["a", "b"])
    (tmp_path / "c").mkdir()
    for k in ("a", "b"):
        (tmp_path / "c" / f"{k}.png").write_bytes(b"\x89PNG fake " + k.encode())
    items = [{"item_id": "ra", "position": 1, "image_sha": fake_sha("a"), "crop": "c/a.png"},
             {"item_id": "rb", "position": 2, "image_sha": fake_sha("b"), "crop": "c/b.png"}]
    build = store.create_session(con, "s1", "yes_no", items, "s1", RCFG["tasks"]["yes_no"])
    con.close()
    with Running(p, tmp_path, RCFG) as run:
        yield run, build, p


def test_save_revisions_and_tag_rule(served):
    run, build, p = served
    st, j = post(run.base, "/s/s1/save", {"build_id": build, "results": {
        "ra": {"label": "no", "reasons": ["old", "lines"], "note_free": "looks old maybe", "ms": 1500, "mt": "t1"}}})
    assert st == 200 and j == {"ok": True, "labeled": 1, "changed": 1}
    # 同樣內容再送一次 → 不新增
    assert post(run.base, "/s/s1/save", {"build_id": build, "results": {
        "ra": {"label": "no", "reasons": ["lines", "old"], "note_free": "looks old maybe", "ms": 9, "mt": "t2"}}})[1]["changed"] == 0
    # 改答案、拿掉 old 勾選（附註仍寫著 old）→ 新 revision；old 只看勾選
    post(run.base, "/s/s1/save", {"build_id": build, "results": {
        "ra": {"label": "yes", "reasons": [], "note_free": "looks old maybe", "ms": 700, "mt": "t3"}}})
    con = connect(p)
    rows = con.execute("SELECT revision, label, old, lines, old_rule, supersedes FROM labels WHERE session_id='s1' ORDER BY revision").fetchall()
    assert [tuple(r) for r in rows] == [(0, "no", 1, 1, "tag", None), (1, "yes", 0, 0, "tag", rows[0]["supersedes"] or 1)]
    cur = con.execute("SELECT label, old FROM v_labels_current WHERE session_id='s1'").fetchall()
    assert [tuple(r) for r in cur] == [("yes", 0)]
    assert (p.parent / "sessions" / "s1" / "journal.jsonl").read_text(encoding="utf-8").count("\n") == 3


def test_stale_build_and_bad_payload_rejected(served):
    run, build, p = served
    assert post(run.base, "/s/s1/save", {"build_id": "old123", "results": {"ra": {"label": "yes"}}})[0] == 409
    assert post(run.base, "/s/s1/save", {"build_id": build})[0] == 400
    assert post(run.base, "/s/nope/save", {"build_id": build, "results": {}})[0] == 404
    con = connect(p)
    assert con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 0       # 什麼都沒寫入
    assert con.execute("SELECT COUNT(*) FROM session_events WHERE kind='reject'").fetchone()[0] == 1


def test_page_state_image_and_restore_event(served):
    import urllib.request
    run, build, p = served
    post(run.base, "/s/s1/save", {"build_id": build, "results": {"rb": {"label": "unsure", "reasons": ["blur"], "mt": "t"}}})
    with urllib.request.urlopen(run.base + "/s/s1/state") as r:
        assert json.loads(r.read())["results"]["rb"]["label"] == "unsure"
    with urllib.request.urlopen(run.base + "/s/s1/img/ra.png") as r:
        assert r.read().startswith(b"\x89PNG fake a")
    with urllib.request.urlopen(run.base + "/s/s1/") as r:
        page = r.read().decode("utf-8")
    assert build in page and "LumenCore" in page and "__" not in page.split("<script>")[0]
    assert post(run.base, "/s/s1/event", {"kind": "restore", "restored": 2, "skipped": 1})[0] == 200
    con = connect(p)
    ev = [r["kind"] for r in con.execute("SELECT kind FROM session_events WHERE session_id='s1' ORDER BY id")]
    assert ev[:1] == ["build"] and "open" in ev and "restore" in ev


def test_report_excludes_anchors_and_repeats(db):
    _, con = db
    add_images(con, ["a", "b", "c"])
    items = [{"item_id": "r1", "position": 1, "image_sha": fake_sha("a")},
             {"item_id": "r2", "position": 2, "image_sha": fake_sha("b"), "is_anchor": 1, "anchor_expected": "yes"},
             {"item_id": "r3", "position": 3, "image_sha": fake_sha("c")},
             {"item_id": "r4", "position": 4, "image_sha": fake_sha("a"), "is_repeat": 1, "repeat_of": "r1"}]
    build = store.create_session(con, "s", "yes_no", items, "s", RCFG["tasks"]["yes_no"])
    store.save(con, "s", {"build_id": build, "results": {
        "r1": {"label": "yes", "ms": 2000}, "r2": {"label": "no", "ms": 3000},
        "r3": {"label": "no", "reasons": ["old"], "ms": 500000}, "r4": {"label": "no", "ms": 1000}}},
        [r["k"] for r in RCFG["reasons"]], None)
    rep = store.report(con, "s", RCFG["idle_seconds"])
    assert (rep["counted"], rep["yes"], rep["no"], rep["old"]) == (2, 1, 1, 1)
    assert rep["anchors"]["agree"] == 0.0 and rep["anchors"]["n"] == 1
    assert rep["repeats"] == {"n": 1, "answered": 1, "agree": 0.0}
    assert rep["idle_items"] == 1 and rep["minutes"] == round((2 + 3 + 1) / 60, 1)
    assert rep["seconds"]["n"] == 3 and rep["seconds"]["median"] == 2.0 and rep["seconds"]["max"] == 3.0
    assert [x["kind"] for x in rep["seconds"]["per_item"]] == ["item", "anchor", "item", "repeat"]


# ---------------------------------------------------------------- 前端暫存補存（Node）

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="沒有 Node")
def test_core_js_merge_rules():
    core = (REPO / "lumen" / "review" / "app" / "core.js").as_posix()
    js = f"""
    const C = require({json.dumps(core)});
    const server = {{a: {{label: "yes", mt: "2026-11-22T01:00:00Z"}}, b: {{label: "no", mt: "2026-11-22T03:00:00Z"}}}};
    const local = {{a: {{label: "no", mt: "2026-11-22T02:00:00Z"}}, b: {{label: "yes", mt: "2026-11-22T00:00:00Z"}},
                   c: {{label: "unsure", mt: "x"}}, z: {{label: "yes", mt: "9"}}}};
    const m = C.mergeStates(server, local, ["a", "b", "c"]);
    const storage = {{"lumen:s:B1": JSON.stringify({{a: 1}}), "lumen:s:B0": JSON.stringify({{a: 1, b: 2}}), "lumen:t:B9": "{{}}"}};
    const e1 = C.answer({{}}, {{label: "yes"}}, 1000, 2500, "T1");
    const e2 = C.answer(e1, {{label: "no"}}, 3000, 3200, "T2");
    const r = C.toggleReason(C.toggleReason({{}}, "old", ["eyes", "old"]), "eyes", ["eyes", "old"]);
    console.log(JSON.stringify({{state: m.state, restored: m.restored, other: C.countOtherBuilds(storage, "lumen:s:", "lumen:s:B1"),
                                e2, r}}));
    """
    out = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["state"]["a"]["label"] == "no"          # 暫存較新 → 採用
    assert out["state"]["b"]["label"] == "no"          # 伺服器較新 → 保留
    assert out["state"]["c"]["label"] == "unsure"      # 伺服器沒有 → 補上
    assert "z" not in out["state"]                     # 不屬於這一頁 → 不採用
    assert out["restored"] == 2 and out["other"] == 2  # 其他建頁的暫存只計數
    assert out["e2"] == {"label": "no", "ms": 200, "ms_total": 1700, "at": "T1", "mt": "T2"}
    assert out["r"]["reasons"] == ["eyes", "old"]      # 依設定順序


# ---------------------------------------------------------------- 重放 v0.2 第 2 場（fixtures）

def test_replay_v02_session2_matches_recorded(tmp_path):
    p = tmp_path / "replay.db"
    con = connect(p, create=True)
    key, res = rj("blind_key.json"), rj("results.json")["results"]
    dec, summ = rj("decision.json"), rj("blind_summary.json")
    add_images(con, list(key["key"]))
    sid = "replay_v02_eval"
    build = build_single_replay(con, RCFG, sid, list(key["key"]), fake_sha, lambda b: None)
    pk, pa, pan = rj("pairwise_key.json"), rj("pairwise_answers.json"), rj("pairwise_analysis.json")
    by_idx = {im["idx"]: im["blind_id"] for im in pk["images"]}
    pbuild = build_pair_replay(con, RCFG, "replay_pw", "old", pk["sequence"], lambda i: fake_sha(by_idx[i]), lambda i: None)
    con.close()
    changed = [b for b, v in res.items() if v.get("n_changes")]
    with Running(p, tmp_path, RCFG) as run:
        codes = replay_single(run.base, sid, build, res, simulate_change=changed)
        pcodes = replay_pairs(run.base, "replay_pw", pbuild, pk["sequence"], pa)
    assert set(codes + pcodes) == {200}
    con = connect(p)
    new = {r["blind_id"]: r for r in con.execute("SELECT * FROM v_labels_current WHERE session_id = ?", (sid,))}
    orig = {r["blind_id"]: r for r in merge_rows(key, {"results": res})}
    for b in key["key"]:   # 逐題：標記與旗標（old 等用勾選）和原場次相同
        assert (new[b]["label"], bool(new[b]["old"]), bool(new[b]["lines"]), bool(new[b]["too_young"])) == \
               (orig[b]["label"], orig[b]["old"], orig[b]["lines"], orig[b]["too_young"]), b
    revs = [r[0] for r in con.execute("SELECT blind_id FROM labels WHERE session_id = ? AND revision > 0", (sid,))]
    assert sorted(revs) == sorted(changed) and len(changed) == 1
    tot = brate([{"label": new[b]["label"], "face_detected": True, "old": new[b]["old"], "lines": new[b]["lines"],
                  "same": new[b]["same"], "too_young": new[b]["too_young"]} for b in key["key"]])
    rec = {k: sum(c[k] for c in summ["by_cond"].values()) for k in ("n", "yes", "unsure", "no", "old")}
    assert {k: tot[k] for k in rec} == rec == {"n": 80, "yes": 19, "unsure": 10, "no": 51, "old": 21}
    imgs = [{"version": key["key"][b]["version"], "generator": key["key"][b]["generator"],
             "label": new[b]["label"], "old": bool(new[b]["old"])} for b in key["key"]]
    assert v02_criteria(imgs, dec["rule"]) == dec["combined"]
    assert v02_criteria(imgs, dec["rule"], lambda r: r["generator"] == "D") == dec["record_only"]["distilled_only"]
    assert v02_criteria(imgs, dec["rule"], lambda r: r["generator"] == "B") == dec["record_only"]["base_only"]
    q = con.execute("""SELECT COUNT(*) n, SUM(is_repeat = 0) orig, SUM(is_repeat = 0 AND choice = 'tie') t
                       FROM v_pairs_current WHERE session_id = 'replay_pw'""").fetchone()
    assert (q["n"], q["orig"], q["t"]) == (pan["n_pairs"], pan["n_orig"], round(pan["tie_rate_originals"] * pan["n_orig"]))
