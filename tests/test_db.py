"""素材庫（issue #3）：schema、只新增不覆寫、old 規則、常用查詢、對帳格式。不需要 L:（最後一個測試除外）。"""
import json
import sqlite3
from pathlib import Path

import pytest

import db_import as D
from lumen.db import connect, glob_to_regex, init_schema, load_config, rel
from lumen.db.queries import QUERIES, run
from lumen.review.notes import note_old

NOW = "2026-11-22T00:00:00-08:00"


@pytest.fixture
def con(tmp_path):
    c = connect(tmp_path / "t.db", create=True)
    yield c
    c.close()


def _img(con, sha, generator, path=None, lora=None, ck=None):
    con.execute("INSERT INTO images (sha, path, generator, lora, checkpoint, imported_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sha, path or f"x/{sha}.png", generator, lora, ck, NOW))


def _session(con, sid, rule="contains", kind="yes_no", status="labeled"):
    con.execute("INSERT INTO sessions (id, kind, date, old_rule, status, imported_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, kind, "2026-11-01", rule, status, NOW))


def _label(con, sid, bid, sha, label, old=0, rev=0, sup=None, fd=1):
    con.execute("""INSERT INTO labels (session_id, blind_id, revision, supersedes, image_sha, label, old, old_rule,
                   face_detected, imported_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'contains', ?, ?)""",
                (sid, bid, rev, sup, sha, label, old, fd, NOW))


# ---------------------------------------------------------------- schema 與只新增

def test_schema_tables(con):
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"images", "image_files", "measurements", "sessions", "labels", "pairs", "edits", "canon", "datasets",
            "models", "runs", "decisions"} <= names
    assert [r[0] for r in con.execute("SELECT version FROM schema_version ORDER BY version")] == [1, 2]


def test_init_schema_is_idempotent(con):
    init_schema(con)
    init_schema(con)
    assert con.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 2


@pytest.mark.parametrize("sql", ["UPDATE images SET generator = 'x'", "DELETE FROM images",
                                 "UPDATE labels SET label = 'no'", "DELETE FROM labels"])
def test_append_only(con, sql):
    _img(con, "a", "FLUX 3 Klein Base")
    _session(con, "s1")
    _label(con, "s1", "b1", "a", "yes")
    con.commit()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute(sql)


def test_relabel_adds_revision(con):
    _img(con, "a", "FLUX 3 Klein Base")
    _session(con, "s1")
    _label(con, "s1", "b1", "a", "no")
    first = con.execute("SELECT id FROM labels").fetchone()[0]
    _label(con, "s1", "b1", "a", "yes", rev=1, sup=first)
    cur = con.execute("SELECT label, supersedes FROM v_labels_current WHERE blind_id = 'b1'").fetchall()
    assert [tuple(r) for r in cur] == [("yes", first)]
    assert con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 2   # 舊的還在


def test_duplicate_import_is_ignored(con):
    _session(con, "s1")
    con.execute("INSERT OR IGNORE INTO sessions (id, kind, imported_at) VALUES ('s1', 'yes_no', ?)", (NOW,))
    assert con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1


def test_file_hash_cache_is_writable(con):
    con.execute("INSERT INTO file_hash_cache VALUES ('a.png', 1, 1, 'x', 1, 1, NULL)")
    con.execute("INSERT OR REPLACE INTO file_hash_cache VALUES ('a.png', 2, 2, 'y', 1, 1, NULL)")
    assert con.execute("SELECT pixel_sha FROM file_hash_cache").fetchone()[0] == "y"


# ---------------------------------------------------------------- old 規則、路徑

@pytest.mark.parametrize("note,exact,contains", [
    ("old", True, True), ("A bit old ", True, True), ("old 紋路", False, True), ("a bit old, lines", False, True),
    ("", False, False), (None, False, False)])
def test_old_rule_by_session(note, exact, contains):
    assert note_old(note, "exact") is exact
    assert note_old(note, "contains") is contains
    with pytest.raises(ValueError):
        note_old(note, "other")


def test_rel_and_glob():
    assert rel(r"L:\LumenData\experiments\m1\x.png", r"L:\LumenData") == "experiments/m1/x.png"
    assert glob_to_regex("**/*blind/img/*").match("experiments/m5_pony/r/eval/bulk_blind/img/b1.png")
    assert glob_to_regex("**/*blind/img/*").match("experiments/m1/r/eval/blind/img/b1.png")
    assert not glob_to_regex("**/*blind/img/*").match("experiments/m1/r/eval/blind/x.png")


def test_config_roles():
    cfg = load_config()
    ctx = D.Ctx(cfg)
    assert ctx.role("experiments/m1/20261020_run001/eval/blind/img/b115502.png") == "crop"
    assert ctx.role("characters/luna/runs/20261115_v02full001/dataset/B001.png") == "copy"
    assert ctx.role("comfy/output/lumen_00001_.png") == "copy"
    assert ctx.role("judge/v3/masks/x.png") == "derived"
    assert ctx.role("experiments/m1/20261020_run001/candidates/B/B_11_s0.png") == "original"
    assert ctx.role("characters/luna/runs/20261115_v02full001/eval/v02eval/img/v02_D_E03_s1.png") == "original"
    assert ctx.role("experiments/m1b/20261020_run001/eval/pick/img/x.png") == "derived"
    assert len(cfg["sessions"]) == 27 and len({s["id"] for s in cfg["sessions"]}) == 27
    assert {s["old_rule"] for s in cfg["sessions"]} == {"exact", "contains"}


def test_pixel_sha_ignores_metadata(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from PIL import PngImagePlugin
    from lumen.db import pixel_sha
    im = Image.new("RGB", (4, 3), (10, 20, 30))
    im.save(tmp_path / "a.png")
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", "different metadata")
    im.save(tmp_path / "b.png", pnginfo=meta)
    assert (tmp_path / "a.png").read_bytes() != (tmp_path / "b.png").read_bytes()
    assert pixel_sha(tmp_path / "a.png") == pixel_sha(tmp_path / "b.png")
    Image.new("RGB", (4, 3), (10, 20, 31)).save(tmp_path / "c.png")
    assert pixel_sha(tmp_path / "c.png")[0] != pixel_sha(tmp_path / "a.png")[0]


# ---------------------------------------------------------------- 常用查詢

@pytest.fixture
def filled(con):
    _img(con, "base1", "FLUX 3 Klein Base")
    _img(con, "base2", "FLUX 3 Klein Base")
    _img(con, "dist1", "FLUX 3 Klein Distilled", lora="v01.safetensors", ck="ck1750")
    _session(con, "s1")
    _session(con, "s2")
    _label(con, "s1", "b1", "base1", "yes")
    _label(con, "s1", "b2", "base2", "no", old=1)
    _label(con, "s1", "b3", "dist1", "yes", old=1)
    _label(con, "s2", "b1", "base1", "yes")            # 同一張圖在另一場也是「是」
    _label(con, "s2", "b2", None, "unsure")            # 對不回原圖的裁切
    con.execute("INSERT INTO datasets (version, image_sha, path, caption, imported_at) VALUES ('v0.2', 'dist1', 'd/1.png', 'lnaxv', ?)", (NOW,))
    con.execute("""INSERT INTO pairs (session_id, n, left_sha, right_sha, choice, is_repeat, imported_at)
                   VALUES ('s1', 1, 'base1', 'dist1', 'tie', 0, ?)""", (NOW,))
    con.commit()
    return con


def test_query_base_yes(filled):
    assert run(filled, "base_yes") == [{"yes_labels": 2, "yes_images": 1}]


def test_query_session_summary(filled):
    rows = {r["session"]: r for r in run(filled, "session_summary")}
    assert (rows["s1"]["n"], rows["s1"]["yes"], rows["s1"]["no"], rows["s1"]["old"]) == (3, 2, 1, 2)
    assert rows["s2"]["unmapped"] == 1


def test_query_unmapped_and_history(filled):
    assert run(filled, "unmapped_labels") == [{"session_id": "s2", "n": 1}]
    assert [r["session_id"] for r in run(filled, "image_history", sha="base1")] == ["s1", "s2"]


def test_every_query_runs(filled):
    params = {"sha": "base1", "version": "v0.2"}
    for name, (desc, sql) in QUERIES.items():
        assert desc
        run(filled, name, **{k: v for k, v in params.items() if f":{k}" in sql})


# ---------------------------------------------------------------- 對帳：當時記錄的格式

def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


@pytest.mark.parametrize("fmt,doc,want", [
    ("all", {"all": {"n": 10, "yes": 4, "unsure": 3, "no": 3, "unlabeled": 0, "yes_rate": 0.4}},
     {"n": 10, "yes": 4, "unsure": 3, "no": 3, "unlabeled": 0}),
    ("by_cond", {"by_cond": {"a": {"n": 2, "yes": 1, "no": 1, "unsure": 0, "old": 1, "yes_rate": 0.5, "by_group": {}},
                             "b": {"n": 3, "yes": 0, "no": 3, "unsure": 0, "old": 2}}},
     {"n": 5, "yes": 1, "no": 4, "unsure": 0, "old": 3}),
    ("conditions", {"conditions": {"A": {"total": 5, "yes": 2, "unsure": 1, "no": 2, "unlabeled": 0, "yes_rate": 0.4}}},
     {"n": 5, "yes": 2, "unsure": 1, "no": 2, "unlabeled": 0}),
    ("m5_angle", {"labels": {"x": {"label": "yes"}, "y": {"label": "no"}}, "old_notes": 1},
     {"n": 2, "yes": 1, "unsure": 0, "no": 1, "old": 1}),
])
def test_recorded_totals(tmp_path, fmt, doc, want):
    p = _write(tmp_path, "s.json", doc)
    ctx = D.Ctx({**load_config(), "data_root": str(tmp_path)})
    got = D.recorded_totals(ctx, {"recorded": {"file": p.name, "format": fmt}})
    assert got == want


def test_bools_not_summed(tmp_path):
    """exploratory: True 之類的布林值不能被當成張數加總。"""
    p = _write(tmp_path, "s.json", {"by_cond": {"a": {"exploratory": True, "n": 2, "yes": 1}}})
    ctx = D.Ctx({**load_config(), "data_root": str(tmp_path)})
    assert D.recorded_totals(ctx, {"recorded": {"file": p.name, "format": "by_cond"}}) == {"n": 2, "yes": 1}


# ---------------------------------------------------------------- 實際資料（只在本機）

@pytest.mark.needs_l
def test_real_db_reconciles():
    cfg = load_config()
    if not Path(cfg["db_path"]).exists():
        pytest.skip("lumen.db 不存在")
    con = connect(cfg["db_path"])
    rep = D.do_reconcile(D.Ctx(cfg), con, write=False)
    assert rep["mismatches"] == []
