"""backup.py 測試（issue #1）：分類規則、上傳／還原／驗證來回、續傳、還原目的地防呆、db 快照。

不需要 L: 也不需要 B2：上傳端用 DirStorage（本機資料夾模擬 bucket）。
"""
import copy
import sys
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import backup
import secrets_check

CFG = backup.load_config()


@pytest.fixture
def clf():
    return backup.Classifier(CFG)


# ---------------------------------------------------------------- glob

@pytest.mark.parametrize("pattern,path,ok", [
    ("**/*.json", "a.json", True),
    ("**/*.json", "x/y/a.json", True),
    ("models/*.bin", "models/a.bin", True),
    ("models/*.bin", "models/x/a.bin", False),
    ("characters/*/runs/**/dataset/**", "characters/luna/runs/r1/dataset/a.png", True),
    ("characters/*/runs/**/dataset/**", "characters/luna/runs/r1/pilots/p/b/dataset/a.png", True),
    ("models/**/.cache/**", "models/.cache/x", True),
    ("models/**/.cache/**", "models/diffusion_models/.cache/hf/x", True),
    ("A/B.TXT", "a/b.txt", True),  # 不分大小寫
])
def test_glob(pattern, path, ok):
    assert bool(backup.glob_to_regex(pattern).match(path)) is ok


# ---------------------------------------------------------------- 分類（實際設定）

@pytest.mark.parametrize("path,cls", [
    # 不可重建
    ("characters/luna/reference/ref1.png", "irreplaceable"),
    ("characters/luna/reference_derived/ref1_flip.png", "irreplaceable"),
    ("judge/v3/crops/x.png", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/dataset/B001.png", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/dataset/B001.txt", "irreplaceable"),
    ("characters/luna/runs/20261021_v0full001/pilots/20261023/rank32/dataset/a.png", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/eval/blind/results.json", "irreplaceable"),
    ("experiments/m1/20261020_run001/eval/blind_key.json", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/manifest.csv", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/luna.yaml", "irreplaceable"),
    ("characters/luna/runs/20261115_v02full001/git_commit.txt", "irreplaceable"),
    ("db/lumen.db", "irreplaceable"),
    ("db/snapshots/lumen_20261201.db", "irreplaceable"),
    (CFG["selected_loras"][2], "irreplaceable"),
    # 雲端必需
    ("models/aitk/diffusion_models/model.safetensors", "cloud_required"),
    ("models/aitk/diffusion_models/config.json", "cloud_required"),  # models/ 不被紀錄規則收走
    ("models/vae/flux2-vae.safetensors", "cloud_required"),
    ("models/diffusion_models/flux3-image-klein-int8-convrot.safetensors", "cloud_required"),
    ("models/text_encoders/qwen3vl_4b_int8_convrot.safetensors", "cloud_required"),
    ("models/text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors", "cloud_required"),
    ("models/insightface/models/buffalo_l/w600k_r50.onnx", "cloud_required"),
    ("models/clip/vit_large_patch14_clip_224.openai/open_clip_model.safetensors", "cloud_required"),
    # 只要備份
    ("characters/luna/runs/20261115_v02full001/eval/x.png", "backup_only"),
    ("characters/luna/runs/20261026_v01full001/lora/lumen_luna_20261026_v01full001/lumen_luna_20261026_v01full001_000000500.safetensors", "backup_only"),
    ("characters/luna/pony_pool/a.png", "backup_only"),
    ("experiments/m1/x.png", "backup_only"),
    ("comfy/output/a.png", "backup_only"),
    ("logs/install.log", "backup_only"),
    ("analysis/_features/a.npy", "backup_only"),
    # 不上傳
    ("characters/luna/runs/r/dataset/_latent_cache/a.safetensors", "skip"),  # 快取優先於 dataset
    ("characters/luna/runs/r/dataset/_t_e_cache/a.safetensors", "skip"),
    ("characters/luna/runs/r/lora/n/optimizer.pt", "skip"),
    ("models/loras/lumen/lumen_luna_20261026_v01full001.safetensors", "skip"),
    ("models/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors", "skip"),
    ("models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "skip"),
    ("models/diffusion_models/flux-2-klein-4b.safetensors", "skip"),
    ("models/text_encoders/qwen_3_4b.safetensors", "skip"),
    ("models/pony/Stable-diffusion/x.safetensors", "skip"),
    ("models/dreamsim/ckpt/x.pth", "skip"),
    ("models/wrinkle/79999_iter.pth", "skip"),
    ("models/insightface/models/buffalo_l.zip", "skip"),
    ("models/diffusion_models/.cache/huggingface/CACHEDIR.TAG", "skip"),
    ("cache/pip/x.whl", "skip"),
    ("cache/certs/ca-bundle.pem", "skip"),
    ("experiments/m5_pony/r/forge_data/cache/hashes/cache.db", "skip"),
])
def test_classify_real_config(clf, path, cls):
    assert clf.classify(path)[0] == cls


def test_unknown_top_level_is_unclassified(clf):
    assert clf.classify("somethingnew/a.bin") == (None, None)


def test_backup_output_is_ignored(clf):
    assert clf.ignored("logs/backup/20261122_000000/plan.json")


# ---------------------------------------------------------------- 上傳／還原／驗證

def _cfg_for(root: Path) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["data_root"] = str(root)
    return cfg


def _make_tree(root: Path) -> None:
    files = {
        "characters/luna/reference/ref1.png": b"ref1",
        "characters/luna/runs/r1/dataset/a.png": b"img-a",
        "characters/luna/runs/r1/dataset/a.txt": b"caption",
        "characters/luna/runs/r1/dataset/_latent_cache/a.safetensors": b"cache",
        "characters/luna/runs/r1/eval/results.json": b'{"yes": 1}',
        "characters/luna/runs/r1/eval/x.png": b"eval-img",
        "models/clip/m.safetensors": b"clip",
        "cache/pip/x.whl": b"pip",
    }
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_roundtrip_upload_restore_verify(tmp_path):
    root, bucket, restore = tmp_path / "data", tmp_path / "bucket", tmp_path / "restore"
    _make_tree(root)
    cfg = _cfg_for(root)
    entries = backup.scan(root, cfg)
    assert not backup.summarize(entries)["unclassified"]
    store = backup.DirStorage(bucket)
    cache = backup.ShaCache(tmp_path / "sha.json")
    log = tmp_path / "upload.jsonl"

    st = backup.do_upload(root, cfg, entries, store, list(backup.UPLOAD_ORDER), cache, log)
    assert st["uploaded"] == 6  # 8 個檔案減掉 2 個 skip（_latent_cache、pip）
    order = [l.split('"class": "')[1].split('"')[0] for l in log.read_text(encoding="utf-8").splitlines()]
    assert order == sorted(order, key=list(backup.UPLOAD_ORDER).index)  # 不可重建最先

    # 續傳：沒變的檔案不重傳；改過的檔案重傳
    st2 = backup.do_upload(root, cfg, entries, store, list(backup.UPLOAD_ORDER), cache, None)
    assert st2 == {"uploaded": 0, "skipped_same": 6, "bytes": 0, "would_upload": 0}
    (root / "characters/luna/runs/r1/eval/results.json").write_bytes(b'{"yes": 2}')
    entries = backup.scan(root, cfg)
    st3 = backup.do_upload(root, cfg, entries, store, list(backup.UPLOAD_ORDER), cache, None)
    assert st3["uploaded"] == 1

    rs = backup.do_restore(cfg, store, restore, None, None)
    assert rs["restored"] == 6 and not rs["sha_mismatch"] and not rs["no_sha"]
    vr = backup.do_verify(root, restore, entries, cache, list(backup.UPLOAD_ORDER))
    assert vr["checked"] == 6 and not vr["missing"] and not vr["mismatch"]

    # 還原後被竄改 → verify 抓得到
    (restore / "characters/luna/reference/ref1.png").write_bytes(b"tampered")
    assert backup.do_verify(root, restore, entries, cache, list(backup.UPLOAD_ORDER))["mismatch"]


def test_dry_run_uploads_nothing(tmp_path):
    root, bucket = tmp_path / "data", tmp_path / "bucket"
    _make_tree(root)
    cfg = _cfg_for(root)
    st = backup.do_upload(root, cfg, backup.scan(root, cfg), backup.DirStorage(bucket),
                          ["irreplaceable"], backup.ShaCache(tmp_path / "s.json"), None, dry_run=True)
    assert st["would_upload"] == 4 and st["uploaded"] == 0 and not bucket.exists()


def test_source_files_untouched(tmp_path):
    root = tmp_path / "data"
    _make_tree(root)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    cfg = _cfg_for(root)
    backup.do_upload(root, cfg, backup.scan(root, cfg), backup.DirStorage(tmp_path / "b"),
                     list(backup.UPLOAD_ORDER), backup.ShaCache(tmp_path / "s.json"), None)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after


@pytest.mark.skipif(sys.platform != "win32", reason="C 槽規則只在 Windows 有意義（GitHub Actions 是 Linux）")
def test_restore_target_refuses_c_drive():
    with pytest.raises(SystemExit):
        backup.check_restore_target(Path("C:/Lumen/tmp/restore_test"))


def test_restore_target_must_be_empty(tmp_path):
    (tmp_path / "x").write_text("x")
    with pytest.raises(SystemExit):   # Windows 上 tmp_path 在 C 槽，也會因 C 槽被拒；兩種都要停
        backup.check_restore_target(tmp_path)


def test_upload_without_keys_skips(monkeypatch, capsys):
    for n in ("B2_KEY_ID", "B2_APPLICATION_KEY"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(secrets_check, "_user_env", lambda name: None)
    assert backup.open_b2(CFG) is None
    assert "B2_KEY_ID" in capsys.readouterr().err


# ---------------------------------------------------------------- db 快照

def test_db_snapshot_null_path_skips(capsys):
    cfg = copy.deepcopy(CFG)
    cfg["db"] = {"path": None, "snapshot_dir": None}
    assert backup.db_snapshot(cfg) is None
    assert "lumen.db" in capsys.readouterr().err


def test_db_snapshot_consistent_copy(tmp_path):
    src = tmp_path / "lumen.db"
    with closing(sqlite3.connect(src)) as c:
        c.execute("create table labels(id integer primary key, v text)")
        c.executemany("insert into labels(v) values (?)", [("是",), ("不是",)])
        c.commit()
    cfg = copy.deepcopy(CFG)
    cfg["db"] = {"path": str(src), "snapshot_dir": str(tmp_path / "snap")}
    out = backup.db_snapshot(cfg)
    with closing(sqlite3.connect(out)) as c:
        assert c.execute("select count(*) from labels").fetchone()[0] == 2
    assert backup.db_snapshot(cfg) == out  # 同一天不重複建立
