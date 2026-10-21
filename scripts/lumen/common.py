"""流水線共用（M2 起）：讀取並驗證角色設定與 pipeline.yaml、建立 run 資料夾、快照與 Git 紀錄、
階段狀態、manifest 讀寫。JSON／JSONL 存檔與 C 槽檢查沿用 m1_common。"""
import csv
import hashlib
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from m1_common import (append_jsonl, images_on_c_drive, preflight as _preflight, read_json,  # noqa: E402,F401
                       read_jsonl, write_json)

APP_DIR = SCRIPTS_DIR.parent
PIPELINE_CONFIG = APP_DIR / "configs" / "pipeline.yaml"
RUN_SUBDIRS = ("plan", "candidates", "rejected", "dataset", "lora", "eval", "logs")
STAGES = ("stage0", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7")

MANIFEST_FIELDS = ["image_id", "shot_item", "outfit", "group", "model", "reference", "seed", "similarity",
                   "anchor_similarity", "head_yaw", "head_pitch", "est_age", "blur", "face_size", "scene_score",
                   "status", "reject_reason", "created_at"]


def character_config_path(character):
    return APP_DIR / "characters" / character / f"{character}.yaml"


def _load_yaml(p):
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def validate(char, pipe):
    """每次執行開始前驗證設定（CLAUDE.md §5）；有問題就停止並列出。"""
    errs = []
    for k in ("character", "trigger_word", "caption_template", "references", "thresholds", "variable_layers",
              "outfit_by_scene", "lighting_by_scene", "outfit_rules", "shot_plan", "quotas", "groups", "scales", "angle_classes"):
        if k not in char:
            errs.append(f"缺少 {k}")
    if errs:
        raise SystemExit("角色設定檔驗證失敗：\n  " + "\n  ".join(errs))
    tw, tpl = char["trigger_word"], char["caption_template"]
    if f" {tw}" not in tpl or tpl.startswith(tw):
        errs.append("caption_template 的觸發詞必須在句中、前面有空格")
    if abs(sum(char["quotas"].values()) - 1) > 1e-6:
        errs.append(f"quotas 合計不是 1：{char['quotas']}")
    layers = char["variable_layers"]
    for g, spec in char["groups"].items():
        if g not in char["quotas"]:
            errs.append(f"groups.{g} 不在 quotas")
        for layer, vals in spec.items():
            bad = [v for v in vals if v not in layers.get(layer, [])]
            if bad:
                errs.append(f"groups.{g}.{layer} 有不在 variable_layers 的值：{bad}")
    for a in layers["angle"]:
        if a not in char["angle_classes"]:
            errs.append(f"angle_classes 缺少 {a}")
    for s in layers["scene"]:
        if s not in char["outfit_by_scene"]:
            errs.append(f"outfit_by_scene 缺少場景 {s}")
        if s not in char.get("scene_prompts", {}):
            errs.append(f"scene_prompts 缺少場景 {s}")
        bad = [x for x in char["lighting_by_scene"].get(s, []) if x not in layers["lighting"]]
        if s not in char["lighting_by_scene"] or not char["lighting_by_scene"][s] or bad:
            errs.append(f"lighting_by_scene.{s} 缺少或有不在 variable_layers 的光線：{bad}")
    forbidden = [w.lower() for w in char["outfit_rules"]["forbidden"] + char["outfit_rules"]["avoid_reference_outfits"]]
    for s, outfits in char["outfit_by_scene"].items():
        for o in outfits:
            hit = [w for w in forbidden if re.search(rf"\b{re.escape(w)}s?\b", o.lower())]
            if hit:
                errs.append(f"outfit_by_scene.{s} 的「{o}」含禁止項目 {hit}")
    ref_dir = Path(char["references"]["dir"])
    for r in char["references"]["generation_references"] + [char["references"]["canonical"]]:
        if not (ref_dir / r).exists():
            errs.append(f"找不到參考圖 {ref_dir / r}")
    if not str(pipe["paths"]["characters_dir"]).upper().startswith("L:"):
        errs.append("characters_dir 必須在 L:（規則 12）")
    if errs:
        raise SystemExit("設定驗證失敗：\n  " + "\n  ".join(errs))


def load(character):
    """回傳 (角色設定, pipeline 設定)，兩者都已驗證。"""
    char = _load_yaml(character_config_path(character))
    pipe = _load_yaml(PIPELINE_CONFIG)
    if char.get("character") != character:
        raise SystemExit(f"{character_config_path(character)} 的 character 不是 {character}")
    validate(char, pipe)
    return char, pipe


def add_common_args(ap):
    ap.add_argument("--character", default="luna")
    ap.add_argument("--run", required=True, help="run 資料夾名稱，例如 20261021_smoke001")


def run_dir(pipe, character, name):
    d = Path(pipe["paths"]["characters_dir"]) / character / "runs" / name
    if not str(d).upper().startswith("L:"):
        raise SystemExit(f"run 資料夾必須在 L:（規則 12）：{d}")
    for sub in RUN_SUBDIRS:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def now_iso():
    """本地時間、含時區的 ISO 格式（例如 2026-10-20T21:57:04-07:00）。run 資料夾日期也用本地日期。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_info():
    def git(*a):
        return subprocess.run(["git", *a], cwd=APP_DIR, capture_output=True, text=True, encoding="utf-8").stdout
    # status 不可 strip：每行開頭的空格是狀態欄位的一部分
    return {"commit": git("rev-parse", "HEAD").strip(),
            "dirty_files": [x for x in git("status", "--porcelain").splitlines() if x.strip()]}


SEED_RE = re.compile(r"(^shot_plan:\r?\n(?:[ #].*\r?\n|\r?\n)*?  seed:[ ]*)(\d+)", re.M)


def _with_seed(text, seed):
    if not SEED_RE.search(text):
        raise SystemExit("角色設定檔找不到 shot_plan.seed")
    return SEED_RE.sub(lambda m: m.group(1) + str(seed), text, count=1)


def snapshot(rd, character, seed=None):
    """run 開始時複製設定檔快照並記錄 Git commit（CLAUDE.md §5）。
    seed：本 run 的抽樣種子（未指定 = luna.yaml 的預設值）；寫進快照，快照記錄實際使用的值。
    快照已存在（續跑）時比對內容：設定有改動就停止，避免同一個 run 混用兩種設定。"""
    char_src, char_dst = character_config_path(character), rd / f"{character}.yaml"
    if seed is None and char_dst.exists():
        seed = run_seed(rd, character)
    char_text = char_src.read_text(encoding="utf-8")
    pairs = [(char_dst, _with_seed(char_text, seed) if seed is not None else char_text),
             (rd / "pipeline.yaml", PIPELINE_CONFIG.read_text(encoding="utf-8"))]
    for dst, text in pairs:
        if dst.exists():
            if dst.read_text(encoding="utf-8") != text:
                raise SystemExit(f"{dst.name} 與此 run 的快照不同；同一個 run 不可更換設定，請開新的 run")
        else:
            dst.write_text(text, encoding="utf-8", newline="")
    gi = rd / "git_commit.txt"
    if not gi.exists():
        info = git_info()
        lines = [f"commit: {info['commit']}", f"recorded_at: {now_iso()}",
                 f"uncommitted_changes: {len(info['dirty_files'])}"] + [f"  {x}" for x in info["dirty_files"]]
        gi.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_seed(rd, character):
    """本 run 實際使用的抽樣種子（讀快照）。"""
    return _load_yaml(rd / f"{character}.yaml")["shot_plan"]["seed"]


def mark_done(rd, stage, summary):
    """階段完成：寫 eval\\<stage>.json 摘要並在 state.json 記錄。"""
    write_json(rd / "eval" / f"{stage}.json", summary)
    st = read_json(rd / "state.json", {})
    st[stage] = {"done_at": now_iso()}
    write_json(rd / "state.json", st)


def require_done(rd, stage):
    if stage not in read_json(rd / "state.json", {}):
        raise SystemExit(f"{stage} 尚未完成；請先執行該階段")


def preflight(pipe):
    _preflight(pipe["preflight"])


def upload_name(pipe, character, ref):
    return pipe["comfy"]["upload_name_template"].format(character=character, ref_name=ref)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(rd):
    p = rd / "manifest.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_manifest(rd, rows):
    p = rd / "manifest.csv"
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})
    tmp.replace(p)


def templates(pipe):
    return _load_yaml(APP_DIR / pipe["instruction_templates_file"])
