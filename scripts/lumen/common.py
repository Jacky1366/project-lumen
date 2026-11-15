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
            if layer == "facing":
                bad = [f"{a}:{v}" for a, fs in vals.items() for v in fs
                       if a not in spec.get("angle", layers["angle"]) or v not in ("frame-left", "frame-right")]
                if bad:
                    errs.append(f"groups.{g}.facing 有不合法的角度或方向：{bad}")
                continue
            bad = [v for v in vals if v not in layers.get(layer, [])]
            if bad:
                errs.append(f"groups.{g}.{layer} 有不在 variable_layers 的值：{bad}")
    for name, sc in char["scales"].items():
        if not isinstance(sc, dict) or "groups" not in sc:
            continue  # 舊格式（{組: 張數}、from_quotas）
        for part in ("groups", "record_only"):   # record_only：只生成留紀錄的候選數（v01）
            for g, counts in (sc.get(part) or {}).items():
                if g not in char["groups"]:
                    errs.append(f"scales.{name}.{part}.{g} 不在 groups")
                    continue
                allowed = char["groups"][g].get("angle", layers["angle"])
                bad = [a for a, n in counts.items() if a not in allowed or not isinstance(n, int) or n < 1]
                if bad:
                    errs.append(f"scales.{name}.{part}.{g} 有不在該組 angle 的角度或張數不合法：{bad}")
                if part == "record_only":
                    both = [a for a in counts if a in (sc["groups"].get(g) or {})]
                    if both:
                        errs.append(f"scales.{name}.record_only.{g} 與 groups 重複的角度：{both}")
        if sc.get("oversample"):
            factors = char["shot_plan"].get("oversample_by_angle", {})
            miss = sorted({a for c in sc["groups"].values() for a in c if not factors.get(a)})
            if miss:
                errs.append(f"scales.{name} 要 oversample，但 shot_plan.oversample_by_angle 缺少 {miss}")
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
    refs = char["references"]
    for r in all_references(char):
        if not ref_path(char, r).exists():
            errs.append(f"找不到參考圖 {ref_path(char, r)}")
    for d in refs.get("derived", []):
        if Path(refs["derived_dir"]) == Path(refs["dir"]):
            errs.append("derived_dir 不得是 reference\\（規則 4）")
        if not str(refs["derived_dir"]).upper().startswith("L:"):
            errs.append("derived_dir 必須在 L:（規則 12）")
    unknown = [r for r in char["thresholds"]["copy_flag"]["refs"] if r not in all_references(char)]
    if unknown:
        errs.append(f"copy_flag.refs 有不在參考圖清單的檔名：{unknown}")
    rl = char["thresholds"].get("ref2_lean")
    if rl and not {rl["ref"], rl["primary"]} <= set(all_references(char)):
        errs.append(f"thresholds.ref2_lean 的參考圖不在參考圖清單：{rl['ref']}、{rl['primary']}")
    if not str(pipe["paths"]["characters_dir"]).upper().startswith("L:"):
        errs.append("characters_dir 必須在 L:（規則 12）")
    if errs:
        raise SystemExit("設定驗證失敗：\n  " + "\n  ".join(errs))


def ref_path(char, name):
    """參考圖的路徑：衍生檔（references.derived，例如 ref1_flip.png）在 derived_dir，其他在 reference\\。"""
    refs = char["references"]
    return Path(refs["derived_dir"] if name in refs.get("derived", []) else refs["dir"]) / name


def refs_for_facing(char, facing):
    """該拍攝項目擴寫與生成用的參考圖（依序）：generation_references_by_facing 有該方向就用它，否則 Ref1＋Ref2。"""
    refs = char["references"]
    return list(refs.get("generation_references_by_facing", {}).get(facing) or refs["generation_references"])


def all_references(char):
    """所有會被讀取的參考圖檔名（生成用、依方向、canonical、衍生檔），不重複、順序固定。"""
    refs = char["references"]
    names = list(refs["generation_references"])
    for v in refs.get("generation_references_by_facing", {}).values():
        names += v
    names += [refs["canonical"]] + list(refs.get("derived", []))
    return list(dict.fromkeys(names))


def max_refill_rounds(pipe, scale):
    v = pipe["gate"]["max_refill_rounds"]
    return v.get(scale, 0) if isinstance(v, dict) else v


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


EXIT_NO_SELECTION = 3  # 階段 3 入選 0 張（run_pipeline 依此決定補圖或停止）
PATCH_FILE = APP_DIR / "patches" / "ai-toolkit-flux3-pad-position.patch"


def _repo_file(key):
    return APP_DIR / _load_yaml(PIPELINE_CONFIG)[key]


def stage_inputs(rd, stage):
    """各階段的輸入檔（m2-plan §9）：本 run 的設定快照、該階段讀的共用設定檔、上游階段的輸出。
    程式碼不列入：改了程式要重跑時用 run_pipeline.py 的 --force／--from。"""
    character = rd.parent.parent.name
    snap = [rd / f"{character}.yaml", rd / "pipeline.yaml"]
    tpl = _repo_file("instruction_templates_file")
    dataset = sorted((rd / "dataset").glob("*.png")) + sorted((rd / "dataset").glob("*.txt"))
    if stage == "stage0":
        char = _load_yaml(snap[0]) if snap[0].exists() else None
        extra = []
        if char:
            extra = [ref_path(char, r) for r in all_references(char)]
            if char["references"].get("derived_record"):
                extra.append(Path(char["references"]["derived_record"]))
    else:
        extra = {
            "stage1": [tpl, rd / "eval" / "stage0.json"],
            "stage2": [rd / "plan" / "shot_list.json", rd / "eval" / "stage0.json"],
            # targets.json：M3 起由階段 1 產生（M2 的 run 沒有，不列入以免改變舊 run 的雜湊）
            "stage3": [rd / "plan" / "generation.jsonl", rd / "eval" / "stage0.json",
                       *[p for p in [rd / "plan" / "targets.json"] if p.exists()]],
            "stage4": [tpl, rd / "plan" / "shot_list.json", rd / "eval" / "gate_scores.json"],
            "stage5": [PATCH_FILE, rd / "eval" / "stage4.json", *dataset],
            "stage6": [tpl, _repo_file("test_prompts_file"), rd / "eval" / "stage5.json",
                       *[p for p in dataset if p.suffix == ".png"]],
            "stage7": [rd / "eval" / "stage3.json", rd / "eval" / "stage6.json"],
        }[stage]
    return snap + extra


def input_hashes(rd, stage):
    """{檔名: SHA-256}；run 資料夾內用相對路徑，其他用絕對路徑；不存在的檔記為 missing。"""
    out = {}
    for p in stage_inputs(rd, stage):
        p = Path(p)
        try:
            key = p.relative_to(rd).as_posix()
        except ValueError:
            key = str(p)
        out[key] = sha256(p) if p.exists() else "missing"
    return out


def combined_hash(hashes):
    return hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(hashes.items())).encode()).hexdigest()


def stage_status(rd, stage):
    """回傳 (狀態, 有變動的輸入)；狀態：not_done／no_hash（雜湊功能加入前完成）／changed／unchanged。"""
    rec = read_json(rd / "state.json", {}).get(stage)
    if not rec:
        return "not_done", []
    if "input_hashes" not in rec:
        return "no_hash", []
    now = input_hashes(rd, stage)
    changed = sorted(k for k in set(now) | set(rec["input_hashes"]) if now.get(k) != rec["input_hashes"].get(k))
    return ("changed" if changed else "unchanged"), changed


def record_input_hash(rd, stage, note=None):
    """在 state.json 記錄該階段目前的輸入雜湊（mark_done 呼叫；run_pipeline 對舊 run 補記時加 note）。"""
    st = read_json(rd / "state.json", {})
    h = input_hashes(rd, stage)
    st[stage].update({"input_hash": combined_hash(h), "input_hashes": h})
    if note:
        st[stage]["hash_note"] = note
    write_json(rd / "state.json", st)


def mark_done(rd, stage, summary):
    """階段完成：寫 eval\\<stage>.json 摘要，並在 state.json 記錄完成時間與輸入雜湊。"""
    write_json(rd / "eval" / f"{stage}.json", summary)
    st = read_json(rd / "state.json", {})
    st[stage] = {"done_at": now_iso()}
    write_json(rd / "state.json", st)
    record_input_hash(rd, stage)


def snapshot_diff(rd, character):
    """目前 repo 的設定檔與本 run 快照不同的檔名（角色設定先套上本 run 的種子再比對）。"""
    diff = []
    char_dst = rd / f"{character}.yaml"
    if char_dst.exists():
        text = _with_seed(character_config_path(character).read_text(encoding="utf-8"), run_seed(rd, character))
        if char_dst.read_text(encoding="utf-8") != text:
            diff.append(char_dst.name)
    pipe_dst = rd / "pipeline.yaml"
    if pipe_dst.exists() and pipe_dst.read_text(encoding="utf-8") != PIPELINE_CONFIG.read_text(encoding="utf-8"):
        diff.append(pipe_dst.name)
    return diff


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


# 盲測備註（大小寫不分）。Jacky 2026-10-31：之後所有盲測，備註中包含「old」即算 old（例如「old 紋路」、「a bit old」）；
# 之前已完成的判定（v0 整理、v01_front、v01_frontfix、v01_skinfix run001／run002）照原規則（完全等於 old／a bit old）保留，不重新計算
NOTE_LINE_WORDS = ("line", "wrinkle", "crease", "fold", "紋", "皺")   # 提到紋路的字（同 v01_frontfix.LINE_WORDS）
NOTE_SAME = {"same", "sane"}                                         # 同 v0_review.SAME（完全相等）


NOTE_SAME_TAG = "[same]"   # 加速盲測頁（m1_blind_page.fast_page）勾選 same 時寫入備註的標籤；2026-11-14 前的備註都不含「[」


def note_flags(note):
    n = (note or "").strip().lower()
    return {"old": "old" in n, "lines": any(w in n for w in NOTE_LINE_WORDS),
            "same": n in NOTE_SAME or NOTE_SAME_TAG in n}
