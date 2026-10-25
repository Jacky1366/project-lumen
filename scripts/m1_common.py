"""M1 共用：讀設定、決定 run 資料夾、依規模展開工作清單、JSON／JSONL 存檔。"""
import json
import os
from datetime import datetime
from pathlib import Path

import yaml

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG = APP_DIR / "configs" / "m1" / "experiment.yaml"
C_DRIVE_COMFY = Path(r"C:\Lumen\ComfyUI")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_config(path=None):
    """讀實驗設定；path 未指定時用 configs\\m1\\experiment.yaml（M1b 用 configs\\m1b\\experiment.yaml）。"""
    p = Path(path) if path else CONFIG
    if not p.is_absolute():
        p = APP_DIR / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def add_config_arg(ap):
    ap.add_argument("--config", help="實驗設定檔，預設 configs\\m1\\experiment.yaml")


def run_dir(cfg, name):
    """run 資料夾：<experiment_root>\\<name>；name 預設 <YYYYMMDD>_run001。"""
    name = name or f"{datetime.now():%Y%m%d}_run001"
    d = Path(cfg["experiment_root"]) / name
    if not str(d).upper().startswith("L:"):
        raise SystemExit(f"run 資料夾必須在 L:（規則 12）：{d}")
    for sub in ("plan", "candidates", "eval", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def refset_key(refs):
    return "+".join(refs)


def ref_items(cfg):
    """設定檔列出的參考圖 {名稱: (檔案路徑, 上傳到 ComfyUI 的檔名)}，依 upload_names 的順序。
    路徑預設為 references.dir 底下的 references.<名稱>；references.paths.<名稱> 可另外指定完整路徑（m3a 的 ref1_flip）。"""
    refs = cfg["references"]
    paths = refs.get("paths", {})
    return {r: (Path(paths[r]) if r in paths else Path(refs["dir"]) / refs[r], name)
            for r, name in refs["upload_names"].items()}


def ref_upload_name(cfg, r):
    return cfg["references"]["upload_names"][r]


def instructions_for(cfg, scale, sel=None):
    sel = cfg["scales"][scale]["instructions"] if sel is None else sel
    items = cfg["instructions"]
    return items if sel == "all" else [i for i in items if i["id"] in sel]


def blocks_of(cfg, scale):
    """[(條件清單, 指令清單, seed 索引)]。scale 有 blocks（m3a：每個題組有自己的條件）時逐一展開，
    否則整個 scale 是一個題組（M1、M1b）。"""
    sc = cfg["scales"][scale]
    if "blocks" not in sc:
        return [(sc["conditions"], instructions_for(cfg, scale), sc["seed_index"])]
    return [(b["conditions"], instructions_for(cfg, scale, b["instructions"]), b.get("seed_index", sc.get("seed_index")))
            for b in sc["blocks"]]


def jobs(cfg, scale):
    """展開 (條件 × 指令 × seed) 工作清單（有 blocks 時依題組順序展開）。
    v01_front 另有兩個選用設定（未設定時行為不變）：
      ref_rotation.<代號>.<題目>_s<k>：條件 refs 裡的代號換成該題該 seed 指定的參考圖
      條件的 instruction_append／upsample_tag：指令後面加一段文字再擴寫，擴寫結果以 tag 區分"""
    out = []
    rot = cfg.get("ref_rotation", {})
    for conds, instructions, seed_index in blocks_of(cfg, scale):
        for cond in conds:
            c = cfg["conditions"][cond]
            for ins in instructions:
                for k in seed_index:
                    slot = f"{ins['id']}_s{k}"
                    refs = [rot[r][slot] if r in rot else r for r in c["refs"]]
                    out.append({
                        "image_id": f"{cond}_{ins['id']}_s{k}",
                        "condition": cond, "model": c["model"], "refs": refs,
                        # 擴寫用的參考圖組合（m5_front：三個條件共用 Ref1＋Ref2 的擴寫）；未設定時與 refs 相同
                        "upsample_refs": c.get("upsample_refs", refs),
                        "upsample_tag": c.get("upsample_tag"),
                        "prompt_kind": c["prompt"], "blind": c["blind"],
                        "instruction_id": ins["id"], "group": ins["group"], "scene": ins["scene"],
                        "instruction": ins["text"] + (" " + c["instruction_append"] if c.get("instruction_append") else ""),
                        "seed_index": k, "seed": ins["seeds"][k],
                    })
    return out


def upsample_key(job):
    key = f"{job['instruction_id']}|{refset_key(job.get('upsample_refs', job['refs']))}"
    return f"{key}|{job['upsample_tag']}" if job.get("upsample_tag") else key


def upsample_keys(cfg, scale):
    """需要擴寫的 (指令, 參考圖組合[, tag])；每道指令每種組合只擴寫一次，兩個 seed 共用。"""
    keys = {}
    for j in jobs(cfg, scale):
        if j["prompt_kind"] == "upsampled":
            keys[upsample_key(j)] = {**j, "refs": j["upsample_refs"]}
    return keys


def read_json(path, default):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _json_default(o):
    """numpy 純量（bool_、int64、float32…）轉成 Python 原生型別。"""
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_json(path, obj):
    """先寫暫存檔再取代，避免中斷時留下半個檔案。"""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, p)


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def preflight(cfg):
    """開跑前檢查可用 VRAM 與系統 RAM；任一不足就停止並提醒關閉程式。"""
    import psutil
    from check_vram import query_vram
    v = query_vram()
    ram_free = round(psutil.virtual_memory().available / 2**20)
    print(f"VRAM 檢查：可用 {v['free']} MiB（需要 ≥ {cfg['min_free_vram_mib']} MiB）")
    print(f"RAM 檢查：可用 {ram_free} MiB（需要 ≥ {cfg['min_free_ram_mib']} MiB）")
    short = []
    if v["free"] < cfg["min_free_vram_mib"]:
        short.append("VRAM")
    if ram_free < cfg["min_free_ram_mib"]:
        short.append("系統 RAM")
    if short:
        raise SystemExit(f"[不足] {'、'.join(short)} 不足，請關閉其他程式後再執行。")


def images_on_c_drive():
    found = []
    for sub in ("output", "input", "temp"):
        d = C_DRIVE_COMFY / sub
        if d.exists():
            found += [str(p) for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    return found
