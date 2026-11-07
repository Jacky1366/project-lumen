import hashlib, json, struct, sys, datetime
from pathlib import Path

SRC = Path(r"C:\Stable Diffusion\Forge\webui_forge_cu121_torch231\webui")
DST = Path(r"L:\LumenData\models\pony")
OUT = DST / "weights.json"

ITEMS = [
    # rel path (same under SRC\models and DST), kind, metadata hash, used_by
    ("Stable-diffusion/lucentxlPonyByKlaabu_b20.safetensors", "checkpoint", "7a67cafac4", ["ref1", "ref2"]),
    ("Lora/zy_AmateurStyle_v2.safetensors", "lora", "2a272eec8ad3", ["ref1", "ref2"]),
    ("Lora/Polaroid_Spirit_600-v1-e14.safetensors", "lora", "361fa1826a99", ["ref1", "ref2"]),
]
SETTINGS = ["config.json", "ui-config.json", "params.txt"]


def sha256(p, offset=0):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        f.seek(offset)
        for b in iter(lambda: f.read(1 << 24), b""):
            d.update(b)
    return d.hexdigest()


def addnet_hash(p):
    # A1111 "Lora hashes": SHA-256 of the safetensors tensor data (skip 8-byte length + JSON header), first 12 chars
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
    return sha256(p, 8 + n)[:12]


files, ok_all = [], True
for rel, kind, meta, used in ITEMS:
    s, d = SRC / "models" / rel, DST / rel
    hs, hd = sha256(s), sha256(d)
    extra = {}
    if kind == "checkpoint":
        a1111, how = hd[:10], "Model hash = SHA-256 全檔前 10 碼"
    else:
        with open(d, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            md = json.loads(f.read(n)).get("__metadata__", {})
        emb = (md.get("sshs_model_hash") or "")[:12]
        add = addnet_hash(d)
        a1111 = emb or add
        how = ("Lora hash（Forge sd_forge_lora\\network.py）= 檔案內嵌 sshs_model_hash 前 12 碼；"
               "沒有內嵌才用 safetensors 張量部分 SHA-256 前 12 碼（addnet）")
        extra = dict(embedded_sshs_model_hash=md.get("sshs_model_hash"), addnet_hash=add,
                     forge_hash_source="metadata" if emb else "addnet",
                     embedded_matches_tensors=(emb == add) if emb else None)
    ok = hs == hd and a1111 == meta and s.stat().st_size == d.stat().st_size
    ok_all &= ok
    files.append(dict(path=str(d), source=str(s), kind=kind, bytes=d.stat().st_size,
                      sha256_source=hs, sha256_dest=hd, sha256_match=hs == hd,
                      a1111_hash=a1111, a1111_hash_method=how, metadata_hash=meta,
                      metadata_hash_match=a1111 == meta, **extra, used_by=used, ok=ok))
    print(f"{'OK ' if ok else 'NG '} {rel}  sha256 {hd}  a1111 {a1111} (meta {meta})")

settings = []
for n in SETTINGS:
    s, d = SRC / n, DST / "settings" / n
    hs, hd = sha256(s), sha256(d)
    ok_all &= hs == hd
    settings.append(dict(path=str(d), source=str(s), bytes=d.stat().st_size,
                         sha256_source=hs, sha256_dest=hd, sha256_match=hs == hd))
    print(f"{'OK ' if hs == hd else 'NG '} settings/{n}  sha256 {hd}")

doc = dict(
    description="舊流程（Forge＋Pony）重現 Ref1、Ref2 所需權重的封存。來源 C:\\Stable Diffusion（唯讀複製）。",
    forge_version="f2.0.1v1.10.1-previous-669-gdfdcbab6",
    forge_commit="dfdcbab685e57677014f05a3309b48cc87383167",
    verified_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    all_ok=ok_all, files=files, settings=settings,
    not_archived=dict(
        embedding="CyberRealistic_Negative_PONY_V2-neg.safetensors：Ref1、Ref2 負面提示詞寫的是 CyberRealisticNegative，名稱不符、未套用（參數無 TI hashes）",
        controlnet="Ref2 參數的 ControlNet 0 為 Module: None, Model: None，沒有載入任何 ControlNet 模型",
    ),
)
OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
print("all_ok", ok_all, "->", OUT)
sys.exit(0 if ok_all else 1)
