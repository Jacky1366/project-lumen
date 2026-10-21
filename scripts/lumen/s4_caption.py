"""階段 4：標註（qc 環境，CPU；M2 以純 Python 模板產生，不依賴 AI）。

- 入選圖複製到 dataset\\<image_id>.png，標註寫到同名 .txt（AI Toolkit 格式）
- 標註：luna.yaml 的 caption_template（a photo of lnaxv, a woman {description}）
  {description} 依 instruction_templates.yaml 的 caption_description，寫入所有變動層（角度、構圖、服裝、場景、
  光線、表情、妝容），不寫固定特徵
- 角度一律依實測類別（threshold_class_by_yaw 的中點分類）與實測方向；looking down、over shoulder 另加在前面
- 文字由 captions.py 產生（與固定測試 prompt 共用同一份對照表）
- 自動檢查：觸發詞前有空格、不在句首；不含固定特徵的字
- 摘要 eval\\stage4.json

用法：
    C:\\Lumen\\envs\\qc\\Scripts\\python.exe -X utf8 scripts\\lumen\\s4_caption.py --run 20261021_smoke001
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from captions import check_caption, describe  # noqa: E402
from common import add_common_args, load, mark_done, read_json, require_done, run_dir, templates  # noqa: E402

POSES = ("looking down", "over shoulder")  # 標註另加實測的角度類別


def caption_for(r, shot, char, tpl):
    """角度一律依實測類別（measured_class）與實測方向；其他層用拍攝清單的值。"""
    return describe(char, tpl, r["measured_class"], r["measured_facing"], shot["framing"], shot["outfit"],
                    shot["expression"], shot["makeup"], shot["scene"], shot["lighting"],
                    pose=shot["angle"] if shot["angle"] in POSES else None)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    char, pipe = load(args.character)
    rd = run_dir(pipe, args.character, args.run)
    require_done(rd, "stage3")
    tpl = templates(pipe)
    shots = {s["shot_item"]: s for s in read_json(rd / "plan" / "shot_list.json", [])}
    store = read_json(rd / "eval" / "gate_scores.json", {})
    selected = {k: v for k, v in sorted(store.items()) if v["status"] == "selected"}
    out = {"captions": {}, "problems": {}}
    for iid, r in selected.items():
        text = caption_for(r, shots[iid], char, tpl)
        probs = check_caption(text, char)
        if probs:
            out["problems"][iid] = probs
            continue
        dst = rd / "dataset" / f"{iid}.png"
        if not dst.exists():
            shutil.copyfile(r["file"], dst)
        (rd / "dataset" / f"{iid}.txt").write_text(text, encoding="utf-8")
        out["captions"][iid] = text
        print(f"{iid}: {text}")
    out["count"] = len(out["captions"])
    if out["problems"]:
        sys.exit(f"標註檢查未通過：{out['problems']}")
    mark_done(rd, "stage4", out)
    print(f"階段 4 完成：{out['count']} 張")


if __name__ == "__main__":
    main()
