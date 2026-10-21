"""AI Toolkit 啟動器（train 環境；由 s5_train.py 以子程序執行，cwd = AI Toolkit 資料夾）。

AI Toolkit 不會印出實際載入的權重檔，這裡在匯入 AI Toolkit 前包裝 safetensors 的讀檔函式：
- 每個開啟的 .safetensors 都寫一行 `[lumen] safetensors: <路徑>` 到 log（階段 5 用來確認載入的是 Base）
- 開啟到 forbidden_dirs 底下的檔案（生成用的 Distilled 等）就立刻停止（規則 13）

用法：python -X utf8 aitk_launch.py <train_config.yaml> <forbidden_dir> [<forbidden_dir> ...]
"""
import os
import runpy
import sys

import safetensors
import safetensors.torch

config = sys.argv[1] if len(sys.argv) > 1 else None
forbidden = [os.path.normcase(os.path.abspath(d)) for d in sys.argv[2:]]


def _check(path):
    p = os.path.normcase(os.path.abspath(str(path)))
    print(f"[lumen] safetensors: {os.path.abspath(str(path))}", flush=True)
    if any(p.startswith(d + os.sep) for d in forbidden):
        print(f"[lumen] 禁止的權重檔（規則 13），停止：{path}", flush=True)
        os._exit(3)


_safe_open, _load_file = safetensors.safe_open, safetensors.torch.load_file


def safe_open(filename, *a, **kw):
    _check(filename)
    return _safe_open(filename, *a, **kw)


def load_file(filename, *a, **kw):
    _check(filename)
    return _load_file(filename, *a, **kw)


safetensors.safe_open = safe_open
safetensors.torch.safe_open = safe_open
safetensors.torch.load_file = load_file

if __name__ == "__main__":  # Windows spawn 的子程序以 __mp_main__ 匯入，不重複啟動
    sys.argv = ["run.py", config]
    sys.path.insert(0, os.getcwd())
    runpy.run_path(os.path.join(os.getcwd(), "run.py"), run_name="__main__")
