import sys
from pathlib import Path

# scripts/lumen 的模組以檔名直接匯入（與現行執行方式相同）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lumen"))
