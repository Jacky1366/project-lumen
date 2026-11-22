"""pre-commit 檢查（issue #2 步驟 2）：圖片、模型、.env、大檔案、權杖都要擋下。"""
import pytest

import precommit_check as pc

CFG = pc.load_config()


@pytest.mark.parametrize("path,size,content,blocked", [
    ("a.png", 1, b"x", True),
    ("m/x.safetensors", 1, b"x", True),
    ("data/lumen.db", 1, b"x", True),
    (".env", 3, b"X=1", True),
    (".env.local", 3, b"X=1", True),
    (".env.example", 3, b"X=1", False),
    ("big.txt", 1_100_000, b"a", True),
    ("tok.py", 40, b'token = "hf_' + b"A" * 34 + b'"', True),
    ("aws.py", 30, b'k = "AKIA' + b"B" * 16 + b'"', True),
    ("gh.py", 50, b'"ghp_' + b"C" * 36 + b'"', True),
    ("key.txt", 40, b"-----BEGIN RSA PRIVATE KEY-----", True),
    ("ok.py", 9, b"print(1)\n", False),
    ("docs/a.md", 30, b"see hf_hub_download for details", False),   # 短字串不是權杖
])
def test_check_file(path, size, content, blocked):
    assert bool(pc.check_file(path, size, content, CFG)) is blocked


def test_secret_value_not_echoed():
    secret = b"hf_" + b"Z" * 34
    msgs = [str(p) for p in pc.check_file("t.py", 40, b"x = '" + secret + b"'", CFG)]
    assert msgs and all(secret.decode() not in m for m in msgs)
