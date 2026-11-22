"""secrets_check 測試（issue #1）：沒有金鑰時只提醒、不報錯、不印出金鑰。"""
import secrets_check


def _clear(monkeypatch):
    for names, _ in secrets_check.SERVICES.values():
        for n in names:
            monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(secrets_check, "_user_env", lambda name: None)


def test_missing_keys_warn_and_skip(monkeypatch, capsys):
    _clear(monkeypatch)
    for svc in secrets_check.SERVICES:
        assert secrets_check.service_ready(svc) is False
        assert secrets_check.credentials(svc) is None
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err and "GEMINI_API_KEY" in err


def test_partial_b2_keys_not_ready(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("B2_KEY_ID", "id-only")
    assert secrets_check.service_ready("b2", warn=False) is False


def test_values_never_printed(monkeypatch, capsys):
    _clear(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-VALUE-123")
    assert secrets_check.credentials("gemini") == {"GEMINI_API_KEY": "SECRET-VALUE-123"}
    secrets_check.main()
    out = capsys.readouterr()
    assert "SECRET-VALUE-123" not in out.out + out.err


def test_user_env_fallback(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(secrets_check, "_user_env", lambda name: "from-registry" if name == "RUNPOD_API_KEY" else None)
    assert secrets_check.service_ready("runpod", warn=False) is True
