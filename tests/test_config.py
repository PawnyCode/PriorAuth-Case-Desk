import pytest
from pydantic import ValidationError

from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)                    # ignore your real .env
    assert s.agent_top_k == 5
    assert s.llm_model == "gpt-4.1-mini"


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("OPSINTEL_AGENT_TOP_K", "8")
    assert Settings(_env_file=None).agent_top_k == 8      # the string "8" became the int 8


def test_bad_config_fails_fast(monkeypatch):
    monkeypatch.setenv("OPSINTEL_AGENT_TOP_K", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_is_hidden(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    s = Settings(_env_file=None)
    assert "sk-test" not in str(s)                        # printing settings never leaks the key
    assert s.openai_api_key.get_secret_value() == "sk-test-not-real"
