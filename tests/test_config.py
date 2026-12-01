from app.config import Settings


def test_defaults_use_ollama_and_a_spend_cap(monkeypatch):
    monkeypatch.delenv("DEFAULT_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.default_provider == "ollama"
    assert settings.paid_spend_cap_usd > 0


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("DEFAULT_PROVIDER", "anthropic")
    monkeypatch.setenv("PAID_SPEND_CAP_USD", "0.25")
    settings = Settings(_env_file=None)
    assert settings.default_provider == "anthropic"
    assert settings.paid_spend_cap_usd == 0.25


def test_secrets_are_not_printed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    settings = Settings(_env_file=None)
    assert "sk-ant-should-not-leak" not in repr(settings)
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-should-not-leak"
