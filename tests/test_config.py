from sdcv_plus.config import Settings, find_api_key


def test_project_key_name_is_preferred(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_SDCV_API_KEY", "project-key")

    assert Settings.from_environment().api_key == "project-key"


def test_home_dotenv_is_used_when_environment_is_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("DEEPSEEK_SDCV_API_KEY", raising=False)
    monkeypatch.setattr("sdcv_plus.config.PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr("sdcv_plus.config.Path.home", lambda: tmp_path)
    (tmp_path / ".env").write_text(
        "DEEPSEEK_SDCV_API_KEY=home-key\nUNRELATED_SECRET=ignored\n",
        encoding="utf-8",
    )

    assert find_api_key() == "home-key"
