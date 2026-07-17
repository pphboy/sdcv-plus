from __future__ import annotations

from sdcv_plus.cli import build_service, main, run_cli_lookup
from sdcv_plus.config import Settings

from conftest import FakeRunner, FakeTutorClient


def test_build_service_prepares_tutor_client_before_tui(tmp_path) -> None:
    settings = Settings(tmp_path / "sdcv.sqlite3", "/fake/sdcv", "test-key")

    service = build_service(settings)

    assert service._tutor_client is not None


def test_cli_lookup_prints_tutor_and_records(
    monkeypatch, capsys, service_factory
) -> None:
    runner = FakeRunner()
    tutor = FakeTutorClient()
    service = service_factory(runner=runner, tutor_client=tutor)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    returncode = run_cli_lookup(["example"], service)
    captured = capsys.readouterr()

    assert returncode == 0
    assert "AI Tutor" in captured.out
    assert "Quick sense" in captured.out
    assert runner.passthrough_calls == [["example"]]
    assert service.repository.count_rows("lookup_events") == 1


def test_cli_dictionary_failure_does_not_record(monkeypatch, service_factory) -> None:
    runner = FakeRunner(returncode=2)
    service = service_factory(runner=runner)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    assert run_cli_lookup(["example"], service) == 2
    assert service.repository.count_rows("lookup_events") == 0


def test_cli_no_entry_does_not_generate(monkeypatch, service_factory) -> None:
    runner = FakeRunner(has_entries=False)
    tutor = FakeTutorClient()
    service = service_factory(runner=runner, tutor_client=tutor)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    assert run_cli_lookup(["not-a-word"], service) == 0
    assert service.repository.count_rows("study_items") == 0
    assert tutor.calls == 0


def test_plus_opens_tui_with_initial_query(
    monkeypatch, tmp_path, service_factory
) -> None:
    launched_with: list[str] = []
    settings = Settings(tmp_path / "sdcv.sqlite3", "/fake/sdcv", "test-key")
    service = service_factory()

    class FakeApp:
        def __init__(self, service, initial_query: str = "") -> None:
            launched_with.append(initial_query)

        def run(self) -> None:
            return None

    monkeypatch.setattr("sdcv_plus.cli.Settings.from_environment", lambda: settings)
    monkeypatch.setattr("sdcv_plus.cli.build_service", lambda _settings: service)
    monkeypatch.setattr("sdcv_plus.tui.SdcvPlusApp", FakeApp)

    assert main(["+", "take off", "encoding"]) == 0
    assert launched_with == ["'take off' encoding"]
