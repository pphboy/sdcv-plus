from __future__ import annotations

from fsrs import Card

from sdcv_plus.db import canonicalize_terms
from sdcv_plus.tutor import TutorGenerationCancelled

from conftest import (
    FakeTutorClient,
    SequenceTutorClient,
    TransientTutorClient,
    VALID_TUTOR,
)


def test_canonicalization_ignores_case_order_and_duplicate_terms() -> None:
    first, _ = canonicalize_terms(["affect", "Effect"])
    second, _ = canonicalize_terms([" effect ", "AFFECT", "affect"])

    assert first == second


def test_lookup_deduplicates_item_but_records_each_event(service_factory) -> None:
    service = service_factory()

    first = service.lookup_for_tui(["affect", "effect"])
    second = service.lookup_for_tui(["Effect", "AFFECT"])

    assert first.item is not None and second.item is not None
    assert first.item.id == second.item.id
    assert second.item.lookup_count == 2
    assert service.repository.count_rows("study_items") == 1
    assert service.repository.count_rows("lookup_events") == 2


def test_generation_cache_fsrs_review_and_regeneration(service_factory) -> None:
    tutor = FakeTutorClient()
    service = service_factory(tutor_client=tutor)
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None

    generated = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    cached = service.get_or_generate_tutor(
        service.repository.get_item(lookup.item.id), lookup.entries_by_term
    )

    assert generated.status == "generated"
    assert cached.status == "cached"
    assert tutor.calls == 1

    ready = service.repository.get_item(lookup.item.id)
    assert ready is not None and ready.fsrs_card_json
    before = Card.from_json(ready.fsrs_card_json)
    reviewed = service.repository.review_item(ready.id, 3)
    after = Card.from_json(reviewed.fsrs_card_json or "")
    assert after.last_review is not None
    assert after.last_review >= before.due
    assert service.repository.count_rows("review_events") == 1

    previous_card_json = reviewed.fsrs_card_json
    regenerated = service.regenerate_item(reviewed)
    updated = service.repository.get_item(reviewed.id)
    assert regenerated.status == "generated"
    assert updated is not None
    assert updated.fsrs_card_json == previous_card_json
    assert tutor.calls == 2


def test_failed_generation_requires_manual_regeneration(service_factory) -> None:
    tutor = FakeTutorClient(error=RuntimeError("network down"))
    service = service_factory(tutor_client=tutor)
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None

    first = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    second = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)

    assert first.status == "failed"
    assert second.status == "failed"
    assert "Library" in (second.error or "")
    assert tutor.calls == 1
    assert service.repository.count_rows("tutor_generations") == 1


def test_missing_key_failure_recovers_automatically_when_key_appears(
    service_factory,
) -> None:
    without_key = service_factory(api_key=None, with_tutor_client=False)
    lookup = without_key.lookup_for_tui(["example"])
    assert lookup.item is not None

    missing_key = without_key.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    assert missing_key.status == "failed"
    assert missing_key.error == "DEEPSEEK_SDCV_API_KEY is not set"

    tutor = FakeTutorClient()
    with_key = service_factory(tutor_client=tutor, api_key="now-present")
    recovered = with_key.get_or_generate_tutor(
        with_key.repository.get_item(lookup.item.id), lookup.entries_by_term
    )

    assert recovered.status == "generated"
    assert tutor.calls == 1
    assert with_key.repository.count_rows("tutor_generations") == 2


def test_cancelled_tutor_recovers_automatically_on_next_lookup(service_factory) -> None:
    cancelled_service = service_factory(
        tutor_client=FakeTutorClient(error=TutorGenerationCancelled())
    )
    lookup = cancelled_service.lookup_for_tui(["example"])
    assert lookup.item is not None

    cancelled = cancelled_service.get_or_generate_tutor(
        lookup.item, lookup.entries_by_term
    )
    assert cancelled.status == "failed"

    tutor = FakeTutorClient()
    resumed_service = service_factory(tutor_client=tutor)
    resumed_item = resumed_service.repository.get_item(lookup.item.id)
    assert resumed_item is not None
    recovered = resumed_service.get_or_generate_tutor(
        resumed_item, lookup.entries_by_term
    )

    assert recovered.status == "generated"
    assert tutor.calls == 1
    assert resumed_service.repository.count_rows("tutor_generations") == 2


def test_archived_item_is_restored_by_lookup(service_factory) -> None:
    service = service_factory()
    first = service.lookup_for_tui(["example"])
    assert first.item is not None
    service.repository.set_archived(first.item.id, True)

    second = service.lookup_for_tui(["EXAMPLE"])

    assert second.item is not None
    assert second.item.archived_at is None


def test_active_generation_lease_prevents_duplicate_api_work(service_factory) -> None:
    service = service_factory()
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    grounding = {
        term: [entry.to_dict() for entry in entries]
        for term, entries in lookup.entries_by_term.items()
    }

    first = service.repository.acquire_generation(
        lookup.item.id, service.settings.model, "v1", grounding
    )
    second = service.repository.acquire_generation(
        lookup.item.id, service.settings.model, "v1", grounding
    )

    assert first.status == "acquired"
    assert second.status == "busy"
    assert service.repository.count_rows("tutor_generations") == 1


def test_client_initialization_failure_clears_generation_lease(
    monkeypatch, service_factory
) -> None:
    service = service_factory(with_tutor_client=False)
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None

    def fail_client(*args, **kwargs):
        raise RuntimeError("client initialization failed")

    monkeypatch.setattr("sdcv_plus.service.DeepSeekClient", fail_client)
    outcome = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)

    item = service.repository.get_item(lookup.item.id)
    assert outcome.status == "failed"
    assert outcome.error == "client initialization failed"
    assert item is not None and item.tutor_status == "needs_tutor"
    assert service.repository.latest_generation_error(item.id) == (
        "client initialization failed"
    )


def test_incomplete_tutor_is_retried_once_in_same_lookup(service_factory) -> None:
    tutor = SequenceTutorClient(
        ["# example\n## Quick sense\nIncomplete response", VALID_TUTOR]
    )
    service = service_factory(tutor_client=tutor)  # type: ignore[arg-type]
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    retries: list[bool] = []

    outcome = service.get_or_generate_tutor(
        lookup.item,
        lookup.entries_by_term,
        on_retry=lambda: retries.append(True),
    )

    assert outcome.status == "generated"
    assert tutor.calls == 2
    assert retries == [True]
    assert service.repository.count_rows("tutor_generations") == 2


def test_non_english_tutor_is_retried_once(service_factory) -> None:
    non_english = VALID_TUTOR.replace(
        "Think: one sample opens the door to the whole pattern.",
        "想象一个样本打开整个模式的大门。",
    )
    tutor = SequenceTutorClient([non_english, VALID_TUTOR])
    service = service_factory(tutor_client=tutor)  # type: ignore[arg-type]
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None

    outcome = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)

    assert outcome.status == "generated"
    assert tutor.calls == 2
    assert service.repository.count_rows("tutor_generations") == 2


def test_non_english_cached_tutor_is_regenerated(service_factory) -> None:
    tutor = FakeTutorClient()
    service = service_factory(tutor_client=tutor)
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    generated = service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    assert generated.status == "generated"

    non_english = VALID_TUTOR.replace(
        "Think: one sample opens the door to the whole pattern.",
        "想象一个样本打开整个模式的大门。",
    )
    with service.repository.transaction() as connection:
        connection.execute(
            "UPDATE study_items SET tutor_content = ? WHERE id = ?",
            (non_english, lookup.item.id),
        )

    refreshed_item = service.repository.get_item(lookup.item.id)
    assert refreshed_item is not None
    outcome = service.get_or_generate_tutor(
        refreshed_item,
        lookup.entries_by_term,
    )

    assert outcome.status == "generated"
    assert tutor.calls == 2
    assert service.repository.count_rows("tutor_generations") == 2


def test_transient_stream_error_is_retried_once(service_factory) -> None:
    tutor = TransientTutorClient(RuntimeError("unknown error (_ssl.c:3036)"))
    service = service_factory(tutor_client=tutor)  # type: ignore[arg-type]
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    retries: list[bool] = []

    outcome = service.get_or_generate_tutor(
        lookup.item,
        lookup.entries_by_term,
        on_retry=lambda: retries.append(True),
    )

    assert outcome.status == "generated"
    assert tutor.calls == 2
    assert retries == [True]
    assert service.repository.count_rows("tutor_generations") == 2
