from __future__ import annotations

import asyncio
from threading import Event

import pytest
from textual.widgets import Button, Input, ListView, Markdown, Static, TabbedContent
from textual.containers import VerticalScroll

from sdcv_plus.tui import SdcvPlusApp
from sdcv_plus.tutor import TUTOR_CANCELLED_ERROR

from conftest import FakeTutorClient, VALID_TUTOR


async def wait_until(predicate, attempts: int = 200) -> None:
    for _attempt in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached")


class PausingTutorClient:
    def __init__(self, paused_term: str) -> None:
        self.paused_term = paused_term
        self.first_chunk_sent = Event()
        self.release = Event()
        self.calls: list[str] = []

    def stream(self, system_prompt: str, user_prompt: str):
        query_line = next(
            line
            for line in user_prompt.splitlines()
            if line.startswith("Create one study lesson for this query: ")
        )
        term = query_line.removeprefix("Create one study lesson for this query: ")
        self.calls.append(term)
        content = VALID_TUTOR.replace("example", term)
        midpoint = len(content) // 2
        if term == self.paused_term:
            self.first_chunk_sent.set()
            yield content[:midpoint]
            self.release.wait(timeout=3)
            yield content[midpoint:]
            return
        yield content[:midpoint]
        yield content[midpoint:]


@pytest.mark.asyncio
async def test_tui_opens_lookup_and_performs_query(service_factory) -> None:
    app = SdcvPlusApp(service_factory())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.query_one("#main-tabs", TabbedContent).active == "lookup"
        assert app.focused is app.query_one("#lookup-input", Input)

        await pilot.click("#lookup-input")
        await pilot.press(*list("example"), "enter")
        await pilot.wait_for_scheduled_animations()
        await asyncio.sleep(0.1)
        await pilot.pause()

        assert "definition for example" in str(
            app.query_one("#dictionary-output", Static).render()
        )
        tutor = app.query_one("#tutor-output", Markdown)
        assert "Quick sense" in tutor.source
        assert app.service.repository.count_rows("lookup_events") == 1


@pytest.mark.asyncio
async def test_tui_initial_query_opens_lookup_and_searches(service_factory) -> None:
    app = SdcvPlusApp(service_factory(), initial_query="'take off'")

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.wait_for_scheduled_animations()
        await asyncio.sleep(0.1)
        await pilot.pause()

        assert app.query_one("#lookup-input", Input).value == "'take off'"
        assert "definition for take off" in str(
            app.query_one("#dictionary-output", Static).render()
        )
        assert app.service.repository.count_rows("lookup_events") == 1


@pytest.mark.asyncio
async def test_tui_waits_for_complete_tutor_before_rendering(service_factory) -> None:
    tutor_client = PausingTutorClient("example")
    app = SdcvPlusApp(
        service_factory(tutor_client=tutor_client)  # type: ignore[arg-type]
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#lookup-input")
        await pilot.press(*list("example"), "enter")
        await wait_until(tutor_client.first_chunk_sent.is_set)
        await pilot.pause()

        tutor = app.query_one("#tutor-output", Markdown)
        assert tutor.source == "Generating Tutor for `example`..."
        assert "Quick sense" not in tutor.source

        tutor_client.release.set()
        await wait_until(lambda: "Quick sense" in tutor.source)
        await pilot.pause()

        assert app.lookup_buffer == VALID_TUTOR.strip()
        assert tutor.source == VALID_TUTOR.strip()
        assert "Tutor generated and saved" in str(
            app.query_one("#lookup-status", Static).render()
        )


@pytest.mark.asyncio
async def test_tui_new_lookup_cancels_old_tutor_without_stale_refresh(
    service_factory,
) -> None:
    tutor_client = PausingTutorClient("alpha")
    service = service_factory(tutor_client=tutor_client)  # type: ignore[arg-type]
    app = SdcvPlusApp(service)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        lookup_input = app.query_one("#lookup-input", Input)
        lookup_input.value = "alpha"
        lookup_input.focus()
        await pilot.press("enter")
        await wait_until(tutor_client.first_chunk_sent.is_set)

        lookup_input.value = "beta"
        await pilot.press("enter")
        tutor = app.query_one("#tutor-output", Markdown)
        await wait_until(lambda: "# beta" in tutor.source)
        await pilot.pause()

        tutor_client.release.set()
        await wait_until(
            lambda: any(
                item.display_query == "alpha" and item.tutor_status == "needs_tutor"
                for item in service.repository.list_items()
            )
        )
        await pilot.pause()

        alpha = next(
            item
            for item in service.repository.list_items()
            if item.display_query == "alpha"
        )
        assert service.repository.latest_generation_error(alpha.id) == (
            TUTOR_CANCELLED_ERROR
        )
        assert "# beta" in tutor.source
        assert "# alpha" not in tutor.source
        assert "definition for beta" in str(
            app.query_one("#dictionary-output", Static).render()
        )


@pytest.mark.asyncio
async def test_tui_repeated_query_keeps_current_generation(service_factory) -> None:
    tutor_client = PausingTutorClient("example")
    service = service_factory(tutor_client=tutor_client)  # type: ignore[arg-type]
    app = SdcvPlusApp(service)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        lookup_input = app.query_one("#lookup-input", Input)
        lookup_input.value = "example"
        lookup_input.focus()
        await pilot.press("enter")
        await wait_until(tutor_client.first_chunk_sent.is_set)

        lookup_input.value = "EXAMPLE"
        await pilot.press("enter")
        await pilot.pause()

        assert tutor_client.calls == ["example"]
        assert service.repository.count_rows("lookup_events") == 1
        assert "already in progress" in str(
            app.query_one("#lookup-status", Static).render()
        )

        tutor_client.release.set()
        tutor = app.query_one("#tutor-output", Markdown)
        await wait_until(lambda: "Quick sense" in tutor.source)
        await pilot.pause()

        assert service.repository.count_rows("tutor_generations") == 1


@pytest.mark.asyncio
async def test_tui_review_reveal_and_rate(service_factory) -> None:
    service = service_factory()
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    app = SdcvPlusApp(service)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#main-tabs", TabbedContent).active = "review"
        await pilot.pause()
        assert "example" in app.query_one("#review-card", Markdown).source

        await pilot.click("#review-reveal")
        await pilot.pause()
        assert app.query_one("#rating-3", Button).disabled is False
        await pilot.click("#rating-3")
        await pilot.pause()

        assert service.repository.count_rows("review_events") == 1
        assert "Session complete" in str(
            app.query_one("#review-status", Static).render()
        )


@pytest.mark.asyncio
async def test_tui_library_archive_confirmation_and_restore(service_factory) -> None:
    service = service_factory()
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    app = SdcvPlusApp(service)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.query_one("#main-tabs", TabbedContent).active = "library"
        await pilot.pause()
        library = app.query_one("#library-list", ListView)
        assert len(library.children) == 1

        await pilot.click("#library-list")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#library-archive")
        await pilot.pause()
        assert app.screen.id is None
        await pilot.click("#confirm-ok")
        await pilot.pause()

        archived = service.repository.get_item(lookup.item.id)
        assert archived is not None and archived.archived_at is not None

        await pilot.click("#library-filter")
        await pilot.press("a", "r", "c", "enter")
        await pilot.pause()
        await pilot.click("#library-list")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#library-archive")
        await pilot.pause()
        await pilot.click("#confirm-ok")
        await pilot.pause()

        restored = service.repository.get_item(lookup.item.id)
        assert restored is not None and restored.archived_at is None


@pytest.mark.asyncio
async def test_tui_small_terminal_shows_warning(service_factory) -> None:
    app = SdcvPlusApp(service_factory())

    async with app.run_test(size=(79, 23)) as pilot:
        await pilot.pause()
        assert app.has_class("too-small")


@pytest.mark.asyncio
async def test_tui_keeps_dictionary_result_when_tutor_fails(service_factory) -> None:
    app = SdcvPlusApp(
        service_factory(tutor_client=FakeTutorClient(error=RuntimeError("API down")))
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#lookup-input")
        await pilot.press(*list("example"), "enter")
        await asyncio.sleep(0.1)
        await pilot.pause()

        assert "definition for example" in str(
            app.query_one("#dictionary-output", Static).render()
        )
        assert "Tutor unavailable" in app.query_one("#tutor-output", Markdown).source
        assert "Tutor failed" in str(app.query_one("#lookup-status", Static).render())


@pytest.mark.asyncio
async def test_tui_stream_abort_clears_running_generation(service_factory) -> None:
    service = service_factory(
        tutor_client=FakeTutorClient(error=GeneratorExit("stream closed"))
    )
    app = SdcvPlusApp(service)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#lookup-input")
        await pilot.press(*list("example"), "enter")
        await asyncio.sleep(0.1)
        await pilot.pause()

        item = service.repository.list_items()[0]
        assert item.tutor_status == "needs_tutor"
        assert service.repository.latest_generation_error(item.id) == "stream closed"
        assert "Tutor unavailable" in app.query_one("#tutor-output", Markdown).source


@pytest.mark.asyncio
async def test_tui_regeneration_requires_confirmation_and_preserves_status(
    service_factory,
) -> None:
    service = service_factory()
    lookup = service.lookup_for_tui(["example"])
    assert lookup.item is not None
    service.get_or_generate_tutor(lookup.item, lookup.entries_by_term)
    app = SdcvPlusApp(service)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.query_one("#main-tabs", TabbedContent).active = "library"
        await pilot.pause()
        await pilot.click("#library-list")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#library-regenerate")
        await pilot.pause()
        await pilot.click("#confirm-ok")
        await asyncio.sleep(0.1)
        await pilot.pause()

        assert service.repository.count_rows("tutor_generations") == 2
        assert "Tutor regenerated" in str(
            app.query_one("#library-status", Static).render()
        )


@pytest.mark.asyncio
async def test_tui_dictionary_and_tutor_panels_scroll(service_factory) -> None:
    service = service_factory()
    app = SdcvPlusApp(service)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        long_dictionary = "\n".join(f"dictionary line {index}" for index in range(100))
        long_tutor = "# Tutor\n\n" + "\n\n".join(
            f"Tutor paragraph {index}" for index in range(100)
        )
        app.query_one("#dictionary-output", Static).update(long_dictionary)
        app.query_one("#tutor-output", Markdown).update(long_tutor)
        await pilot.pause()

        dictionary_scroll = app.query_one("#dictionary-scroll", VerticalScroll)
        tutor_scroll = app.query_one("#tutor-scroll", VerticalScroll)
        dictionary_scroll.focus()
        await pilot.press("pagedown")
        tutor_scroll.focus()
        await pilot.press("pagedown")
        await pilot.pause()

        assert dictionary_scroll.scroll_y > 0
        assert tutor_scroll.scroll_y > 0
