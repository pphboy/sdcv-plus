from __future__ import annotations

import shlex
from dataclasses import dataclass

from rich.markup import escape
from textual import events, on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.worker import Worker, get_current_worker
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from .db import canonicalize_terms
from .models import LookupResult, StudyItem
from .service import LookupService
from .tutor import TutorGenerationCancelled


class LookupResolved(Message):
    def __init__(self, lookup_id: int, result: LookupResult) -> None:
        self.lookup_id = lookup_id
        self.result = result
        super().__init__()


class LookupFailed(Message):
    def __init__(self, lookup_id: int, error: str) -> None:
        self.lookup_id = lookup_id
        self.error = error
        super().__init__()


class TutorRetry(Message):
    def __init__(self, lookup_id: int) -> None:
        self.lookup_id = lookup_id
        super().__init__()


class TutorFinished(Message):
    def __init__(self, lookup_id: int, status: str, content: str, error: str) -> None:
        self.lookup_id = lookup_id
        self.status = status
        self.content = content
        self.error = error
        super().__init__()


class ConfirmScreen(ModalScreen[bool]):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield Label(self.message, id="confirm-message")
            with Horizontal(id="confirm-actions"):
                yield Button("Cancel", id="confirm-cancel")
                yield Button("Confirm", variant="error", id="confirm-ok")

    @on(Button.Pressed, "#confirm-cancel")
    def cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirm-ok")
    def confirm(self) -> None:
        self.dismiss(True)


@dataclass
class ReviewSession:
    items: list[StudyItem]
    total_due: int
    index: int = 0
    revealed: bool = False
    reviewed: int = 0

    @property
    def current(self) -> StudyItem | None:
        if self.index >= len(self.items):
            return None
        return self.items[self.index]


class SdcvPlusApp(App[None]):
    TITLE = "sdcv-plus"
    SUB_TITLE = "Dictionary, Tutor, Review"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {
        background: $surface;
    }

    #terminal-warning {
        display: none;
        height: 1fr;
        content-align: center middle;
        padding: 2;
        color: $warning;
    }

    .too-small #terminal-warning {
        display: block;
    }

    .too-small #main-tabs {
        display: none;
    }

    Header {
        background: $primary-background;
        color: $text;
    }

    TabbedContent {
        height: 1fr;
    }

    TabPane {
        padding: 0 1;
    }

    #lookup-input, #library-search {
        width: 1fr;
    }

    #lookup-status, #review-status, #library-status {
        height: 1;
        color: $text-muted;
        margin: 0;
    }

    #lookup-results {
        height: 1fr;
    }

    .lookup-column {
        width: 1fr;
        min-width: 34;
        height: 1fr;
        border: none;
        padding: 0;
    }

    .panel-title {
        height: 1;
        color: $accent;
        border-bottom: solid $primary 40%;
    }

    #dictionary-scroll, #tutor-scroll, #review-scroll, #library-detail-scroll {
        height: 1fr;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
    }

    #dictionary-output {
        width: 100%;
    }

    #review-card {
        width: 100%;
        min-height: 10;
    }

    #review-actions {
        height: 3;
        align: center middle;
    }

    #review-actions Button {
        width: 1fr;
        min-width: 0;
        margin: 0;
    }

    #library-toolbar {
        height: 3;
    }

    #library-filter {
        width: 20;
        margin-left: 0;
    }

    #library-body {
        height: 1fr;
    }

    #library-list {
        width: 35%;
        min-width: 28;
        border: none;
        border-top: solid $primary 40%;
    }

    #library-detail-column {
        width: 1fr;
        border: none;
        border-top: solid $primary 40%;
        padding: 0;
    }

    #library-actions {
        height: 3;
        align: left middle;
    }

    #library-actions Button {
        margin-right: 1;
    }

    #confirm-dialog {
        width: 56;
        height: auto;
        padding: 1 2;
        border: thick $error;
        background: $surface;
        align: center middle;
    }

    #confirm-actions {
        height: 3;
        align: right middle;
        margin-top: 1;
    }

    #confirm-actions Button {
        margin-left: 1;
    }

    .narrow #lookup-results, .narrow #library-body {
        layout: vertical;
    }

    .narrow .lookup-column, .narrow #library-list, .narrow #library-detail-column {
        width: 100%;
        min-width: 0;
    }

    .narrow #lookup-results .lookup-column {
        height: 1fr;
    }

    .narrow #library-list {
        height: 35%;
    }

    .narrow #library-detail-column {
        height: 1fr;
    }
    """
    BINDINGS = [
        ("ctrl+l", "focus_lookup", "Lookup"),
        ("ctrl+r", "open_review", "Review"),
        ("ctrl+b", "open_library", "Library"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, service: LookupService, initial_query: str = "") -> None:
        super().__init__()
        self.service = service
        self.initial_query = initial_query
        self.review_session = ReviewSession([], 0)
        self.library_items: dict[str, StudyItem] = {}
        self.library_generation = 0
        self.selected_library_item: StudyItem | None = None
        self.lookup_buffer = ""
        self.lookup_sequence = 0
        self.active_lookup_id: int | None = None
        self.active_lookup_key: str | None = None
        self.active_lookup_worker: Worker[None] | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(
            "Terminal is too small. Resize to at least 80 columns by 24 rows.",
            id="terminal-warning",
        )
        with TabbedContent(initial="lookup", id="main-tabs"):
            with TabPane("Lookup", id="lookup"):
                yield Input(
                    placeholder='Word, phrase, or comparison set: affect effect / "take off"',
                    id="lookup-input",
                )
                yield Static("Ready", id="lookup-status")
                with Horizontal(id="lookup-results"):
                    with Vertical(classes="lookup-column"):
                        yield Label("Local dictionary", classes="panel-title")
                        with VerticalScroll(id="dictionary-scroll", can_focus=True):
                            yield Static(
                                "Enter a word or phrase and press Enter.",
                                id="dictionary-output",
                                markup=False,
                            )
                    with Vertical(classes="lookup-column"):
                        yield Label("AI Tutor", classes="panel-title")
                        with VerticalScroll(id="tutor-scroll", can_focus=True):
                            yield Markdown(
                                "Tutor content appears after a successful local lookup.",
                                id="tutor-output",
                            )
            with TabPane("Review", id="review"):
                yield Static("Loading review queue...", id="review-status")
                with VerticalScroll(id="review-scroll", can_focus=True):
                    yield Markdown("", id="review-card")
                with Horizontal(id="review-actions"):
                    yield Button("Show answer", id="review-reveal", variant="primary")
                    yield Button("1 Again", id="rating-1", disabled=True)
                    yield Button("2 Hard", id="rating-2", disabled=True)
                    yield Button("3 Good", id="rating-3", disabled=True)
                    yield Button("4 Easy", id="rating-4", disabled=True)
                    yield Button("Skip", id="review-skip")
            with TabPane("Library", id="library"):
                with Horizontal(id="library-toolbar"):
                    yield Input(
                        placeholder="Search saved study items", id="library-search"
                    )
                    yield Select(
                        [
                            ("Active", "active"),
                            ("Needs Tutor", "needs_tutor"),
                            ("Archived", "archived"),
                        ],
                        value="active",
                        allow_blank=False,
                        id="library-filter",
                    )
                yield Static("", id="library-status")
                with Horizontal(id="library-body"):
                    yield ListView(id="library-list")
                    with Vertical(id="library-detail-column"):
                        with VerticalScroll(id="library-detail-scroll", can_focus=True):
                            yield Markdown("Select a study item.", id="library-detail")
                        with Horizontal(id="library-actions"):
                            yield Button("Regenerate Tutor", id="library-regenerate")
                            yield Button(
                                "Archive", id="library-archive", variant="error"
                            )
        yield Footer()

    def on_mount(self) -> None:
        self._apply_responsive_class(self.size.width, self.size.height)
        lookup_input = self.query_one("#lookup-input", Input)
        lookup_input.value = self.initial_query
        lookup_input.focus()
        self.load_review_queue()
        self.refresh_library()
        if self.initial_query:
            self.call_after_refresh(self._start_lookup, self.initial_query)

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_class(event.size.width, event.size.height)

    def _apply_responsive_class(self, width: int, height: int) -> None:
        self.set_class(width < 96, "narrow")
        self.set_class(width < 80 or height < 24, "too-small")

    def action_focus_lookup(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "lookup"
        self.query_one("#lookup-input", Input).focus()

    def action_open_review(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "review"
        self.load_review_queue()

    def action_open_library(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "library"
        self.refresh_library()

    @on(TabbedContent.TabActivated, "#main-tabs")
    def tab_activated(self, event: TabbedContent.TabActivated) -> None:
        pane_id = event.pane.id if event.pane else None
        if pane_id == "lookup":
            self.query_one("#lookup-input", Input).focus()
        elif pane_id == "review":
            self.load_review_queue()
        elif pane_id == "library":
            self.refresh_library()

    @on(Input.Submitted, "#lookup-input")
    def submit_lookup(self, event: Input.Submitted) -> None:
        self._start_lookup(event.value)

    def _start_lookup(self, query: str) -> None:
        try:
            terms = shlex.split(query)
        except ValueError as error:
            self.query_one("#lookup-status", Static).update(f"Input error: {error}")
            return
        terms = [term.strip() for term in terms if term.strip()]
        if not terms:
            self.query_one("#lookup-status", Static).update(
                "Enter at least one word or phrase"
            )
            return
        canonical_key, _normalized_terms = canonicalize_terms(terms)
        active_worker = self.active_lookup_worker
        if (
            canonical_key == self.active_lookup_key
            and active_worker is not None
            and not active_worker.is_finished
        ):
            self.query_one("#lookup-status", Static).update(
                f"Tutor generation already in progress for {' / '.join(terms)}"
            )
            return

        self.lookup_sequence += 1
        lookup_id = self.lookup_sequence
        previous_worker = self.active_lookup_worker
        self.active_lookup_id = lookup_id
        self.active_lookup_key = canonical_key
        if previous_worker is not None and not previous_worker.is_finished:
            previous_worker.cancel()

        display_query = " / ".join(terms).replace("`", "")
        self.query_one("#lookup-status", Static).update(
            "Looking up local dictionaries..."
        )
        self.query_one("#dictionary-output", Static).update("")
        self.query_one("#tutor-output", Markdown).update(
            f"Generating Tutor for `{display_query}`..."
        )
        self.lookup_buffer = ""
        self.active_lookup_worker = self.run_worker(
            lambda: self._lookup_worker(terms, lookup_id),
            thread=True,
            group="lookup",
            exit_on_error=False,
        )

    def _lookup_worker(self, terms: list[str], lookup_id: int) -> None:
        worker = get_current_worker()
        try:
            result = self.service.lookup_for_tui(terms)
        except Exception as error:
            self.post_message(LookupFailed(lookup_id, str(error)))
            return
        if worker.is_cancelled:
            return
        self.post_message(LookupResolved(lookup_id, result))
        if result.item is None:
            return

        def on_chunk(_chunk: str) -> None:
            if worker.is_cancelled:
                raise TutorGenerationCancelled()

        def on_retry() -> None:
            if worker.is_cancelled:
                raise TutorGenerationCancelled()
            self.post_message(TutorRetry(lookup_id))

        try:
            outcome = self.service.get_or_generate_tutor(
                result.item,
                result.entries_by_term,
                on_chunk=on_chunk,
                on_retry=on_retry,
            )
        except BaseException as error:
            self.post_message(
                TutorFinished(
                    lookup_id,
                    "failed",
                    "",
                    str(error) or type(error).__name__,
                )
            )
            return
        self.post_message(
            TutorFinished(
                lookup_id,
                outcome.status,
                outcome.content or "",
                outcome.error or "",
            )
        )

    def _is_current_lookup(self, lookup_id: int) -> bool:
        return lookup_id == self.active_lookup_id

    def _clear_active_lookup(self, lookup_id: int) -> None:
        if not self._is_current_lookup(lookup_id):
            return
        self.active_lookup_id = None
        self.active_lookup_key = None
        self.active_lookup_worker = None

    @on(LookupFailed)
    def lookup_crashed(self, message: LookupFailed) -> None:
        if not self._is_current_lookup(message.lookup_id):
            return
        self.query_one("#lookup-status", Static).update(
            f"Lookup failed: {message.error}"
        )
        self.query_one("#dictionary-output", Static).update(
            "Local dictionary unavailable."
        )
        self.query_one("#tutor-output", Markdown).update("Tutor was not started.")
        self._clear_active_lookup(message.lookup_id)

    @on(LookupResolved)
    def show_lookup_result(self, message: LookupResolved) -> None:
        if not self._is_current_lookup(message.lookup_id):
            return
        result = message.result
        dictionary = result.dictionary_text.strip() or "No local dictionary result."
        self.query_one("#dictionary-output", Static).update(dictionary)
        if result.errors:
            self.query_one("#lookup-status", Static).update("; ".join(result.errors))
        elif result.item:
            self.query_one("#lookup-status", Static).update(
                f"Saved: {result.item.display_query} · lookup #{result.item.lookup_count}"
            )
        else:
            self.query_one("#lookup-status", Static).update(
                "No dictionary entry; this query was not saved"
            )
        if result.item is None:
            self._clear_active_lookup(message.lookup_id)

    @on(TutorRetry)
    def reset_tutor_for_retry(self, message: TutorRetry) -> None:
        if not self._is_current_lookup(message.lookup_id):
            return
        self.lookup_buffer = ""
        self.query_one("#tutor-output", Markdown).update(
            "The first Tutor attempt failed. Retrying the full Tutor..."
        )
        self.query_one("#lookup-status", Static).update("Retrying complete Tutor...")

    @on(TutorFinished)
    def finish_tutor(self, message: TutorFinished) -> None:
        if not self._is_current_lookup(message.lookup_id):
            return
        status = message.status
        content = message.content
        error = message.error
        if status in {"cached", "generated"}:
            self.lookup_buffer = content
            self.query_one("#tutor-output", Markdown).update(content)
        if status == "cached":
            self.query_one("#lookup-status", Static).update("Loaded cached Tutor")
        elif status == "generated":
            self.query_one("#lookup-status", Static).update("Tutor generated and saved")
        elif status == "busy":
            self.query_one("#tutor-output", Markdown).update(
                "Tutor generation is already running for this study item."
            )
        else:
            self.query_one("#tutor-output", Markdown).update(
                f"Tutor unavailable.\n\n`{error}`"
            )
            self.query_one("#lookup-status", Static).update(
                "Local lookup saved; Tutor failed"
            )
        self._clear_active_lookup(message.lookup_id)
        self.refresh_library()
        self.load_review_queue()

    def load_review_queue(self) -> None:
        items, total_due = self.service.repository.due_items(limit=20)
        self.review_session = ReviewSession(items, total_due)
        self._render_review_card()

    def _render_review_card(self) -> None:
        session = self.review_session
        item = session.current
        status = self.query_one("#review-status", Static)
        card = self.query_one("#review-card", Markdown)
        reveal = self.query_one("#review-reveal", Button)
        rating_buttons = [
            self.query_one(f"#rating-{value}", Button) for value in range(1, 5)
        ]
        if item is None:
            remaining = max(session.total_due - session.reviewed, 0)
            status.update(
                f"Session complete · reviewed {session.reviewed} · due remaining {remaining}"
            )
            card.update("# Review complete\n\nNo more cards in this session.")
            reveal.disabled = True
            for button in rating_buttons:
                button.disabled = True
            return
        position = session.index + 1
        status.update(
            f"Card {position}/{len(session.items)} · {session.total_due} due when session started"
        )
        if session.revealed:
            card.update(item.tutor_content or "Tutor content unavailable")
            reveal.disabled = True
            for button in rating_buttons:
                button.disabled = False
        else:
            card.update(
                f"# {item.display_query}\n\n"
                f"**Hint:** {item.recall_hint or 'Recall the core meaning and usage.'}\n\n"
                f"**Question:** {item.recall_question or 'How would you use this naturally?'}"
            )
            reveal.disabled = False
            for button in rating_buttons:
                button.disabled = True

    @on(Button.Pressed, "#review-reveal")
    def reveal_review(self) -> None:
        if self.review_session.current is not None:
            self.review_session.revealed = True
            self._render_review_card()

    @on(Button.Pressed, "#rating-1, #rating-2, #rating-3, #rating-4")
    def rate_review(self, event: Button.Pressed) -> None:
        if not self.review_session.revealed or self.review_session.current is None:
            return
        rating = int(event.button.id.rsplit("-", 1)[1])
        self.service.repository.review_item(self.review_session.current.id, rating)
        self.review_session.reviewed += 1
        self.review_session.index += 1
        self.review_session.revealed = False
        self._render_review_card()
        self.refresh_library()

    @on(Button.Pressed, "#review-skip")
    def skip_review(self) -> None:
        if self.review_session.current is None:
            return
        self.review_session.index += 1
        self.review_session.revealed = False
        self._render_review_card()

    def on_key(self, event: events.Key) -> None:
        if self.query_one("#main-tabs", TabbedContent).active != "review":
            return
        if event.key in {"space", "enter"} and not self.review_session.revealed:
            self.reveal_review()
            event.prevent_default()
            event.stop()
        elif event.character in {"1", "2", "3", "4"} and self.review_session.revealed:
            item = self.review_session.current
            if item:
                self.service.repository.review_item(item.id, int(event.character))
                self.review_session.reviewed += 1
                self.review_session.index += 1
                self.review_session.revealed = False
                self._render_review_card()
                self.refresh_library()
            event.prevent_default()
            event.stop()

    @on(Input.Changed, "#library-search")
    def search_library(self) -> None:
        self.refresh_library()

    @on(Select.Changed, "#library-filter")
    def filter_library(self) -> None:
        self.refresh_library()

    def refresh_library(self) -> None:
        try:
            state_value = self.query_one("#library-filter", Select).value
            state = state_value if isinstance(state_value, str) else "active"
            search = self.query_one("#library-search", Input).value
            items = self.service.repository.list_items(state=state, search=search)  # type: ignore[arg-type]
        except Exception:
            return
        list_view = self.query_one("#library-list", ListView)
        list_view.clear()
        self.library_generation += 1
        self.library_items = {
            f"library-item-{self.library_generation}-{item.id}": item for item in items
        }
        list_view.extend(
            [
                ListItem(
                    Label(
                        f"{escape(item.display_query)}\n"
                        f"[dim]{item.lookup_count} lookups · {escape(item.tutor_status)}[/]"
                    ),
                    id=f"library-item-{self.library_generation}-{item.id}",
                )
                for item in items
            ]
        )
        list_view.index = 0 if items else None
        self.query_one("#library-status", Static).update(f"{len(items)} study items")
        self.selected_library_item = None
        self.query_one("#library-detail", Markdown).update("Select a study item.")
        self.query_one("#library-regenerate", Button).disabled = not items
        self.query_one("#library-archive", Button).disabled = not items

    @on(ListView.Selected, "#library-list")
    def select_library_item(self, event: ListView.Selected) -> None:
        if event.item.id is None:
            return
        item = self.library_items.get(event.item.id)
        if item is None:
            return
        self.selected_library_item = item
        self.query_one("#library-regenerate", Button).disabled = False
        self.query_one("#library-archive", Button).disabled = False
        dictionary = self.service.repository.latest_dictionary_text(item.id).strip()
        detail = (
            f"# {item.display_query}\n\n"
            f"**Lookups:** {item.lookup_count}  \n"
            f"**Last seen:** {item.last_seen_at.astimezone().strftime('%Y-%m-%d %H:%M')}  \n"
            f"**Tutor:** {item.tutor_status}\n\n"
            f"## Local dictionary\n\n```text\n{dictionary or 'No stored text output.'}\n```\n\n"
            f"## Tutor\n\n{item.tutor_content or 'Tutor has not been generated.'}"
        )
        self.query_one("#library-detail", Markdown).update(detail)
        archived = item.archived_at is not None
        archive_button = self.query_one("#library-archive", Button)
        archive_button.label = "Restore" if archived else "Archive"
        archive_button.variant = "success" if archived else "error"

    @on(Button.Pressed, "#library-regenerate")
    def request_regenerate(self) -> None:
        item = self.selected_library_item
        if item is None:
            self.query_one("#library-status", Static).update("Select an item first")
            return

        async def confirm_and_run() -> None:
            confirmed = await self.push_screen_wait(
                ConfirmScreen(
                    f"Regenerate Tutor for {item.display_query}? This uses the API."
                )
            )
            if confirmed:
                self.query_one("#library-status", Static).update(
                    "Regenerating Tutor..."
                )
                self.run_worker(
                    lambda: self._regenerate_worker(item),
                    thread=True,
                    exclusive=True,
                    group="regenerate",
                    exit_on_error=False,
                )

        self.run_worker(confirm_and_run(), exit_on_error=False)

    def _regenerate_worker(self, item: StudyItem) -> None:
        try:
            outcome = self.service.regenerate_item(item)
        except Exception as error:
            self.call_from_thread(self._finish_regeneration, "failed", str(error))
            return
        self.call_from_thread(
            self._finish_regeneration, outcome.status, outcome.error or ""
        )

    def _finish_regeneration(self, status: str, error: str) -> None:
        self.refresh_library()
        self.load_review_queue()
        if status == "generated":
            self.query_one("#library-status", Static).update("Tutor regenerated")
        else:
            self.query_one("#library-status", Static).update(
                f"Regeneration failed: {error or status}"
            )

    @on(Button.Pressed, "#library-archive")
    def request_archive(self) -> None:
        item = self.selected_library_item
        if item is None:
            self.query_one("#library-status", Static).update("Select an item first")
            return
        archived = item.archived_at is not None

        async def confirm_and_apply() -> None:
            action = "restore" if archived else "archive"
            confirmed = await self.push_screen_wait(
                ConfirmScreen(f"{action.title()} {item.display_query}?")
            )
            if confirmed:
                self.service.repository.set_archived(item.id, not archived)
                self.refresh_library()
                self.load_review_queue()

        self.run_worker(confirm_and_apply(), exit_on_error=False)
