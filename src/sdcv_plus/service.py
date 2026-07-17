from __future__ import annotations

from collections.abc import Callable, Sequence
from ssl import SSLError
from typing import Any

from openai import APIConnectionError, APITimeoutError

from .config import Settings
from .db import Repository
from .models import (
    DictionaryEntry,
    GenerationOutcome,
    LookupResult,
    StudyItem,
)
from .sdcv import SdcvRunner
from .tutor import (
    PROMPT_VERSION,
    TUTOR_CANCELLED_ERROR,
    DeepSeekClient,
    TutorStreamingClient,
    generate_tutor,
    parse_tutor_markdown,
)


AUTO_RETRY_TUTOR_ERRORS = {
    "DEEPSEEK_SDCV_API_KEY is not set",
    TUTOR_CANCELLED_ERROR,
}
RETRIABLE_TUTOR_ERROR_PREFIXES = (
    "Tutor response is missing sections:",
    "Tutor response needs Hint and Question lines",
    "Tutor response must be English-only",
)
RETRIABLE_TUTOR_EXCEPTIONS = (
    SSLError,
    ConnectionError,
    TimeoutError,
    APIConnectionError,
    APITimeoutError,
    GeneratorExit,
)
RETRIABLE_TUTOR_ERROR_FRAGMENTS = ("_ssl.c:",)


def is_retriable_tutor_error(error: BaseException) -> bool:
    message = str(error)
    return (
        isinstance(error, RETRIABLE_TUTOR_EXCEPTIONS)
        or message.startswith(RETRIABLE_TUTOR_ERROR_PREFIXES)
        or any(fragment in message for fragment in RETRIABLE_TUTOR_ERROR_FRAGMENTS)
    )


def serialize_grounding(
    entries_by_term: dict[str, Any],
) -> dict[str, list[dict[str, str]]]:
    serialized: dict[str, list[dict[str, str]]] = {}
    for term, entries in entries_by_term.items():
        serialized[term] = [
            entry.to_dict() if isinstance(entry, DictionaryEntry) else dict(entry)
            for entry in entries
        ]
    return serialized


def cached_tutor_needs_refresh(item: StudyItem) -> bool:
    if not item.tutor_content:
        return False
    try:
        parse_tutor_markdown(item.tutor_content)
    except ValueError:
        return True
    return False


class LookupService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        runner: SdcvRunner,
        tutor_client: TutorStreamingClient | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.runner = runner
        self._tutor_client = tutor_client

    def record_after_cli_lookup(
        self,
        terms: Sequence[str],
        raw_args: Sequence[str],
        grounding_options: Sequence[str],
        dictionary_text: str,
    ) -> LookupResult:
        entries, errors = self.runner.lookup_entries(terms, grounding_options)
        return self._record_lookup(
            terms=terms,
            raw_args=raw_args,
            entries=entries,
            dictionary_text=dictionary_text,
            source="cli",
            errors=errors,
        )

    def lookup_for_tui(self, terms: Sequence[str]) -> LookupResult:
        returncode, stdout, stderr = self.runner.run_text(terms)
        errors = [stderr.strip()] if stderr.strip() else []
        if returncode != 0:
            errors.append(f"sdcv exited with status {returncode}")
            return LookupResult(stdout, {term: [] for term in terms}, None, errors)
        entries, entry_errors = self.runner.lookup_entries(terms)
        errors.extend(entry_errors)
        return self._record_lookup(
            terms=terms,
            raw_args=list(terms),
            entries=entries,
            dictionary_text=stdout,
            source="tui",
            errors=errors,
        )

    def _record_lookup(
        self,
        *,
        terms: Sequence[str],
        raw_args: Sequence[str],
        entries: dict[str, list[DictionaryEntry]],
        dictionary_text: str,
        source: str,
        errors: list[str],
    ) -> LookupResult:
        if not any(entries.values()):
            return LookupResult(dictionary_text, entries, None, errors)
        try:
            item = self.repository.record_lookup(
                terms,
                source,  # type: ignore[arg-type]
                raw_args,
                entries,
                dictionary_text,
            )
        except Exception as error:
            errors.append(f"could not record lookup: {error}")
            item = None
        return LookupResult(dictionary_text, entries, item, errors)

    def get_or_generate_tutor(
        self,
        item: StudyItem,
        entries_by_term: dict[str, list[DictionaryEntry]] | dict[str, Any],
        *,
        force: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        on_retry: Callable[[], None] | None = None,
    ) -> GenerationOutcome:
        serialized_grounding = serialize_grounding(entries_by_term)
        retry_previous_failure = False
        if self.settings.api_key or self._tutor_client is not None:
            latest_error = self.repository.latest_generation_error(item.id)
            retry_previous_failure = latest_error in AUTO_RETRY_TUTOR_ERRORS or bool(
                latest_error and latest_error.startswith(RETRIABLE_TUTOR_ERROR_PREFIXES)
            )
        lease = self.repository.acquire_generation(
            item.id,
            self.settings.model,
            PROMPT_VERSION,
            serialized_grounding,
            force=force or retry_previous_failure or cached_tutor_needs_refresh(item),
        )
        if lease.status == "cached":
            return GenerationOutcome("cached", content=lease.cached_content)
        if lease.status == "busy":
            return GenerationOutcome(
                "busy", error="Tutor generation is already running"
            )
        if lease.status == "manual_retry":
            return GenerationOutcome(
                "failed",
                error="Previous Tutor generation failed; regenerate it from Library",
            )
        if not self.settings.api_key and self._tutor_client is None:
            error = "DEEPSEEK_SDCV_API_KEY is not set"
            self.repository.fail_generation(item.id, lease.generation_id or 0, error)
            return GenerationOutcome("failed", error=error)

        generation_id = lease.generation_id or 0
        try:
            client = self._tutor_client or DeepSeekClient(
                self.settings.api_key or "", self.settings.model
            )
            for attempt in range(2):
                try:
                    document = generate_tutor(
                        client, item.terms, serialized_grounding, on_chunk=on_chunk
                    )
                    self.repository.complete_generation(
                        item.id, generation_id, document
                    )
                    return GenerationOutcome("generated", content=document.content)
                except BaseException as error:
                    message = str(error) or type(error).__name__
                    self.repository.fail_generation(item.id, generation_id, message)
                    if isinstance(error, (KeyboardInterrupt, SystemExit)):
                        raise
                    retriable = is_retriable_tutor_error(error)
                    if attempt == 0 and retriable:
                        if on_retry:
                            on_retry()
                        next_lease = self.repository.acquire_generation(
                            item.id,
                            self.settings.model,
                            PROMPT_VERSION,
                            serialized_grounding,
                            force=True,
                        )
                        generation_id = next_lease.generation_id or 0
                        continue
                    return GenerationOutcome("failed", error=message)
        except BaseException as error:
            message = str(error) or type(error).__name__
            self.repository.fail_generation(item.id, generation_id, message)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            return GenerationOutcome("failed", error=message)

        return GenerationOutcome("failed", error="Tutor generation failed")

    def regenerate_item(
        self,
        item: StudyItem,
        on_chunk: Callable[[str], None] | None = None,
    ) -> GenerationOutcome:
        grounding = self.repository.latest_grounding(item.id)
        return self.get_or_generate_tutor(
            item, grounding, force=True, on_chunk=on_chunk
        )
