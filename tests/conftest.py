from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from sdcv_plus.config import Settings
from sdcv_plus.db import Repository
from sdcv_plus.models import DictionaryEntry
from sdcv_plus.service import LookupService


VALID_TUTOR = """# example
## Quick sense
An example is one clear case that helps you understand a larger idea.
## Native-speaker picture
Picture one object held up in front of a class so everyone can see the rule.
## Memory hook
Think: one sample opens the door to the whole pattern.
## Usage and contrast
Use *example* for a case that explains a rule. Use *sample* for a small physical part.
## Grammar tip
Say *an example of something* and *for example*. The noun is countable in most uses.
## Recall card
Hint: countable noun; a case that shows a pattern
Question: What word names one case used to make a general idea clear?
## Summary
An example is a representative case. Recall one case, then use it to see the pattern.
"""


class FakeTutorClient:
    def __init__(
        self, content: str = VALID_TUTOR, error: BaseException | None = None
    ) -> None:
        self.content = content
        self.error = error
        self.calls = 0

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        self.calls += 1
        if self.error:
            raise self.error
        midpoint = len(self.content) // 2
        yield self.content[:midpoint]
        yield self.content[midpoint:]


class SequenceTutorClient:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls = 0

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        content = self.contents[self.calls]
        self.calls += 1
        yield content


class TransientTutorClient:
    def __init__(self, error: BaseException, content: str = VALID_TUTOR) -> None:
        self.error = error
        self.content = content
        self.calls = 0

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        self.calls += 1
        if self.calls == 1:
            raise self.error
        yield self.content


class FakeRunner:
    def __init__(self, *, has_entries: bool = True, returncode: int = 0) -> None:
        self.has_entries = has_entries
        self.returncode = returncode
        self.passthrough_calls: list[list[str]] = []
        self.lookup_calls: list[tuple[list[str], list[str]]] = []

    def run_passthrough(self, arguments: Sequence[str]) -> int:
        self.passthrough_calls.append(list(arguments))
        return self.returncode

    def run_passthrough_and_capture(
        self, arguments: Sequence[str], output: object | None = None
    ) -> tuple[int, str]:
        self.passthrough_calls.append(list(arguments))
        return self.returncode, "native dictionary output\n"

    def run_text(self, terms: Sequence[str]) -> tuple[int, str, str]:
        if self.returncode:
            return self.returncode, "", "dictionary failed"
        return 0, f"definition for {' '.join(terms)}\n", ""

    def lookup_entries(
        self, terms: Sequence[str], grounding_options: Sequence[str] = ()
    ) -> tuple[dict[str, list[DictionaryEntry]], list[str]]:
        self.lookup_calls.append((list(terms), list(grounding_options)))
        entries = {
            term: (
                [DictionaryEntry("Test Dictionary", term, f"definition of {term}")]
                if self.has_entries
                else []
            )
            for term in terms
        }
        return entries, []


@pytest.fixture
def service_factory(tmp_path: Path):
    def make(
        *,
        runner: FakeRunner | None = None,
        tutor_client: FakeTutorClient | None = None,
        api_key: str | None = "test-key",
        with_tutor_client: bool = True,
    ) -> LookupService:
        settings = Settings(tmp_path / "sdcv.sqlite3", "/fake/sdcv", api_key)
        client = (tutor_client or FakeTutorClient()) if with_tutor_client else None
        return LookupService(
            settings,
            Repository(settings.database_path),
            runner or FakeRunner(),  # type: ignore[arg-type]
            client,
        )

    return make
