from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


LookupSource = Literal["cli", "tui"]


@dataclass(frozen=True)
class DictionaryEntry:
    dictionary: str
    word: str
    definition: str

    @classmethod
    def from_sdcv_json(cls, value: dict[str, object]) -> "DictionaryEntry":
        return cls(
            dictionary=str(value.get("dict", "")),
            word=str(value.get("word", "")),
            definition=str(value.get("definition", "")),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "dict": self.dictionary,
            "word": self.word,
            "definition": self.definition,
        }


@dataclass(frozen=True)
class ParsedSdcvArguments:
    terms: list[str]
    grounding_options: list[str]
    passthrough: bool
    reason: str | None = None


@dataclass
class StudyItem:
    id: int
    canonical_key: str
    display_query: str
    terms: list[str]
    lookup_count: int
    last_seen_at: datetime
    archived_at: datetime | None
    tutor_content: str | None
    tutor_status: str
    fsrs_card_json: str | None
    recall_hint: str | None
    recall_question: str | None


@dataclass
class LookupResult:
    dictionary_text: str
    entries_by_term: dict[str, list[DictionaryEntry]]
    item: StudyItem | None
    errors: list[str] = field(default_factory=list)

    @property
    def has_entries(self) -> bool:
        return any(self.entries_by_term.values())


@dataclass(frozen=True)
class TutorDocument:
    content: str
    sections: dict[str, str]
    recall_hint: str
    recall_question: str


@dataclass(frozen=True)
class GenerationLease:
    status: Literal["acquired", "cached", "busy", "manual_retry"]
    generation_id: int | None = None
    cached_content: str | None = None


@dataclass(frozen=True)
class GenerationOutcome:
    status: Literal["generated", "cached", "busy", "failed"]
    content: str | None = None
    error: str | None = None
