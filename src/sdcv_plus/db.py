from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from fsrs import Card, Rating, Scheduler

from .models import DictionaryEntry, GenerationLease, StudyItem, TutorDocument


UTC = timezone.utc
SCHEMA_VERSION = 1


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value else None


def from_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def normalize_term(term: str) -> str:
    normalized = unicodedata.normalize("NFKC", term)
    return " ".join(normalized.strip().split()).casefold()


def canonicalize_terms(terms: Sequence[str]) -> tuple[str, list[str]]:
    normalized = sorted({normalize_term(term) for term in terms if normalize_term(term)})
    return "\x1f".join(normalized), normalized


class Repository:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def migrate(self) -> None:
        with self.transaction() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema {version} is newer than supported {SCHEMA_VERSION}"
                )
            if version == 0:
                connection.executescript(
                    """
                    CREATE TABLE study_items (
                        id INTEGER PRIMARY KEY,
                        canonical_key TEXT NOT NULL UNIQUE,
                        display_query TEXT NOT NULL,
                        terms_json TEXT NOT NULL,
                        lookup_count INTEGER NOT NULL DEFAULT 0,
                        first_seen_at TEXT NOT NULL,
                        last_seen_at TEXT NOT NULL,
                        archived_at TEXT,
                        tutor_content TEXT,
                        tutor_status TEXT NOT NULL DEFAULT 'needs_tutor',
                        tutor_generation_id INTEGER,
                        generation_lease_until TEXT,
                        fsrs_card_json TEXT,
                        recall_hint TEXT,
                        recall_question TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE lookup_events (
                        id INTEGER PRIMARY KEY,
                        study_item_id INTEGER NOT NULL REFERENCES study_items(id),
                        source TEXT NOT NULL CHECK(source IN ('cli', 'tui')),
                        raw_args_json TEXT NOT NULL,
                        dictionary_json TEXT NOT NULL,
                        dictionary_text TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX lookup_events_item_time
                        ON lookup_events(study_item_id, created_at DESC);

                    CREATE TABLE tutor_generations (
                        id INTEGER PRIMARY KEY,
                        study_item_id INTEGER NOT NULL REFERENCES study_items(id),
                        model TEXT NOT NULL,
                        prompt_version TEXT NOT NULL,
                        grounding_json TEXT NOT NULL,
                        status TEXT NOT NULL CHECK(status IN ('running', 'succeeded', 'failed')),
                        content TEXT,
                        error TEXT,
                        started_at TEXT NOT NULL,
                        finished_at TEXT
                    );
                    CREATE INDEX tutor_generations_item_time
                        ON tutor_generations(study_item_id, started_at DESC);

                    CREATE TABLE review_events (
                        id INTEGER PRIMARY KEY,
                        study_item_id INTEGER NOT NULL REFERENCES study_items(id),
                        rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 4),
                        review_log_json TEXT NOT NULL,
                        reviewed_at TEXT NOT NULL
                    );
                    CREATE INDEX review_events_item_time
                        ON review_events(study_item_id, reviewed_at DESC);
                    """
                )
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def record_lookup(
        self,
        terms: Sequence[str],
        source: Literal["cli", "tui"],
        raw_args: Sequence[str],
        entries_by_term: dict[str, list[DictionaryEntry]],
        dictionary_text: str,
    ) -> StudyItem:
        canonical_key, _normalized = canonicalize_terms(terms)
        if not canonical_key:
            raise ValueError("at least one non-empty term is required")
        now = utc_now()
        display_query = " · ".join(terms)
        dictionary_json = {
            term: [entry.to_dict() for entry in entries]
            for term, entries in entries_by_term.items()
        }
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM study_items WHERE canonical_key = ?", (canonical_key,)
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO study_items (
                        canonical_key, display_query, terms_json, lookup_count,
                        first_seen_at, last_seen_at, archived_at, created_at, updated_at
                    ) VALUES (?, ?, ?, 1, ?, ?, NULL, ?, ?)
                    """,
                    (
                        canonical_key,
                        display_query,
                        json.dumps(list(terms), ensure_ascii=False),
                        to_iso(now),
                        to_iso(now),
                        to_iso(now),
                        to_iso(now),
                    ),
                )
                item_id = int(cursor.lastrowid)
            else:
                item_id = int(row["id"])
                connection.execute(
                    """
                    UPDATE study_items
                    SET lookup_count = lookup_count + 1,
                        last_seen_at = ?, archived_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (to_iso(now), to_iso(now), item_id),
                )
            connection.execute(
                """
                INSERT INTO lookup_events (
                    study_item_id, source, raw_args_json, dictionary_json,
                    dictionary_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    source,
                    json.dumps(list(raw_args), ensure_ascii=False),
                    json.dumps(dictionary_json, ensure_ascii=False),
                    dictionary_text,
                    to_iso(now),
                ),
            )
            item_row = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_item(item_row)

    def get_item(self, item_id: int) -> StudyItem | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_item(row) if row else None

    def acquire_generation(
        self,
        item_id: int,
        model: str,
        prompt_version: str,
        grounding: dict[str, Any],
        *,
        force: bool = False,
    ) -> GenerationLease:
        now = utc_now()
        lease_until = now + timedelta(minutes=10)
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown study item {item_id}")
            if row["tutor_content"] and not force:
                return GenerationLease("cached", cached_content=row["tutor_content"])
            current_lease = from_iso(row["generation_lease_until"])
            if (
                row["tutor_status"] == "running"
                and current_lease is not None
                and current_lease > now
            ):
                return GenerationLease("busy")
            if row["tutor_status"] == "running" and row["tutor_generation_id"]:
                connection.execute(
                    """
                    UPDATE tutor_generations
                    SET status = 'failed', error = 'generation lease expired', finished_at = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (to_iso(now), row["tutor_generation_id"]),
                )
            if row["tutor_generation_id"] is not None and not force:
                return GenerationLease("manual_retry")
            cursor = connection.execute(
                """
                INSERT INTO tutor_generations (
                    study_item_id, model, prompt_version, grounding_json,
                    status, started_at
                ) VALUES (?, ?, ?, ?, 'running', ?)
                """,
                (
                    item_id,
                    model,
                    prompt_version,
                    json.dumps(grounding, ensure_ascii=False),
                    to_iso(now),
                ),
            )
            generation_id = int(cursor.lastrowid)
            connection.execute(
                """
                UPDATE study_items
                SET tutor_status = 'running', tutor_generation_id = ?,
                    generation_lease_until = ?, updated_at = ?
                WHERE id = ?
                """,
                (generation_id, to_iso(lease_until), to_iso(now), item_id),
            )
        return GenerationLease("acquired", generation_id=generation_id)

    def complete_generation(
        self, item_id: int, generation_id: int, document: TutorDocument
    ) -> StudyItem:
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT tutor_generation_id, fsrs_card_json FROM study_items WHERE id = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown study item {item_id}")
            if row["tutor_generation_id"] != generation_id:
                raise RuntimeError("generation lease is no longer owned by this worker")
            card_json = row["fsrs_card_json"] or Card().to_json()
            connection.execute(
                """
                UPDATE tutor_generations
                SET status = 'succeeded', content = ?, finished_at = ?
                WHERE id = ?
                """,
                (document.content, to_iso(now), generation_id),
            )
            connection.execute(
                """
                UPDATE study_items
                SET tutor_content = ?, tutor_status = 'ready',
                    generation_lease_until = NULL, fsrs_card_json = ?,
                    recall_hint = ?, recall_question = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    document.content,
                    card_json,
                    document.recall_hint,
                    document.recall_question,
                    to_iso(now),
                    item_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_item(updated)

    def fail_generation(self, item_id: int, generation_id: int, error: str) -> None:
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE tutor_generations
                SET status = 'failed', error = ?, finished_at = ?
                WHERE id = ?
                """,
                (error, to_iso(now), generation_id),
            )
            connection.execute(
                """
                UPDATE study_items
                SET tutor_status = CASE
                        WHEN tutor_content IS NULL THEN 'needs_tutor'
                        ELSE 'ready'
                    END,
                    generation_lease_until = NULL, updated_at = ?
                WHERE id = ? AND tutor_generation_id = ?
                """,
                (to_iso(now), item_id, generation_id),
            )

    def latest_grounding(self, item_id: int) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT dictionary_json FROM lookup_events
                WHERE study_item_id = ? ORDER BY id DESC LIMIT 1
                """,
                (item_id,),
            ).fetchone()
        if row is None:
            return {}
        value = json.loads(row["dictionary_json"])
        return value if isinstance(value, dict) else {}

    def latest_generation_error(self, item_id: int) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT error FROM tutor_generations
                WHERE study_item_id = ? AND status = 'failed'
                ORDER BY id DESC LIMIT 1
                """,
                (item_id,),
            ).fetchone()
        return str(row["error"]) if row and row["error"] else None

    def latest_dictionary_text(self, item_id: int) -> str:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT dictionary_text FROM lookup_events
                WHERE study_item_id = ? ORDER BY id DESC LIMIT 1
                """,
                (item_id,),
            ).fetchone()
        return str(row["dictionary_text"]) if row else ""

    def list_items(
        self,
        *,
        state: Literal["active", "archived", "needs_tutor"] = "active",
        search: str = "",
        limit: int = 500,
    ) -> list[StudyItem]:
        conditions: list[str] = []
        parameters: list[Any] = []
        if state == "archived":
            conditions.append("archived_at IS NOT NULL")
        else:
            conditions.append("archived_at IS NULL")
        if state == "needs_tutor":
            conditions.append("tutor_content IS NULL")
        if search.strip():
            conditions.append("display_query LIKE ?")
            parameters.append(f"%{search.strip()}%")
        parameters.append(limit)
        query = (
            "SELECT * FROM study_items WHERE "
            + " AND ".join(conditions)
            + " ORDER BY last_seen_at DESC LIMIT ?"
        )
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._row_to_item(row) for row in rows]

    def set_archived(self, item_id: int, archived: bool) -> None:
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE study_items SET archived_at = ?, updated_at = ? WHERE id = ?",
                (to_iso(now) if archived else None, to_iso(now), item_id),
            )

    def due_items(self, limit: int = 20) -> tuple[list[StudyItem], int]:
        now = utc_now()
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM study_items
                WHERE archived_at IS NULL
                  AND tutor_content IS NOT NULL
                  AND fsrs_card_json IS NOT NULL
                """
            ).fetchall()
        due: list[tuple[datetime, StudyItem]] = []
        for row in rows:
            item = self._row_to_item(row)
            card = Card.from_json(item.fsrs_card_json or "")
            if card.due <= now:
                due.append((card.due, item))
        due.sort(key=lambda pair: pair[0])
        return [item for _, item in due[:limit]], len(due)

    def review_item(self, item_id: int, rating_value: int) -> StudyItem:
        rating = Rating(rating_value)
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None or not row["fsrs_card_json"]:
                raise ValueError("study item is not ready for review")
            card = Card.from_json(row["fsrs_card_json"])
            scheduler = Scheduler(desired_retention=0.9)
            updated_card, review_log = scheduler.review_card(card, rating, now)
            connection.execute(
                "UPDATE study_items SET fsrs_card_json = ?, updated_at = ? WHERE id = ?",
                (updated_card.to_json(), to_iso(now), item_id),
            )
            connection.execute(
                """
                INSERT INTO review_events (
                    study_item_id, rating, review_log_json, reviewed_at
                ) VALUES (?, ?, ?, ?)
                """,
                (item_id, rating_value, review_log.to_json(), to_iso(now)),
            )
            updated = connection.execute(
                "SELECT * FROM study_items WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_item(updated)

    def count_rows(self, table: str) -> int:
        if table not in {
            "study_items",
            "lookup_events",
            "tutor_generations",
            "review_events",
        }:
            raise ValueError("unsupported table")
        with self.connect() as connection:
            return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> StudyItem:
        return StudyItem(
            id=int(row["id"]),
            canonical_key=str(row["canonical_key"]),
            display_query=str(row["display_query"]),
            terms=list(json.loads(row["terms_json"])),
            lookup_count=int(row["lookup_count"]),
            last_seen_at=from_iso(row["last_seen_at"]) or utc_now(),
            archived_at=from_iso(row["archived_at"]),
            tutor_content=row["tutor_content"],
            tutor_status=str(row["tutor_status"]),
            fsrs_card_json=row["fsrs_card_json"],
            recall_hint=row["recall_hint"],
            recall_question=row["recall_question"],
        )
