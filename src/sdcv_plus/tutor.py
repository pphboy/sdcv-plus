from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

from markdown_it import MarkdownIt
from openai import OpenAI

from .models import DictionaryEntry, TutorDocument


PROMPT_VERSION = "v2"
TUTOR_CANCELLED_ERROR = "Tutor generation cancelled by newer lookup"
REQUIRED_SECTIONS = (
    "quick sense",
    "native-speaker picture",
    "memory hook",
    "usage and contrast",
    "grammar tip",
    "recall card",
    "summary",
)
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


class TutorGenerationCancelled(Exception):
    def __init__(self) -> None:
        super().__init__(TUTOR_CANCELLED_ERROR)


class TutorStreamingClient(Protocol):
    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]: ...


class DeepSeekClient:
    def __init__(self, api_key: str, model: str = "deepseek-v4-flash") -> None:
        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            max_retries=1,
            timeout=90.0,
        )

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
            max_tokens=8192,
            extra_body={"thinking": {"type": "disabled"}},
        )
        for chunk in response:
            content = chunk.choices[0].delta.content if chunk.choices else None
            if content:
                yield content


def build_prompts(
    terms: Sequence[str],
    entries_by_term: Mapping[str, Sequence[DictionaryEntry | dict[str, Any]]],
) -> tuple[str, str]:
    system_prompt = """You are an advanced English tutor who teaches through cognitive psychology.
Write natural English-to-English explanations in short, low-Lexile sentences. Write every part of
the response in English only, even when the local dictionary contains Chinese. Do not include
Chinese translations or Chinese memory hooks. Use concrete mental images, retrieval cues,
contrastive examples, and precise grammar advice. Never invent etymology. Ground the lesson in the
provided local dictionary. You may add common modern usage only inside an explicitly labelled
'Tutor supplement' paragraph. Return only Markdown with the exact required headings."""
    grounding_parts: list[str] = []
    for term in terms:
        grounding_parts.append(f"TERM: {term}")
        raw_entries = entries_by_term.get(term, ())
        if not raw_entries:
            grounding_parts.append("LOCAL DICTIONARY: no entry")
            continue
        for raw_entry in raw_entries:
            if isinstance(raw_entry, DictionaryEntry):
                dictionary = raw_entry.dictionary
                word = raw_entry.word
                definition = raw_entry.definition
            else:
                dictionary = str(raw_entry.get("dict", ""))
                word = str(raw_entry.get("word", ""))
                definition = str(raw_entry.get("definition", ""))
            grounding_parts.extend(
                [
                    f"DICTIONARY: {dictionary}",
                    f"HEADWORD: {word}",
                    f"DEFINITION:\n{definition}",
                ]
            )
    user_prompt = f"""Create one study lesson for this query: {" / ".join(terms)}

The response should be about 350-500 English words. For a multi-term query, teach the terms as one
comparison set. Keep every term visible in the examples. Use this exact structure:

# {" / ".join(terms)}
## Quick sense
## Native-speaker picture
## Memory hook
## Usage and contrast
## Grammar tip
## Recall card
Hint: <one short part-of-speech or context hint>
Question: <one active-recall question; do not reveal the answer>
## Summary

Local dictionary grounding:

{chr(10).join(grounding_parts)}
"""
    return system_prompt, user_prompt


def parse_tutor_markdown(content: str) -> TutorDocument:
    if CJK_PATTERN.search(content):
        raise ValueError("Tutor response must be English-only")

    tokens = MarkdownIt().parse(content)
    headings: list[tuple[int, str, int]] = []
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or index + 1 >= len(tokens):
            continue
        inline = tokens[index + 1]
        if inline.type != "inline":
            continue
        level = int(token.tag[1])
        headings.append(
            (level, inline.content.strip(), token.map[0] if token.map else 0)
        )

    lines = content.splitlines()
    sections: dict[str, str] = {}
    for heading_index, (level, title, start_line) in enumerate(headings):
        if level != 2:
            continue
        end_line = len(lines)
        for next_level, _next_title, next_line in headings[heading_index + 1 :]:
            if next_level <= level:
                end_line = next_line
                break
        key = title.casefold().strip()
        sections[key] = "\n".join(lines[start_line + 1 : end_line]).strip()

    missing = [name for name in REQUIRED_SECTIONS if not sections.get(name)]
    if missing:
        raise ValueError(f"Tutor response is missing sections: {', '.join(missing)}")

    recall = sections["recall card"]
    hint_match = re.search(r"(?im)^\s*Hint:\s*(.+?)\s*$", recall)
    question_match = re.search(r"(?im)^\s*Question:\s*(.+?)\s*$", recall)
    if not hint_match or not question_match:
        raise ValueError("Tutor response needs Hint and Question lines in Recall card")
    return TutorDocument(
        content=content.strip(),
        sections=sections,
        recall_hint=hint_match.group(1).strip(),
        recall_question=question_match.group(1).strip(),
    )


def generate_tutor(
    client: TutorStreamingClient,
    terms: Sequence[str],
    entries_by_term: Mapping[str, Sequence[DictionaryEntry | dict[str, Any]]],
    on_chunk: Callable[[str], None] | None = None,
) -> TutorDocument:
    system_prompt, user_prompt = build_prompts(terms, entries_by_term)
    chunks: list[str] = []
    try:
        for chunk in client.stream(system_prompt, user_prompt):
            chunks.append(chunk)
            if on_chunk:
                on_chunk(chunk)
    except TutorGenerationCancelled:
        raise
    except (Exception, GeneratorExit):
        content = "".join(chunks)
        if content:
            try:
                return parse_tutor_markdown(content)
            except ValueError:
                pass
        raise
    return parse_tutor_markdown("".join(chunks))
