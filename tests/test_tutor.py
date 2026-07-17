import pytest

from sdcv_plus.models import DictionaryEntry
from sdcv_plus.tutor import (
    DeepSeekClient,
    build_prompts,
    generate_tutor,
    parse_tutor_markdown,
)

from conftest import FakeTutorClient, VALID_TUTOR


class TrailingStreamErrorClient:
    def stream(self, system_prompt: str, user_prompt: str):
        yield VALID_TUTOR
        raise GeneratorExit("unknown error (_ssl.c:3036)")


class RecordingCompletions:
    def __init__(self) -> None:
        self.arguments: dict[str, object] = {}

    def create(self, **kwargs):
        self.arguments = kwargs
        return []


class RecordingOpenAIClient:
    def __init__(self) -> None:
        self.chat = type("Chat", (), {"completions": RecordingCompletions()})()


def test_parse_tutor_markdown_extracts_recall_fields() -> None:
    document = parse_tutor_markdown(VALID_TUTOR)

    assert document.recall_hint.startswith("countable noun")
    assert document.recall_question.endswith("clear?")
    assert document.sections["grammar tip"].startswith("Say")


def test_invalid_tutor_markdown_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing sections"):
        parse_tutor_markdown("# example\n\n## Quick sense\nSomething")


def test_tutor_markdown_with_chinese_is_rejected() -> None:
    content = VALID_TUTOR.replace(
        "Think: one sample opens the door to the whole pattern.",
        "想象一个样本打开整个模式的大门。",
    )

    with pytest.raises(ValueError, match="English-only"):
        parse_tutor_markdown(content)


def test_deepseek_request_disables_thinking() -> None:
    openai_client = RecordingOpenAIClient()
    client = object.__new__(DeepSeekClient)
    client.model = "deepseek-v4-flash"
    client.client = openai_client

    assert list(client.stream("system", "user")) == []

    arguments = openai_client.chat.completions.arguments
    assert "reasoning_effort" not in arguments
    assert arguments["extra_body"] == {"thinking": {"type": "disabled"}}


def test_prompt_is_grounded_and_generation_streams() -> None:
    entries = {
        "example": [DictionaryEntry("Oxford", "example", "a representative case")]
    }
    system, user = build_prompts(["example"], entries)
    chunks: list[str] = []

    document = generate_tutor(FakeTutorClient(), ["example"], entries, chunks.append)

    assert "Never invent etymology" in system
    assert "response in English only" in system
    assert "DICTIONARY: Oxford" in user
    assert "a representative case" in user
    assert "".join(chunks) == VALID_TUTOR
    assert document.content == VALID_TUTOR.strip()


def test_complete_tutor_survives_trailing_stream_error() -> None:
    entries = {
        "example": [DictionaryEntry("Oxford", "example", "a representative case")]
    }

    document = generate_tutor(TrailingStreamErrorClient(), ["example"], entries)

    assert document.content == VALID_TUTOR.strip()
