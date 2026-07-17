from sdcv_plus.sdcv import parse_sdcv_arguments


def test_parse_plain_words_and_grounding_options() -> None:
    parsed = parse_sdcv_arguments(
        ["--use-dict", "Oxford", "--exact-search", "affect", "effect"]
    )

    assert parsed.terms == ["affect", "effect"]
    assert parsed.grounding_options == ["--use-dict", "Oxford", "--exact-search"]
    assert parsed.passthrough is False


def test_machine_readable_and_management_modes_are_passthrough() -> None:
    for arguments in (["--json", "example"], ["--list-dicts"], ["--version"]):
        assert parse_sdcv_arguments(arguments).passthrough is True


def test_unknown_option_is_safely_passthrough() -> None:
    parsed = parse_sdcv_arguments(["--future-option", "example"])

    assert parsed.passthrough is True
    assert "unknown option" in (parsed.reason or "")


def test_review_is_an_ordinary_lookup_term() -> None:
    parsed = parse_sdcv_arguments(["review"])

    assert parsed.passthrough is False
    assert parsed.terms == ["review"]
