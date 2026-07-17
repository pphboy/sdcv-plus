from __future__ import annotations

import shlex
import sys
from collections.abc import Sequence

from rich.console import Console

from .config import Settings
from .db import Repository
from .sdcv import SdcvRunner, parse_sdcv_arguments
from .service import LookupService
from .tutor import DeepSeekClient


def build_service(settings: Settings | None = None) -> LookupService:
    settings = settings or Settings.from_environment()
    tutor_client = (
        DeepSeekClient(settings.api_key, settings.model) if settings.api_key else None
    )
    return LookupService(
        settings,
        Repository(settings.database_path),
        SdcvRunner(settings.sdcv_binary),
        tutor_client,
    )


def run_cli_lookup(arguments: Sequence[str], service: LookupService) -> int:
    parsed = parse_sdcv_arguments(arguments)
    if parsed.passthrough or not sys.stdout.isatty():
        return service.runner.run_passthrough(arguments)

    returncode, dictionary_text = service.runner.run_passthrough_and_capture(arguments)
    if returncode != 0 or not parsed.terms:
        return returncode

    result = service.record_after_cli_lookup(
        parsed.terms, arguments, parsed.grounding_options, dictionary_text
    )
    error_console = Console(stderr=True)
    for error in result.errors:
        error_console.print(f"[yellow]sdcv-plus:[/] {error}")
    if result.item is None:
        return returncode

    print("\n--- AI Tutor ---\n", flush=True)
    streamed = False

    def write_chunk(chunk: str) -> None:
        nonlocal streamed
        streamed = True
        print(chunk, end="", flush=True)

    def retry_output() -> None:
        nonlocal streamed
        streamed = False
        print("\n\n--- Retrying complete AI Tutor ---\n", flush=True)

    outcome = service.get_or_generate_tutor(
        result.item,
        result.entries_by_term,
        on_chunk=write_chunk,
        on_retry=retry_output,
    )
    if outcome.status == "cached" and outcome.content:
        print(outcome.content)
    elif outcome.status == "generated":
        if streamed:
            print()
    elif outcome.status == "busy":
        error_console.print("[yellow]sdcv-plus:[/] Tutor generation is already running")
    elif outcome.error:
        error_console.print(f"[yellow]sdcv-plus:[/] Tutor unavailable: {outcome.error}")
    return returncode


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    settings = Settings.from_environment()
    open_tui = not arguments or arguments[0] == "+"
    if open_tui:
        from .tui import SdcvPlusApp

        try:
            service = build_service(settings)
        except Exception as error:
            Console(stderr=True).print(
                f"[red]sdcv-plus:[/] database unavailable: {error}"
            )
            return 1
        initial_query = shlex.join(arguments[1:]) if arguments else ""
        SdcvPlusApp(service, initial_query=initial_query).run()
        return 0

    parsed = parse_sdcv_arguments(arguments)
    if parsed.passthrough or not sys.stdout.isatty():
        return SdcvRunner(settings.sdcv_binary).run_passthrough(arguments)

    try:
        service = build_service(settings)
    except Exception as error:
        Console(stderr=True).print(
            f"[yellow]sdcv-plus:[/] database unavailable: {error}; using native sdcv"
        )
        return SdcvRunner(settings.sdcv_binary).run_passthrough(arguments)
    return run_cli_lookup(arguments, service)


if __name__ == "__main__":
    raise SystemExit(main())
