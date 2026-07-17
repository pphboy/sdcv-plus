from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from typing import BinaryIO

from .models import DictionaryEntry, ParsedSdcvArguments


PASSTHROUGH_FLAGS = {
    "-h",
    "--help",
    "-v",
    "--version",
    "-l",
    "--list-dicts",
    "-j",
    "--json",
    "--json-output",
}
VALUE_OPTIONS = {"-u", "--use-dict", "-2", "--data-dir"}
GROUNDING_FLAGS = {
    "-u",
    "--use-dict",
    "-e",
    "--exact-search",
    "-2",
    "--data-dir",
    "-x",
    "--only-data-dir",
}
KNOWN_FLAGS = {
    "-n",
    "--non-interactive",
    "-e",
    "--exact-search",
    "-0",
    "--utf8-output",
    "-1",
    "--utf8-input",
    "-x",
    "--only-data-dir",
    "-c",
    "--color",
}


def parse_sdcv_arguments(arguments: Sequence[str]) -> ParsedSdcvArguments:
    terms: list[str] = []
    grounding_options: list[str] = []
    index = 0
    positional_only = False

    while index < len(arguments):
        argument = arguments[index]
        if positional_only:
            terms.append(argument)
            index += 1
            continue
        if argument == "--":
            positional_only = True
            index += 1
            continue
        if argument in PASSTHROUGH_FLAGS:
            return ParsedSdcvArguments([], [], True, f"{argument} is passthrough-only")
        if argument.startswith("--") and "=" in argument:
            option, _value = argument.split("=", 1)
            if option in VALUE_OPTIONS:
                if option in GROUNDING_FLAGS:
                    grounding_options.append(argument)
                index += 1
                continue
            return ParsedSdcvArguments([], [], True, f"unknown option {option}")
        if argument in VALUE_OPTIONS:
            if index + 1 >= len(arguments):
                return ParsedSdcvArguments([], [], True, f"missing value for {argument}")
            if argument in GROUNDING_FLAGS:
                grounding_options.extend([argument, arguments[index + 1]])
            index += 2
            continue
        if argument in KNOWN_FLAGS:
            if argument in GROUNDING_FLAGS:
                grounding_options.append(argument)
            index += 1
            continue
        if argument.startswith("-"):
            return ParsedSdcvArguments([], [], True, f"unknown option {argument}")
        terms.append(argument)
        index += 1

    return ParsedSdcvArguments(terms, grounding_options, False)


class SdcvRunner:
    def __init__(self, binary: str = "/usr/bin/sdcv") -> None:
        self.binary = binary

    def run_passthrough(self, arguments: Sequence[str]) -> int:
        completed = subprocess.run([self.binary, *arguments], check=False)
        return completed.returncode

    def run_passthrough_and_capture(
        self, arguments: Sequence[str], output: BinaryIO | None = None
    ) -> tuple[int, str]:
        destination = output or sys.stdout.buffer
        process = subprocess.Popen(
            [self.binary, *arguments],
            stdout=subprocess.PIPE,
            stderr=None,
        )
        captured = bytearray()
        if process.stdout is None:
            return process.wait(), ""
        while chunk := process.stdout.read(8192):
            captured.extend(chunk)
            destination.write(chunk)
            destination.flush()
        return process.wait(), captured.decode("utf-8", errors="replace")

    def run_text(self, terms: Sequence[str]) -> tuple[int, str, str]:
        completed = subprocess.run(
            [self.binary, "-n", "-0", *terms],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return completed.returncode, completed.stdout, completed.stderr

    def lookup_entries(
        self, terms: Sequence[str], grounding_options: Sequence[str] = ()
    ) -> tuple[dict[str, list[DictionaryEntry]], list[str]]:
        entries_by_term: dict[str, list[DictionaryEntry]] = {}
        errors: list[str] = []
        for term in terms:
            completed = subprocess.run(
                [
                    self.binary,
                    "-n",
                    "-0",
                    "-j",
                    *grounding_options,
                    term,
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                errors.append(
                    f"sdcv JSON lookup failed for {term!r}: {completed.stderr.strip()}"
                )
                entries_by_term[term] = []
                continue
            try:
                payload = json.loads(completed.stdout or "[]")
            except json.JSONDecodeError as error:
                errors.append(f"invalid sdcv JSON for {term!r}: {error}")
                entries_by_term[term] = []
                continue
            if not isinstance(payload, list):
                errors.append(f"unexpected sdcv JSON for {term!r}")
                entries_by_term[term] = []
                continue
            entries_by_term[term] = [
                DictionaryEntry.from_sdcv_json(entry)
                for entry in payload
                if isinstance(entry, dict)
            ]
        return entries_by_term, errors
