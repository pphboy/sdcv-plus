# sdcv-plus

An AI-assisted [`sdcv`](https://dushistov.github.io/sdcv/) wrapper with a
terminal user interface, SQLite lookup history, English vocabulary lessons,
and FSRS spaced repetition.

`sdcv-plus` keeps the native dictionary workflow fast and local. After a
successful lookup, it can generate a structured English-only Tutor lesson with
DeepSeek, save it alongside the dictionary result, and turn it into a review
card.

## Features

- Wraps the installed `sdcv` command instead of replacing its dictionaries.
- Records successful lookups and dictionary output in SQLite.
- Generates grounded, English-to-English Tutor lessons with
  `deepseek-v4-flash`.
- Explicitly disables model thinking for lower latency and predictable output.
- Uses concrete memory cues, usage contrasts, grammar notes, and active recall.
- Provides a Textual TUI for Lookup, Review, and Library workflows.
- Schedules reviews with [FSRS](https://github.com/open-spaced-repetition/fsrs4anki/wiki/The-Algorithm).
- Reuses valid cached lessons and preserves review state during regeneration.
- Passes native `sdcv` management, JSON, and redirected-output workflows
  through unchanged.

## How It Works

```text
query
  -> local sdcv lookup
  -> SQLite history and dictionary grounding
  -> DeepSeek Tutor lesson
  -> FSRS review card
```

The local dictionary result remains available when the API key is missing or
Tutor generation fails. The API key and model reasoning are never stored.

## Requirements

- Linux
- Python 3.11 or newer
- [`sdcv`](https://dushistov.github.io/sdcv/)
- [`uv`](https://docs.astral.sh/uv/)
- A DeepSeek API key for Tutor generation

On Debian or Ubuntu, install the dictionary client with:

```bash
sudo apt install sdcv
```

Install the StarDict dictionaries you want `sdcv` to search before using
`sdcv-plus`.

## Installation

From a repository checkout:

```bash
uv tool install .
```

For an editable development installation:

```bash
uv tool install --editable .
```

The executable is normally installed as `~/.local/bin/sdcv-plus`. If that
directory is not on `PATH`, run:

```bash
uv tool update-shell
```

## Configuration

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `DEEPSEEK_SDCV_API_KEY` | For Tutor only | None | DeepSeek API authentication |
| `SDCV_PLUS_DATABASE` | No | Project-root `sdcv.sqlite3` | SQLite database path |
| `SDCV_PLUS_SDCV_BIN` | No | `/usr/bin/sdcv` | Path to the native `sdcv` binary |

Export the API key in your shell:

```bash
export DEEPSEEK_SDCV_API_KEY='your-api-key'
```

Alternatively, place only that field in either the repository `.env` or
`~/.env`:

```dotenv
DEEPSEEK_SDCV_API_KEY=your-api-key
```

An exported value takes priority over `.env`. Other `.env` fields are not
loaded into the process environment.

For a stable per-user database location, set:

```bash
export SDCV_PLUS_DATABASE="${XDG_DATA_HOME:-$HOME/.local/share}/sdcv-plus/sdcv.sqlite3"
```

The parent directory is created automatically.

## Quick Start

### CLI Lookup

Pass one or more words to keep the normal terminal-oriented `sdcv` workflow:

```bash
sdcv-plus example
sdcv-plus affect effect
sdcv-plus "take off"
```

The command prints the native dictionary result first. When the lookup succeeds
and has at least one dictionary entry, it records the query and then prints a
cached or newly generated Tutor lesson.

Tutor output is streamed in CLI mode.

### TUI

Open the terminal interface:

```bash
sdcv-plus
```

Open the TUI and immediately look up a word or phrase:

```bash
sdcv-plus + example
sdcv-plus + affect effect
sdcv-plus + "take off"
```

The TUI starts on the Lookup tab. Tutor Markdown is rendered once, after the
complete lesson is ready, so partial output cannot reflow or flicker. Starting a
different lookup cancels the previous Tutor request. Submitting the same query
again keeps the current request running.

### TUI Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+L` | Open Lookup |
| `Ctrl+R` | Open Review |
| `Ctrl+B` | Open Library |
| `Ctrl+Q` | Quit |

Dictionary, Tutor, Review, and Library detail panels support scrolling.

## Tutor Lesson Format

Tutor lessons are grounded in the saved local dictionary result and are
strictly English-only, even when the local dictionary contains another
language.

Each lesson contains:

1. Quick sense
2. Native-speaker picture
3. Memory hook
4. Usage and contrast
5. Grammar tip
6. Recall card
7. Summary

The Recall card supplies a short hint and an active-recall question. These are
stored with the FSRS card and used by the Review tab.

## Review and Library

The Review tab presents due cards and supports the standard FSRS ratings:

| Rating | Meaning |
|---:|---|
| `1` | Again |
| `2` | Hard |
| `3` | Good |
| `4` | Easy |

The Library tab supports:

- Searching saved study items
- Filtering active, archived, and Needs Tutor items
- Viewing the saved dictionary output and Tutor lesson
- Regenerating a Tutor lesson without resetting the FSRS schedule
- Archiving and restoring study items

## Native `sdcv` Compatibility

Machine-readable and management modes are passed directly to `sdcv`:

```bash
sdcv-plus --json example
sdcv-plus --list-dicts
sdcv-plus --version
```

Redirected output is also passed through unchanged:

```bash
sdcv-plus example > result.txt
```

Passthrough operations do not write lookup history or append Tutor output.

## Data and Privacy

The SQLite database stores:

- Study items and lookup counts
- Lookup events and native dictionary output
- Tutor lessons and generation status
- Recall hints and questions
- FSRS cards and review events

It does not store:

- `DEEPSEEK_SDCV_API_KEY`
- DeepSeek reasoning content

DeepSeek thinking is explicitly disabled in API requests. Local dictionary
lookups and saved history remain usable without an API key.

## Reliability

- A failed Tutor request does not make a successful local lookup fail.
- Generation leases prevent duplicate work for the same study item.
- Transient transport errors and structurally incomplete Tutor responses are
  retried once.
- Non-English Tutor output is rejected and regenerated.
- Cancelled TUI generations return to Needs Tutor and recover automatically on
  the next lookup.
- Late messages from an older lookup cannot overwrite the current TUI result.

## Development

Install development dependencies:

```bash
uv sync --all-groups
```

Run the test suite and static checks:

```bash
uv run pytest
uvx ruff check src tests
```

Build the source distribution and wheel:

```bash
uv build
```

The Textual interface is tested headlessly with its Pilot API. Automated tests
use fake `sdcv` and Tutor clients and do not consume DeepSeek quota.

## Current Scope

- Linux-first terminal application
- DeepSeek API backend
- StarDict dictionaries accessed through `sdcv`
- Single-user local SQLite storage

## Contributing

Issues and pull requests are welcome. Please keep changes focused and include
tests for behavioral changes, especially database, generation, and TUI workflow
changes.

## License

This project is licensed under the [MIT License](LICENSE).

## Uninstall

```bash
uv tool uninstall sdcv-plus
```

If `SDCV_PLUS_DATABASE` points outside the tool installation, uninstalling the
command does not remove the SQLite database.
