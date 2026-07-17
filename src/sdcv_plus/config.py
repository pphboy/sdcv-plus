from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_api_key() -> str | None:
    api_key = os.environ.get("DEEPSEEK_SDCV_API_KEY")
    if api_key:
        return api_key

    for dotenv_path in (PROJECT_ROOT / ".env", Path.home() / ".env"):
        if not dotenv_path.is_file():
            continue
        value = dotenv_values(dotenv_path).get("DEEPSEEK_SDCV_API_KEY")
        if value:
            return str(value)
    return None


@dataclass(frozen=True)
class Settings:
    database_path: Path
    sdcv_binary: str
    api_key: str | None
    model: str = "deepseek-v4-flash"

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            database_path=Path(
                os.environ.get("SDCV_PLUS_DATABASE", PROJECT_ROOT / "sdcv.sqlite3")
            ),
            sdcv_binary=os.environ.get("SDCV_PLUS_SDCV_BIN", "/usr/bin/sdcv"),
            api_key=find_api_key(),
        )
