"""The Bible versions the app knows how to show.

``versions.json`` holds one entry per version code: its name, year, color, a
clue to its style for the game, and John 3:16 as sample text. Entries without a color are samples only (Geneva,
Douay-Rheims and Tyndale, which are not in the dataset). The model decides which of them are in play: every
part of the app is built from the ``classes`` listed in ``model/model.json``.
Listing a version here does not make the model predict it; versions the model
doesn't know are offered as "never seen" examples under *Try any text*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Version:
    code: str
    name: str
    year: str
    sample: str
    color: str | None = None
    clue: str = ""  # how to recognise it, shown in the game

    @property
    def title(self) -> str:
        return f"{self.name}, {self.year}"


def load_versions(path: Path | str = Path(__file__).parent / "versions.json") -> dict[str, Version]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return {code: Version(code=code, **entry) for code, entry in entries.items()}


def select(registry: dict[str, Version], classes: Sequence[str]) -> list[Version]:
    """The model's versions, in the model's class order."""
    missing = [c for c in classes if c not in registry or registry[c].color is None]
    if missing:
        raise KeyError(f"Add {', '.join(missing)} to app/versions.json: the model predicts them but the app can't show them")
    return [registry[c] for c in classes]


def join_words(words: Sequence[str], conjunction: str) -> str:
    """["a", "b", "c"], "or" -> "a, b or c"."""
    words = list(words)
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {conjunction} {words[-1]}"
