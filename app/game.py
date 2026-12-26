"""The rules of "Beat the model": which verses can come up, and what the model answers.

A round shows a verse from one version and offers a few versions to choose from. The visitor and the model
get the same words and the same choices. The model's answers are the held-out predictions in the verse table,
narrowed down to the versions on offer, so it never plays a verse it was trained on. Sealed test verses never
come up, and neither does a verse that reads the same in two of the versions on offer.

This module holds no interface code; ``app.py`` draws the game.
"""

from __future__ import annotations

import difflib
import random
from dataclasses import dataclass
from functools import cached_property
from typing import Collection, Sequence

import numpy as np
import pandas as pd

from textclean import clean

ROUNDS = 5  # per game
MAX_SHOWN = 5  # verses a player can ask to see before answering
PASSAGE = 10  # verses the model reads on to in the reveal
WORDS = (8, 45)  # length of an opening verse: long enough to hold a clue, short enough to read


@dataclass(frozen=True)
class Level:
    key: str
    name: str
    blurb: str
    choices: tuple[str, ...]


_LEVELS = (
    Level("easy", "Three distinct styles", "One old, one literal, one plain. A good place to start.", ("KJV", "YLT", "BBE")),
    Level("hard", "Close relatives", "Four versions from the same family. Often one or two words decide it.",
          ("KJV", "WBT", "ASV", "DBY")),
)


def levels_for(classes: Sequence[str]) -> list[Level]:
    """The levels a model can play: the fixed ones whose versions it knows, then all of its versions."""
    fixed = [lv for lv in _LEVELS if set(lv.choices) < set(classes)]
    return fixed + [Level("all", "Every version", "Everything the model knows, all at once.", tuple(classes))]


@dataclass(frozen=True)
class Question:
    truth: str
    choices: tuple[str, ...]
    rows: tuple[int, ...]  # row numbers in the verse table: the opening verse and the ones that follow it
    p: np.ndarray  # (verses read, choices): the model's probabilities after 1, 2, ... verses

    def model_pick(self, shown: int) -> str:
        return self.choices[int(self.p[shown - 1].argmax())]


def _softmax(s: np.ndarray) -> np.ndarray:
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Pool:
    """Every question one level can ask."""

    def __init__(self, verses: pd.DataFrame, level: Level):
        self.level = level
        choices = level.choices
        p = verses[[f"p_{c}" for c in choices]].to_numpy(dtype=float)
        version = verses["version"].map({c: i for i, c in enumerate(choices)}).fillna(-1).to_numpy(dtype=int)  # -1: not on offer
        usable = np.flatnonzero((version >= 0) & ~np.isnan(p[:, 0]) & (verses["split"] != "test").to_numpy())
        # Reading order within each version. Sealed verses are left out, so a passage can skip a verse.
        ids = verses["id"].to_numpy()
        self.rows = rows = usable[np.lexsort((ids[usable], version[usable]))]
        self.truth = version[rows]
        # Several verses are judged together by adding up their log-probabilities. The table is rounded to 4 decimals.
        logs = np.log(np.clip(p[rows], 5e-5, None))
        self._sums = np.vstack([np.zeros(len(choices)), np.cumsum(logs, axis=0)])

        n = len(rows)
        book, last = verses["book"].to_numpy()[rows], np.arange(n) + PASSAGE - 1
        fits = last < n
        last = np.minimum(last, max(n - 1, 0))
        fits &= (self.truth == self.truth[last]) & (book == book[last])
        opening = verses.iloc[rows]
        length = opening["display"].str.split().str.len().to_numpy()
        same = opening["same_as"].map(lambda s: not set(s.split()).isdisjoint(choices)).to_numpy(dtype=bool)
        everywhere = verses.loc[version >= 0, "id"].value_counts()
        complete = opening["id"].map(everywhere).to_numpy() == len(choices)
        self.starts = np.flatnonzero(fits & ~same & complete & (length >= WORDS[0]) & (length <= WORDS[1]))
        self._ids = ids[rows]

    @property
    def playable(self) -> bool:
        return len(np.unique(self.truth[self.starts])) == len(self.level.choices)

    def draw(self, rng: random.Random, used: Collection[int] = ()) -> Question:
        """A random question. Every version is equally likely, and verse ids in ``used`` are avoided if possible."""
        k = rng.randrange(len(self.level.choices))
        starts = self.starts[self.truth[self.starts] == k]
        fresh = starts[~np.isin(self._ids[starts], list(used))]
        return self.question(int(rng.choice(fresh if len(fresh) else starts)))

    def question(self, start: int) -> Question:
        sums = self._sums[start + 1 : start + PASSAGE + 1] - self._sums[start]
        choices = self.level.choices
        return Question(choices[self.truth[start]], choices, tuple(self.rows[start : start + PASSAGE].tolist()), _softmax(sums))

    @cached_property
    def accuracy(self) -> np.ndarray:
        """How often the model is right after 1, 2, ... verses, over every question this level can ask."""
        truth = self.truth[self.starts]
        out = []
        for n in range(1, PASSAGE + 1):
            right = (self._sums[self.starts + n] - self._sums[self.starts]).argmax(axis=1) == truth
            out.append(np.mean([right[truth == k].mean() for k in range(len(self.level.choices))]))
        return np.array(out)


def differences(text: str, reference: str) -> list[tuple[str, bool]]:
    """The words of ``text``, each with whether it departs from ``reference`` (case and punctuation aside)."""
    words, a, b = text.split(), [clean(w) for w in reference.split()], [clean(w) for w in text.split()]
    a = [w for w in a if w]
    keep = [i for i, w in enumerate(b) if w]  # a lone dash is never a difference
    changed = set(keep)
    for block in difflib.SequenceMatcher(None, a, [b[i] for i in keep], autojunk=False).get_matching_blocks():
        changed -= set(keep[block.b : block.b + block.size])
    return [(w, i in changed) for i, w in enumerate(words)]
