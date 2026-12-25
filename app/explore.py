"""The numbers behind the guided "Explore" tab.

Some come from the bundled model while the visitor plays with it. The ones that take minutes to work out
(which words give each version away, how much wording the versions share) are written to
``data/explore.json.gz`` by ``scripts/build_explore_data.py``, which the model export runs.

This module holds no interface code; ``app.py`` draws the tab.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Sequence

import numpy as np

DATA_FILE = "explore.json.gz"

OPENING = 19023001  # Psalm 23:1, the verse of the first step. No version of it is in the test set.

# One verse per version for "take words away". For most, a single word decides the answer.
EXAMPLES = {
    "YLT": 46013013,  # "doth remain"
    "KJV": 40028019,  # "Holy Ghost"
    "WBT": 42002001,  # "Cesar"
    "ASV": 1003009,  # "Jehovah"
    "DBY": 43011023,  # "Jesus says"
    "WEB": 20003031,  # "Don't"
    "BBE": 19023004,  # many small clues: hard to break
}

# Psalm 23:1 in parts. Each version uses one of the names and most use one of the endings.
NAMES = ("The LORD", "Jehovah", "Yahweh")
MIDDLE = "is my shepherd;"
ENDINGS = ("I shall not want.", "I shall lack nothing.", "I do not lack.")


def shepherd(name: str, ending: str) -> str:
    return f"{name} {MIDDLE} {ending}"


def without(words: Sequence[str], dropped: Collection[int]) -> str:
    return " ".join(w for i, w in enumerate(words) if i not in dropped)


@dataclass(frozen=True)
class Band:
    """Predictions of similar confidence, and how often they were right."""

    low: float
    high: float
    count: int
    claimed: float  # mean confidence
    right: float


def reliability(p: np.ndarray, truth: np.ndarray, width: float = 0.1, at_least: int = 500) -> list[Band]:
    """Bands of confidence from high to low, without those that hold too few predictions to say much."""
    top, right = p.max(axis=1), p.argmax(axis=1) == truth
    n = round(1 / width)
    band = np.minimum((top * n + 1e-9).astype(int), n - 1)
    return [
        Band(b / n, (b + 1) / n, int((band == b).sum()), float(top[band == b].mean()), float(right[band == b].mean()))
        for b in range(n - 1, -1, -1) if (band == b).sum() >= at_least
    ]


@dataclass(frozen=True)
class Node:
    """A branch of the similarity tree. ``height`` is the share of words its two sides do not have in common."""

    members: tuple[int, ...]
    height: float = 0.0
    children: tuple["Node", ...] = ()


def tree(shared: np.ndarray) -> Node:
    """Average-linkage clustering: join the two most similar groups until one is left."""
    distance = 1 - np.asarray(shared, dtype=float)
    nodes = [Node((i,)) for i in range(len(distance))]
    while len(nodes) > 1:
        gap, i, j = min((float(distance[np.ix_(a.members, b.members)].mean()), i, j)
                        for i, a in enumerate(nodes) for j, b in enumerate(nodes) if i < j)
        a, b = nodes[i], nodes.pop(j)
        nodes[i] = Node(a.members + b.members, gap, (a, b))
    return nodes[0]


@dataclass(frozen=True)
class Giveaway:
    """A word that points the model to one version."""

    word: str
    pull: float  # average drop in the version's log-odds when the word is deleted
    here: float  # share of the version's verses that contain it
    elsewhere: float  # the same for the other versions, on average


@dataclass(frozen=True)
class ExploreData:
    giveaways: dict[str, list[Giveaway]]
    shared: np.ndarray  # (versions, versions) share of words two versions have in common, verse by verse
    usage: dict[str, np.ndarray]  # word -> share of each version's verses that contain it


def load(data_dir: Path, classes: Sequence[str]) -> ExploreData | None:
    """The precomputed numbers, or None if there are none for these versions."""
    path = Path(data_dir) / DATA_FILE
    if not path.exists():
        return None
    raw = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    if raw["classes"] != list(classes):
        return None
    totals = np.array(raw["verses"], dtype=float)
    return ExploreData(
        giveaways={c: [Giveaway(**g) for g in raw["giveaways"][c]] for c in classes},
        shared=np.array(raw["shared"]),
        usage={w: np.array(n) / totals for w, n in raw["words"].items()},
    )
