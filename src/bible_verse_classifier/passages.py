"""Passages: several consecutive verses of one version, classified together.

Two ways to classify a passage:

* **pool** the single-verse predictions (:func:`pool_predictions`), which needs
  no new model;
* **join** its verses into one text and give that to a network, trained on
  single verses or on passages too (the ``passages`` setting in ``versions_cv``).

The usual folds deal single verses out at random, so a verse's neighbours are
mostly in training. :func:`chapter_folds` keeps whole chapters together instead,
which passages need: every verse of a scored passage comes from a chapter the
model has not seen in any version.

This module does not import TensorFlow.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RULES = ("vote", "mean", "product", "most_confident")


def chapter_key(df: pd.DataFrame) -> np.ndarray:
    return (df["book"] * 1000 + df["chapter"]).to_numpy()


def chapter_folds(pool: pd.DataFrame, n_folds: int = 5, seed: int = 2412) -> pd.DataFrame:
    """The pool with ``fold`` redrawn so that a chapter, in every version, stays in one fold."""
    verses = pool.drop_duplicates("id")
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(0, index=verses["id"])
    for k, (_, held) in enumerate(splitter.split(verses, verses["book"], chapter_key(verses)), start=1):
        fold.iloc[held] = k
    return pool.assign(fold=pool["id"].map(fold))


def chapter_split(pool: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(train, validation)`` for a chapter fold.

    Some wording recurs in other chapters (Kings and Chronicles, for example), so
    training rows whose text group also occurs in the validation fold are left
    out. Training groups become chapters, so early stopping holds out whole chapters.
    """
    val = pool[pool["fold"] == fold].reset_index(drop=True)
    train = pool[(pool["fold"] != fold) & ~pool["grp"].isin(val["grp"])].reset_index(drop=True)
    return train.assign(grp=chapter_key(train)), val


def passage_starts(df: pd.DataFrame, size: int) -> np.ndarray:
    """Row positions of non-overlapping runs of ``size`` verses, shape ``(passages, size)``.

    A run stays in one version and chapter and takes the verses that are there,
    in order: it steps over sealed test verses and verses the version lacks. For
    a shorter passage take the first columns, so all lengths are compared from
    the same starting points.
    """
    versions, chapters = pd.factorize(df["version"], sort=True)[0], chapter_key(df)
    order = np.lexsort((df["id"], chapters, versions))
    change = (np.diff(versions[order]) != 0) | (np.diff(chapters[order]) != 0)
    runs = np.split(order, np.flatnonzero(change) + 1)
    rows = [r[i : i + size] for r in runs for i in range(0, len(r) - size + 1, size)]
    return np.array(rows, dtype=np.int64).reshape(-1, size)


def random_passages(df: pd.DataFrame, max_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Cut every chapter of every version into runs of 2 to ``max_size`` verses (row positions)."""
    order = np.lexsort((df["id"], chapter_key(df), df["version"]))
    versions, chapters = df["version"].to_numpy()[order], chapter_key(df)[order]
    out, start = [], 0
    for end in range(1, len(order) + 1):
        if end == len(order) or versions[end] != versions[start] or chapters[end] != chapters[start]:
            while end - start >= 2:
                size = min(int(rng.integers(2, max_size + 1)), end - start)
                out.append(order[start : start + size])
                start += size
            start = end
    return out


def pool_predictions(prob: np.ndarray, rule: str = "product") -> np.ndarray:
    """Class scores per passage from single-verse probabilities, shape ``(passages, verses, classes)``.

    ``vote``: share of verses won, ties settled by the product. ``mean``: average
    probability. ``product``: probabilities multiplied and rescaled, right if the
    verses were independent evidence. ``most_confident``: the verse with the
    highest top probability decides alone.
    """
    logs = np.log(np.clip(prob, 1e-5, 1)).sum(axis=1)
    product = np.exp(logs - logs.max(axis=1, keepdims=True))
    product /= product.sum(axis=1, keepdims=True)
    if rule == "product":
        return product
    if rule == "mean":
        return prob.mean(axis=1)
    if rule == "vote":
        votes = (prob == prob.max(axis=2, keepdims=True)).mean(axis=1)
        return votes + 1e-3 * product
    if rule == "most_confident":
        best = prob.max(axis=2).argmax(axis=1)
        return prob[np.arange(len(prob)), best]
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


def join_verses(X: np.ndarray, passages: Sequence[np.ndarray]) -> np.ndarray:
    """Word ids of each passage as one text: its verses' ids end to end, padded with 0."""
    lengths = (X != 0).sum(axis=1)
    out = np.zeros((len(passages), max(int(lengths[p].sum()) for p in passages)), dtype=X.dtype)
    for i, rows in enumerate(passages):
        text = np.concatenate([X[r, : lengths[r]] for r in rows])
        out[i, : len(text)] = text
    return out
