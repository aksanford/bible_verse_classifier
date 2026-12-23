"""Loading the cleaned, split data produced by the R cleaning step.

Cleaning and the train/val/test split are done in R (``r/bible_clean.qmd``),
which writes to ``data/processed/``:

* ``d_trn.csv``, ``d_val.csv``, ``d_test.csv``: columns ``id, b, c, v, version, t``,
  where ``v`` is the verse number and ``version`` the label (KJV or WEB);
* ``bbe_cln.csv``, ``wbt_cln.csv``: columns ``id, b, c, v, t``.

The text is already fully cleaned in R: lowercased, with all punctuation
removed. Rendering the R script with ``keep_case: true`` writes a variant that
keeps divine terms capitalized mid-sentence to ``data/processed_case/``; pass
that folder as ``data_dir`` to use it.

This module reads them into one tidy layout with one row per (verse, version):

    id | book | chapter | text | version
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SPLITS = ("train", "val", "test")

_SPLIT_FILES = {"train": "d_trn.csv", "val": "d_val.csv", "test": "d_test.csv"}
_EXTERNAL_FILES = {"BBE": "bbe_cln.csv", "WBT": "wbt_cln.csv"}


def _read(path: Path, rename: dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[]).rename(columns=rename)
    df["text"] = df["text"].astype(str)
    return df


def load_splits(data_dir: Path | str = config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load ``{"train", "val", "test"}`` frames."""
    data_dir = Path(data_dir)
    rename = {"b": "book", "c": "chapter", "v": "verse", "t": "text"}
    return {name: _read(data_dir / f, rename) for name, f in _SPLIT_FILES.items()}


def load_external(data_dir: Path | str = config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load the held-out versions (BBE, WBT) used for the generalisation test."""
    data_dir = Path(data_dir)
    rename = {"b": "book", "c": "chapter", "v": "verse", "t": "text"}
    return {v: _read(data_dir / f, rename).assign(version=v) for v, f in _EXTERNAL_FILES.items()}


def make_splits(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    stratify_by_book: bool = True,
    seed: int = config.SPLIT_SEED,
) -> dict[str, pd.DataFrame]:
    """Draw a fresh random split, keeping each verse's versions together.

    Used for the split-stability experiment. Splitting is on verse ``id`` so the
    KJV and WEB renderings of a verse always land in the same split; with
    ``stratify_by_book`` the proportions are applied within each book.
    """
    rng = np.random.default_rng(seed)
    ids = df[["id", "book"]].drop_duplicates("id")
    groups = ids.groupby("book")["id"] if stratify_by_book else [(None, ids["id"])]

    assignment: dict[int, str] = {}
    for _, book_ids in groups:
        shuffled = rng.permutation(book_ids.to_numpy())
        n_test = int(round(len(shuffled) * test_frac))
        n_val = int(round(len(shuffled) * val_frac))
        for i, verse_id in enumerate(shuffled):
            assignment[verse_id] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    split_col = df["id"].map(assignment)
    return {name: df[split_col == name].reset_index(drop=True) for name in SPLITS}


def parallel_view(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per verse id with one text column per version."""
    return df.pivot(index="id", columns="version", values="text").dropna()
