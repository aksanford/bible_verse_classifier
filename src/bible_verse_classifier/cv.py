"""Cross-validation on train + validation, with the test set kept sealed.

The R cleaning step (``r/bible_clean.qmd``) assigns every train/validation
verse to one of 5 folds and writes ``data/processed/folds.csv`` with columns
``id, grp, fold``. ``grp`` is the text group: verses that share their text
(in either version) always land in the same fold, and folds are stratified by
book. Test verses are not in the file.

This module only arranges data; it does not import TensorFlow. The Keras
training loop for one fold lives in :func:`run_keras_fold`, which imports it
lazily.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config
from .data import load_splits

FOLDS_FILE = "folds.csv"


# --------------------------------------------------------------------------- #
# Loading and checking folds
# --------------------------------------------------------------------------- #
def load_folds(data_dir: Path | str = config.PROCESSED_DIR) -> pd.DataFrame:
    """Read the fold assignment written by R (``id, grp, fold``)."""
    return pd.read_csv(Path(data_dir) / FOLDS_FILE)


def cv_pool(splits: Mapping[str, pd.DataFrame], folds: pd.DataFrame) -> pd.DataFrame:
    """Train + validation rows with ``grp`` and ``fold`` columns attached.

    Raises if the folds do not cover exactly the train + validation verses, or
    break any of the rules checked in :func:`check_folds`.
    """
    pool = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    pool = pool.merge(folds[["id", "grp", "fold"]], on="id", how="left", validate="many_to_one")
    check_folds(pool, splits["test"])
    return pool


def check_folds(pool: pd.DataFrame, test: pd.DataFrame) -> None:
    """Assert the fold rules: full coverage, groups intact, versions together, test excluded."""
    if pool["fold"].isna().any():
        raise ValueError(f"{pool['fold'].isna().sum()} train/val rows have no fold")
    if pool.groupby("grp")["fold"].nunique().max() > 1:
        raise ValueError("a text group is split across folds")
    if pool.groupby("id")["fold"].nunique().max() > 1:
        raise ValueError("the two versions of a verse are in different folds")
    if set(pool["id"]) & set(test["id"]):
        raise ValueError("test verses appear in the cross-validation pool")
    shared = set(pool["text"]) & set(test["text"])
    if shared:
        raise ValueError(f"{len(shared)} texts appear in both the pool and the test set")


def iter_folds(pool: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(fold, train_part, validation_part)`` for each fold."""
    for k in sorted(pool["fold"].unique()):
        yield int(k), pool[pool["fold"] != k].reset_index(drop=True), pool[pool["fold"] == k].reset_index(drop=True)


def early_stopping_split(
    train_part: pd.DataFrame, frac: float = 0.1, seed: int = config.SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out about ``frac`` of a training fold for early stopping.

    The hold-out is grouped by ``grp`` (or by verse ``id`` if there is no
    ``grp`` column) and stratified by book, like the folds, so it never shares
    text with the rows the model is fit on. The fold's own
    validation part is left untouched for scoring.
    """
    ids = train_part.drop_duplicates("id")
    groups = ids["grp"] if "grp" in ids else ids["id"]
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, held = next(sgkf.split(ids, ids["book"], groups))
    held_ids = set(ids.iloc[held]["id"])
    is_held = train_part["id"].isin(held_ids)
    return train_part[~is_held].reset_index(drop=True), train_part[is_held].reset_index(drop=True)


def freeze_test_ids(test: pd.DataFrame, out_dir: Path | str) -> str:
    """Write the sorted test ids and their SHA-256 so later runs can check the test set is unchanged."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write bytes, not text, so the file (and its digest) uses LF line endings on every OS;
    # text mode on Windows would write CRLF and change the hash.
    data = ("\n".join(map(str, np.sort(test["id"].unique()))) + "\n").encode("ascii")
    (out_dir / "test_ids.txt").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (out_dir / "test_ids.sha256").write_bytes(f"{digest}  test_ids.txt\n".encode("ascii"))
    return digest


def load_cv_data(data_dir: Path | str = config.PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience: ``(pool, test)`` for cross-validation from the R output folder."""
    splits = load_splits(data_dir)
    return cv_pool(splits, load_folds(data_dir)), splits["test"]


# --------------------------------------------------------------------------- #
# Out-of-fold predictions and summaries
# --------------------------------------------------------------------------- #
def oof_frame(val_part: pd.DataFrame, p_kjv: np.ndarray, run: str, fold: int, seed: int | None) -> pd.DataFrame:
    """One row per validation verse: id, label, predicted P(KJV) and prediction."""
    p_kjv = np.asarray(p_kjv, dtype=float)
    return val_part[["id", "book", "version"]].assign(
        run=run,
        fold=fold,
        seed=-1 if seed is None else seed,
        p_KJV=p_kjv,
        pred=np.where(p_kjv > 0.5, "KJV", "WEB"),
    )


def summarise(results: pd.DataFrame, metric: str = "val_acc") -> pd.DataFrame:
    """Mean and SD of ``metric`` across folds and seeds, best run first."""
    out = results.groupby("run")[metric].agg(["mean", "std", "count"])
    return out.sort_values("mean", ascending=False)


# --------------------------------------------------------------------------- #
# Keras networks
# --------------------------------------------------------------------------- #
def fit_keras(
    train_part: pd.DataFrame,
    eval_frames: Mapping[str, pd.DataFrame],
    params: Mapping = config.BEST_PARAMS,
    seed: int = config.BEST_SEED,
    early_stopping: bool = True,
    max_epochs: int = 30,
    patience: int = 2,
    build=None,
    vectorizer_kwargs: Mapping | None = None,
    text_transform=None,
):
    """Fit one network on ``train_part``; return ``(model, ds, info)``.

    ``eval_frames`` (for example ``{"val": ...}``) are encoded with the same
    vectorizer but never used for training or stopping. With
    ``early_stopping`` (the default after B0), a grouped 10% of ``train_part``
    is held out, training runs up to ``max_epochs`` and stops when hold-out
    loss has not improved for ``patience`` epochs, restoring the best weights.
    Without it, the network trains for ``params["epochs"]`` (as in B0).
    ``build(ds)`` may return a compiled custom model instead of the default.
    ``text_transform(text)`` rewrites every verse before vectorizing (phase 1
    uses it to add character trigrams).
    """
    from tensorflow import keras

    from .train import prepare_dataset, set_seed, train_model

    if text_transform is not None:
        train_part = train_part.assign(text=train_part["text"].map(text_transform))
        eval_frames = {k: v.assign(text=v["text"].map(text_transform)) for k, v in eval_frames.items()}

    if early_stopping:
        fit_part, es_part = early_stopping_split(train_part, seed=seed)
        splits = {"train": fit_part, "es": es_part, **eval_frames}
    else:
        splits = {"train": train_part, **eval_frames}
    ds = prepare_dataset(splits, **(vectorizer_kwargs or {}))

    set_seed(seed)
    model = build(ds) if build is not None else None
    if early_stopping:
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
        model, hist = train_model(ds, params, seed=seed, val_on="es", epochs=max_epochs, callbacks=[stop], model=model)
        stopped = int(np.argmin(hist.history["val_loss"])) + 1
    else:
        model, hist = train_model(ds, params, seed=seed, val_on=None, model=model)
        stopped = None  # fixed number of epochs: no stopping point
    info = {"epochs_run": len(hist.history["loss"]), "best_epoch": "" if stopped is None else stopped,
            "n_fit": len(splits["train"])}
    return model, ds, info


def add_char_trigrams(text: str) -> str:
    """Append each word's character trigrams (with ``<``/``>`` word boundaries) as ``#``-prefixed tokens.

    ``"unto"`` becomes ``"unto #<un #unt #nto #to>"``, a fastText-style bag of
    subword features that lets the network score words it never saw in
    training. Use with ``standardize=None`` so the markers are kept.
    """
    words = text.split()
    grams = [f"#{w[i:i + 3]}" for word in words for w in [f"<{word}>"] for i in range(len(w) - 2)]
    return " ".join(words + grams)


def run_keras_fold(
    train_part: pd.DataFrame,
    val_part: pd.DataFrame,
    **kwargs,
) -> tuple[np.ndarray, dict]:
    """Fit one network on one fold (see :func:`fit_keras`); return validation P(KJV) and run info."""
    model, ds, info = fit_keras(train_part, {"val": val_part}, **kwargs)
    prob = model.predict(ds.encoded["val"].X, verbose=0)
    return prob[:, ds.class_names.index("KJV")], info
