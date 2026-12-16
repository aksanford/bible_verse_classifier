"""Training utilities: single runs, grid search, seed sweeps and the final fit."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

from . import config
from .model import Encoded, build_model, encode, make_vectorizer


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for (more) repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@dataclass
class Dataset:
    """Splits plus the fitted vectoriser / label encoder shared across runs."""

    splits: dict[str, pd.DataFrame]
    vectorizer: keras.layers.TextVectorization
    label_encoder: LabelEncoder
    encoded: dict[str, Encoded] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.label_encoder.classes_)

    @property
    def class_names(self) -> list[str]:
        return list(self.label_encoder.classes_)

    def encode_frame(self, df: pd.DataFrame) -> Encoded:
        return encode(df["text"], df["version"], self.vectorizer, self.label_encoder)


def prepare_dataset(splits: dict[str, pd.DataFrame], **vectorizer_kwargs) -> Dataset:
    """Fit the vectoriser/label encoder on the training split and encode all splits."""
    vectorizer = make_vectorizer(splits["train"]["text"], **vectorizer_kwargs)
    le = LabelEncoder().fit(splits["train"]["version"])
    ds = Dataset(splits=splits, vectorizer=vectorizer, label_encoder=le)
    ds.encoded = {name: ds.encode_frame(df) for name, df in splits.items()}
    return ds


def train_model(
    ds: Dataset,
    params: Mapping = config.BEST_PARAMS,
    seed: int | None = config.BEST_SEED,
    train_on: tuple[str, ...] = ("train",),
    val_on: str | None = "val",
    epochs: int | None = None,
    verbose: int = 0,
    callbacks: list[keras.callbacks.Callback] | None = None,
    model: keras.Model | None = None,
) -> tuple[keras.Model, keras.callbacks.History]:
    """Build and fit one model.

    ``callbacks`` are passed to ``model.fit`` (e.g. early stopping on the
    ``val_on`` split). ``model`` replaces the default architecture from
    :func:`build_model`; it must be compiled.

    ``train_on=("train", "val")`` with ``val_on=None`` reproduces the final
    model, which was refit on training + validation data before testing.
    """
    if seed is not None:
        set_seed(seed)
    X = tf.concat([ds.encoded[s].X for s in train_on], axis=0)
    y = np.concatenate([ds.encoded[s].y for s in train_on])
    # Keras' per-epoch shuffle uses a fixed seed that ignores ``seed`` (and the
    # R output is sorted by version), so shuffle once here to make the seed
    # control the order the examples are seen in, not just the initial weights.
    order = np.random.default_rng(seed).permutation(len(y))
    X, y = tf.gather(X, order), y[order]
    val = (ds.encoded[val_on].X, ds.encoded[val_on].y) if val_on else None

    if model is None:
        model = build_model(
            ds.num_classes,
            params,
            max_tokens=ds.vectorizer.vocabulary_size(),
            seq_length=ds.vectorizer.get_config()["output_sequence_length"],
        )
    history = model.fit(
        X,
        y,
        validation_data=val,
        epochs=epochs or params["epochs"],
        batch_size=params["batch_size"],
        verbose=verbose,
        callbacks=callbacks,
    )
    return model, history


def grid_search(
    ds: Dataset,
    grid: Mapping[str, list] = config.PARAM_GRID,
    seed: int | None = config.SEEDS["seed_122197"],
    verbose: bool = True,
) -> pd.DataFrame:
    """Exhaustive search over ``grid``; returns one row per configuration.

    Rows are sorted by best validation accuracy (descending).
    """
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        _, history = train_model(ds, params, seed=seed)
        best = max(history.history["val_accuracy"])
        rows.append({**params, "val_accuracy": best})
        if verbose:
            print(f"{params} -> val_acc={best:.4f}")
    return pd.DataFrame(rows).sort_values("val_accuracy", ascending=False, ignore_index=True)


def seed_sweep(
    ds: Dataset,
    seeds: Mapping[str, int] = config.SEEDS,
    params: Mapping = config.BEST_PARAMS,
) -> dict[str, keras.callbacks.History]:
    """Train the same configuration under different weight-initialisation seeds."""
    return {name: train_model(ds, params, seed=s)[1] for name, s in seeds.items()}


def split_sweep(
    splits: dict[str, pd.DataFrame],
    n_random: int = 2,
    params: Mapping = config.BEST_PARAMS,
    seed: int = config.BEST_SEED,
) -> dict[str, keras.callbacks.History]:
    """Compare the book-stratified split to fully random re-splits of train+val."""
    from .data import make_splits

    histories = {"stratified": train_model(prepare_dataset(splits), params, seed=seed)[1]}
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    for i in range(1, n_random + 1):
        resplit = make_splits(train_val, val_frac=0.1, test_frac=0.0, stratify_by_book=False, seed=config.SPLIT_SEED + i)
        resplit["test"] = splits["test"]
        histories[f"random_{i}"] = train_model(prepare_dataset(resplit), params, seed=seed)[1]
    return histories


def train_final_model(
    ds: Dataset,
    params: Mapping = config.BEST_PARAMS,
    seed: int = config.BEST_SEED,
    epochs: int = config.FINAL_EPOCHS,
    verbose: int = 2,
) -> tuple[keras.Model, keras.callbacks.History]:
    """Refit the chosen configuration on train + validation for the final test."""
    return train_model(ds, params, seed=seed, train_on=("train", "val"), val_on=None, epochs=epochs, verbose=verbose)
