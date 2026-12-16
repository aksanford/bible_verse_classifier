"""Vectoriser, label encoder and the feed-forward classifier."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers

from . import config


def make_vectorizer(
    train_texts: Sequence[str],
    max_tokens: int | None = config.MAX_TOKENS,
    seq_length: int = config.SEQ_LENGTH,
    ngrams: int | None = None,
    min_count: int | None = None,
    standardize: str | None = "lower_and_strip_punctuation",
) -> layers.TextVectorization:
    """Word-level ``TextVectorization`` layer adapted on the training text.

    Index 0 is padding and index 1 is the out-of-vocabulary token. Keras'
    default ``standardize="lower_and_strip_punctuation"`` is used. The R
    cleaning step already lowercases the text and removes all punctuation, so
    this changes nothing for the default data; it guarantees the same
    treatment for any other text passed in. Case-preserving alternatives, used
    with the ``keep_case`` variant of the data, are in
    ``scripts/case_experiment.py`` (see the README section "Does
    capitalization help?").

    Options used in the cross-validation experiment (phase 1): ``max_tokens=None``
    keeps the whole vocabulary; ``min_count`` keeps only words seen at least
    that often in training (applied after ``max_tokens``); ``ngrams=2`` adds
    word bigrams as extra tokens after the words.
    """
    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_length,
        ngrams=ngrams,
        standardize=standardize,
    )
    texts = np.asarray(train_texts, dtype=str)
    vectorizer.adapt(texts)
    if min_count:
        counts = Counter(w for t in texts for w in t.split())
        keep = [w for w in vectorizer.get_vocabulary()[2:] if counts.get(w, min_count) >= min_count]
        vectorizer = layers.TextVectorization(
            vocabulary=keep, output_mode="int", output_sequence_length=seq_length, ngrams=ngrams, standardize=standardize
        )
    return vectorizer


@dataclass
class Encoded:
    """Vectorised inputs and integer labels for one split."""

    X: tf.Tensor
    y: np.ndarray


def encode(texts, labels, vectorizer: layers.TextVectorization, label_encoder: LabelEncoder) -> Encoded:
    return Encoded(
        X=vectorizer(np.asarray(texts, dtype=str)),
        y=label_encoder.transform(np.asarray(labels)),
    )


def build_model(
    num_classes: int = 2,
    params: Mapping = config.BEST_PARAMS,
    max_tokens: int = config.MAX_TOKENS,
    seq_length: int = config.SEQ_LENGTH,
) -> keras.Model:
    """Embedding -> GlobalAveragePooling -> Dense(ReLU) -> Dropout -> Softmax.

    A two-unit softmax (rather than one sigmoid unit) is used so the same
    architecture extends to more Bible versions by adding output units.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(seq_length,), dtype="int64"),
            layers.Embedding(input_dim=max_tokens, output_dim=params["embedding_dim"], name="embedding"),
            layers.GlobalAveragePooling1D(name="pool"),
            layers.Dense(params["dense_units"], activation="relu", name="dense"),
            layers.Dropout(params["dropout_rate"], name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def embedding_weights(model: keras.Model) -> np.ndarray:
    """Return the learned ``(vocab_size, embedding_dim)`` embedding matrix."""
    return model.get_layer("embedding").get_weights()[0]
