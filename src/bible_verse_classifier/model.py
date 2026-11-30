"""Vectoriser, label encoder and the feed-forward classifier."""

from __future__ import annotations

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
    max_tokens: int = config.MAX_TOKENS,
    seq_length: int = config.SEQ_LENGTH,
) -> layers.TextVectorization:
    """Word-level ``TextVectorization`` layer adapted on the training text.

    Index 0 is padding and index 1 is the out-of-vocabulary token. Note that
    Keras' default ``standardize="lower_and_strip_punctuation"`` is used, which
    matches the original experiments. This lowercases all text and strips all
    punctuation before tokenizing, so it undoes the capitalization of divine
    terms (e.g. "He", "LORD") preserved by ``r/bible_clean.qmd`` and also
    strips the in-word apostrophes and hyphens that script keeps ("God's"
    becomes "gods"). The model therefore never sees capitalization.
    """
    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_length,
    )
    vectorizer.adapt(np.asarray(train_texts, dtype=str))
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
) -> keras.Model:
    """Embedding -> GlobalAveragePooling -> Dense(ReLU) -> Dropout -> Softmax.

    A two-unit softmax (rather than one sigmoid unit) is used so the same
    architecture extends to more Bible versions by adding output units.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(config.SEQ_LENGTH,), dtype="int64"),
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
