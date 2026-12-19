"""Phase 3 variants of the ground-up network (see docs/experiment_plan.md).

Each ``build_*`` function takes the prepared dataset (for the vocabulary size
and sequence length) and returns a compiled model with the same input and
two-unit softmax output as :func:`model.build_model`, so it plugs into
:func:`cv.fit_keras` through ``build=``. Use :func:`builder` to bind settings.

    A1  average + max pooling concatenated
    A2  1D CNN, kernels 2-4, global max pooling
    A3  bidirectional GRU(64)
    T1  original network + AdamW weight decay, SpatialDropout on embeddings,
        label smoothing 0.05
"""

from __future__ import annotations

from functools import partial
from typing import Mapping

from tensorflow import keras
from tensorflow.keras import layers

from . import config


def _sizes(ds) -> tuple[int, int]:
    return ds.vectorizer.vocabulary_size(), ds.vectorizer.get_config()["output_sequence_length"]


def smoothed_sparse_crossentropy(smoothing: float):
    """Sparse categorical cross-entropy with label smoothing (integer labels)."""

    def loss(y_true, y_pred):
        y_true = keras.ops.one_hot(keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32"), keras.ops.shape(y_pred)[-1])
        return keras.losses.categorical_crossentropy(y_true, y_pred, label_smoothing=smoothing)

    return loss


def _compile(model: keras.Model, params: Mapping, weight_decay: float = 0.0, smoothing: float = 0.0) -> keras.Model:
    if weight_decay:
        opt = keras.optimizers.AdamW(learning_rate=params["learning_rate"], weight_decay=weight_decay)
    else:
        opt = keras.optimizers.Adam(learning_rate=params["learning_rate"])
    loss = smoothed_sparse_crossentropy(smoothing) if smoothing else "sparse_categorical_crossentropy"
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"])
    return model


def _head(x, params: Mapping, num_classes: int):
    x = layers.Dense(params["dense_units"], activation="relu", name="dense")(x)
    x = layers.Dropout(params["dropout_rate"], name="dropout")(x)
    return layers.Dense(num_classes, activation="softmax", name="output")(x)


def build_avg_max(ds, params: Mapping = config.BEST_PARAMS, num_classes: int = 2) -> keras.Model:
    """A1: average and max pooling of the word embeddings, concatenated."""
    vocab, seq = _sizes(ds)
    inp = keras.Input(shape=(seq,), dtype="int64")
    emb = layers.Embedding(vocab, params["embedding_dim"], name="embedding")(inp)
    pooled = layers.Concatenate(name="pool")(
        [layers.GlobalAveragePooling1D()(emb), layers.GlobalMaxPooling1D()(emb)]
    )
    return _compile(keras.Model(inp, _head(pooled, params, num_classes)), params)


def build_cnn(
    ds, params: Mapping = config.BEST_PARAMS, num_classes: int = 2, filters: int = 64, kernels=(2, 3, 4)
) -> keras.Model:
    """A2: parallel 1D convolutions (one per kernel size), each max-pooled over the verse."""
    vocab, seq = _sizes(ds)
    inp = keras.Input(shape=(seq,), dtype="int64")
    emb = layers.Embedding(vocab, params["embedding_dim"], name="embedding")(inp)
    branches = [
        layers.GlobalMaxPooling1D()(layers.Conv1D(filters, k, activation="relu", padding="same")(emb)) for k in kernels
    ]
    pooled = layers.Concatenate(name="pool")(branches)
    return _compile(keras.Model(inp, _head(pooled, params, num_classes)), params)


def build_bigru(ds, params: Mapping = config.BEST_PARAMS, num_classes: int = 2, units: int = 64) -> keras.Model:
    """A3: bidirectional GRU over the words (padding masked), final states concatenated."""
    vocab, seq = _sizes(ds)
    inp = keras.Input(shape=(seq,), dtype="int64")
    emb = layers.Embedding(vocab, params["embedding_dim"], mask_zero=True, name="embedding")(inp)
    pooled = layers.Bidirectional(layers.GRU(units), name="pool")(emb)
    return _compile(keras.Model(inp, _head(pooled, params, num_classes)), params)


def build_regularized(
    ds,
    params: Mapping = config.BEST_PARAMS,
    num_classes: int = 2,
    weight_decay: float = 1e-4,
    spatial_dropout: float = 0.2,
    smoothing: float = 0.05,
) -> keras.Model:
    """T1: the original network plus AdamW, SpatialDropout1D on the embeddings and label smoothing."""
    vocab, seq = _sizes(ds)
    inp = keras.Input(shape=(seq,), dtype="int64")
    emb = layers.Embedding(vocab, params["embedding_dim"], name="embedding")(inp)
    emb = layers.SpatialDropout1D(spatial_dropout, name="spatial_dropout")(emb)
    pooled = layers.GlobalAveragePooling1D(name="pool")(emb)
    return _compile(keras.Model(inp, _head(pooled, params, num_classes)), params, weight_decay, smoothing)


BUILDERS = {"A1": build_avg_max, "A2": build_cnn, "A3": build_bigru, "T1": build_regularized}


def builder(name: str, params: Mapping = config.BEST_PARAMS, **kwargs):
    """Return ``build(ds)`` for :func:`cv.fit_keras` with ``params`` and extra settings bound."""
    return partial(BUILDERS[name], params=params, **kwargs)
