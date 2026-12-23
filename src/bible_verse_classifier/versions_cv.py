"""Cross-validated CNNs for telling apart any number of Bible versions.

Reads ``data/processed/all_versions.csv`` (written by ``r/bible_clean.qmd``),
where every verse has a fold, a text group ``grp`` and a split shared by all
versions. Test verses are never loaded into the pool.

Many verses are worded identically in two or more versions (KJV and Webster's
above all), and no model can say which version such a verse came from. So

* training uses only wording found in a single version (``unique`` rows), one
  copy of each;
* validation scores every row, and reports the unique rows and all rows
  separately, next to the best score any model could reach on all rows.

Verses average 27 words but are padded to 100, so training batches verses of
similar length together and pads each batch only as far as needed. Beyond
``PAD_MARGIN`` padding tokens every further position is the same, so max pooling
ignores it and :func:`fixed_length_average` can account for it exactly: this
changes the speed and not the model.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import config
from .cv import early_stopping_split

ALL_VERSIONS_FILE = "all_versions.csv"
VERSIONS = ("KJV", "WBT", "ASV", "DBY", "YLT", "BBE", "WEB")
PAD_MARGIN = 10  # more than twice the widest kernel's reach on one side

DEFAULTS = {
    "embedding_dim": 128,
    "filters": 256,
    "kernels": "3-5",
    "pooling": "max",  # "max", "avg" or "both"
    "skip": 0,  # 1: the pooled features also feed the output layer directly, past the dense layer
    "dense_units": 64,
    "dropout": 0.4,
    "spatial_dropout": 0.0,
    "word_dropout": 0.0,  # share of training words replaced by the unknown-word token, redrawn every epoch
    "context": 0,  # 1: a first Conv1D of width 3 whose output is added to the embeddings as extra channels
    "learning_rate": 4.26e-4,
    "batch_size": 64,
    "by_verse": 0,  # 1: all versions of a verse go in the same batch, so a batch contrasts wording, not content
    "min_count": 1,
    "label_smoothing": 0.0,
    "decay_epochs": 0,  # > 0: cosine decay to zero over this many epochs, which is also the epoch limit
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_version_pool(
    data_dir: Path | str = config.PROCESSED_DIR, versions: Sequence[str] = VERSIONS
) -> pd.DataFrame:
    """Train + validation rows of ``versions``, with ``grp``, ``fold`` and the ``unique`` flag.

    Left out are test verses, verses without a split, and verses whose wording
    also occurs in the test set (``repeats_test``). ``n_versions`` counts the
    versions that share a row's wording and ``unique`` marks the rows where it is 1.
    """
    df = pd.read_csv(Path(data_dir) / ALL_VERSIONS_FILE, keep_default_na=False, na_values=[], dtype=str)
    missing = {"grp", "repeats_test"} - set(df.columns)
    if missing:
        raise ValueError(f"{ALL_VERSIONS_FILE} has no {sorted(missing)}: render r/bible_clean.qmd from main again")
    df = df.rename(columns={"b": "book", "c": "chapter", "v": "verse", "t": "text"})
    test_text = set(df.loc[(df["split"] == "test") & df["version"].isin(versions), "text"])
    keep = df["split"].isin(["train", "val"]) & df["version"].isin(versions)
    df = df[keep & (df["repeats_test"].str.upper() != "TRUE")].copy()
    for col in ("id", "book", "chapter", "verse", "fold", "grp"):
        df[col] = pd.to_numeric(df[col]).astype(int)
    df["fold"] = df.groupby("grp")["fold"].transform("first")
    df["n_versions"] = df.groupby("text")["version"].transform("nunique")
    df["unique"] = df["n_versions"] == 1
    if df.groupby("text")["fold"].nunique().max() > 1:
        raise ValueError("a wording is split across folds")
    if test_text & set(df["text"]):
        raise ValueError("a wording appears in both the pool and the test set")
    return df.drop(columns=["split", "repeats_test"]).reset_index(drop=True)


def training_rows(part: pd.DataFrame) -> pd.DataFrame:
    """The rows a model may learn from: wording of a single version, one copy each."""
    return part[part["unique"]].drop_duplicates("text").reset_index(drop=True)


def build_vocab(texts: Sequence[str], min_count: int = 1) -> list[str]:
    """Words seen at least ``min_count`` times, most frequent first (ties alphabetical)."""
    counts = Counter(w for t in texts for w in t.split())
    return [w for w, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= min_count]


def encode_texts(texts: Sequence[str], vocab: Sequence[str], seq_length: int = config.SEQ_LENGTH) -> np.ndarray:
    """Integer sequences as ``TextVectorization`` makes them: 0 is padding, 1 an unknown word."""
    index = {w: i + 2 for i, w in enumerate(vocab)}
    out = np.zeros((len(texts), seq_length), dtype=np.int32)
    for i, t in enumerate(texts):
        ids = [index.get(w, 1) for w in t.split()[:seq_length]]
        out[i, : len(ids)] = ids
    return out


def trimmed(X: np.ndarray, lengths: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Rows ``idx`` of ``X``, cut to the longest of them plus the padding margin."""
    return X[idx, : min(X.shape[1], int(lengths[idx].max()) + PAD_MARGIN)]


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def fixed_length_average(seq_length: int = config.SEQ_LENGTH, name: str | None = None):
    """Average over ``seq_length`` positions, for input that was padded less than that.

    The positions cut off by :func:`trimmed` all equal one well inside the
    padding, so the result is what ``GlobalAveragePooling1D`` gives on the full length.
    """
    from tensorflow import keras

    class FixedLengthAverage(keras.layers.Layer):
        def call(self, x):
            n = keras.ops.shape(x)[1]
            missing = keras.ops.cast(seq_length - n, x.dtype)
            return (keras.ops.sum(x, axis=1) + missing * x[:, -(PAD_MARGIN // 2)]) / seq_length

        def compute_output_shape(self, shape):
            return shape[0], shape[2]

    return FixedLengthAverage(name=name)


def build_network(vocab_size: int, num_classes: int, p: Mapping, steps_per_epoch: int = 1, seq_length: int | None = None):
    """Embedding -> parallel Conv1D + global pooling -> Dense -> softmax.

    With ``seq_length`` the input length is fixed and only standard Keras layers
    are used; without it, input may be padded to any length (see :func:`trimmed`).
    The weights are the same either way.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    kernels = [int(k) for k in str(p["kernels"]).split("-")]
    if 2 * max(kernels) > PAD_MARGIN:
        raise ValueError(f"kernels {kernels} need a larger PAD_MARGIN")
    inp = keras.Input(shape=(seq_length,), dtype="int32")
    x = layers.Embedding(vocab_size, p["embedding_dim"], name="embedding")(inp)
    if p["spatial_dropout"]:
        x = layers.SpatialDropout1D(p["spatial_dropout"], name="spatial_dropout")(x)
    if p["context"]:
        around = layers.Conv1D(p["embedding_dim"], 3, activation="relu", padding="same", name="context")(x)
        x = layers.Concatenate(name="embedding_context")([x, around])
    pooled = []
    for k in kernels:
        h = layers.Conv1D(p["filters"], k, activation="relu", padding="same", name=f"conv_{k}")(x)
        if p["pooling"] in ("max", "both"):
            pooled.append(layers.GlobalMaxPooling1D(name=f"max_{k}")(h))
        if p["pooling"] in ("avg", "both"):
            average = layers.GlobalAveragePooling1D(name=f"avg_{k}") if seq_length else fixed_length_average(name=f"avg_{k}")
            pooled.append(average(h))
    features = layers.Concatenate(name="pool")(pooled) if len(pooled) > 1 else pooled[0]
    x = features
    if p["dense_units"]:
        x = layers.Dense(p["dense_units"], activation="relu", name="dense")(x)
        if p["skip"]:
            x = layers.Concatenate(name="skip")([x, features])
    x = layers.Dropout(p["dropout"], name="dropout")(x)
    model = keras.Model(inp, layers.Dense(num_classes, activation="softmax", name="output")(x))

    lr = p["learning_rate"]
    if p["decay_epochs"]:
        lr = keras.optimizers.schedules.CosineDecay(lr, steps_per_epoch * p["decay_epochs"], alpha=0.02)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=p["label_smoothing"]),
        metrics=["accuracy"],
    )
    return model


def length_bucketed_batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator, window: int = 50) -> list[np.ndarray]:
    """Random batches of similar length: shuffle, sort by length within windows of 50 batches, shuffle batches."""
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), batch_size * window):
        chunk = order[start : start + batch_size * window]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def verse_batches(verse_ids: np.ndarray, lengths: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Batches of about ``batch_size`` rows holding every version of each of their verses, similar lengths together."""
    order = np.argsort(verse_ids, kind="stable")
    verses = np.split(order, np.flatnonzero(np.diff(verse_ids[order])) + 1)
    longest = np.array([lengths[v].max() for v in verses])
    per_batch = max(1, round(batch_size * len(verses) / len(verse_ids)))
    return [np.concatenate([verses[i] for i in b]) for b in length_bucketed_batches(longest, per_batch, rng)]


def predict(model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Class probabilities, computed in length order and returned in input order."""
    lengths = (X != 0).sum(axis=1)
    order = np.argsort(lengths, kind="stable")
    out = np.empty((len(X), model.output_shape[-1]), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        out[idx] = model.predict_on_batch(trimmed(X, lengths, idx))
    return out


def fit_network(train_part: pd.DataFrame, versions: Sequence[str], p: Mapping, seed: int, max_epochs: int = 20, patience: int = 2):
    """Train one CNN on the unique rows of ``train_part``; return ``(model, vocab, info)``.

    A grouped 10 % is held out for early stopping: training stops once its
    loss has not improved for ``patience`` epochs, and the best weights are kept.
    """
    import tensorflow as tf
    from tensorflow import keras

    p = {**DEFAULTS, **p}
    t0 = time.time()
    fit_part, es_part = early_stopping_split(training_rows(train_part), seed=seed)
    vocab = build_vocab(fit_part["text"], p["min_count"])
    code = {v: i for i, v in enumerate(versions)}
    data = {}
    for name, part in {"fit": fit_part, "es": es_part}.items():
        X = encode_texts(part["text"].tolist(), vocab)
        data[name] = X, (X != 0).sum(axis=1), np.eye(len(versions), dtype=np.float32)[part["version"].map(code)]
    X, lengths, Y = data["fit"]
    Xe, _, Ye = data["es"]

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    steps = int(np.ceil(len(X) / p["batch_size"])) + 1
    model = build_network(len(vocab) + 2, len(versions), p, steps)

    signature = [tf.TensorSpec((None, None), tf.int32), tf.TensorSpec((None, len(versions)), tf.float32)]

    @tf.function(input_signature=signature)
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = model.compute_loss(xb, yb, model(xb, training=True))
        model.optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    best, best_weights, history = np.inf, None, []
    for epoch in range(1, (p["decay_epochs"] or max_epochs) + 1):
        if p["by_verse"]:
            batches = verse_batches(fit_part["id"].to_numpy(), lengths, p["batch_size"], rng)
        else:
            batches = length_bucketed_batches(lengths, p["batch_size"], rng)
        for idx in batches:
            xb = trimmed(X, lengths, idx)
            if p["word_dropout"]:
                xb = np.where((rng.random(xb.shape) < p["word_dropout"]) & (xb != 0), 1, xb).astype(np.int32)
            step(xb, Y[idx])
        prob = predict(model, Xe)
        loss = float(-np.log(np.clip((prob * Ye).sum(axis=1), 1e-7, 1)).mean())
        history.append({"epoch": epoch, "es_loss": loss, "es_acc": float((prob.argmax(1) == Ye.argmax(1)).mean())})
        if loss < best:
            best, best_weights = loss, model.get_weights()
        elif epoch - min(history, key=lambda h: h["es_loss"])["epoch"] >= patience:
            break
    model.set_weights(best_weights)
    top = min(history, key=lambda h: h["es_loss"])
    info = {
        "n_fit": len(X), "vocab": len(vocab), "params": int(model.count_params()), "epochs_run": len(history),
        "best_epoch": top["epoch"], "es_loss": top["es_loss"], "es_acc": top["es_acc"], "seconds": round(time.time() - t0, 1),
    }
    return model, vocab, info


def as_text_model(model, vocab: Sequence[str], p: Mapping, seq_length: int = config.SEQ_LENGTH):
    """The trained network as a model that takes strings, for saving and for the app export."""
    import tensorflow as tf
    from tensorflow import keras

    net = build_network(len(vocab) + 2, model.output_shape[-1], {**DEFAULTS, **p}, seq_length=seq_length)
    net.set_weights(model.get_weights())
    vectorizer = keras.layers.TextVectorization(vocabulary=list(vocab), output_mode="int", output_sequence_length=seq_length)
    text = keras.Input(shape=(1,), dtype=tf.string)
    return keras.Model(text, net(vectorizer(text)))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def oof_rows(part: pd.DataFrame, prob: np.ndarray, versions: Sequence[str]) -> pd.DataFrame:
    """One row per scored verse: id, version, fold, unique flag and ``p_<version>`` columns."""
    out = part[["id", "version", "fold", "n_versions", "unique"]].reset_index(drop=True)
    return out.assign(**{f"p_{v}": prob[:, i].round(5) for i, v in enumerate(versions)})


def score(part: pd.DataFrame, prob: np.ndarray, versions: Sequence[str]) -> dict[str, float]:
    """Accuracy on uniquely worded verses and on all verses.

    ``macro``: mean of the per-version recalls on unique rows. ``any_match``: on
    all rows, right if the guess is any version with that exact wording for
    the verse (or for another verse in this part).
    """
    pred = np.asarray(versions)[prob.argmax(axis=1)]
    truth, unique = part["version"].to_numpy(), part["unique"].to_numpy()
    hit = pred == truth
    owners = part.groupby("text")["version"].agg(set)
    any_match = np.fromiter((g in owners[t] for g, t in zip(pred, part["text"])), bool, len(part))
    out = {"acc_unique": hit[unique].mean(), "acc_all": hit.mean(), "any_match": any_match.mean()}
    recalls = {f"recall_{v}": hit[unique & (truth == v)].mean() for v in versions}
    p_true = prob[np.arange(len(part)), [list(versions).index(v) for v in truth]]
    return {k: float(x) for k, x in {
        **out, "macro": np.mean(list(recalls.values())), "logloss": -np.log(np.clip(p_true[unique], 1e-7, 1)).mean(), **recalls
    }.items()}


def ceiling_all_rows(part: pd.DataFrame) -> float:
    """Best accuracy any text classifier can reach on all rows, given the shared wording."""
    return float(part.groupby(["text", "version"]).size().groupby("text").max().sum() / len(part))
