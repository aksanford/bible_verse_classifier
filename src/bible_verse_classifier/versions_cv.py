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
from .passages import join_verses, random_passages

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
    "phrases": 0,  # 2 or 3: a direct weight per version for every word and phrase of up to this many words
    "phrase_min_count": 2,  # phrases seen less often in training get no weight
    "phrase_init": 0.0,  # start those weights at this multiple of their naive-Bayes log-count ratios
    "phrase_dropout": 0.0,
    "passages": 0,  # > 1: each epoch also trains on every chapter cut into random runs of 2 to this many verses
    "ema": 0.0,  # > 0: score and keep an exponential moving average of the weights with this decay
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


class PhraseTable:
    """Finds the known 1..``n``-word phrases in rows of word ids; 0 means no known phrase starts here."""

    def __init__(self, X: np.ndarray, n: int, min_count: int = 2):
        self.n, self.base = n, int(X.max()) + 1
        self.keys = []
        for size in range(1, n + 1):
            keys, counts = np.unique(self._codes(X, size), return_counts=True)
            self.keys.append(keys[(counts >= min_count) & (keys > 0)])

    def _codes(self, X: np.ndarray, size: int) -> np.ndarray:
        """One integer per phrase; 0 where the phrase would hold padding or an unknown word."""
        X = X.astype(np.int64)
        width = X.shape[1] - size + 1
        code, ok = np.zeros((len(X), width), np.int64), np.ones((len(X), width), bool)
        for k in range(size):
            part = X[:, k : k + width]
            code, ok = code * self.base + part, ok & (part > 1)
        return np.where(ok, code, 0)

    def __len__(self) -> int:
        return 1 + sum(map(len, self.keys))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        out, offset = [], 1
        for size, keys in enumerate(self.keys, start=1):
            codes = self._codes(X, size)
            at = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
            out.append(np.where(keys[at] == codes, at + offset, 0))
            offset += len(keys)
        return np.concatenate(out, axis=1).astype(np.int32)

    def log_count_ratios(self, X: np.ndarray, Y: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Per phrase and class: log of how much more common the phrase is in the class than in the others."""
        counts = np.zeros((len(self), Y.shape[1]))
        ids = self(X)
        rows, cols = np.nonzero(ids)
        np.add.at(counts, ids[rows, cols], Y[rows])
        inside, outside = alpha + counts, alpha + counts.sum(axis=1, keepdims=True) - counts
        ratios = np.log((inside / inside.sum(axis=0)) / (outside / outside.sum(axis=0)))
        ratios[0] = 0
        return ratios.astype(np.float32)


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


def build_network(vocab_size: int, num_classes: int, p: Mapping, steps_per_epoch: int = 1, seq_length: int | None = None, n_phrases: int = 0):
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
    if n_phrases:
        phrases = keras.Input(shape=(None,), dtype="int32", name="phrases")
        w = layers.Embedding(n_phrases, num_classes, embeddings_initializer="zeros", name="phrase_weights")(phrases)
        w = keras.ops.where(keras.ops.expand_dims(phrases, -1) > 0, w, 0.0)
        if p["phrase_dropout"]:
            w = layers.Dropout(p["phrase_dropout"], noise_shape=(None, None, 1), name="phrase_dropout")(w)
        scores = layers.Add()([layers.Dense(num_classes, name="output")(x), keras.ops.sum(w, axis=1)])
        model = keras.Model([inp, phrases], layers.Softmax()(scores))
    else:
        model = keras.Model(inp, layers.Dense(num_classes, activation="softmax", name="output")(x))

    lr = p["learning_rate"]
    if p["decay_epochs"]:
        lr = keras.optimizers.schedules.CosineDecay(lr, steps_per_epoch * p["decay_epochs"], alpha=0.02)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=p["label_smoothing"]),
        metrics=["accuracy"],
    )
    model.phrases = None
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


def predict(model, X: np.ndarray, batch_size: int = 512, phrases: PhraseTable | None = None) -> np.ndarray:
    """Class probabilities, computed in length order and returned in input order."""
    lengths = (X != 0).sum(axis=1)
    order = np.argsort(lengths, kind="stable")
    out = np.empty((len(X), model.output_shape[-1]), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        xb = trimmed(X, lengths, idx)
        out[idx] = model.predict_on_batch([xb, phrases(xb)] if phrases else xb)
    return out


def add_passages(X: np.ndarray, lengths: np.ndarray, Y: np.ndarray, part: pd.DataFrame, max_verses: int, rng: np.random.Generator):
    """``(X, lengths, Y)`` with random passages of the same verses added after the single verses."""
    rows = random_passages(part, max_verses, rng)
    joined = join_verses(X, rows)
    width = max(X.shape[1], joined.shape[1] + PAD_MARGIN)
    both = np.zeros((len(X) + len(rows), width), dtype=X.dtype)
    both[: len(X), : X.shape[1]], both[len(X) :, : joined.shape[1]] = X, joined
    return both, np.concatenate([lengths, (joined != 0).sum(axis=1)]), np.concatenate([Y, Y[[r[0] for r in rows]]])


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
    singles = X, lengths, Y  # phrases are counted on single verses, so each occurrence counts once
    if p["passages"]:
        if p["by_verse"]:
            raise ValueError("passages cannot be combined with by_verse")
        Xe, _, Ye = add_passages(*data["es"], es_part, p["passages"], np.random.default_rng(seed))

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    n_examples = len(X) + (len(random_passages(fit_part, p["passages"], np.random.default_rng(seed))) if p["passages"] else 0)
    steps = int(np.ceil(n_examples / p["batch_size"])) + 1
    phrases = PhraseTable(X, p["phrases"], p["phrase_min_count"]) if p["phrases"] else None
    model = build_network(len(vocab) + 2, len(versions), p, steps, n_phrases=len(phrases) if phrases else 0)
    model.phrases = phrases
    if phrases and p["phrase_init"]:
        model.get_layer("phrase_weights").set_weights([p["phrase_init"] * phrases.log_count_ratios(X, Y)])

    average = [tf.Variable(w, trainable=False) for w in model.trainable_variables] if p["ema"] else []
    seen = tf.Variable(0.0)  # the average starts short and lengthens to the full decay
    words = tf.TensorSpec((None, None), tf.int32)
    signature = [[words, words] if phrases else words, tf.TensorSpec((None, len(versions)), tf.float32)]

    @tf.function(input_signature=signature)
    def step(xb, yb):
        seen.assign_add(1.0)
        decay = tf.minimum(p["ema"], (1 + seen) / (10 + seen))
        with tf.GradientTape() as tape:
            loss = model.compute_loss(xb, yb, model(xb, training=True))
        model.optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        for a, w in zip(average, model.trainable_variables):
            a.assign_sub((1 - decay) * (a - w))
        return loss

    best, best_weights, history = np.inf, None, []
    for epoch in range(1, (p["decay_epochs"] or max_epochs) + 1):
        if p["passages"]:
            X, lengths, Y = add_passages(*singles, fit_part, p["passages"], rng)
        if p["by_verse"]:
            batches = verse_batches(fit_part["id"].to_numpy(), lengths, p["batch_size"], rng)
        else:
            batches = length_bucketed_batches(lengths, p["batch_size"], rng)
        for idx in batches:
            xb = trimmed(X, lengths, idx)
            if p["word_dropout"]:
                xb = np.where((rng.random(xb.shape) < p["word_dropout"]) & (xb != 0), 1, xb).astype(np.int32)
            step([xb, phrases(xb)] if phrases else xb, Y[idx])
        raw = model.get_weights()
        if average:
            model.set_weights([a.numpy() for a in average])
        prob = predict(model, Xe, phrases=phrases)
        loss = float(-np.log(np.clip((prob * Ye).sum(axis=1), 1e-7, 1)).mean())
        history.append({"epoch": epoch, "es_loss": loss, "es_acc": float((prob.argmax(1) == Ye.argmax(1)).mean())})
        if loss < best:
            best, best_weights = loss, model.get_weights()
        elif epoch - min(history, key=lambda h: h["es_loss"])["epoch"] >= patience:
            break
        if average:
            model.set_weights(raw)
    model.set_weights(best_weights)
    top = min(history, key=lambda h: h["es_loss"])
    info = {
        "n_fit": len(fit_part), "vocab": len(vocab), "params": int(model.count_params()), "epochs_run": len(history),
        "best_epoch": top["epoch"], "es_loss": top["es_loss"], "es_acc": top["es_acc"], "seconds": round(time.time() - t0, 1),
    }
    return model, vocab, info


def as_text_model(model, vocab: Sequence[str], p: Mapping, seq_length: int = config.SEQ_LENGTH):
    """The trained network as a model that takes strings, for saving and for the app export.

    With a phrase path, this is the word part alone and its output is the scores
    before the softmax: add the weights from :func:`phrase_weights` to them.
    """
    import tensorflow as tf
    from tensorflow import keras

    net = build_network(len(vocab) + 2, model.output_shape[-1], {**DEFAULTS, **p, "phrases": 0}, seq_length=seq_length)
    if model.phrases:
        net.get_layer("output").activation = keras.activations.linear
    for layer in net.layers:
        layer.set_weights(model.get_layer(layer.name).get_weights() if layer.weights else [])
    vectorizer = keras.layers.TextVectorization(vocabulary=list(vocab), output_mode="int", output_sequence_length=seq_length)
    text = keras.Input(shape=(1,), dtype=tf.string)
    return keras.Model(text, net(vectorizer(text)))


def phrase_weights(model, vocab: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The phrases of the phrase path as text, and their ``(phrases, classes)`` weights."""
    table, names = model.phrases, []
    for size, keys in enumerate(table.keys, start=1):
        for key in keys.tolist():
            ids = [key // table.base**k % table.base for k in range(size - 1, -1, -1)]
            names.append(" ".join(vocab[i - 2] for i in ids))
    return names, model.get_layer("phrase_weights").get_weights()[0][1:]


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
