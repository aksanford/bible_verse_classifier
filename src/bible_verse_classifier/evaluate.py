"""Prediction and diagnostic analyses used in the paper.

"Confidence" follows the original notebooks: ``|P(KJV) - P(WEB)|``, i.e. 0 for
a coin flip and 1 for a certain prediction. For calibration the winning-class
probability ``(1 + confidence) / 2`` is used instead.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
from keras import Model
from sklearn.calibration import calibration_curve
from sklearn.metrics import classification_report, confusion_matrix

from .data import parallel_view
from .train import Dataset

_WORD_RE = re.compile(r"\w+")

LENGTH_BINS = [0, 5, 10, 15, 20, 30, 40, 50, 100]
LENGTH_LABELS = ["1-5", "6-10", "11-15", "16-20", "21-30", "31-40", "41-50", "51+"]


def tokens(text: str) -> list[str]:
    return _WORD_RE.findall(str(text).lower())


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def predict_frame(model: Model, ds: Dataset, df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with predicted label, class probabilities and confidence."""
    probs = model.predict(ds.vectorizer(df["text"].astype(str).to_numpy()), verbose=0)
    out = df.copy()
    for i, name in enumerate(ds.class_names):
        out[f"p_{name}"] = probs[:, i]
    out["predicted"] = ds.label_encoder.inverse_transform(probs.argmax(axis=1))
    out["confidence"] = np.abs(probs[:, 0] - probs[:, 1]) if probs.shape[1] == 2 else probs.max(axis=1)
    if "version" in out:
        out["correct"] = (out["version"] == out["predicted"]).astype(int)
    out["word_count"] = out["text"].astype(str).str.split().str.len()
    return out


def report(pred: pd.DataFrame, class_names: list[str]) -> str:
    return classification_report(pred["version"], pred["predicted"], labels=class_names, digits=4, zero_division=0)


def confusion(pred: pd.DataFrame, class_names: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(pred["version"], pred["predicted"], labels=class_names)
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def classify_external(model: Model, ds: Dataset, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count how verses from unseen versions (e.g. BBE, WBT) get labelled."""
    rows = []
    for name, df in frames.items():
        counts = predict_frame(model, ds, df.drop(columns="version", errors="ignore"))["predicted"].value_counts()
        rows.append({"version": name, **counts.to_dict()})
    return pd.DataFrame(rows).fillna(0).set_index("version")


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def token_difference(corpus: pd.DataFrame, a: str = "KJV", b: str = "WEB") -> pd.Series:
    """Symmetric token difference between two versions of each verse id."""
    par = parallel_view(corpus)
    diff = [len(set(tokens(x)) ^ set(tokens(y))) for x, y in zip(par[a], par[b])]
    return pd.Series(diff, index=par.index, name="token_diff")


def by_length(pred: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and mean confidence per verse-length bucket."""
    bucket = pd.cut(pred["word_count"], bins=LENGTH_BINS, labels=LENGTH_LABELS)
    return pred.groupby(bucket, observed=False).agg(
        n=("correct", "size"), accuracy=("correct", "mean"), confidence=("confidence", "mean")
    )


def by_token_difference(pred: pd.DataFrame, token_diff: pd.Series, max_diff: int = 20) -> pd.DataFrame:
    """Accuracy and mean confidence per symmetric-token-difference value."""
    merged = pred.merge(token_diff, left_on="id", right_index=True)
    merged = merged[merged["token_diff"] <= max_diff]
    return merged.groupby("token_diff").agg(
        n=("correct", "size"), accuracy=("correct", "mean"), confidence=("confidence", "mean")
    )


def word_impact(pred: pd.DataFrame, min_count: int = 50, class_names: Iterable[str] = ("KJV", "WEB")) -> pd.DataFrame:
    """Per-word mean confidence/accuracy over the verses containing that word.

    Sorted by mean confidence, so ``.head()`` gives the most decisive words
    ("yahweh", "hath", "thou", ...) and ``.tail()`` the most ambiguous.
    """
    verse_tokens = pred["text"].map(lambda t: set(tokens(t)))
    index: dict[str, list[int]] = {}
    for row, toks in enumerate(verse_tokens):
        for tok in toks:
            index.setdefault(tok, []).append(row)

    rows = []
    for word, idx in index.items():
        if len(idx) < min_count:
            continue
        sub = pred.iloc[idx]
        row = {"word": word, "n": len(idx), "confidence": sub["confidence"].mean(), "accuracy": sub["correct"].mean()}
        for c in class_names:
            row[f"n_{c}"] = int((sub["version"] == c).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("confidence", ascending=False, ignore_index=True)


def top_words(texts: Iterable[str], n: int = 20) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(tokens(t))
    return counter.most_common(n)


def calibration(pred: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Reliability-diagram data: mean winning probability vs. observed accuracy."""
    winning = (1 + pred["confidence"]) / 2
    frac_correct, mean_prob = calibration_curve(pred["correct"], winning, n_bins=n_bins, strategy="uniform")
    return pd.DataFrame({"mean_confidence": mean_prob, "accuracy": frac_correct})
