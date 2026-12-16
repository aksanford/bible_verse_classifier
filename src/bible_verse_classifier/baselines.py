"""Non-neural baselines: linear text classifiers (L1-L3) and shortcut rules (R1-R3).

Each ``fit_predict_*`` function takes the training and validation parts of one
fold and returns P(KJV) for the validation rows. They are deterministic and run
in seconds, so they set the bar the networks have to beat.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Archaic markers for the rule baseline. Words ending in -eth/-est count unless
# they are common modern words or names that happen to end that way.
ARCHAIC_PATTERN = re.compile(r"\b(?:thee|thou|thy|thine|ye|hath|doth|\w+eth|\w+est)\b")
NOT_ARCHAIC = frozenset(
    """seth beth teeth bethel nazareth elizabeth japheth heth best rest west east least priest
    priests feast beast forest test nest chest breast guest request interest honest quest
    harvest greatest highest biggest oldest youngest eldest wrest just most lest manifest""".split()
)


def _y(df: pd.DataFrame) -> np.ndarray:
    return (df["version"] == "KJV").to_numpy(dtype=int)


def has_archaic_marker(text: str) -> bool:
    """True if ``text`` (lowercase, no punctuation) contains an archaic marker."""
    return any(m.group(0) not in NOT_ARCHAIC for m in ARCHAIC_PATTERN.finditer(text))


# --------------------------------------------------------------------------- #
# Linear models
# --------------------------------------------------------------------------- #
def fit_predict_tfidf_logreg(train: pd.DataFrame, val: pd.DataFrame, C: float = 10.0) -> np.ndarray:
    """L1: TF-IDF on word 1-2 grams + logistic regression."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(C=C, max_iter=3000).fit(vec.fit_transform(train["text"]), _y(train))
    return clf.predict_proba(vec.transform(val["text"]))[:, 1]


def fit_predict_char_svm(train: pd.DataFrame, val: pd.DataFrame, C: float = 0.5) -> np.ndarray:
    """L2: TF-IDF on character 2-5 grams (within words) + linear SVM.

    The SVM margin is squashed with a logistic curve so it reads as a score in
    [0, 1]; it is not a calibrated probability.
    """
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    svm = LinearSVC(C=C).fit(vec.fit_transform(train["text"]), _y(train))
    return 1 / (1 + np.exp(-2 * svm.decision_function(vec.transform(val["text"]))))


def fit_predict_nbsvm(train: pd.DataFrame, val: pd.DataFrame, alpha: float = 1.0, C: float = 4.0) -> np.ndarray:
    """L3: NB-SVM (Wang & Manning, 2012) on binary word 1-3 grams.

    Features are scaled by their naive-Bayes log-count ratio before a logistic
    regression, which works well for short-text classification.
    """
    vec = CountVectorizer(ngram_range=(1, 3), min_df=2, binary=True)
    X, y = vec.fit_transform(train["text"]), _y(train)
    p = alpha + X[y == 1].sum(axis=0)
    q = alpha + X[y == 0].sum(axis=0)
    r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
    clf = LogisticRegression(C=C, max_iter=2000).fit(X.multiply(r).tocsr(), y)
    return clf.predict_proba(vec.transform(val["text"]).multiply(r).tocsr())[:, 1]


# --------------------------------------------------------------------------- #
# Shortcut rules
# --------------------------------------------------------------------------- #
def predict_archaic_rule(train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
    """R1: KJV if the verse has an archaic marker, else WEB. Uses no training data."""
    return val["text"].map(has_archaic_marker).to_numpy(dtype=float)


def fit_predict_length(train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
    """R2: logistic regression on verse length (word count) alone."""
    n_words = lambda df: df["text"].str.split().str.len().to_frame("n")  # noqa: E731
    clf = LogisticRegression().fit(n_words(train), _y(train))
    return clf.predict_proba(n_words(val))[:, 1]


def predict_archaic_or_yahweh(train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
    """R3: R1, except that any verse containing "yahweh" (used only by WEB) is WEB."""
    yahweh = val["text"].str.contains(r"\byahweh\b").to_numpy()
    return np.where(yahweh, 0.0, predict_archaic_rule(train, val))


BASELINES: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]] = {
    "L1": fit_predict_tfidf_logreg,
    "L2": fit_predict_char_svm,
    "L3": fit_predict_nbsvm,
    "R1": predict_archaic_rule,
    "R2": fit_predict_length,
    "R3": predict_archaic_or_yahweh,
}
