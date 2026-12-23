"""Does preserving capitalization help the classifier?

By default the R cleaning step lowercases all text and removes all
punctuation. Rendered with ``keep_case: true`` it writes a variant to
``data/processed_case/`` in which every sentence start is lowercased and only
a list of divine terms (God, LORD, Lord, Spirit, Most High, Hosts, ...) keeps
its capital mid-sentence. Run this script on that folder (``--data-dir
data/processed_case``) to compare a lowercasing vectorizer with a
case-preserving one on the same text. (The original version of the R script
also kept in-word apostrophes and hyphens, which the ``*_keep`` variants
test.) The 2 x 2 variants:

    lower_strip  lowercase, strip all punctuation (the default, used everywhere else)
    lower_keep   lowercase, keep in-word ' and -
    case_strip   keep case, strip all punctuation
    case_keep    keep case, keep in-word ' and -

Each (variant, seed) run trains ``config.BEST_PARAMS`` on the training split
only (8 epochs) and records validation accuracy, which is used for the
comparison, plus test accuracy for reference. Rows are appended to ``--out``
as they finish, and pairs already in the file are skipped, so the script can
be stopped and resumed or split across processes with ``--seeds``.

Usage:
    python scripts/case_experiment.py                      # 40 runs, about 45-60 min on a CPU
    python scripts/case_experiment.py --summary-only       # paired comparison of saved results
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers

from bible_verse_classifier import config
from bible_verse_classifier import train as T
from bible_verse_classifier.data import load_splits
from bible_verse_classifier.evaluate import predict_frame

# Keras' default punctuation pattern, and the same pattern without ' and -.
ALL_PUNCT = r'[!"#$%&()\*\+,-\./:;<=>?@\[\\\]^_`{|}~\']'
KEEP_APOS_HYPHEN = r'[!"#$%&()\*\+,\./:;<=>?@\[\\\]^_`{|}~]'

STANDARDIZERS = {
    "lower_strip": "lower_and_strip_punctuation",
    "lower_keep": lambda x: tf.strings.regex_replace(tf.strings.lower(x), KEEP_APOS_HYPHEN, ""),
    "case_strip": lambda x: tf.strings.regex_replace(x, ALL_PUNCT, ""),
    "case_keep": lambda x: tf.strings.regex_replace(x, KEEP_APOS_HYPHEN, ""),
}
SEEDS = [62095, 122197, 90165, 123456, 1, 2, 3, 4, 5, 6]
FIELDS = ["variant", "seed", "val_acc_best", "val_acc_final", "test_acc"]
DEFAULT_OUT = config.PROJECT_ROOT / "docs" / "results" / "case_experiment.csv"


def prepare(splits, standardize) -> T.Dataset:
    vec = layers.TextVectorization(
        max_tokens=config.MAX_TOKENS,
        output_mode="int",
        output_sequence_length=config.SEQ_LENGTH,
        standardize=standardize,
    )
    vec.adapt(np.asarray(splits["train"]["text"], dtype=str))
    ds = T.Dataset(splits=splits, vectorizer=vec, label_encoder=LabelEncoder().fit(splits["train"]["version"]))
    ds.encoded = {n: ds.encode_frame(df) for n, df in splits.items()}
    return ds


def summarize(path: Path) -> None:
    """Print means and the paired (same-seed) main effects of case and punctuation."""
    df = pd.read_csv(path)
    for metric in ["val_acc_best", "test_acc"]:
        w = df.pivot(index="seed", columns="variant", values=metric) * 100
        print(f"\n{metric} (%)\n" + w.agg(["mean", "std"]).round(2).to_string())
        pairs = {
            "keep case": [("case_strip", "lower_strip"), ("case_keep", "lower_keep")],
            "keep ' and -": [("lower_keep", "lower_strip"), ("case_keep", "case_strip")],
        }
        for name, cols in pairs.items():
            diffs = [w[a] - w[b] for a, b in cols if a in w and b in w]
            if not diffs:
                continue
            d = sum(diffs) / len(diffs)
            print(f"  {name:13s} {d.mean():+.2f} pts, better in {(d > 0).sum()}/{len(d)} seeds")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--variants", nargs="+", default=list(STANDARDIZERS), choices=list(STANDARDIZERS))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()

    if not a.summary_only:
        done = set()
        if a.out.exists():
            done = {(r["variant"], int(r["seed"])) for r in csv.DictReader(a.out.open())}
        todo = [(v, s) for s in a.seeds for v in a.variants if (v, s) not in done]
        splits = load_splits(a.data_dir) if todo else None
        cache: dict[str, T.Dataset] = {}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        for v, s in todo:
            if v not in cache:
                cache[v] = prepare(splits, STANDARDIZERS[v])
            ds = cache[v]
            t0 = time.time()
            model, hist = T.train_model(ds, seed=s)
            row = {
                "variant": v,
                "seed": s,
                "val_acc_best": round(max(hist.history["val_accuracy"]), 4),
                "val_acc_final": round(hist.history["val_accuracy"][-1], 4),
                "test_acc": round(float(predict_frame(model, ds, ds.splits["test"])["correct"].mean()), 4),
            }
            new = not a.out.exists()
            with a.out.open("a", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(row, f"({time.time() - t0:.0f}s)", flush=True)
    summarize(a.out)


if __name__ == "__main__":
    main()
