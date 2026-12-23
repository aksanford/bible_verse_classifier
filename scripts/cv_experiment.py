"""Run cross-validation experiments on the train + validation folds written by R.

Each run is scored on every fold's validation part; the test set is never
touched (its ids are frozen with a checksum in the output folder). Results go
to ``<out>/results.csv``, one row per (run, fold, seed), and out-of-fold
predictions to ``<out>/oof/``. Rows already in ``results.csv`` are skipped, so
an interrupted run picks up where it stopped.

Runs (see docs/experiment_plan.md for the full plan):
    B0       original network and settings, fixed 8 epochs (seeded)
    B0ES     original network with early stopping (seeded; phase 1 reference)
    L1-L3    linear baselines (deterministic)
    L3tuned  phase 5: NB-SVM with the settings chosen by scripts/tune_nbsvm.py
    R1-R3    shortcut baselines (deterministic)
    I1full   phase 1: whole training vocabulary instead of the 10k cap
    I1min2   phase 1: whole vocabulary minus words seen once in training
    I2bigram phase 1: word bigrams added as tokens (fastText style)
    I3char   phase 1: character trigrams of every word added as tokens
    A1avgmax phase 3: average + max pooling concatenated
    A2cnn    phase 3: 1D CNN, kernels 2-4, global max pooling
    A3bigru  phase 3: bidirectional GRU(64)
    T1reg    phase 3: AdamW weight decay, SpatialDropout, label smoothing 0.05
    A2tuned  phase 5: CNN with the settings chosen by scripts/tune_cnn.py
    A2tunedP4, A2tunedP6  the tuned CNN with early-stopping patience 4 and 6

Every network after B0 uses early stopping on a grouped 10% of each training fold.

Usage:
    python scripts/cv_experiment.py --runs B0 L1 L2 L3 R1 R2 R3
    python scripts/cv_experiment.py --runs B0 --seeds 62095 122197 --folds 1 2
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.architectures import builder
from bible_verse_classifier.baselines import BASELINES, has_archaic_marker
from bible_verse_classifier.cv import add_char_trigrams, freeze_test_ids, iter_folds, load_cv_data, oof_frame, summarise

TUNED_CNN = {"embedding_dim": 128, "dense_units": 64, "dropout_rate": 0.4, "learning_rate": 0.0004260236639580928, "batch_size": 32, "epochs": 8}
NETWORK_RUNS = {
    "B0": {"early_stopping": False},
    "B0ES": {"early_stopping": True},
    "I1full": {"vectorizer_kwargs": {"max_tokens": None}},
    "I1min2": {"vectorizer_kwargs": {"max_tokens": None, "min_count": 2}},
    "I2bigram": {"vectorizer_kwargs": {"ngrams": 2, "max_tokens": 30_000, "seq_length": 200}},
    "I3char": {
        "text_transform": add_char_trigrams,
        "vectorizer_kwargs": {"standardize": None, "max_tokens": 30_000, "seq_length": 512},
    },
    # Phase 3 keeps the phase 1 reference input (10k words): no input variant
    # beat B0ES by more than the fold-to-fold noise.
    "A1avgmax": {"build": builder("A1")},
    "A2cnn": {"build": builder("A2")},
    "A3bigru": {"build": builder("A3")},
    "T1reg": {"build": builder("T1")},
    # Phase 5: best Optuna trial (28) after confirmation with a second seed; see docs/results/cv/phase5_*.
    "A2tuned": {"params": TUNED_CNN, "build": builder("A2", TUNED_CNN, filters=256, kernels=(3, 5))},
    "A2tunedP4": {"params": TUNED_CNN, "build": builder("A2", TUNED_CNN, filters=256, kernels=(3, 5)), "patience": 4},
    "A2tunedP6": {"params": TUNED_CNN, "build": builder("A2", TUNED_CNN, filters=256, kernels=(3, 5)), "patience": 6},
}
FIELDS = ["run", "fold", "seed", "val_acc", "undecided_acc", "n_val", "epochs_run", "best_epoch", "seconds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "cv")
    parser.add_argument("--runs", nargs="+", default=["B0", "L1", "L2", "L3", "R1", "R2", "R3"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[62095, 122197], help="seeds for network runs")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="only these folds (default: all)")
    args = parser.parse_args()

    unknown = set(args.runs) - set(NETWORK_RUNS) - set(BASELINES)
    if unknown:
        parser.error(f"unknown runs: {sorted(unknown)}")

    pool, test = load_cv_data(args.data_dir)
    digest = freeze_test_ids(test, args.out)
    print(f"test set: {test['id'].nunique()} verses, sha256 {digest[:12]}")
    pool["undecided"] = ~pool["text"].map(has_archaic_marker)
    (args.out / "oof").mkdir(parents=True, exist_ok=True)

    results_path = args.out / "results.csv"
    done = set()
    if results_path.exists():
        prev = pd.read_csv(results_path)
        done = set(zip(prev["run"], prev["fold"], prev["seed"]))

    for fold, train_part, val_part in iter_folds(pool):
        if args.folds and fold not in args.folds:
            continue
        for run in args.runs:
            seeds = args.seeds if run in NETWORK_RUNS else [-1]
            for seed in seeds:
                if (run, fold, seed) in done:
                    continue
                t0 = time.time()
                info = {"epochs_run": "", "best_epoch": ""}
                if run in NETWORK_RUNS:
                    from bible_verse_classifier.cv import run_keras_fold

                    p_kjv, info = run_keras_fold(train_part, val_part, seed=seed, **NETWORK_RUNS[run])
                else:
                    p_kjv = BASELINES[run](train_part, val_part)
                oof = oof_frame(val_part, p_kjv, run, fold, seed)
                oof.to_csv(args.out / "oof" / f"{run}_seed{seed}_fold{fold}.csv.gz", index=False)
                correct = (oof["pred"] == oof["version"]).to_numpy()
                undecided = val_part["undecided"].to_numpy()
                row = {
                    "run": run,
                    "fold": fold,
                    "seed": seed,
                    "val_acc": correct.mean(),
                    "undecided_acc": correct[undecided].mean(),
                    "n_val": len(val_part),
                    "epochs_run": info["epochs_run"],
                    "best_epoch": info["best_epoch"],
                    "seconds": round(time.time() - t0, 1),
                }
                new_file = not results_path.exists()
                with results_path.open("a", newline="") as fh:
                    writer = csv.DictWriter(fh, FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
                print(f"{run:>4} fold {fold} seed {seed:>6}: val_acc {row['val_acc']:.4f} ({row['seconds']}s)", flush=True)

    print(summarise(pd.read_csv(results_path)).round(4).to_string())


if __name__ == "__main__":
    main()
