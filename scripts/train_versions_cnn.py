"""Train one seven-version CNN configuration on all non-test data and save it for the app.

Writes ``versions_cnn.keras`` (takes strings) and ``metrics.json`` (class order,
settings and the cross-validation scores) to ``--out-dir``, and copies the
configuration's out-of-fold predictions there if the tuning run has them.
The test set is not loaded or scored. A network with a phrase path also gets ``phrases.txt`` and
``phrase_weights.npz``; its ``.keras`` file then ends before the softmax.

Usage:
    python scripts/train_versions_cnn.py --config-id ccbaf955 --out-dir models/versions_cnn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from bible_verse_classifier import config
from bible_verse_classifier.versions_cv import (
    VERSIONS, as_text_model, ceiling_all_rows, encode_texts, fit_network, load_version_pool, phrase_weights, predict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-id", required=True, help="configuration in the tuning run's results.csv")
    parser.add_argument("--tuning-dir", type=Path, default=config.PROJECT_ROOT / "outputs" / "versions_cnn")
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.MODELS_DIR / "versions_cnn")
    parser.add_argument("--seed", type=int, default=config.BEST_SEED)
    parser.add_argument("--threads", type=int, default=0, help="TensorFlow threads; 0 uses every core")
    args = parser.parse_args()

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    results = pd.read_csv(args.tuning_dir / "results.csv", dtype={"config": str})
    results = results[results["config"] == args.config_id]
    settings = json.loads(results["settings"].iloc[0])
    pool = load_version_pool(args.data_dir)
    model, vocab, info = fit_network(pool, VERSIONS, settings, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_model = as_text_model(model, vocab, settings)
    text_model.save(args.out_dir / "versions_cnn.keras")
    sample = pool["text"].iloc[::500].tolist()
    out = text_model.predict(tf.constant(sample), verbose=0)
    if model.phrases:  # rebuild the scores from the saved pieces, as the app does
        names, weights = phrase_weights(model, vocab)
        (args.out_dir / "phrases.txt").write_text("\n".join(names), encoding="utf-8")
        np.savez_compressed(args.out_dir / "phrase_weights.npz", coef=weights)
        index = {name: i for i, name in enumerate(names)}
        for row, text in zip(out, sample):
            words = text.split()[: config.SEQ_LENGTH]
            for n in range(1, settings["phrases"] + 1):
                for i in range(len(words) - n + 1):
                    j = index.get(" ".join(words[i : i + n]))
                    row += 0 if j is None else weights[j]
        out = np.exp(out - np.logaddexp.reduce(out, axis=1, keepdims=True))
    gap = np.abs(out - predict(model, encode_texts(sample, vocab), phrases=model.phrases)).max()

    scores = ["acc_unique", "acc_all", "any_match", "macro", "logloss"] + [f"recall_{v}" for v in VERSIONS]
    metrics = {
        "classes": list(VERSIONS),
        "model": "seven-version CNN",
        "config": args.config_id,
        "seed": args.seed,
        "settings": settings,
        "output": "scores (add phrase weights, then softmax)" if model.phrases else "probabilities",
        "training": info,
        "cv": {"folds": int(results["fold"].nunique()), "seeds": sorted(results["seed"].unique().tolist()),
               **results[scores].mean().round(4).to_dict()},
        "cv_best_possible_all_rows": round(ceiling_all_rows(pool), 4),
        "test_set": "not scored",
        "largest_difference_saved_vs_trained": float(gap),
        "tensorflow": tf.__version__,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for f in sorted((args.tuning_dir / "oof").glob(f"{args.config_id}_*.csv.gz")):
        (args.out_dir / f.name).write_bytes(f.read_bytes())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
