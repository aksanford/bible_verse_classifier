"""Train the final model (the tuned CNN) on all non-test data and score it once on the test set.

The recipe is the one cross-validation scored (phase 5, trial 28: 93.38 % over
5 folds x 2 seeds), applied to the whole train + validation pool instead of
four-fifths of it:

* vocabulary: the 10,000 most frequent words of the pool, 100 tokens per verse;
* network: embedding 128 -> parallel Conv1D (256 filters, kernels 3 and 5,
  ReLU, "same" padding), each global-max-pooled -> concatenate -> Dense 64
  ReLU -> dropout 0.4 -> softmax over KJV/WEB;
* Adam, learning rate 4.26e-4, batch size 32;
* early stopping exactly as in every CV run: a grouped 10 % of the pool is held
  out, training stops when its loss has not improved for 2 epochs, and the
  best weights are restored;
* seed 62095.

The test set is used once, after training, and only for this model. The
script writes the end-to-end model (string input) and ``metrics.json`` to
``--out-dir`` and the test result to ``docs/results/final_cnn_test.json``.

Usage:
    python scripts/train_final_cnn.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from bible_verse_classifier import config
from bible_verse_classifier.architectures import builder
from bible_verse_classifier.cv import fit_keras, load_cv_data

SEED = 62095
PARAMS = {
    "embedding_dim": 128,
    "dense_units": 64,
    "dropout_rate": 0.4,
    "learning_rate": 0.0004260236639580928,
    "batch_size": 32,
    "epochs": config.BEST_PARAMS["epochs"],  # unused with early stopping
}
FILTERS, KERNELS = 256, (3, 5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.MODELS_DIR / "final_cnn")
    parser.add_argument("--result", type=Path, default=config.PROJECT_ROOT / "docs" / "results" / "final_cnn_test.json")
    args = parser.parse_args()

    pool, test = load_cv_data(args.data_dir)
    t0 = time.time()
    model, ds, info = fit_keras(
        pool,
        {"test": test},
        params=PARAMS,
        seed=SEED,
        build=builder("A2", PARAMS, filters=FILTERS, kernels=KERNELS),
    )
    seconds = time.time() - t0

    # Save before looking at the test set, so the scored model is exactly the saved one.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = tf.keras.Input(shape=(1,), dtype=tf.string)
    tf.keras.Model(inputs, model(ds.vectorizer(inputs))).save(args.out_dir / "final_cnn.keras")

    # The single look at the test set.
    kjv = ds.class_names.index("KJV")
    p_kjv = model.predict(ds.encoded["test"].X, verbose=0)[:, kjv]
    truth = (test["version"] == "KJV").to_numpy()
    pred = p_kjv > 0.5
    result = {
        "model": "tuned CNN (phase 5 trial 28)",
        "seed": SEED,
        "params": PARAMS | {"filters": FILTERS, "kernels": list(KERNELS), "max_tokens": config.MAX_TOKENS},
        "trained_on": f"train + validation pool ({len(pool):,} rows; {info['n_fit']:,} fitted, rest held out for early stopping)",
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "train_seconds": round(seconds),
        "test_rows": int(len(test)),
        "test_accuracy": float((pred == truth).mean()),
        "kjv_recall": float(pred[truth].mean()),
        "web_recall": float((~pred[~truth]).mean()),
        "tensorflow": tf.__version__,
    }
    print(json.dumps(result, indent=2))

    (args.out_dir / "metrics.json").write_text(json.dumps({"classes": ds.class_names, **result}, indent=2))
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    np.savetxt(args.out_dir / "test_p_kjv.txt", p_kjv, fmt="%.6f")


if __name__ == "__main__":
    main()
