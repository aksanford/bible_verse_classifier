"""Train the final KJV-vs-WEB classifier and report test-set performance.

Fits the tuned configuration on train + validation, evaluates on the held-out
test split and saves the model (with its vectoriser baked in) to ``models/``.

Usage:
    python scripts/train.py --data-dir data/processed --epochs 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

from bible_verse_classifier import config
from bible_verse_classifier.data import load_splits
from bible_verse_classifier.evaluate import confusion, predict_frame, report
from bible_verse_classifier.train import prepare_dataset, train_final_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=config.FINAL_EPOCHS)
    parser.add_argument("--seed", type=int, default=config.BEST_SEED)
    args = parser.parse_args()

    ds = prepare_dataset(load_splits(args.data_dir))
    model, _ = train_final_model(ds, seed=args.seed, epochs=args.epochs)

    pred = predict_frame(model, ds, ds.splits["test"])
    accuracy = float(pred["correct"].mean())
    print(f"\nTest accuracy: {accuracy:.4f}\n")
    print(report(pred, ds.class_names))
    print(confusion(pred, ds.class_names))

    # Save an end-to-end model that accepts raw (cleaned) verse strings.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = tf.keras.Input(shape=(1,), dtype=tf.string)
    end_to_end = tf.keras.Model(inputs, model(ds.vectorizer(inputs)))
    end_to_end.save(args.out_dir / "bible_version_classifier.keras")
    (args.out_dir / "metrics.json").write_text(
        json.dumps({"test_accuracy": accuracy, "classes": ds.class_names, "epochs": args.epochs, "seed": args.seed}, indent=2)
    )
    print(f"\nSaved model to {args.out_dir}")


if __name__ == "__main__":
    main()
