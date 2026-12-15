"""Export the trained model and verse predictions for the Shiny app.

Reads ``models/bible_version_classifier.keras`` (written by
``scripts/train.py``), the cleaned splits in ``data/processed/`` and the raw
KJV/WEB text in ``data/raw/``, and writes:

* ``app/model/vocab.txt`` and ``app/model/weights.npz``: everything the
  NumPy-only predictor in ``app/predictor.py`` needs;
* ``app/data/verses.csv.gz``: one row per (verse, version) with the display
  text, the split it belongs to and the Keras model's P(KJV).

It checks that the NumPy predictor reproduces Keras before writing anything.

Usage:
    python scripts/export_app_assets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from bible_verse_classifier import config
from bible_verse_classifier.data import load_splits

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
from predictor import Predictor, clean  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=config.MODELS_DIR / "bible_version_classifier.keras")
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_DIR / "raw")
    parser.add_argument("--out-dir", type=Path, default=APP_DIR)
    args = parser.parse_args()

    end_to_end = keras.models.load_model(args.model)
    vectorizer = next(l for l in end_to_end.layers if isinstance(l, keras.layers.TextVectorization))
    model = next(l for l in end_to_end.layers if isinstance(l, keras.Model))
    metrics = json.loads((args.model.parent / "metrics.json").read_text())

    emb = model.get_layer("embedding").get_weights()[0]
    w1, b1 = model.get_layer("dense").get_weights()
    w2, b2 = model.get_layer("output").get_weights()

    model_dir = args.out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "vocab.txt").write_text("\n".join(vectorizer.get_vocabulary()), encoding="utf-8")
    np.savez_compressed(
        model_dir / "weights.npz",
        proj=(emb.astype(np.float64) @ w1.astype(np.float64)).astype(np.float32),
        b1=b1,
        w2=w2,
        b2=b2,
        seq_length=config.SEQ_LENGTH,
        classes=np.array(metrics["classes"]),
        test_accuracy=metrics["test_accuracy"],
    )

    # Keras predictions on exactly the text the model was trained/tested on.
    splits = load_splits(args.data_dir)
    df = pd.concat([d.assign(split=name) for name, d in splits.items()], ignore_index=True)
    kjv = metrics["classes"].index("KJV")
    df["p_kjv"] = model.predict(vectorizer(np.asarray(df["text"], dtype=str)), batch_size=1024, verbose=0)[:, kjv]

    # The NumPy predictor must agree with Keras.
    pred = Predictor(model_dir)
    ids = np.stack([pred.vectorize(t) for t in df["text"].str.lower().map(clean)])
    keras_ids = vectorizer(np.asarray(df["text"], dtype=str)).numpy()
    assert (ids == keras_ids).all(), "NumPy vectoriser disagrees with Keras"
    max_diff = np.abs(pred.proba(ids)[:, kjv] - df["p_kjv"]).max()
    assert max_diff < 1e-4, f"NumPy predictions differ from Keras by {max_diff}"
    print(f"NumPy predictor matches Keras (max |dP| = {max_diff:.2e})")

    # Display text: the raw verse with WEB footnotes removed.
    raw = pd.concat(
        [pd.read_csv(args.raw_dir / f"t_{v.lower()}.csv").assign(version=v) for v in ("KJV", "WEB")],
        ignore_index=True,
    ).rename(columns={"b": "book", "c": "chapter", "v": "verse", "t": "display"})
    raw["display"] = raw["display"].str.replace(r"\{[^}]*\}", "", regex=True).str.split().str.join(" ")
    raw_ids = np.stack([pred.vectorize(clean(t)) for t in raw["display"]])
    out = df[["id", "version", "split", "p_kjv"]].merge(raw, on=["id", "version"], how="left", validate="1:1")
    assert out["display"].notna().all()

    # Re-cleaning the raw text should give the model the same input as R did.
    raw_lookup = dict(zip(zip(raw["id"], raw["version"]), map(tuple, raw_ids)))
    agree = np.mean([raw_lookup[(i, v)] == tuple(x) for i, v, x in zip(df["id"], df["version"], ids)])
    print(f"Raw text re-cleaned in Python matches the R-cleaned model input for {agree:.2%} of verses")

    out["p_kjv"] = out["p_kjv"].round(4)
    out = out[["id", "book", "chapter", "verse", "version", "split", "p_kjv", "display"]].sort_values(["id", "version"])
    (args.out_dir / "data").mkdir(exist_ok=True)
    out.to_csv(args.out_dir / "data" / "verses.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    test = out[out["split"] == "test"]
    acc = ((test["p_kjv"] >= 0.5) == (test["version"] == "KJV")).mean()
    print(f"Wrote {len(out):,} verses; test accuracy {acc:.4f}")


if __name__ == "__main__":
    main()
