"""Export a model, plus the verse table, for the Shiny app in ``app/``.

The app runs in the browser (Shinylive), so it can't use scikit-learn or
TensorFlow. This script writes the model in the app's own format
(``app/model/model.json`` + weights + vocabulary, read by ``app/models.py``),
checks that the app's NumPy runtime reproduces the original model on every
verse, and writes ``app/data/verses.csv.gz`` with each verse's display text
and held-out probabilities for every version (``p_<version>``). It ends with
``scripts/build_explore_data.py``, which works out the numbers of the Explore tab.

While the test set is sealed (the default), test verses are listed with their
text only: nothing is scored on them. Pass ``--unseal-test`` only once the
final model has been evaluated. For train/validation verses the table also
holds held-out predictions from 5-fold cross-validation: fitted
here for NB-SVM, or read from the CV experiment's out-of-fold file (``--oof``)
for a Keras model.

The versions come from the model: ``--versions`` for NB-SVM (fitted here), and
``classes`` in the ``metrics.json`` next to a Keras model, in the order of the
network's outputs. A phrase table next to the Keras model (``phrases.txt`` and
``phrase_weights.npz``) is added to its logits. KJV + WEB use the original split files; any other set uses
``all_versions.csv``. Each version needs an entry in ``app/versions.json``.

Usage:
    # NB-SVM (linear model on word n-grams), fitted here on train + validation
    python scripts/export_app_model.py nbsvm --alpha 1 --C 4 --ngram-max 3 \\
        --metric "5-fold cross-validated accuracy" 0.9363

    # A Keras model saved by scripts/train_final_cnn.py or scripts/train.py (any
    # end-to-end model whose first layer is TextVectorization), here the final CNN
    python scripts/export_app_model.py --name "CNN" --status final --unseal-test \\
        --metric "test accuracy" 0.9381 --metric "5-fold cross-validated accuracy" 0.9338 \\
        keras models/final_cnn/final_cnn.keras --oof docs/results/cv/oof/cnn_28_*.csv.gz

    # A stand-in for a model of four versions, to look at locally
    python scripts/export_app_model.py --out-dir outputs/preview nbsvm --versions KJV WEB ASV BBE
    APP_BUNDLE=outputs/preview shiny run app/app.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.cv import iter_folds, load_folds, cv_pool
from bible_verse_classifier.data import load_splits, load_version_splits

APP_DIR = config.PROJECT_ROOT / "app"
sys.path[:0] = [str(APP_DIR), str(Path(__file__).resolve().parent)]
from build_explore_data import build as build_explore_data  # noqa: E402
from explore import DATA_FILE  # noqa: E402
from models import load_model  # noqa: E402
from textclean import clean, strip_markup  # noqa: E402
from versions import load_versions, select  # noqa: E402

WEIGHTS, VOCAB, PHRASES = "weights.npz", "vocab.txt", "phrases.txt"


# --------------------------------------------------------------------------- #
# Model exporters: each writes model.json/weights/vocab and returns a function
# giving the *original* model's (texts, classes) probabilities, for the check.
# --------------------------------------------------------------------------- #
def fit_nbsvm(train: pd.DataFrame, versions: list[str], alpha: float, C: float, ngram_max: int, min_df: int):
    """NB-SVM as in ``baselines.fit_predict_nbsvm``, for two or more versions.

    Two versions need one classifier (first version vs. second). With more,
    there is one classifier per version against all the others, each with its
    own log-count ratios. Returns (vectorizer, coef, intercept, predict), with
    one column of ``coef`` per classifier, on the unscaled binary features.
    Wording that occurs in more than one version is left out of the training data.
    """
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    train = train[train.groupby("text")["version"].transform("nunique") == 1]
    vec = CountVectorizer(ngram_range=(1, ngram_max), min_df=min_df, binary=True)
    X = vec.fit_transform(train["text"])
    fitted = []
    for version in versions[:1] if len(versions) == 2 else versions:
        y = (train["version"] == version).to_numpy(dtype=int)
        p = alpha + X[y == 1].sum(axis=0)
        q = alpha + X[y == 0].sum(axis=0)
        r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
        fitted.append((r, LogisticRegression(C=C, max_iter=3000).fit(X.multiply(r).tocsr(), y)))

    def predict(texts) -> np.ndarray:
        X = vec.transform(texts)
        p = np.column_stack([clf.predict_proba(X.multiply(r).tocsr())[:, 1] for r, clf in fitted])
        return np.hstack([p, 1 - p]) if len(versions) == 2 else p / p.sum(axis=1, keepdims=True)

    # Binary features scaled by r and then weighted by coef == binary features weighted by r * coef.
    coef = np.column_stack([clf.coef_.ravel() * r for r, clf in fitted])
    return vec, coef, np.array([clf.intercept_[0] for _, clf in fitted]), predict


def export_nbsvm(args, train: pd.DataFrame, out: Path, display: dict):
    settings = dict(alpha=args.alpha, C=args.C, ngram_max=args.ngram_max, min_df=args.min_df)
    vec, coef, intercept, predict = fit_nbsvm(train, args.versions, **settings)
    vocab = vec.get_feature_names_out()
    spec = {
        "type": "linear_ngram",
        "classes": args.versions,
        "link": "sigmoid" if len(args.versions) == 2 else "ovr",
        "features": {
            "token_pattern": vec.token_pattern,
            "lowercase": True,
            "ngram_range": [1, args.ngram_max],
            "binary": True,
        },
        "score_scale": 1.0,
        "settings": settings,
    }
    np.savez_compressed(out / WEIGHTS, coef=coef.astype(np.float32), intercept=intercept)
    (out / VOCAB).write_text("\n".join(vocab), encoding="utf-8")
    display.setdefault("name", "NB-SVM")
    display.setdefault(
        "summary",
        f"A linear model on word 1–{args.ngram_max}-grams. Each n-gram is weighted by how much more often it "
        "appears in one translation than in the rest (its naive-Bayes log-count ratio), then a logistic "
        "regression combines them.",
    )
    return spec, predict


def _keras_layers(model) -> list[dict]:
    """Flatten a Sequential or functional Keras model into layers with named inputs."""
    from tensorflow import keras

    if isinstance(model, keras.Sequential):
        layers, prev = [], None
        for layer in model.layers:
            layers.append({"layer": layer, "inbound": [prev] if prev else ["input"]})
            prev = layer.name
        return [{"layer": None, "name": "input", "inbound": []}] + layers

    def history(obj, found):
        if isinstance(obj, dict):
            if "keras_history" in obj.get("config", {}):
                found.append(obj["config"]["keras_history"][0])
            for v in obj.values():
                history(v, found)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                history(v, found)
        return found

    cfg = {c["name"]: c for c in model.get_config()["layers"]}
    return [{"layer": model.get_layer(n), "inbound": history(c.get("inbound_nodes", []), [])} for n, c in cfg.items()]


def keras_classes(model_path: Path) -> list[str]:
    """The versions a saved network predicts, in output order, from the metrics.json next to it."""
    metrics = Path(model_path).parent / "metrics.json"  # written by scripts/train.py and train_final_cnn.py
    return json.loads(metrics.read_text())["classes"] if metrics.exists() else ["KJV", "WEB"]


def load_phrases(model_dir: Path, n_classes: int) -> tuple[list[str], np.ndarray] | None:
    """The phrase table saved next to a network, if it has one: phrases.txt and phrase_weights.npz (``coef``)."""
    if not (model_dir / "phrases.txt").exists():
        return None
    phrases = (model_dir / "phrases.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    with np.load(model_dir / "phrase_weights.npz") as npz:
        coef = npz["coef"]
    if coef.shape != (len(phrases), n_classes) or len(set(phrases)) < len(phrases):
        raise SystemExit(f"phrase_weights.npz is {coef.shape} for {len(phrases)} phrases ({len(set(phrases))} different) "
                         f"and {n_classes} classes")
    return phrases, coef


def export_keras(args, train: pd.DataFrame, out: Path, display: dict):
    from tensorflow import keras

    full = keras.models.load_model(args.model, compile=False)
    vectorizer = next(l for l in full.layers if isinstance(l, keras.layers.TextVectorization))
    net = next(l for l in full.layers if isinstance(l, keras.Model))
    vcfg = vectorizer.get_config()
    if vcfg.get("ngrams") or vcfg.get("output_mode") != "int":
        raise SystemExit("Only word-level TextVectorization (output_mode='int', no ngrams) is supported")

    layers, weights = [], {}
    for item in _keras_layers(net):
        layer = item["layer"]
        if layer is None:
            layers.append({"name": "input", "class_name": "InputLayer", "config": {}, "inbound": []})
            continue
        lc = layer.get_config()
        if lc.get("mask_zero"):
            raise SystemExit(f"Layer {layer.name}: masked embeddings (RNNs) are not supported by the app runtime")
        layers.append(
            {
                "name": layer.name,
                "class_name": layer.__class__.__name__,
                "config": {k: lc[k] for k in ("activation", "padding", "use_bias", "axis") if k in lc},
                "inbound": item["inbound"],
            }
        )
        for i, w in enumerate(layer.get_weights()):
            weights[f"{layer.name}/{i}"] = w.astype(np.float32)

    classes = keras_classes(args.model)
    if net.output_shape[-1] != len(classes):
        raise SystemExit(f"The network has {net.output_shape[-1]} outputs but metrics.json lists classes {classes}")
    spec = {"type": "keras_graph", "seq_length": vcfg["output_sequence_length"], "classes": classes, "layers": layers}
    table = load_phrases(Path(args.model).parent, len(classes))
    linear = layers[-1]["config"].get("activation") == "linear"
    if table and not linear:
        raise SystemExit("A network with a phrase table must output logits (a linear last layer)")
    if table:
        spec["phrases"] = PHRASES
        weights["phrases"] = table[1].astype(np.float32)
        (out / PHRASES).write_text("\n".join(table[0]), encoding="utf-8")
    if args.half_precision:
        weights = {k: w.astype(np.float16) for k, w in weights.items()}
    np.savez_compressed(out / WEIGHTS, **weights)
    (out / VOCAB).write_text("\n".join(vectorizer.get_vocabulary()), encoding="utf-8")
    display.setdefault("name", "Neural network")
    display.setdefault("summary", "A neural network trained on the words of each verse.")

    def predict(texts) -> np.ndarray:
        p = net.predict(vectorizer(np.asarray(texts, dtype=str)), batch_size=1024, verbose=0).astype(np.float64)
        if not linear:
            return p
        if table:
            from sklearn.feature_extraction.text import CountVectorizer

            ns = [phrase.count(" ") + 1 for phrase in table[0]]
            count = CountVectorizer(vocabulary=table[0], ngram_range=(min(ns), max(ns)), token_pattern=r"\S+")
            p += count.transform(" ".join(t.split()[: spec["seq_length"]]) for t in texts) @ table[1]
        return np.exp(p - np.logaddexp.reduce(p, axis=1, keepdims=True))

    return spec, predict


# --------------------------------------------------------------------------- #
# Marks in the raw files that are not part of the verse, beyond what strip_markup removes.
RAW_MARKUP = {
    "BBE": r"<[^>]*>|&lt;.*?&gt;|\*\*\*|\[\]",
    "DBY": r"[*+\[\]]|[^\x00-\x7F]",
    "WBT": r"\\[\d:]+\\",
}


def raw_file(raw_dir: Path, version: str) -> Path:
    """The raw CSV, preferring the undamaged copies of DBY and YLT (see the README)."""
    name = f"t_{version.lower()}.csv"
    intact = raw_dir / "bible_databases-master" / name
    return intact if intact.exists() else raw_dir / name


def _pieces(text: str) -> list[tuple[str, int, int]]:
    """``(cleaned word, start, end)`` for every word of a display text."""
    found = ((clean(m.group()), m.start(), m.end()) for m in re.finditer(r"(?:(?!--|\u2014)[^\s-])+", text))
    return [piece for piece in found if piece[0]]


def display_texts(raw_dir: Path, verses: pd.DataFrame) -> pd.Series:
    """The original wording, with capitals and punctuation, for each cleaned verse.

    R moves some verses to other ids and drops Psalm titles, so where the raw
    verse with the same id doesn't clean to R's text, that text is looked up
    word by word in the rest of the book, nearest chapter first. Verses not
    found there keep R's lowercase text.
    """
    display = pd.Series(index=verses.index, dtype=object)
    for version, rows in verses.groupby("version"):
        raw = pd.read_csv(raw_file(raw_dir, version), header=0, names=["id", "b", "c", "v", "t"], keep_default_na=False)
        raw["id"] = raw["id"].astype(int)
        marks = re.compile(RAW_MARKUP.get(version, r"(?!)"))
        raw["t"] = raw["t"].map(lambda t: strip_markup(marks.sub("", t)))
        by_id = dict(zip(raw["id"], raw["t"]))
        chapters = {k: " ".join(g["t"]) for k, g in raw.sort_values("id").groupby(raw["id"] // 1000)}
        pieces: dict[int, list] = {}
        moved = missing = 0
        for idx, vid, text in zip(rows.index, rows["id"], rows["text"]):
            if clean(by_id.get(vid, "")) == text:
                display[idx] = by_id[vid]
                continue
            words, chapter = text.split(), vid // 1000
            same_book = [c for c in chapters if c // 1000 == chapter // 1000]
            for c in sorted(same_book, key=lambda c: abs(c - chapter)):  # nearest chapter first
                if c not in pieces:
                    pieces[c] = _pieces(chapters[c])
                ps = pieces[c]
                hit = next((i for i in range(len(ps) - len(words) + 1)
                            if ps[i][0] == words[0] and [w for w, *_ in ps[i : i + len(words)]] == words), None)
                if hit is not None:
                    display[idx] = chapters[c][ps[hit][1] : ps[hit + len(words) - 1][2]]
                    moved += 1
                    break
            else:
                display[idx] = text
                missing += 1
        print(f"{version}: {len(rows):,} verses, {moved} found under another id or without their title, "
              f"{missing} shown in cleaned form")
    return display


def held_out_predictions(args, versions: list[str], splits) -> pd.DataFrame | None:
    """``id, version, fold, p_<version>...`` for the train/val verses, or None if unavailable."""
    cols = [f"p_{v}" for v in versions]
    if args.kind == "nbsvm":
        if "fold" in splits["train"]:
            pool = pd.concat([splits["train"], splits["val"]], ignore_index=True)
        else:
            pool = cv_pool(splits, load_folds(args.data_dir))
        parts = []
        for k, train_part, val_part in iter_folds(pool):
            *_, predict = fit_nbsvm(train_part, versions, args.alpha, args.C, args.ngram_max, args.min_df)
            p = pd.DataFrame(predict(list(val_part["text"])), columns=cols)
            parts.append(pd.concat([val_part[["id", "version"]].assign(fold=k), p], axis=1))
        return pd.concat(parts, ignore_index=True)
    if args.oof is None:
        return None
    oof = pd.concat([pd.read_csv(f) for f in args.oof], ignore_index=True)
    if args.oof_run:
        oof = oof[oof["run"] == args.oof_run]
    if len(versions) == 2 and f"p_{versions[1]}" not in oof:  # two-version files only hold P(first version)
        oof[f"p_{versions[1]}"] = 1 - oof[f"p_{versions[0]}"]
    return oof.groupby(["id", "version"], as_index=False).agg(
        fold=("fold", "first"), **{c: (c, "mean") for c in cols}
    )


def same_wording(verses: pd.DataFrame) -> pd.Series:
    """Per row, the other versions with exactly the same cleaned text for that verse ("ASV WBT"), or ""."""
    codes = verses.groupby(["id", "text"])["version"].transform(" ".join)
    return pd.Series([" ".join(c for c in cs.split() if c != v) for cs, v in zip(codes, verses["version"])], index=verses.index)


def accuracy(table: pd.DataFrame, versions: list[str]) -> pd.Series:
    """Per row: is the most likely version the true one?"""
    guess = table[[f"p_{v}" for v in versions]].to_numpy(dtype=float).argmax(axis=1)
    return pd.Series(np.asarray(versions)[guess] == table["version"].to_numpy(), index=table.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_DIR / "raw")
    parser.add_argument("--out-dir", type=Path, default=APP_DIR)
    parser.add_argument("--name", help="model name shown in the app")
    parser.add_argument("--summary", help="one-paragraph description shown in the app")
    parser.add_argument("--metric", nargs=2, action="append", metavar=("LABEL", "VALUE"),
                        help='repeatable, e.g. --metric "test accuracy" 0.938; the first is shown in the header')
    parser.add_argument("--status", choices=["preview", "candidate", "final"], default="preview",
                        help="preview: a stand-in; candidate: tuned, but not the chosen model yet")
    parser.add_argument("--unseal-test", action="store_true", help="include test verses (only after the final evaluation)")
    sub = parser.add_subparsers(dest="kind", required=True)
    nb = sub.add_parser("nbsvm", help="fit NB-SVM on train + validation and export it")
    nb.add_argument("--versions", nargs="+", default=["KJV", "WEB"], help="two or more version codes")
    nb.add_argument("--alpha", type=float, default=1.0)
    nb.add_argument("--C", type=float, default=4.0)
    nb.add_argument("--ngram-max", type=int, default=3)
    nb.add_argument("--min-df", type=int, default=2)
    ke = sub.add_parser("keras", help="export a saved end-to-end Keras model")
    ke.add_argument("model", type=Path)
    ke.add_argument("--oof", type=Path, nargs="+", help="out-of-fold prediction files from the CV experiment (cv.oof_frame format); several seeds are averaged; models of 3+ versions need a p_<version> column for each")
    ke.add_argument("--half-precision", action="store_true",
                    help="store the weights as 16-bit floats: half the download, probabilities within 0.001")
    ke.add_argument("--oof-run", help="keep only this run from --oof")
    args = parser.parse_args()

    versions = args.versions if args.kind == "nbsvm" else keras_classes(args.model)
    if len(set(versions)) < 2 or len(set(versions)) < len(versions):
        parser.error("give at least two different versions")
    select(load_versions(), versions)  # fails early if the app has no entry for one of them
    if set(versions) == {"KJV", "WEB"}:
        splits = load_splits(args.data_dir)
    else:
        splits = load_version_splits(versions, args.data_dir)
    fit_on = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    # Test verses are listed (so every verse can be looked up) but not scored while the test set is sealed.
    verses = pd.concat([splits[s].assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
    scored = (verses["split"] != "test") | args.unseal_test

    model_dir = args.out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.iterdir():
        old.unlink()
    display = {k: v for k, v in {"name": args.name, "summary": args.summary}.items() if v}
    spec, original = (export_nbsvm if args.kind == "nbsvm" else export_keras)(args, fit_on, model_dir, display)
    spec.update(
        weights=WEIGHTS,
        vocab=VOCAB,
        display=display | {"status": args.status, "trained_on": "training + validation verses"},
        metrics=[{"label": label, "value": float(value)} for label, value in (args.metric or [])],
        test_sealed=not args.unseal_test,
    )
    (model_dir / "model.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # 1. Python cleaning of the display text == R's cleaned text, for every verse shown.
    verses["display"] = display_texts(args.raw_dir, verses)
    mismatch = verses["display"].map(clean) != verses["text"]
    assert not mismatch.any(), f"{mismatch.sum()} verses clean differently in Python, e.g.\n{verses[mismatch].head()}"
    print(f"Python cleaning matches R on all {len(verses):,} verses")

    # 2. The app runtime == the original model.
    app_model = load_model(model_dir)
    p_app = app_model.probs(list(verses.loc[scored, "text"]))
    diff = np.abs(p_app - original(list(verses.loc[scored, "text"]))).max()
    assert diff < (1e-3 if getattr(args, "half_precision", False) else 1e-4), f"app runtime differs from the original model by {diff}"
    print(f"App runtime matches the original model (max |dP| = {diff:.1e})")
    p_cols = [f"p_{v}" for v in versions]
    own = verses.loc[scored, ["split", "version"]].join(pd.DataFrame(p_app, columns=p_cols, index=verses.index[scored]))
    fit = own[own["split"] != "test"]
    print(f"Accuracy on the verses it was trained on: {accuracy(fit, versions).mean():.4f}")

    # 3. Held-out predictions: for each train/val verse, the probabilities from
    #    the cross-validation model that did not see it.
    verses["same_as"] = same_wording(verses)
    verses = verses.drop(columns="fold", errors="ignore")
    oof = held_out_predictions(args, versions, splits)
    if oof is not None:
        verses = verses.merge(oof, on=["id", "version"], how="left", validate="1:1")
        pool = verses[verses[p_cols[0]].notna()]
        ok = accuracy(pool, versions)
        fold_acc = ok.groupby(pool["fold"]).mean()
        print(f"Held-out (5-fold CV) accuracy: {fold_acc.mean():.4f} (folds {', '.join(f'{a:.4f}' for a in fold_acc)}); "
              f"{ok[pool['same_as'] == ''].mean():.4f} without wording shared between versions")
        if not args.metric:
            unique = float(ok[pool["same_as"] == ""].mean())
            spec["metrics"] = [{"label": "5-fold cross-validated accuracy", "value": float(fold_acc.mean())}]
            if len(versions) > 2:
                spec["metrics"].insert(0, {"label": "cross-validated accuracy on verses with unique wording", "value": unique})
                spec["metrics"][1]["label"] = "on all verses"
            (model_dir / "model.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    else:
        verses[p_cols + ["fold"]] = np.nan

    # 4. Test verses, once the test set is open: the final model never saw them.
    if args.unseal_test:
        test = own[own["split"] == "test"]
        verses.loc[test.index, p_cols] = test[p_cols]
        print(f"Test accuracy of the exported model: {accuracy(test, versions).mean():.4f}")
    verses[p_cols] = verses[p_cols].astype(float).round(4)
    table = verses[
        ["id", "book", "chapter", "verse", "version", "split", "fold", *p_cols, "same_as", "display"]
    ].sort_values(["id", "version"])
    table["fold"] = table["fold"].astype("Int64")
    (args.out_dir / "data").mkdir(exist_ok=True)
    table.to_csv(args.out_dir / "data" / "verses.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {len(table):,} verses" + ("" if args.unseal_test else " (test verses listed without predictions)"))

    # 5. The slower numbers of the Explore tab. The tab needs held-out predictions, so it is left out without them.
    if oof is not None:
        build_explore_data(args.out_dir)
    else:
        (args.out_dir / "data" / DATA_FILE).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
