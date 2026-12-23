"""The app's NumPy runtime (app/models.py) must reproduce the models it replaces."""

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models import load_model  # noqa: E402
from textclean import clean  # noqa: E402

spec = importlib.util.spec_from_file_location("export_app_model", ROOT / "scripts" / "export_app_model.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)

TEXTS = [
    "and he said unto them thou shalt not",
    "he said to them you shall not",
    "the lord is my shepherd i shall not want",
    "yahweh is my shepherd i shall lack nothing",
    "and it came to pass that the people hath gone",
    "it happened that the people have gone",
] * 4
LABELS = ["KJV", "WEB"] * 12


def test_clean_matches_r_rules():
    assert clean('In the beginning God{After "God," a note.} created') == "in the beginning god created"
    assert clean("the Lord--that the wife's sin-offering; don't &gt;") == "the lord that the wifes sin offering dont"


def _finish(out: Path, spec: dict) -> None:
    spec.update(weights=export.WEIGHTS, vocab=export.VOCAB, display={"name": "test"})
    (out / "model.json").write_text(json.dumps(spec))


def test_nbsvm_export_matches_sklearn(tmp_path):
    train = pd.DataFrame({"text": TEXTS, "version": LABELS})
    args = Namespace(alpha=1.0, C=4.0, ngram_max=3, min_df=1)
    spec, original = export.export_nbsvm(args, train, tmp_path, {})
    _finish(tmp_path, spec)
    model = load_model(tmp_path)
    probe = TEXTS[:6] + ["thou art a new sentence", ""]
    np.testing.assert_allclose(model.p_kjv(probe), original(probe), atol=1e-6)


def _keras_model(kind: str):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(0)
    vec = layers.TextVectorization(max_tokens=50, output_sequence_length=12)
    vec.adapt(np.asarray(TEXTS))
    vocab = vec.vocabulary_size()
    if kind == "avg":
        net = keras.Sequential(
            [keras.Input(shape=(12,), dtype="int64"), layers.Embedding(vocab, 8), layers.GlobalAveragePooling1D(),
             layers.Dense(4, activation="relu"), layers.Dropout(0.4), layers.Dense(2, activation="softmax")]
        )
    else:
        inp = keras.Input(shape=(12,), dtype="int64")
        emb = layers.Embedding(vocab, 8)(inp)
        branches = [layers.GlobalMaxPooling1D()(layers.Conv1D(6, k, activation="relu", padding=p)(emb))
                    for k, p in ((2, "same"), (3, "same"), (5, "valid"))]
        x = layers.Concatenate()(branches + [layers.GlobalAveragePooling1D()(emb)])
        x = layers.Dense(4, activation="relu")(x)
        net = keras.Model(inp, layers.Dense(2, activation="softmax")(x))
    s = keras.Input(shape=(1,), dtype="string")
    return keras.Model(s, net(vec(s)))


@pytest.mark.parametrize("kind", ["avg", "cnn"])
def test_keras_export_matches_keras(tmp_path, kind):
    pytest.importorskip("tensorflow")
    path = tmp_path / "m.keras"
    _keras_model(kind).save(path)
    out = tmp_path / "out"
    out.mkdir()
    spec, original = export.export_keras(Namespace(model=path), None, out, {})
    _finish(out, spec)
    model = load_model(out)
    probe = TEXTS[:6] + ["unknown words only here", "and " * 20]
    np.testing.assert_allclose(model.p_kjv(probe), original(probe), atol=1e-5)


def test_explanation_points_the_right_way():
    model = load_model(ROOT / "app" / "model")
    ex = model.explain("And thou shalt say unto them")
    infl = dict(zip(ex.words, ex.influence))
    assert ex.label == "KJV"
    assert infl["thou"] > 0 and infl["unto"] > 0
    assert len(ex.p_kjv_without) == len(ex.words) == 6


def test_bundled_verse_table_matches_bundled_model():
    verses = pd.read_csv(ROOT / "app" / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
    spec = json.loads((ROOT / "app" / "model" / "model.json").read_text())
    if spec["test_sealed"]:
        assert verses.loc[verses["split"] == "test", ["p_kjv", "p_cv"]].isna().all().all()
    sample = verses[verses["split"] != "test"].sample(300, random_state=0)
    p = load_model(ROOT / "app" / "model").p_kjv([clean(t) for t in sample["display"]])
    assert np.abs(p - sample["p_kjv"].to_numpy()).max() < 1e-4
