"""The app's NumPy runtime (app/models.py) must reproduce the models it replaces, for any number of versions."""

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
from versions import join_words, load_versions, select  # noqa: E402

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
SEQ = 40  # long enough for the runtime to cut padding
PROBE = TEXTS[:6] + ["thou art a new sentence", ""]


def test_clean_matches_r_rules():
    assert clean('In the beginning God{After "God," a note.} created') == "in the beginning god created"
    assert clean("the Lord--that the wife's sin-offering; don't &gt;") == "the lord that the wifes sin offering dont"


def _finish(out: Path, spec: dict) -> None:
    spec.update(weights=export.WEIGHTS, vocab=export.VOCAB, display={"name": "test", "status": "preview"})
    (out / "model.json").write_text(json.dumps(spec))


@pytest.mark.parametrize("versions", [["KJV", "WEB"], ["KJV", "WEB", "ASV"]])
def test_nbsvm_export_matches_sklearn(tmp_path, versions):
    train = pd.DataFrame({"text": TEXTS, "version": (versions * 12)[:24]})
    args = Namespace(alpha=1.0, C=4.0, ngram_max=3, min_df=1, versions=versions)
    spec, original = export.export_nbsvm(args, train, tmp_path, {})
    _finish(tmp_path, spec)
    model = load_model(tmp_path)
    p = model.probs(PROBE)
    np.testing.assert_allclose(p, original(PROBE), atol=1e-6)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p.shape == (len(PROBE), len(versions))


def _keras_model(kind: str, n_classes: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(0)
    vec = layers.TextVectorization(max_tokens=50, output_sequence_length=SEQ)
    vec.adapt(np.asarray(TEXTS))
    vocab = vec.vocabulary_size()
    if kind == "avg":
        net = keras.Sequential(
            [keras.Input(shape=(SEQ,), dtype="int64"), layers.Embedding(vocab, 8), layers.GlobalAveragePooling1D(),
             layers.Dense(4, activation="relu"), layers.Dropout(0.4), layers.Dense(n_classes, activation="softmax")]
        )
    else:
        inp = keras.Input(shape=(SEQ,), dtype="int64")
        emb = layers.Embedding(vocab, 8)(inp)
        branches = [layers.GlobalMaxPooling1D()(layers.Conv1D(6, k, activation="relu", padding=p)(emb))
                    for k, p in ((2, "same"), (3, "same"), (5, "valid"))]
        x = layers.Concatenate()(branches + [layers.GlobalAveragePooling1D()(emb)])
        x = layers.Dense(4, activation="relu")(x)
        net = keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x))
    s = keras.Input(shape=(1,), dtype="string")
    return keras.Model(s, net(vec(s)))


@pytest.mark.parametrize("versions", [["KJV", "WEB"], ["WEB", "BBE", "KJV", "YLT"]])
@pytest.mark.parametrize("kind", ["avg", "cnn"])
def test_keras_export_matches_keras(tmp_path, kind, versions):
    pytest.importorskip("tensorflow")
    path = tmp_path / "m.keras"
    _keras_model(kind, len(versions)).save(path)
    (tmp_path / "metrics.json").write_text(json.dumps({"classes": versions}))
    out = tmp_path / "out"
    out.mkdir()
    spec, original = export.export_keras(Namespace(model=path, half_precision=False), None, out, {})
    _finish(out, spec)
    model = load_model(out)
    probe = TEXTS[:6] + ["unknown words only here", "and " * 60, "thou"]
    np.testing.assert_allclose(model.probs(probe), original(probe), atol=1e-5)
    np.testing.assert_allclose(model.probs(["thou shalt"]), original(["thou shalt"]), atol=1e-5)  # most padding cut
    assert model.classes == versions


def test_network_with_phrase_table_matches_keras(tmp_path):
    keras = pytest.importorskip("tensorflow").keras
    versions = ["KJV", "WEB", "ASV"]
    full = _keras_model("cnn", 3)
    next(l for l in full.layers if isinstance(l, keras.Model)).layers[-1].activation = keras.activations.linear
    full.save(tmp_path / "m.keras")
    (tmp_path / "metrics.json").write_text(json.dumps({"classes": versions}))
    phrases = ["thou", "the lord", "it came to", "and"]
    coef = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    (tmp_path / "phrases.txt").write_text("\n".join(phrases))
    np.savez(tmp_path / "phrase_weights.npz", coef=coef)
    out = tmp_path / "out"
    out.mkdir()
    spec, original = export.export_keras(Namespace(model=tmp_path / "m.keras", half_precision=False), None, out, {})
    _finish(out, spec)
    model = load_model(out)
    probe = PROBE + ["and thou and thou", "and " * 60]  # repeats count, but only within the first SEQ words
    np.testing.assert_allclose(model.probs(probe), original(probe), atol=1e-5)
    np.testing.assert_allclose(model.phrase_scores(["and thou and thou"])[0], 2 * coef[0] + 2 * coef[3], rtol=1e-5)
    np.testing.assert_allclose(model.phrase_scores(["and " * 60])[0], SEQ * coef[3], rtol=1e-5)


def test_explanation_points_the_right_way():
    ex = load_model(ROOT / "app" / "model").explain("Yahweh said to them, You don't know")
    assert ex.label == "WEB"
    assert dict(zip(ex.words, ex.influence))["yahweh"] > 0
    assert dict(zip(ex.words, ex.toward))["yahweh"] == "WEB"
    assert len(ex.p_without) == len(ex.words) == 7


def test_explanation_with_three_versions(tmp_path):
    """A word against the prediction points to the version that gains from it."""
    vocab = ["modern", "old", "plain"]
    coef = np.array([[-2.0, 2.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 0.0, 1.5]], dtype=np.float32)
    np.savez(tmp_path / export.WEIGHTS, coef=coef, intercept=np.zeros(3))
    (tmp_path / export.VOCAB).write_text("\n".join(vocab))
    features = {"token_pattern": r"\b\w+\b", "ngram_range": [1, 1], "binary": True}
    _finish(tmp_path, {"type": "linear_ngram", "classes": ["KJV", "WEB", "BBE"], "link": "softmax", "features": features})
    ex = load_model(tmp_path).explain("old plain word")
    assert ex.label == "KJV"
    assert ex.toward[:2] == ["KJV", "BBE"]
    assert ex.influence[0] > 0 > ex.influence[1]
    assert ex.known == [True, True, False]
    np.testing.assert_allclose(ex.p.sum(), 1)


def test_same_wording():
    df = pd.DataFrame({"id": [1, 1, 1, 2], "version": ["KJV", "WEB", "WBT", "KJV"], "text": ["a", "b", "a", "a"]})
    assert export.same_wording(df).tolist() == ["WBT", "", "KJV", ""]


def test_version_registry():
    registry = load_versions()
    colors = [v.color for v in registry.values() if v.color]
    assert len(set(colors)) == len(colors) >= 7
    assert [v.code for v in select(registry, ["WEB", "KJV"])] == ["WEB", "KJV"]
    with pytest.raises(KeyError, match="NIV"):
        select(registry, ["KJV", "NIV"])
    assert join_words(["a", "b", "c"], "or") == "a, b or c"


def _load_app(monkeypatch, bundle: Path | None) -> tuple:
    """Load app/app.py on a bundle; returns the module and the page it serves."""
    pytest.importorskip("shiny")
    monkeypatch.setenv("APP_BUNDLE", str(bundle or ""))
    spec = importlib.util.spec_from_file_location("app_under_test", ROOT / "app" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, str(module.app_ui)


def test_app_loads_with_the_bundled_model(monkeypatch):
    module, page = _load_app(monkeypatch, None)
    assert module.CODES == json.loads((ROOT / "app" / "model" / "model.json").read_text())["classes"]
    assert all(module.VERSIONS[c].name in page for c in module.CODES)
    assert all(module.VERSIONS[c].clue for c in module.CODES)
    assert 'id="open_game"' in page and 'id="game_view"' in page
    assert 'id="open_tour"' in page and page.count('tour-nav') == 2 * (len(module.STEPS) - 1)
    assert "Look up a verse" in page.split('class="nav-link active"')[1][:200]  # the game is not the landing tab


def test_app_adapts_to_three_versions(monkeypatch, tmp_path):
    versions = ["KJV", "WEB", "BBE"]
    (tmp_path / "model").mkdir()
    (tmp_path / "data").mkdir()
    train = pd.DataFrame({"text": TEXTS, "version": versions * 8})
    args = Namespace(alpha=1.0, C=4.0, ngram_max=1, min_df=1, versions=versions)
    _finish(tmp_path / "model", export.export_nbsvm(args, train, tmp_path / "model", {})[0])
    rows = [
        # held-out prediction right, wrong, and a sealed test verse
        dict(id=19023001, book=19, chapter=23, verse=1, version="KJV", split="train", display="The LORD is my shepherd;",
             fold=1, p_KJV=.7, p_WEB=.2, p_BBE=.1),
        dict(id=19023002, book=19, chapter=23, verse=2, version="BBE", split="val", display="He makes a resting-place",
             fold=1, p_KJV=.2, p_WEB=.5, p_BBE=.3),
        # taken for KJV, which has the same words: not a miss
        dict(id=19023004, book=19, chapter=23, verse=4, version="WEB", split="val", display="Selah.",
             fold=1, same_as="KJV", p_KJV=.6, p_WEB=.4, p_BBE=0),
        dict(id=19023003, book=19, chapter=23, verse=3, version="WEB", split="test", display="He restores my soul."),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "data" / "verses.csv.gz", index=False)
    module, page = _load_app(monkeypatch, tmp_path)
    assert "which of three" in page and "stand-in" in page
    assert module.MISSES == [(19023002, "BBE")]
    assert not module.HAS_GAME and module.GAME_TAB not in page  # too few verses to play with
    assert not module.HAS_TOUR and 'id="tour"' not in page  # no Explore data
    assert module.CONFUSION[False].tolist() == [[1, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert module.CONFUSION[True].sum() == 2
    assert "BBE" not in [code for code, *_ in module.EXAMPLES]  # a known version is no "never seen" example
    cards = [str(module.verse_card(row)) for _, row in module.verses.iterrows()]
    assert "✓ correct" in cards[0] and "✗ wrong" in cards[1] and "same wording" in cards[2] and "sealed" in cards[3]
    assert all(f'data-version="{v}"' in cards[0] for v in versions)


def test_bundled_verse_table_matches_bundled_model():
    verses = pd.read_csv(ROOT / "app" / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
    spec = json.loads((ROOT / "app" / "model" / "model.json").read_text())
    if spec["test_sealed"]:
        assert verses.loc[verses["split"] == "test", [c for c in verses if c.startswith("p_")]].isna().all().all()
        pytest.skip("test verses are unscored")
    sample = verses[verses["split"] == "test"].sample(300, random_state=0)
    p = load_model(ROOT / "app" / "model").probs([clean(t) for t in sample["display"]])
    assert np.abs(p - sample[[f"p_{c}" for c in spec["classes"]]].to_numpy()).max() < 1e-4


def test_asv_footnotes_are_not_shown_as_verses():
    """The ASV source file holds some printed footnotes as if they were verse text."""
    verses = pd.read_csv(ROOT / "app" / "data" / "verses.csv.gz", keep_default_na=False)
    asv = verses[verses["version"] == "ASV"].set_index("id")["display"]
    whole = [40017021, 40018011, 40023014, 41007016, 41009044, 41009046, 41011026, 41015028, 42023017, 43005004, 44028029]
    assert not asv.index.isin(whole).any()
    if len(asv):
        assert "waiting for the moving" not in asv[43005003]
        assert "judged him" not in asv[44024006] and "his accusers" not in asv[44024008]
        same = verses[verses["id"].isin(whole)]["same_as"].str.split()
        assert not same.map(lambda s: "ASV" in s).any()
