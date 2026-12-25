"""The guided tour (app/explore.py and scripts/build_explore_data.py): sound numbers, and no sealed verses."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "scripts")]

import build_explore_data as builder  # noqa: E402
import explore  # noqa: E402
from models import load_model  # noqa: E402
from textclean import clean  # noqa: E402


def test_tree_joins_the_closest_first():
    shared = np.array([[1, .9, .5], [.9, 1, .7], [.5, .7, 1]])
    root = explore.tree(shared)
    assert root.members == (0, 1, 2)
    assert root.height == pytest.approx(.4)  # mean of .5 and .3
    pair, last = root.children
    assert pair.members == (0, 1) and pair.height == pytest.approx(.1)
    assert last.members == (2,) and not last.children


def test_reliability_bands():
    p = np.array([[.95, .05]] * 4 + [[.4, .6]] * 5 + [[.75, .25]])
    truth = np.array([0, 0, 0, 1] + [1, 1, 1, 0, 0] + [0])
    high, low = explore.reliability(p, truth, at_least=2)  # one prediction is too few for a band
    assert (high.low, high.count, high.right) == (.9, 4, .75) and high.claimed == pytest.approx(.95)
    assert (low.low, low.count, low.right) == (.6, 5, .6)


def test_without():
    assert explore.without(["a", "b", "a", "c"], [0, 3]) == "b a"


def test_shared_words_counts_repeats():
    verses = pd.DataFrame([(1, "A", "the king the"), (1, "B", "the king"), (2, "A", "only here")], columns=["id", "version", "text"])
    np.testing.assert_allclose(builder.shared_words(verses, ["A", "B"]), [[1, .8], [.8, 1]])


class _Marker:
    """A model that knows one thing: "unto" means A."""

    classes, max_words = ["A", "B"], None

    def log_odds(self, texts, k):
        return np.array([2.0 * t.split().count("unto") * (1 if k == 0 else -1) for t in texts])


def test_giveaways_come_from_deleting_words():
    pulls = builder.word_pulls(_Marker(), ["he said unto them", "go unto him unto day"], "A")
    assert pulls["unto"] == [2.0, 2.0, 2.0] and pulls["said"] == [0.0]


def test_missing_or_mismatched_data_turns_the_tour_off(tmp_path):
    assert explore.load(tmp_path, ["A", "B"]) is None
    raw = dict(classes=["A", "B"], verses=[10, 20], shared=[[1, .5], [.5, 1]], words={"unto": [5, 5]},
               giveaways={"A": [dict(word="unto", pull=2.0, here=.5, elsewhere=.25)], "B": []})
    (tmp_path / explore.DATA_FILE).write_bytes(gzip.compress(json.dumps(raw).encode()))
    assert explore.load(tmp_path, ["B", "A"]) is None
    np.testing.assert_allclose(explore.load(tmp_path, ["A", "B"]).usage["unto"], [.5, .25])


# --- the bundled app -------------------------------------------------------- #
@pytest.fixture(scope="module")
def bundled():
    model = load_model(ROOT / "app" / "model")
    data = explore.load(ROOT / "app" / "data", model.classes)
    if data is None:
        pytest.skip("this bundle has no Explore data")
    verses = pd.read_csv(ROOT / "app" / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
    return model, data, verses.assign(same_as=verses["same_as"].fillna(""))


def test_tour_verses_are_not_sealed(bundled):
    model, _, verses = bundled
    for code in model.classes:
        for verse_id in (explore.OPENING, explore.EXAMPLES[code]):
            row = verses[(verses["id"] == verse_id) & (verses["version"] == code)]
            assert len(row) == 1 and row["split"].iloc[0] != "test"
        # the example teaches something only if the model starts out right
        assert model.explain(row["display"].iloc[0]).label == code and row["same_as"].iloc[0] == ""


def test_word_counts_leave_out_the_test_set(bundled):
    model, data, verses = bundled
    for i, code in enumerate(model.classes[:2]):
        texts = verses.loc[(verses["version"] == code) & (verses["split"] != "test"), "display"].map(clean)
        assert data.usage["thine"][i] == pytest.approx(np.mean(["thine" in t.split() for t in texts]))


def test_giveaways_fit_the_bundled_model(bundled):
    """Fails if a new model was exported without rebuilding the Explore data."""
    model, data, verses = bundled
    for code in model.classes:
        words = data.giveaways[code]
        assert words and [g.pull for g in words] == sorted((g.pull for g in words), reverse=True)
        pool = verses[(verses["version"] == code) & (verses["split"] != "test") & (verses["same_as"] == "")]
        texts = [t for t in pool["display"].map(clean) if words[0].word in t.split()][:25]
        pull = np.mean(builder.word_pulls(model, texts, code)[words[0].word])
        assert pull == pytest.approx(words[0].pull, rel=.6)
