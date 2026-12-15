"""Checks for the NumPy predictor that powers the Shiny app (no TensorFlow needed)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from predictor import OOV, PAD, Predictor, clean  # noqa: E402


def test_clean_matches_training_pipeline():
    assert clean("In the beginning God{After \"God,\" a note.} created") == "in the beginning god created"
    assert clean("God's burnt-offering; “behold”!") == "gods burntoffering behold"


@pytest.fixture(scope="module")
def predictor():
    return Predictor(APP_DIR / "model")


def test_vectorize_pads_and_marks_unknown_words(predictor):
    ids = predictor.vectorize("the qwertyuiop")
    assert ids.shape == (predictor.seq_length,)
    assert ids[0] > OOV and ids[1] == OOV and (ids[2:] == PAD).all()


def test_predictions_match_exported_keras_probabilities(predictor):
    verses = pd.read_csv(APP_DIR / "data" / "verses.csv.gz", keep_default_na=False, na_values=[])
    sample = verses.sample(500, random_state=0)
    p = np.array([predictor.predict(t).p_kjv for t in sample["display"]])
    # verses.csv.gz stores Keras' P(KJV) rounded to 4 decimals.
    assert np.abs(p - sample["p_kjv"].to_numpy()).max() < 1e-4


def test_influence_points_the_right_way(predictor):
    pred = predictor.predict("and thou shalt say unto them")
    infl = dict(zip(pred.tokens, pred.influence))
    assert pred.label == "KJV"
    assert infl["thou"] > 0 and infl["unto"] > 0
