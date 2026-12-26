"""The guessing game (app/game.py): fair questions, and a model that plays only held-out verses."""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from game import PASSAGE, Level, Pool, differences, levels_for  # noqa: E402

SEVEN = ["KJV", "WBT", "ASV", "DBY", "YLT", "BBE", "WEB"]


def _table(n: int = 14) -> pd.DataFrame:
    """One chapter in three versions. The model leans to the right version, except for KJV."""
    lean = {"KJV": (.3, .5, .2), "BBE": (.1, .8, .1), "WEB": (.1, .2, .7)}
    rows = []
    for v in range(1, n + 1):
        for code, p in lean.items():
            rows.append(dict(id=1001000 + v, book=1, chapter=1, verse=v, version=code, split="train", same_as="",
                             display=f"{code} verse {v} with a handful of words in it", **dict(zip(("p_KJV", "p_BBE", "p_WEB"), p))))
    return pd.DataFrame(rows)


LEVEL = Level("t", "t", "", ("KJV", "BBE"))


def _openings(table: pd.DataFrame, level: Level = LEVEL) -> set[tuple[str, int]]:
    pool = Pool(table, level)
    return {(q.truth, int(table["verse"].iloc[q.rows[0]])) for q in map(pool.question, pool.starts)}


def test_levels_follow_the_model():
    assert [lv.key for lv in levels_for(SEVEN)] == ["easy", "hard", "all"]
    assert levels_for(["KJV", "WEB"])[0].choices == ("KJV", "WEB")
    assert len(levels_for(["KJV", "WEB"])) == 1


def test_passages_stay_in_one_version_and_in_order():
    table = _table()
    assert _openings(table) == {(c, v) for c in ("KJV", "BBE") for v in range(1, 14 - PASSAGE + 2)}
    pool = Pool(table, LEVEL)
    for q in map(pool.question, pool.starts):
        rows = table.iloc[list(q.rows)]
        assert set(rows["version"]) == {q.truth} and rows["verse"].is_monotonic_increasing and len(rows) == PASSAGE


def test_sealed_shared_and_missing_verses_are_not_asked():
    table = _table()
    sealed = table["verse"] == 2
    table.loc[sealed, "split"] = "test"
    table.loc[(table["verse"] == 3) & (table["version"] == "KJV"), "same_as"] = "WBT BBE"
    table.loc[(table["verse"] == 4) & (table["version"] == "KJV"), "same_as"] = "WEB"  # not on offer, so no matter
    table = table[~((table["verse"] == 1) & (table["version"] == "BBE"))].reset_index(drop=True)
    openings = _openings(table)
    assert ("KJV", 1) not in openings  # nothing to compare it with in BBE
    assert ("KJV", 3) not in openings and ("BBE", 3) in openings
    assert ("KJV", 4) in openings
    pool = Pool(table, LEVEL)
    asked = {r for q in map(pool.question, pool.starts) for r in q.rows}
    assert (table["split"].iloc[list(asked)] != "test").all()


def test_model_answers_among_the_choices_and_adds_up_verses():
    pool = Pool(_table(), LEVEL)
    q = next(q for q in map(pool.question, pool.starts) if q.truth == "KJV")
    np.testing.assert_allclose(q.p[0], [.3 / .8, .5 / .8])
    np.testing.assert_allclose(q.p[1], np.array([.09, .25]) / .34)
    assert q.model_pick(1) == "BBE"
    np.testing.assert_allclose(pool.accuracy, .5)  # always right on BBE, never on KJV


def test_draw_covers_every_version_and_avoids_repeats():
    table = _table()
    pool, rng = Pool(table, LEVEL), random.Random(0)
    assert pool.playable
    used = {1001001, 1001002, 1001003, 1001004}
    questions = [pool.draw(rng, used) for _ in range(40)]
    assert {q.truth for q in questions} == {"KJV", "BBE"}
    assert {int(table["id"].iloc[q.rows[0]]) for q in questions} == {1001005}
    pool.draw(rng, used | {1001005})  # nothing fresh left: repeats rather than fails


def test_differences_ignore_case_and_punctuation():
    marked = differences("The LORD -- is my guide; I shall lack nothing.", "the Lord is my shepherd, I shall not want.")
    assert [w for w, changed in marked if changed] == ["guide;", "lack", "nothing."]
    assert " ".join(w for w, _ in marked) == "The LORD -- is my guide; I shall lack nothing."


@pytest.fixture(scope="module")
def bundled() -> pd.DataFrame:
    verses = pd.read_csv(ROOT / "app" / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
    return verses.assign(same_as=verses["same_as"].fillna(""))


def test_bundled_table_can_be_played(bundled):
    for level in levels_for([c[2:] for c in bundled if c.startswith("p_")]):
        pool = Pool(bundled, level)
        assert pool.playable
        assert pool.accuracy[0] > 1.5 / len(level.choices)
        assert pool.accuracy[-1] > pool.accuracy[0]
        q = pool.draw(random.Random(1))
        rows = bundled.iloc[list(q.rows)]
        assert set(rows["version"]) == {q.truth} and (rows["split"] != "test").all()
