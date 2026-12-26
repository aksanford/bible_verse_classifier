"""Bible Version Classifier: an interactive front end for the verse classifier.

Runs entirely in the browser with Shinylive. The model behind it is whatever
``scripts/export_app_model.py`` last exported to ``model/``. Nothing in this
file is specific to one model or to a number of versions: the model's
``classes`` say which versions it tells apart, and ``versions.json`` says how
to show each of them.

To look at another export without replacing the bundled one, point
``APP_BUNDLE`` at its folder: ``APP_BUNDLE=outputs/preview shiny run app/app.py``.
"""

from __future__ import annotations

import functools
import html
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

import explore
from game import MAX_SHOWN, PASSAGE, ROUNDS, Pool, Question, differences, levels_for
from models import Explanation, load_model
from textclean import clean
from versions import join_words, load_versions, select

HERE = Path(__file__).parent
REPO_URL = "https://github.com/aksanford/bible_verse_classifier"

BUNDLE = Path(os.environ.get("APP_BUNDLE") or HERE)  # holds model/ and data/
model = load_model(BUNDLE / "model")
CODES = model.classes
REGISTRY = load_versions()
VERSIONS = {v.code: v for v in select(REGISTRY, CODES)}
TWO = len(CODES) == 2
AS_CARDS = len(CODES) <= 3  # side-by-side cards; more versions get a list with one detail view
STATUS = model.display.get("status", "preview")  # preview (a stand-in), candidate (tuned, not yet chosen) or final
SEALED = model.spec.get("test_sealed", True)
FULL_MODEL = {"final": "final model", "candidate": "full model"}.get(STATUS, "stand-in model")
P_COLS = [f"p_{c}" for c in CODES]
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}

# One row per verse and version. The p_ columns are held-out predictions: from cross-validation, or from
# the final model for test verses once the test set is open. They are empty where there is none.
verses = pd.read_csv(BUNDLE / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
verses["same_as"] = verses["same_as"].fillna("")  # other versions with the same words, e.g. "ASV WBT"

_p = verses[P_COLS].to_numpy(dtype=float)
_scored = ~np.isnan(_p[:, 0])
_truth = pd.Categorical(verses["version"], categories=CODES).codes
_guess = np.where(_scored, np.nan_to_num(_p).argmax(axis=1), -1)
_shared = (verses["same_as"] != "").to_numpy()


def find_misses() -> list[tuple[int, str]]:
    """(id, version) of every wrong held-out prediction.

    Taking a version for another one with the same words is not counted: no model could do better.
    """
    wrong = verses.loc[_scored & (_guess != _truth), ["id", "version", "same_as"]].assign(
        guess=[CODES[g] for g in _guess[_scored & (_guess != _truth)]]
    )
    return [(i, v) for i, v, same, g in wrong.itertuples(index=False) if g not in same.split()]


def confusion(unique_only: bool) -> np.ndarray:
    """(true version, predicted version) counts of the cross-validated predictions."""
    rows = _scored & (verses["split"] != "test").to_numpy()
    if unique_only:
        rows &= ~_shared
    counts = np.zeros((len(CODES), len(CODES)), dtype=int)
    np.add.at(counts, (_truth[rows], _guess[rows]), 1)
    return counts


MISSES = find_misses()
# Verses that read the same in n versions can be right 1 time in n at best.
_cv = _scored & (verses["split"] != "test").to_numpy()
CEILING = float((1 / (1 + verses.loc[_cv, "same_as"].str.split().str.len())).mean()) if _cv.any() else 1.0
CONFUSION = {unique: confusion(unique) for unique in (True, False)}

BOOKS = [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra",
    "Nehemiah", "Esther", "Job", "Psalms", "Proverbs", "Ecclesiastes", "Song of Solomon",
    "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos",
    "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah",
    "Malachi", "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians",
    "2 Corinthians", "Galatians", "Ephesians", "Philippians", "Colossians",
    "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus", "Philemon",
    "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude",
    "Revelation",
]
BOOK_CHOICES = {str(i + 1): name for i, name in enumerate(BOOKS) if (verses["book"] == i + 1).any()}

# John 3:16 from the versions the model never saw, plus one text that isn't a verse.
UNSEEN = [v for code, v in REGISTRY.items() if code not in CODES]
EXAMPLES = [(v.code, v.title, v.sample) for v in UNSEEN] + [
    ("Not scripture", "An everyday sentence",
     "Could you send me the slides before tomorrow's meeting? Thanks so much."),
]


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def pct(p: float) -> str:
    """A probability as a percentage, never rounding a near-certainty to 100 % or 0 %."""
    if p > 0.999:
        return ">99.9%"
    if p < 0.001:
        return "<0.1%"
    return f"{100 * p:.1f}%"


def tag(code: str) -> ui.Tag:
    return ui.span(code, class_="tag", data_version=code, title=VERSIONS[code].title)


def prob_bar(p: np.ndarray, codes: Sequence[str] = CODES, before: np.ndarray | None = None) -> ui.Tag:
    """Two versions share one split bar; more get one labelled bar each, most likely first.

    With ``before``, the bars keep the order of the versions, so that they can be watched while they change,
    and a tick marks each earlier value.
    """
    if len(codes) == 2:
        return ui.div(
            ui.div(
                *[ui.div(class_="seg", data_version=c, style=f"flex-basis: {100 * q:.2f}%") for c, q in zip(codes, p)],
                class_="bar",
                role="img",
                aria_label=", ".join(f"P({c}) {pct(q)}" for c, q in zip(codes, p)),
            ),
            ui.div(*[ui.span(f"{c} {pct(q)}") for c, q in zip(codes, p)], class_="bar-labels"),
        )
    cells = []
    for i in np.argsort(-p) if before is None else range(len(codes)):
        code, top = codes[i], " top" if i == p.argmax() else ""
        was = [] if before is None else [ui.div(class_="was", style=f"left: {100 * before[i]:.2f}%", title=f"Before: {pct(before[i])}")]
        cells += [
            ui.span(code, class_=f"name{top}", title=VERSIONS[code].title),
            ui.div(ui.div(class_="fill", data_version=code, style=f"width: {100 * p[i]:.2f}%"), *was, class_="track"),
            ui.span(pct(p[i]), class_=f"value{top}"),
        ]
    return ui.div(*cells, class_="prob-rows")


def outcome(label: str, truth: str, same_as: Sequence[str]) -> tuple[str, str]:
    if label == truth:
        return "ok", "✓"
    return ("same", "=") if label in same_as else ("bad", "✗")


def verdict(p: np.ndarray, truth: str | None = None, same_as: Sequence[str] = ()) -> ui.Tag:
    label = CODES[int(p.argmax())]
    parts = [tag(label), ui.span(f"{pct(p.max())} confident", class_="conf")]
    if truth is not None:
        kind, mark = outcome(label, truth, same_as)
        text = {"ok": "correct", "same": "same wording", "bad": "wrong"}[kind]
        parts.append(ui.span(f"{mark} {text}", class_=f"outcome {kind}"))
    return ui.div(*parts, class_="verdict")


def word_chips(ex: Explanation) -> list[str]:
    """Each cleaned word as HTML, tinted by its influence, with the numbers on hover."""
    chips, top = [], ex.classes.index(ex.label)
    for word, known, infl, side, p_wo in zip(ex.words, ex.known, ex.influence, ex.toward, ex.p_without):
        alpha = min(1.0, abs(infl) / 2.0) * 0.55
        alpha = alpha if alpha >= 0.04 else 0.0  # leave near-neutral words unshaded
        tip = f"Without this word: {ex.label} {pct(p_wo[top])} (now {pct(ex.p[top])})"
        if not known:
            tip = "Not in the model's vocabulary. " + tip
        chips.append(
            f'<span class="w{"" if known else " unk"}" style="--a:{alpha:.3f}" data-version="{side}" '
            f'title="{html.escape(tip)}">{html.escape(word)}</span>'
        )
    return chips


def word_view(ex: Explanation) -> ui.Tag:
    """The cleaned words, each shaded by how far deleting it moves the prediction."""
    if not ex.words:
        return ui.p("Nothing left to read after cleaning.", class_="note")
    note = [ui.p(f"Only the first {len(ex.words)} words are read.", class_="note")] if ex.truncated else []
    return ui.div(ui.div(ui.HTML(" ".join(word_chips(ex))), class_="words"), *note)


def shading_key() -> ui.Tag:
    return ui.div(
        *[ui.span(f"toward {c}", class_="w", style="--a:.45", data_version=c) for c in CODES],
        ui.span("unknown word", class_="w unk"),
        ui.span("Word shading shows how much deleting each word would change the prediction. A word is tinted in the "
                "color of the version it points to. Hover a word for numbers.",
                class_="note"),
        class_="key",
    )


def held_out(row: pd.Series) -> np.ndarray | None:
    p = row[P_COLS].to_numpy(dtype=float)
    return None if np.isnan(p[0]) else p


def verse_card(row: pd.Series, with_text: bool = True) -> ui.Tag:
    """The prediction for one version of a verse, and what each word contributes to it."""
    same_as, p = row["same_as"].split(), held_out(row)
    parts = [ui.div(tag(row["version"]), ui.span(VERSIONS[row["version"]].title, class_="edition"), class_="card-head")]
    if with_text:
        parts.append(ui.p(row["display"], class_="scripture"))
    if same_as:
        parts.append(ui.p(f"Word for word the same as {join_words(same_as, 'and')} once cleaned, so no model could "
                          "tell them apart here.", class_="note same"))
    if row["split"] == "test" and SEALED:
        parts.append(ui.p("This verse is in the sealed test set, so the model's view of it stays hidden until the "
                          "final evaluation.", class_="sealed"))
        return ui.div(*parts, class_="vcard")

    ex = model.explain(row["display"])
    full = f"gives {ex.label} {pct(ex.confidence)}"
    if p is None:
        parts += [ui.p("Prediction (the model was trained on this verse)", class_="eyebrow"),
                  verdict(ex.p, row["version"], same_as), prob_bar(ex.p)]
    elif row["split"] == "test":
        parts += [ui.p("Test-set prediction", class_="eyebrow"), verdict(p, row["version"], same_as), prob_bar(p),
                  ui.p(f"This verse was held out as a test verse, so the {FULL_MODEL} never trained on it.", class_="note")]
    else:
        parts += [ui.p("Held-out prediction", class_="eyebrow",
                       title="From the cross-validation model that never saw this verse"),
                  verdict(p, row["version"], same_as), prob_bar(p),
                  ui.p(f"The {FULL_MODEL}, which was trained on this verse, {full}.", class_="note")]
    return ui.div(*parts, ui.p(f"Word influence, {FULL_MODEL}", class_="eyebrow"), word_view(ex), class_="vcard")


def verse_row(row: pd.Series) -> ui.Tag:
    """One line of the version list: the text, and the held-out prediction in short."""
    p = held_out(row)
    if p is None:
        result = ui.span("sealed" if row["split"] == "test" else "", class_="short")
    else:
        label = CODES[int(p.argmax())]
        kind, mark = outcome(label, row["version"], row["same_as"].split())
        result = ui.span(ui.span(f"{mark} {label}", class_=f"outcome {kind}"), f" {pct(p.max())}", class_="short",
                         title="Held-out prediction")
    return ui.span(tag(row["version"]), ui.span(row["display"], class_="scripture"), result, class_="vrow")


def results_table(unique_only: bool) -> ui.Tag:
    """Confusion matrix of the cross-validated predictions, one row per true version."""
    counts = CONFUSION[unique_only]
    totals = counts.sum(axis=1)
    share = counts / np.maximum(totals, 1)[:, None]
    head = ui.tags.tr(ui.tags.th("True version"), *[ui.tags.th(c, title=VERSIONS[c].title) for c in CODES],
                      ui.tags.th("Verses"))
    rows = []
    for i, code in enumerate(CODES):
        cells = [
            ui.tags.td(f"{100 * share[i, j]:.0f}%" if share[i, j] >= 0.005 else ("<1%" if counts[i, j] else "–"),
                       class_="cell" + (" hit" if i == j else ""), data_version=code,
                       style=f"--a: {0.75 * share[i, j]:.3f}",
                       title=f"{counts[i, j]:,} of {totals[i]:,} {code} verses were taken for {CODES[j]}")
            for j in range(len(CODES))
        ]
        rows.append(ui.tags.tr(ui.tags.th(tag(code), ui.span(VERSIONS[code].name, class_="edition"), scope="row"),
                               *cells, ui.tags.td(f"{totals[i]:,}", class_="total")))
    return ui.div(ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*rows), class_="confusion"), class_="scroll")


def accuracy(counts: np.ndarray) -> float:
    return counts.trace() / max(counts.sum(), 1)


# --------------------------------------------------------------------------- #
# The game (rules in game.py)
# --------------------------------------------------------------------------- #
LEVELS = {lv.key: lv for lv in levels_for(CODES)}
GAME_TAB = "Beat the model"
# Some held-out predictions are enough to offer the tab; the levels are worked out when it is opened.
HAS_GAME = bool((_scored & ~_shared & (verses["split"] != "test").to_numpy()).sum() >= 1000)


@functools.cache
def pool(key: str) -> Pool:
    """Built when the game is first opened, so that it doesn't slow down the landing page."""
    return Pool(verses, LEVELS[key])


def ref(row: pd.Series) -> str:
    return f"{BOOKS[row['book'] - 1]} {row['chapter']}:{row['verse']}"


def passage(q: Question, shown: int) -> ui.Tag:
    rows, parts = [verses.iloc[r] for r in q.rows[:shown]], []
    for i, row in enumerate(rows):
        new_chapter = i and row["chapter"] != rows[i - 1]["chapter"]
        number = f"{row['chapter']}:{row['verse']}" if new_chapter else str(row["verse"])
        parts += [ui.tags.sup(number) if shown > 1 else "", row["display"], " "]
    return ui.p(*parts, class_="scripture passage")


def scoreboard(rounds: Sequence[dict], current: int) -> ui.Tag:
    you, machine = sum(r["you"] == r["truth"] for r in rounds), sum(r["model"] == r["truth"] for r in rounds)
    return ui.div(ui.span(f"Round {current} of {ROUNDS}", class_="eyebrow inline"),
                  ui.span("You ", ui.tags.b(you)), ui.span("Model ", ui.tags.b(machine)), class_="scoreboard")


def answer_line(who: str, pick: str, truth: str) -> ui.Tag:
    ok = pick == truth
    return ui.div(ui.span(who, class_="who"), tag(pick),
                  ui.span("✓ correct" if ok else "✗ wrong", class_=f"outcome {'ok' if ok else 'bad'}"), class_="answer")


def game_start() -> ui.Tag:
    cards = [
        ui.div(
            ui.h3(lv.name),
            ui.p(lv.blurb),
            ui.div(*[tag(c) for c in lv.choices], class_="tags"),
            ui.p(f"The model gets {100 * pool(key).accuracy[0]:.0f}% right from one verse. "
                 f"Guessing would get {100 / len(lv.choices):.0f}%.", class_="note"),
            ui.input_action_button(f"play_{key}", "Play", class_="btn-main game-nav", aria_label=f"Play: {lv.name}"),
            class_="vcard level",
        )
        for key, lv in LEVELS.items() if pool(key).playable
    ]
    return ui.div(
        ui.h2("Can you beat the model?", class_="ref"),
        ui.p(f"Read a Bible verse and guess which translation it comes from. The model gets the same words and the same "
             f"choices. After each of the {ROUNDS} rounds you see what it answered and why. No Bible knowledge needed: "
             "it's all in the style.", class_="game-intro"),
        ui.div(*cards, class_="levels"),
        ui.p("The model never trained on the verses it plays: its answers come from cross-validation. "
             "Verses set aside for the final test are skipped.", class_="note"),
    )


def game_question(q: Question, shown: int, rounds: Sequence[dict]) -> ui.Tag:
    more = (ui.input_action_button("more_text", "Show the next verse too", class_="btn-quiet") if shown < MAX_SHOWN
            else ui.span(f"That's the limit of {MAX_SHOWN} verses.", class_="note"))
    return ui.div(
        scoreboard(rounds, len(rounds) + 1),
        ui.div(ui.p(ref(verses.iloc[q.rows[0]]), class_="eyebrow"), passage(q, shown),
               ui.div(more, ui.span("The model reads whatever you read.", class_="note"), class_="more"), class_="vcard"),
        ui.h2("Which version is this?", class_="ask"),
        ui.div(*[ui.input_action_button(
            f"guess_{c}",
            ui.TagList(ui.span(tag(c), ui.span(VERSIONS[c].title, class_="option-name"), class_="option-head"),
                       ui.span(VERSIONS[c].clue, class_="option-clue")),
            class_="option game-nav") for c in q.choices], class_="options" + (" pairs" if len(q.choices) == 4 else "")),
    )


def column_chart(values: np.ndarray, tips: Sequence[str], now: int, version: str | None = None) -> ui.Tag:
    """One column per number of verses read. The first, the last and the current one are labelled."""
    columns = []
    for n, (v, tip) in enumerate(zip(values, tips), start=1):
        columns.append(ui.div(
            ui.span((">99%" if v > .995 else f"{100 * v:.0f}%") if n in {1, now, len(values)} else "", class_="value"),
            ui.div(class_="column", data_version=version, style=f"height: {max(1.0, 90 * v):.1f}px"),
            ui.span(str(n), class_="n"),
            class_="step" + (" now" if n == now else ""), title=tip, tabindex="0", role="img", aria_label=tip))
    return ui.div(*columns, class_="columns")


def reading_on(q: Question, shown: int) -> ui.Tag:
    """The probability of the true version as the model reads more of the passage."""
    p = q.p[:, q.choices.index(q.truth)]
    tips = [f"After {n} verse{'s' if n > 1 else ''}: {q.truth} {pct(v)}, model says {q.model_pick(n)}"
            for n, v in enumerate(p, start=1)]
    average = pool(next(k for k, lv in LEVELS.items() if lv.choices == q.choices)).accuracy
    return ui.div(
        ui.p("What if it read on?", class_="eyebrow"),
        ui.p(f"How sure the model is that this is the {q.truth} after reading 1 to {PASSAGE} verses of the passage.",
             class_="chart-title"),
        column_chart(p, tips, shown, q.truth),
        ui.p(f"Across all passages with these choices, it is right {100 * average[0]:.0f}% of the time after one verse, "
             f"{100 * average[4]:.0f}% after five and {100 * average[-1]:.0f}% after {PASSAGE}.", class_="note"),
        class_="vcard",
    )


def game_reveal(q: Question, shown: int, rounds: Sequence[dict]) -> ui.Tag:
    row, done = verses.iloc[q.rows[0]], len(rounds) == ROUNDS
    you, machine, p = rounds[-1]["you"], rounds[-1]["model"], q.p[shown - 1]
    headline = {
        (True, True): "You both got it.", (True, False): "You beat the model on this one.",
        (False, True): "The model got this one.", (False, False): "This one fooled you both.",
    }[you == q.truth, machine == q.truth]

    ex = model.explain(row["display"], among=q.choices)
    first = "" if shown == 1 else " of the first verse"
    why = [
        ui.p("The model's answer", class_="eyebrow"), prob_bar(p, q.choices),
        ui.p(f"Word influence{first}", class_="eyebrow"), word_view(ex),
        ui.p("A word is tinted in the color of the version it points to; the stronger the tint, the more it matters. "
             f"The shading comes from the {FULL_MODEL}, which has seen this verse. The answer above comes from a "
             "cross-validation model that has not.", class_="note"),
    ]

    same_verse = verses[verses["id"] == row["id"]].set_index("version")["display"]
    others = []
    for c in q.choices:
        if c == q.truth:
            continue
        words = [ui.tags.mark(w) if changed else w for w, changed in differences(same_verse[c], row["display"])]
        others.append(ui.div(ui.div(tag(c), ui.span(VERSIONS[c].name, class_="edition"), class_="card-head"),
                             ui.p(*[x for w in words for x in (w, " ")], class_="scripture"), class_="other"))
    return ui.div(
        scoreboard(rounds, len(rounds)),
        ui.div(
            ui.div(ui.h2(headline, class_="ask"),
                   ui.p("It's the ", ui.tags.b(VERSIONS[q.truth].name), f" ({VERSIONS[q.truth].year}).", class_="truth"),
                   aria_live="polite"),
            ui.div(answer_line("You", you, q.truth), answer_line("Model", machine, q.truth), class_="answers"),
            ui.input_action_button("next_round", "See the final score" if done else "Next verse", class_="btn-main game-nav"),
            class_="reveal-head",
        ),
        ui.div(ui.div(tag(q.truth), ui.span(ref(row), class_="edition"), class_="card-head"), passage(q, shown), class_="vcard"),
        ui.div(
            ui.div(ui.div(*why, class_="vcard"), reading_on(q, shown), class_="stack"),
            ui.div(ui.p(f"{ref(row)} in the other versions", class_="eyebrow"), *others,
                   ui.p(f"Marked words are not in the {q.truth} wording.", class_="note"), class_="vcard"),
            class_="two-col",
        ),
    )


def game_over(rounds: Sequence[dict]) -> ui.Tag:
    you, machine = sum(r["you"] == r["truth"] for r in rounds), sum(r["model"] == r["truth"] for r in rounds)
    headline = "You beat the model." if you > machine else "A draw." if you == machine else "The model wins."
    recap = [ui.tags.tr(ui.tags.td(r["ref"]), ui.tags.td(tag(r["truth"])),
                        *[ui.tags.td(tag(r[who]), ui.span(" ✓" if r[who] == r["truth"] else " ✗",
                                                          class_=f"outcome {'ok' if r[who] == r['truth'] else 'bad'}"))
                          for who in ("you", "model")]) for r in rounds]
    head = ui.tags.tr(*[ui.tags.th(t, scope="col") for t in ("Verse", "Version", "You", "Model")])
    return ui.div(
        ui.h2(headline, class_="ref"),
        ui.div(*[ui.div(ui.div(f"{n} / {ROUNDS}", class_="figure"), ui.div(who, class_="note"), class_="stat")
                 for who, n in (("You", you), ("Model", machine))], class_="stats final"),
        ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*recap), class_="recap"),
        ui.div(ui.input_action_button("again", "Play again", class_="btn-main game-nav"),
               ui.input_action_button("levels", "Choose another level", class_="btn-quiet game-nav"), class_="after"),
        ui.p(f"{ROUNDS} rounds leave a lot to chance. The Results tab shows how the model does on every held-out verse.",
             class_="note"),
        aria_live="polite",
    )


# --------------------------------------------------------------------------- #
# The guided tour (numbers from explore.py)
# --------------------------------------------------------------------------- #
LOOKUP_TAB, TOUR_TAB = "Look up a verse", "Explore"
TOUR = explore.load(BUNDLE / "data", CODES)


def find_row(verse_id: int, code: str) -> pd.Series | None:
    rows = verses[(verses["id"] == verse_id) & (verses["version"] == code)]
    return None if rows.empty else rows.iloc[0]


OPENING = {c: find_row(explore.OPENING, c) for c in CODES}
HAS_TOUR = TOUR is not None and HAS_GAME and all(r is not None and held_out(r) is not None for r in OPENING.values())
TRY_TEXT = EXAMPLES[-1][-1]  # the everyday sentence


def version_picker(id: str, label: str, codes: Sequence[str], selected: str) -> ui.Tag:
    return ui.div(ui.input_radio_buttons(id, label, {c: ui.span(tag(c), ui.span(VERSIONS[c].name, class_="pick-name")) for c in codes},
                                         selected=selected, inline=True, width="100%"), class_="picker")


def step_reading() -> list:
    return [
        ui.p("The model never sees a page, a book name or a verse number. Punctuation and capitals go too, so that it "
             "has to learn the wording rather than the typesetting. What's left is a string of lowercase words, and it "
             f"answers with a probability for each of the {NUMBER_WORDS.get(len(CODES), len(CODES))} versions."),
        version_picker("tour_read", f"{ref(OPENING[CODES[0]])} in", CODES, "YLT" if "YLT" in CODES else CODES[0]),
        ui.output_ui("tour_reading"),
    ]


def reading_view(code: str) -> ui.Tag:
    row, p = OPENING[code], held_out(OPENING[code])
    same = row["same_as"].split()
    note = (f"The {join_words([code, *same], 'and')} have exactly the same words here, so the model can only split its "
            "guess between them." if same else "The model that gave this answer never saw this verse in training.")
    return ui.div(
        ui.div(ui.p("As printed", class_="eyebrow"), ui.p(row["display"], class_="scripture"),
               ui.p("As the model reads it", class_="eyebrow"), ui.p(clean(row["display"]), class_="stripped"), class_="vcard"),
        ui.div(ui.p("Its answer", class_="eyebrow"), verdict(p, code, same), prob_bar(p), ui.p(note, class_="note"), class_="vcard"),
        class_="two-col",
    )


def step_words() -> list:
    codes = [c for c in explore.EXAMPLES if c in CODES and find_row(explore.EXAMPLES[c], c) is not None]
    return [
        ui.p("To find out what a word is worth, delete it and ask again. If the model becomes much less sure, the word "
             "mattered. The tint shows the result for each word on its own: the stronger it is, the more the "
             "answer depends on that word, and its color is the version the word points to."),
        ui.p(ui.tags.b("Click words to delete them"), " and try to change the model's mind."),
        version_picker("tour_example", "A verse from", codes, codes[0]),
        ui.div(
            ui.div(ui.output_ui("tour_words"),
                   ui.div(ui.input_action_button("tour_strongest", "Delete the strongest word", class_="btn-quiet"),
                          ui.input_action_button("tour_restore", "Put them back", class_="btn-quiet"), class_="after"),
                   class_="vcard"),
            ui.div(ui.output_ui("tour_without"), class_="vcard"),
            class_="two-col",
        ),
        ui.p("This is how word importance is measured throughout this site. It has a blind spot: when two words give "
             "the same hint, deleting either one changes little, and both look unimportant.", class_="takeaway"),
        ui.p(f"The {FULL_MODEL} answers here, and it trained on these verses. It is surer of them than of new text.", class_="note"),
    ]


def words_view(ex: Explanation, where: str) -> ui.Tag:
    return ui.div(
        ui.p(where, class_="eyebrow"),
        ui.div(ui.input_checkbox_group("tour_drop", ui.span("Words to delete", class_="visually-hidden"),
                                       {str(i): ui.HTML(chip) for i, chip in enumerate(word_chips(ex))}, inline=True, width="100%"),
               class_="words droppable"),
    )


def without_view(ex: Explanation, dropped: Sequence[int], truth: str) -> ui.Tag:
    if len(dropped) == len(ex.words):
        return ui.p("Nothing left to read. Put some words back.", class_="note")
    p = model.probs([explore.without(ex.words, dropped)])[0] if dropped else ex.p
    label, gone = CODES[int(p.argmax())], join_words([f"“{ex.words[i]}”" for i in dropped], "and") if dropped else ""
    if not dropped:
        text = "All words in place. The ticks will mark these values once you delete something."
    elif label != ex.label:
        text = f"Without {gone}, the answer changes from {ex.label} to {label}."
    else:
        text = f"Without {gone}, it still says {label}. It was {pct(ex.confidence)} sure before."
    return ui.div(ui.p("The model's answer", class_="eyebrow"), verdict(p, truth), prob_bar(p, before=ex.p),
                  ui.p(text, class_="note", aria_live="polite"))


def step_swap() -> list:
    def choices(options: Sequence[str]) -> dict[str, str]:
        return {str(i): o for i, o in enumerate(options)}

    return [
        ui.p("Translators faced the same line and chose different words. Swap them and watch the answer move. "
             "Some combinations below are real, others were never printed."),
        ui.div(
            ui.div(ui.input_radio_buttons("tour_name", "Name for God", choices(explore.NAMES), selected="0", inline=True),
                   ui.input_radio_buttons("tour_ending", "Ending", choices(explore.ENDINGS), selected="0", inline=True),
                   ui.output_ui("tour_line"), class_="vcard picker"),
            ui.div(ui.p("Every combination", class_="eyebrow"), ui.output_ui("tour_grid"), class_="vcard"),
            class_="two-col",
        ),
        ui.p("A word has no fixed value. The model also looks at neighboring words and short phrases, so the same name "
             "can settle the answer next to one ending and be outweighed next to another.", class_="takeaway"),
    ]


@functools.cache
def swap_scores() -> np.ndarray:
    """(names, endings, versions) probabilities of every combination."""
    lines = [clean(explore.shepherd(n, e)) for n in explore.NAMES for e in explore.ENDINGS]
    return model.probs(lines).reshape(len(explore.NAMES), len(explore.ENDINGS), -1)


def printed_in(line: str) -> list[str]:
    return [c for c, row in OPENING.items() if clean(row["display"]) == clean(line)]


def line_view(name: int, ending: int) -> ui.Tag:
    line = explore.shepherd(explore.NAMES[name], explore.ENDINGS[ending])
    real, p = printed_in(line), swap_scores()[name, ending]
    note = f"This is the real line in the {join_words(real, 'and')}." if real else "None of the versions reads exactly like this."
    return ui.div(ui.p(line, class_="scripture swapped"), verdict(p), prob_bar(p), ui.p(note, class_="note"))


def grid_view(name: int, ending: int) -> ui.Tag:
    rows = []
    for i, n in enumerate(explore.NAMES):
        cells = []
        for j, e in enumerate(explore.ENDINGS):
            p, real = swap_scores()[i, j], printed_in(explore.shepherd(n, e))
            code = CODES[int(p.argmax())]
            cells.append(ui.tags.td(tag(code), ui.span(f"{100 * p.max():.0f}%", class_="value"),
                                    ui.span(f"real: {', '.join(real)}" if real else "", class_="real"),
                                    data_version=code, class_="swap" + (" now" if (i, j) == (name, ending) else ""),
                                    style=f"--a: {0.35 * p.max():.3f}"))
        rows.append(ui.tags.tr(ui.tags.th(n, scope="row"), *cells))
    head = ui.tags.tr(ui.tags.th(), *[ui.tags.th(f"… {e}", scope="col") for e in explore.ENDINGS])
    return ui.div(ui.div(ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*rows), class_="swaps"), class_="scroll"),
                  ui.p("The model's answer for each pair of choices. Yours is outlined.", class_="note"))


SEARCHES = ("unto", "hath", "jehovah", "assembly", "behold", "dont")


def step_giveaways() -> list:
    searches = [w for w in SEARCHES if w in TOUR.usage]
    return [
        ui.p("Repeat the delete-a-word test on thousands of verses, and each version's habits show up. Some are "
             "spellings, some are grammar, some are a translator's favorite word."),
        version_picker("tour_version", "Giveaway words of", CODES, CODES[0]),
        ui.div(
            ui.div(ui.output_ui("tour_giveaways"), class_="vcard"),
            ui.div(ui.p("Look up a word", class_="eyebrow"),
                   ui.input_text("tour_word", ui.span("Word", class_="visually-hidden"), value=searches[0] if searches else "", width="100%"),
                   ui.div(*[ui.input_action_button(f"tour_word_{w}", w, class_="btn-chip") for w in searches], class_="chips"),
                   ui.output_ui("tour_usage"), class_="vcard"),
            class_="two-col",
        ),
        ui.p("A common word isn't always a strong clue, and a strong clue isn't always common. The best giveaways are "
             "words one version uses where the others would write something else. Even a word that all of them use can "
             "be a clue, through the words around it.", class_="takeaway"),
    ]


def count_in(share: float) -> str:
    """A share of verses as "12 in 1,000"."""
    n = 1000 * share
    return f"{n:.0f}" if n >= 9.95 else f"{n:.1f}" if n >= 0.05 else "0" if n == 0 else "<0.1"


def giveaways_view(code: str) -> ui.Tag:
    words = TOUR.giveaways[code]
    most = max(g.pull for v in TOUR.giveaways.values() for g in v)
    cells = [ui.span("Word", class_="col"), ui.span("Pull toward the version", class_="col"),
             ui.span("Verses in 1,000", class_="col num")]
    for g in words:
        cells += [ui.span(g.word, class_="name word"),
                  ui.div(ui.div(class_="fill", data_version=code, style=f"width: {100 * g.pull / most:.1f}%"), class_="track",
                         title=f"Deleting it divides the odds of {code} by {np.exp(g.pull):.1f} on average"),
                  ui.span(ui.tags.b(count_in(g.here)), f" vs {count_in(g.elsewhere)}", class_="value",
                          title=f"{count_in(g.here)} in the {code}, {count_in(g.elsewhere)} in the others on average")]
    return ui.div(
        ui.p(f"What gives the {VERSIONS[code].name} away", class_="eyebrow"),
        ui.div(*cells, class_="prob-rows giveaways"),
        ui.p(f"The longest bar is the strongest: deleting “{words[0].word}” divides the odds of {code} by "
             f"{np.exp(words[0].pull):.0f} on average. The numbers compare how often the {code} and the other versions use "
             "the word. Apostrophes are gone, as in everything the model reads.", class_="note"),
    )


def usage_view(text: str) -> ui.Tag:
    words = clean(text).split()
    if not words:
        return ui.p("Type a word to see which versions use it.", class_="note")
    word = words[0]
    if word not in TOUR.usage:
        return ui.p(f"“{word}” is in fewer than five verses, or in none.", class_="note")
    share = TOUR.usage[word]
    cells = []
    for i, code in enumerate(CODES):
        cells += [ui.span(code, class_="name" + (" top" if i == share.argmax() else ""), title=VERSIONS[code].title),
                  ui.div(ui.div(class_="fill", data_version=code, style=f"width: {100 * share[i] / share.max():.1f}%"), class_="track"),
                  ui.span(count_in(share[i]), class_="value" + (" top" if i == share.argmax() else ""))]
    return ui.div(ui.p(f"Verses in 1,000 that contain “{word}”", class_="chart-title"), ui.div(*cells, class_="prob-rows"))


def step_family() -> list:
    takeaway = ("The model's mistakes follow the family. It rarely mixes up versions that sound different, and most of its "
                "errors are between close relatives.")
    if {"KJV", "WBT"} <= set(CODES):
        takeaway += (" But closeness isn't everything. Webster's keeps nearly all of the King James wording, yet it makes the same "
                     "few changes everywhere, such as dropping “unto”, and those are easy to spot.")
    return [
        ui.p("Several of these versions are revisions of one another, and keep most of the wording. The more words two "
             "versions share, the fewer clues are left to tell them apart."),
        version_picker("tour_relative", "Compare the others with", CODES, CODES[0]),
        ui.div(
            ui.div(ui.p("Who sounds like whom", class_="eyebrow"), ui.output_ui("tour_tree"), class_="vcard"),
            ui.div(ui.output_ui("tour_relatives"), class_="vcard"),
            class_="two-col",
        ),
        ui.p(takeaway, class_="takeaway"),
    ]


def tree_view(selected: str) -> ui.Tag:
    """The similarity tree as SVG: versions that join further right share more words."""
    root, row_h, left, right = explore.tree(TOUR.shared), 34, 12, 250
    scale = (right - left) / (np.ceil(root.height * 10) / 10)
    x = lambda h: right - h * scale  # noqa: E731
    order, lines = root.members, []

    def draw(node: explore.Node) -> float:
        """Draws the branch and returns its vertical position."""
        if not node.children:
            return order.index(node.members[0]) * row_h + row_h / 2
        ys = [draw(child) for child in node.children]
        lines.append(f"M{x(node.height):.1f} {ys[0]:.1f}V{ys[1]:.1f}")
        lines.extend(f"M{x(node.height):.1f} {y:.1f}H{x(child.height):.1f}" for y, child in zip(ys, node.children))
        return sum(ys) / 2

    draw(root)
    bottom = len(order) * row_h
    labels = []
    for i, k in enumerate(order):
        v, y = VERSIONS[CODES[k]], i * row_h + row_h / 2
        cls = "leaf now" if v.code == selected else "leaf"
        labels.append(f'<g class="{cls}" data-version="{v.code}"><circle cx="{right + 8}" cy="{y}" r="5"/>'
                      f'<text x="{right + 20}" y="{y + 4.5}">{html.escape(v.name)}</text></g>')
    ticks = np.arange(0, root.height + 0.1, 0.1)
    axis = "".join(f'<text class="tick" x="{x(t):.1f}" y="{bottom + 20}" text-anchor="middle">{100 - 100 * t:.0f}%</text>'
                   f'<path class="grid" d="M{x(t):.1f} 0V{bottom + 4}"/>' for t in ticks if x(t) >= left - 1)
    alt = "Similarity tree. " + " ".join(
        f"{VERSIONS[a].name} shares most words with {VERSIONS[b].name}." for a, b in
        ((c, CODES[int(np.argmax(np.where(np.arange(len(CODES)) == i, 0, TOUR.shared[i])))]) for i, c in enumerate(CODES)))
    svg = (f'<svg class="tree" viewBox="-6 0 484 {bottom + 28}" role="img" aria-label="{html.escape(alt)}">{axis}'
           f'<path class="branch" d="{"".join(lines)}"/>{"".join(labels)}</svg>')
    return ui.div(ui.HTML(svg), ui.p("The axis shows the share of words in common where two branches meet. The tree groups versions by "
                                     "wording. It isn't a history of who revised whom.", class_="note"))


def relatives_view(code: str) -> ui.Tag:
    k, counts = CODES.index(code), CONFUSION[True]
    taken = counts[k] / max(counts[k].sum(), 1)
    cells = [ui.span("Version", class_="col"), ui.span("Words in common", class_="col"), ui.span("Taken for it", class_="col")]
    for i in np.argsort(-TOUR.shared[k]):
        if i == k:
            continue
        c = CODES[i]
        cells.append(ui.span(c, class_="name", title=VERSIONS[c].title))
        for share in (TOUR.shared[k][i], taken[i]):
            label = f"{100 * share:.0f}%" if share >= 0.005 else "<1%" if share else "0%"
            cells.append(ui.div(ui.div(ui.div(class_="fill", data_version=c, style=f"width: {100 * share:.1f}%"), class_="track"),
                                ui.span(label, class_="value"), class_="measure"))
    return ui.div(
        ui.p(f"{VERSIONS[code].name} and the others", class_="eyebrow"),
        ui.div(*cells, class_="prob-rows relatives"),
        ui.p(f"The model recognizes {100 * taken[k]:.0f}% of {code} verses. “Taken for it” is the share it mistook for each "
             "other version. Verses that read the same in two versions are left out.", class_="note"),
    )


def step_more_text() -> list:
    return [
        ui.p("One verse can be ambiguous even for an expert. The same small hints add up over a longer passage, because "
             "the model can combine its verdict on each verse. Move the slider to let it read on."),
        ui.div(
            ui.div(ui.input_slider("tour_length", "Verses read", 1, PASSAGE, 1, step=1, ticks=False, width="100%"),
                   ui.output_ui("tour_passage"),
                   ui.input_action_button("tour_another", "Another passage", class_="btn-quiet"), class_="vcard"),
            ui.div(ui.output_ui("tour_sum"), class_="vcard"),
            class_="two-col",
        ),
    ]


def sum_view(q: Question, shown: int) -> ui.Tag:
    average, p = pool("all").accuracy, q.p[shown - 1]
    tips = [f"{n} verse{'s' if n > 1 else ''}: right {100 * a:.0f}% of the time" for n, a in enumerate(average, start=1)]
    return ui.div(
        ui.p(f"Its answer after {shown} verse{'s' if shown > 1 else ''}", class_="eyebrow"),
        verdict(p, q.truth), prob_bar(p, q.choices, before=q.p[0]),
        ui.p("The ticks mark the answer after the first verse.", class_="note"),
        ui.p("How often it is right, over all passages", class_="eyebrow"),
        column_chart(average, tips, shown),
        ui.p("Number of verses read. Passages start with a verse whose wording is unique, and the model never trained on them.",
             class_="note"),
    )


@functools.cache
def slow_start() -> Question:
    """The first passage: one the model gets wrong from one verse, and right for good from the third."""
    p = pool("all")
    rng = random.Random(23)
    for _ in range(2000):
        q = p.draw(rng)
        picks = [q.model_pick(n) for n in range(1, PASSAGE + 1)]
        if picks[0] != q.truth and set(picks[2:]) == {q.truth} and q.p[-1].max() > .95:
            return q
    return p.draw(rng)


def step_trust() -> list:
    bands = explore.reliability(_p[_cv & ~_shared], _truth[_cv & ~_shared])
    everyday = model.explain(TRY_TEXT)
    rows = [ui.span("Model says", class_="col"), ui.span("How often it is right", class_="col"), ui.span("Verses", class_="col num")]
    for b in bands:
        tip = f"Average confidence {100 * b.claimed:.0f}%, right {100 * b.right:.0f}% of the time"
        rows += [ui.span(f"{100 * b.low:.0f}–{100 * b.high:.0f}%", class_="name"),
                 ui.div(ui.div(ui.div(class_="fill", style=f"width: {100 * b.right:.1f}%"),
                               ui.div(class_="was", style=f"left: {100 * b.claimed:.1f}%"), class_="track"),
                        ui.span(f"{100 * b.right:.0f}%", class_="value"), class_="measure", title=tip),
                 ui.span(f"{b.count:,}", class_="value")]
    shared = float(_shared[_cv].mean())
    limits = [ui.div(ui.h3("It only knows its own versions"),
                     ui.p(f"“{TRY_TEXT}”", class_="scripture"), verdict(everyday.p),
                     ui.p("That isn't a Bible verse, but the model has no way to say so. It has to pick a version, and its "
                          "confidence means nothing here.", class_="note"), class_="vcard")]
    if shared:
        limits.insert(0, ui.div(ui.h3("Some verses can't be told apart"),
                                ui.p(f"{100 * shared:.0f}% of verses read word for word the same in at least one other version. "
                                     f"Even a perfect model would get no more than {100 * CEILING:.0f}% of all verses right."), class_="vcard"))
    return [
        ui.p("A useful model also knows when it might be wrong. Here are its held-out predictions grouped by how sure it "
             "was. If its confidence is honest, each bar ends at the tick."),
        ui.div(
            ui.div(ui.div(*rows, class_="prob-rows trust"),
                   ui.p("The tick is the average confidence of the group. Verses that read the same in two versions are left out.",
                        class_="note"), class_="vcard"),
            ui.div(*limits, class_="stack"),
            class_="two-col",
        ),
        ui.div(ui.input_action_button("tour_game", "Now try to beat it", class_="btn-main"),
               ui.input_action_button("tour_lookup", "Look up a verse", class_="btn-quiet"), class_="after finish"),
    ]


STEPS = [
    ("Reading", "What the model reads", step_reading),
    ("Words", "Take a word away", step_words),
    ("Context", "Change the words", step_swap),
    ("Habits", "Every version has giveaway words", step_giveaways),
    ("Family", "Close relatives are hard to tell apart", step_family),
    ("More text", "Let it read on", step_more_text),
    ("Trust", "When to believe it", step_trust),
]


def tour_panel() -> ui.Tag:
    def step(i: int, title: str, body: list) -> ui.Tag:
        back = ui.input_action_button(f"tour_back_{i}", "Back", class_="btn-quiet tour-nav") if i else None
        ahead = (ui.input_action_button(f"tour_next_{i}", f"Next: {STEPS[i + 1][1][0].lower()}{STEPS[i + 1][1][1:]}",
                                        class_="btn-main tour-nav") if i + 1 < len(STEPS) else None)
        return ui.nav_panel(None, ui.h2(title, class_="ref"), *body, ui.div(back, ahead, class_="step-buttons"), value=str(i))

    return ui.nav_panel(TOUR_TAB, ui.div(
        ui.div(ui.input_radio_buttons("tour_step", ui.span("Step", class_="visually-hidden"),
                                      {str(i): ui.TagList(ui.span(str(i + 1), class_="number"), short)
                                       for i, (short, _, _) in enumerate(STEPS)}, inline=True, width="100%"), class_="stepper"),
        ui.navset_hidden(*[step(i, title, body()) for i, (_, title, body) in enumerate(STEPS)], id="tour_panels"),
        id="tour",
    ))


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
metrics = model.spec.get("metrics") or []
model_line = [ui.span("Model", class_="eyebrow inline"), ui.span(model.name, class_="model-name")]
model_line += [ui.span(f"{100 * m['value']:.1f}% {m['label']}") for m in metrics]
NOTICES = {
    "preview": "Preview: the model behind this page is a stand-in, so its predictions and scores are only placeholders.",
    "candidate": "Work in progress: this model is tuned but not final, and it has not been scored on the test set.",
}
if STATUS != "final":
    model_line.append(ui.span("preview" if STATUS == "preview" else "in progress", class_="pill"))
banner = [ui.div(NOTICES[STATUS], class_="banner")] if STATUS in NOTICES else []
version_list = join_words(
    [f"{'' if chr(39) + 's ' in v.name else 'the '}{v.name} ({v.code}, {v.year})" for v in VERSIONS.values()], "or"
)

masthead = ui.div(
    ui.h1("Bible Version Classifier"),
    ui.p(
        f"A text classifier that reads a Bible verse and guesses which of {NUMBER_WORDS.get(len(CODES), len(CODES))} "
        f"English translations it comes from: {version_list}. It learns from words and short phrases, "
        "such as archaic forms like ", ui.em("hath"), " and ", ui.em("thou"), " against modern ones like ",
        ui.em("has"), " and ", ui.em("you"), ".",
        class_="lede",
    ),
    ui.div(*model_line, class_="model-line"),
    ui.div(
        *([ui.input_action_link("open_tour", "See how it decides, step by step")] if HAS_TOUR else []),
        *([ui.input_action_link("open_game", "Can you beat the model? Play a quick guessing game")] if HAS_GAME else []),
        class_="play-link",
    ) if HAS_TOUR or HAS_GAME else None,
    *banner,
    class_="masthead",
)

lookup = ui.nav_panel(
    LOOKUP_TAB,
    ui.div(
        ui.input_select("book", "Book", BOOK_CHOICES, selected="19"),
        ui.input_select("chapter", "Chapter", []),
        ui.input_select("verse", "Verse", []),
        ui.div(
            ui.input_action_button("random", "Random verse", class_="btn-quiet"),
            *([ui.input_action_button("miss", "Random miss", class_="btn-quiet",
                                      title="A verse the held-out prediction got wrong")] if len(MISSES) else []),
            class_="buttons",
        ),
        class_="controls",
    ),
    ui.output_ui("verse_heading"),
    ui.output_ui("verse_cards") if AS_CARDS
    else ui.div(ui.output_ui("verse_cards"), ui.output_ui("verse_detail"), class_="list-detail"),
    shading_key(),
)

own_text = ui.nav_panel(
    "Try any text",
    ui.div(
        ui.div(
            ui.input_text_area("text", "Paste a verse from any translation, or any English text",
                               value=EXAMPLES[0][2], rows=6, width="100%", resize="vertical"),
            ui.p("Or try John 3:16 from a translation the model never saw:" if UNSEEN else "Or try something else:",
                 class_="note"),
            ui.div(*[ui.input_action_button(f"ex{i}", short, class_="btn-chip", title=long)
                     for i, (short, long, _) in enumerate(EXAMPLES)], class_="chips"),
            ui.p(f"The model knows only {NUMBER_WORDS.get(len(CODES), len(CODES))} answers, so every text is forced into "
                 f"{join_words(CODES, 'or')}.", class_="note"),
        ),
        ui.div(ui.output_ui("own_result"), class_="vcard"),
        class_="two-col",
    ),
)


results = ui.nav_panel(
    "Results",
    ui.output_ui("results_summary"),
    ui.input_switch("unique_only", "Leave out verses that read the same in two or more versions", True, width="auto")
    if _shared.any() else None,
    ui.output_ui("results_matrix"),
    ui.p("Each row shows what the verses of one version were taken for. The outlined cells are correct. Every "
         "prediction comes from a cross-validation model that never saw the verse, so these figures can differ "
         "slightly from the score at the top, which averages separate runs.", class_="note"),
)


game_panel = ui.nav_panel(GAME_TAB, ui.div(ui.output_ui("game_view"), id="game"))


def about_panel() -> ui.Tag:
    score = "; ".join(f"**{100 * m['value']:.1f} %** {m['label']}" for m in metrics) or "no score reported yet"
    sealed = (
        "The test set is sealed until the final model is chosen, so the app reports no test results and "
        "leaves test verses unscored."
        if SEALED
        else "The test set has been opened, so test verses show the final model's predictions."
    )
    test_note = "" if SEALED else f" Test verses are scored by the {FULL_MODEL}."
    game_note = (
        f"- In *{GAME_TAB}*, the answers are the same held-out predictions, narrowed down to the versions on offer.\n"
        "  For several verses, the model adds up its log-probabilities.\n"
        if HAS_GAME
        else ""
    )
    tour_note = (
        f"- In *{TOUR_TAB}*, the giveaway words come from deleting every word of up to 2,000 verses per version, one at a time.\n"
        "  Shared wording and word counts cover every verse outside the test set.\n"
        if HAS_TOUR
        else ""
    )
    left_out = (
        "Verses that read the same in both translations are left out, since nothing could tell them apart."
        if TWO
        else "Some verses read the same in two or more translations. Nothing can tell those apart, and the verse "
        "pages point them out."
    )
    return ui.div(
        ui.markdown(
            f"""
### The model

**{model.name}.** {model.display.get('summary', '')}

- Trained on the {model.display.get('trained_on', 'training verses')}: {score}.
- {sealed}
- Under *Look up a verse*, every headline prediction is for a verse the model never trained on.{test_note}
  Training verses are scored by cross-validation: the model that made the prediction was trained on the
  other four-fifths of the data. The {FULL_MODEL} has seen those verses, so its own figure is shown underneath for comparison.
{game_note}{tour_note}- Word shading deletes each word in turn and measures the change in the model's log-odds.

### Data and cleaning

The {join_words(CODES, 'and')} texts come from the [Bible Corpus](https://www.kaggle.com/datasets/oswinrh/bible) on Kaggle.
Before the model reads a verse, footnotes and punctuation are removed and everything is lowercased, exactly as
in training. {left_out}

### How it runs

The app runs entirely in your browser with [Shinylive](https://shiny.posit.co/py/docs/shinylive.html), so
nothing you type is sent anywhere. The model is re-implemented in NumPy, and the export step checks that it
matches the original on every verse.

This is a machine-learning project, not a religious resource. The code, the R cleaning script and the full
analysis are on [GitHub]({REPO_URL}).
"""
        ),
        class_="prose",
    )


def version_colors() -> str:
    return "\n".join(f'[data-version="{v.code}"] {{ --c: {v.color}; }}' for v in VERSIONS.values())


footer_note = f"The {join_words(CODES, 'and')} texts are in the public domain"
footer_note += " (the KJV is under Crown copyright in the UK)." if "KJV" in CODES else "."

# A new round or step starts at the top of the game or the tour, wherever the button was.
SCROLL_TO_TOP = """
document.addEventListener("click", e => {
  const button = e.target.closest(".game-nav, .tour-nav");
  if (button)
    setTimeout(() => {
      const top = document.getElementById(button.matches(".game-nav") ? "game" : "tour");
      if (top.getBoundingClientRect().top < 0) top.scrollIntoView({behavior: "smooth", block: "start"});
    }, 300);
});
"""

# On a phone the details sit below the list, so bring them into view after a pick.
SCROLL_TO_DETAIL = """
document.addEventListener("change", e => {
  if (e.target.name === "pick" && window.innerWidth <= 640)
    setTimeout(() => document.getElementById("verse_detail").scrollIntoView({behavior: "smooth", block: "start"}), 300);
});
"""

app_ui = ui.page_fixed(
    ui.head_content(
        ui.tags.link(rel="preconnect", href="https://fonts.gstatic.com", crossorigin=""),
        ui.tags.link(
            rel="stylesheet",
            href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;"
            "0,8..60,600;1,8..60,400&family=Inter:wght@400;500;600&display=swap",
        ),
        ui.tags.style((HERE / "style.css").read_text(encoding="utf-8") + version_colors()),
        ui.tags.script(SCROLL_TO_DETAIL),
        ui.tags.script(SCROLL_TO_TOP),
        ui.tags.meta(name="description", content=f"An interactive Bible version classifier: {join_words(CODES, 'or')}?"),
    ),
    masthead,
    ui.navset_underline(lookup, *([tour_panel()] if HAS_TOUR else []), own_text,
                        *([game_panel] if HAS_GAME else []), *([results] if CONFUSION[False].any() else []),
                        ui.nav_panel("About", about_panel()), id="tabs"),
    ui.div(
        ui.a("Source on GitHub", href=REPO_URL, target="_blank"),
        ui.span(footer_note),
        class_="footer",
    ),
    title="Bible Version Classifier",
)


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #
def server(input, output, session):
    # Chapter/verse to select once the dependent menus refresh; opens on Psalm 23:1.
    pending: dict[str, str] = {"chapter": "23", "verse": "1"}
    shown: dict[str, str] = {"version": CODES[0]}  # the version open in the detail view
    filled: dict[str, tuple[str, str] | None] = {"verses_for": None}

    def go_to(verse_id: int) -> None:
        book, rest = divmod(int(verse_id), 1_000_000)
        chapter, verse = divmod(rest, 1_000)
        pending.update(chapter=str(chapter), verse=str(verse))
        if input.book() == str(book):
            set_chapters(str(book))
        else:
            ui.update_select("book", selected=str(book))

    def set_chapters(book: str) -> None:
        choices = [str(c) for c in sorted(verses.loc[verses["book"] == int(book), "chapter"].unique())]
        chapter = pending.pop("chapter", None)
        chapter = chapter if chapter in choices else choices[0]
        ui.update_select("chapter", choices=choices, selected=chapter)
        set_verses(book, chapter)

    def set_verses(book: str, chapter: str) -> None:
        rows = verses[(verses["book"] == int(book)) & (verses["chapter"] == int(chapter))]
        choices = [str(v) for v in sorted(rows["verse"].unique())]
        verse = pending.pop("verse", None)
        ui.update_select("verse", choices=choices, selected=verse if verse in choices else choices[0])
        filled["verses_for"] = (book, chapter)

    @reactive.effect
    @reactive.event(input.book)
    def _():
        set_chapters(input.book())

    @reactive.effect
    @reactive.event(input.chapter)
    def _():
        # Skip when the verse menu was already filled for this chapter (e.g. by `go_to`).
        if input.chapter() and filled["verses_for"] != (input.book(), input.chapter()):
            set_verses(input.book(), input.chapter())

    @reactive.effect
    @reactive.event(input.random)
    def _():
        go_to(random.choice(verses["id"].unique()))

    if len(MISSES):
        @reactive.effect
        @reactive.event(input.miss)
        def _():
            verse_id, shown["version"] = random.choice(MISSES)
            go_to(verse_id)

    @reactive.calc
    def current() -> pd.DataFrame:
        if not (input.chapter() and input.verse()):
            return verses.iloc[0:0]
        return verses[
            (verses["book"] == int(input.book()))
            & (verses["chapter"] == int(input.chapter()))
            & (verses["verse"] == int(input.verse()))
        ]

    @render.ui
    def verse_heading():
        rows = current()
        if rows.empty:
            return ui.div()
        r = rows.iloc[0]
        return ui.h2(f"{BOOKS[r['book'] - 1]} {r['chapter']}:{r['verse']}", class_="ref")

    @render.ui
    def verse_cards():
        rows = current()
        if rows.empty:
            return ui.div()
        by_version = {r["version"]: r for _, r in rows.iterrows()}
        absent = [c for c in CODES if c not in by_version]
        note = [ui.p(f"No matching verse in {join_words(absent, 'or')}.", class_="note")] if absent else []
        present = [c for c in CODES if c in by_version]
        if AS_CARDS:
            return ui.div(ui.div(*[verse_card(by_version[c]) for c in present], class_="two-col"), *note)
        pick = shown["version"] if shown["version"] in present else present[0]
        return ui.div(ui.input_radio_buttons("pick", "Pick a version to see why", selected=pick, width="100%",
                                             choices={c: verse_row(by_version[c]) for c in present}), *note)

    @reactive.effect
    @reactive.event(input.pick)
    def _():
        shown["version"] = input.pick()

    @render.ui
    def verse_detail():
        rows = current()
        row = rows[rows["version"] == input.pick()]
        return ui.div() if AS_CARDS or row.empty else verse_card(row.iloc[0], with_text=False)

    @render.ui
    def results_summary():
        unique, everything = accuracy(CONFUSION[True]), accuracy(CONFUSION[False])
        boxes = [(unique if _shared.any() else everything, "of held-out verses identified correctly"
                  + (", leaving out shared wording" if _shared.any() else ""))]
        if _shared.any():
            boxes.append((everything, "counting every verse. Identical wording in two or more versions caps any model "
                                      f"at {100 * CEILING:.1f}%"))
        boxes.append((1 / len(CODES), "expected from guessing at random"))
        return ui.div(*[ui.div(ui.div(f"{100 * v:.1f}%", class_="figure"), ui.div(label, class_="note"), class_="stat")
                        for v, label in boxes], class_="stats")

    @render.ui
    def results_matrix():
        return results_table(bool(input.unique_only()) if _shared.any() else False)

    for i, (_, _, text) in enumerate(EXAMPLES):
        def make(i=i, text=text):
            @reactive.effect
            @reactive.event(input[f"ex{i}"])
            def _():
                ui.update_text_area("text", value=text)
        make()

    @render.ui
    def own_result():
        text = input.text().strip()
        if not text:
            return ui.p("Paste some text to see a prediction.", class_="note")
        ex = model.explain(text)
        return ui.div(
            ui.p("Prediction", class_="eyebrow"),
            verdict(ex.p),
            prob_bar(ex.p),
            ui.p(f"{sum(ex.known)} of {len(ex.words)} words are in the model's vocabulary.", class_="note"),
            ui.p("Word influence", class_="eyebrow"),
            word_view(ex),
        )

    # The tour. Each step is a hidden panel, so its outputs wait until the step is opened.
    if HAS_TOUR:
        tour_question = reactive.value(None)  # None: the default passage

        def on_click(button: str, action) -> None:
            @reactive.effect
            @reactive.event(input[button])
            def _():
                action()

        def go_to_step(i: int):
            return lambda: ui.update_radio_buttons("tour_step", selected=str(i))

        def open_tab(name: str):
            return lambda: ui.update_navset("tabs", selected=name)

        on_click("open_tour", open_tab(TOUR_TAB))
        on_click("tour_game", open_tab(GAME_TAB))
        on_click("tour_lookup", open_tab(LOOKUP_TAB))
        for i in range(len(STEPS)):
            if i:
                on_click(f"tour_back_{i}", go_to_step(i - 1))
            if i + 1 < len(STEPS):
                on_click(f"tour_next_{i}", go_to_step(i + 1))
        for w in SEARCHES:
            if w in TOUR.usage:
                on_click(f"tour_word_{w}", lambda w=w: ui.update_text("tour_word", value=w))

        @reactive.effect
        @reactive.event(input.tour_step)
        def _():
            ui.update_navset("tour_panels", selected=input.tour_step())

        @render.ui
        def tour_reading():
            return reading_view(input.tour_read())

        @reactive.calc
        def tour_verse() -> pd.Series:
            return find_row(explore.EXAMPLES[input.tour_example()], input.tour_example())

        @reactive.calc
        def tour_explained() -> Explanation:
            return model.explain(tour_verse()["display"])

        @reactive.calc
        def dropped() -> list[int]:
            return sorted(i for i in map(int, input.tour_drop() or ()) if i < len(tour_explained().words))

        @render.ui
        def tour_words():
            return words_view(tour_explained(), ref(tour_verse()))

        @render.ui
        def tour_without():
            return without_view(tour_explained(), dropped(), tour_verse()["version"])

        def drop_strongest() -> None:
            ex, gone = tour_explained(), dropped()
            kept = [i for i in range(len(ex.words)) if i not in gone]
            if len(kept) > 1:
                now = model.explain(explore.without(ex.words, gone))
                ui.update_checkbox_group("tour_drop", selected=[str(i) for i in gone + [kept[int(now.influence.argmax())]]])

        on_click("tour_strongest", drop_strongest)
        on_click("tour_restore", lambda: ui.update_checkbox_group("tour_drop", selected=[]))

        @render.ui
        def tour_line():
            return line_view(int(input.tour_name()), int(input.tour_ending()))

        @render.ui
        def tour_grid():
            return grid_view(int(input.tour_name()), int(input.tour_ending()))

        @render.ui
        def tour_giveaways():
            return giveaways_view(input.tour_version())

        @render.ui
        def tour_usage():
            return usage_view(input.tour_word())

        @render.ui
        def tour_tree():
            return tree_view(input.tour_relative())

        @render.ui
        def tour_relatives():
            return relatives_view(input.tour_relative())

        def another_passage() -> None:
            tour_question.set(pool("all").draw(random.Random()))
            ui.update_slider("tour_length", value=1)

        on_click("tour_another", another_passage)

        @render.ui
        def tour_passage():
            q = tour_question() or slow_start()
            row = verses.iloc[q.rows[0]]
            return ui.div(ui.div(tag(q.truth), ui.span(f"{VERSIONS[q.truth].name}, from {ref(row)}", class_="edition"), class_="card-head"),
                          passage(q, input.tour_length()))

        @render.ui
        def tour_sum():
            return sum_view(tour_question() or slow_start(), input.tour_length())

    # The game. `question` is None on the start screen; a round is over once its answer is in `rounds`.
    level = reactive.value(None)
    question = reactive.value(None)
    shown_verses = reactive.value(1)
    rounds = reactive.value([])  # one dict per answered round: ref, truth, you, model
    finished = reactive.value(False)
    used: set[int] = set()  # verse ids already asked in this visit

    def deal() -> None:
        q = pool(level()).draw(random.Random(), used)
        used.add(int(verses["id"].iloc[q.rows[0]]))
        question.set(q)
        shown_verses.set(1)

    def start_game(key: str) -> None:
        level.set(key)
        rounds.set([])
        finished.set(False)
        deal()

    def answered() -> bool:
        """Whether the current question has been answered (each round adds one entry)."""
        return bool(rounds()) and rounds()[-1]["question"] is question()

    @reactive.effect
    @reactive.event(input.open_game)
    def _():
        ui.update_navset("tabs", selected=GAME_TAB)

    for key in LEVELS:
        def make_play(key=key):
            @reactive.effect
            @reactive.event(input[f"play_{key}"])
            def _():
                start_game(key)
        make_play()

    for code in CODES:
        def make_guess(code=code):
            @reactive.effect
            @reactive.event(input[f"guess_{code}"])
            def _():
                q = question()
                if q is None or answered():  # a double click
                    return
                rounds.set(rounds() + [dict(question=q, ref=ref(verses.iloc[q.rows[0]]), truth=q.truth, you=code,
                                            model=q.model_pick(shown_verses()))])
        make_guess()

    @reactive.effect
    @reactive.event(input.more_text)
    def _():
        if not answered():
            shown_verses.set(min(shown_verses() + 1, MAX_SHOWN))

    @reactive.effect
    @reactive.event(input.next_round)
    def _():
        if not answered():
            return
        if len(rounds()) == ROUNDS:
            finished.set(True)
        else:
            deal()

    @reactive.effect
    @reactive.event(input.again)
    def _():
        start_game(level())

    @reactive.effect
    @reactive.event(input.levels)
    def _():
        question.set(None)
        finished.set(False)

    @render.ui
    def game_view():
        q = question()
        if q is None:
            return game_start()
        if finished():
            return game_over(rounds())
        return (game_reveal if answered() else game_question)(q, shown_verses(), rounds())


app = App(app_ui, server)
