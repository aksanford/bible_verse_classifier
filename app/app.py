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

import html
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

from models import Explanation, load_model
from versions import join_words, load_versions, select

HERE = Path(__file__).parent
REPO_URL = "https://github.com/aksanford/bible_verse_classifier"

BUNDLE = Path(os.environ.get("APP_BUNDLE") or HERE)  # holds model/ and data/
model = load_model(BUNDLE / "model")
CODES = model.classes
REGISTRY = load_versions()
VERSIONS = {v.code: v for v in select(REGISTRY, CODES)}
TWO = len(CODES) == 2
FULL_MODEL = "final model" if model.display.get("status") == "final" else "stand-in model"
P_COLS, CV_COLS = [f"p_{c}" for c in CODES], [f"cv_{c}" for c in CODES]

verses = pd.read_csv(BUNDLE / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
verses["same_as"] = verses["same_as"].fillna("")  # other versions with the same words, e.g. "ASV WBT"


def find_misses() -> list[int]:
    """Verses with a wrong held-out prediction: from cross-validation, or the final model on test verses.

    Taking a version for another one with the same words is not counted: no model could do better.
    """
    wrong = pd.Series(False, index=verses.index)
    for cols, rows in ((CV_COLS, verses[CV_COLS[0]].notna()), (P_COLS, verses["split"].eq("test") & verses[P_COLS[0]].notna())):
        if rows.any():
            guess = verses.loc[rows, cols].idxmax(axis=1).str.split("_").str[1]
            wrong[rows] = [g != v and g not in s.split()
                           for g, v, s in zip(guess, verses.loc[rows, "version"], verses.loc[rows, "same_as"])]
    return verses.loc[wrong, "id"].drop_duplicates().tolist()


MISSES = find_misses()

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


def prob_bar(p: np.ndarray) -> ui.Tag:
    """Two versions share one split bar; more get one labelled bar each, most likely first."""
    if TWO:
        return ui.div(
            ui.div(
                *[ui.div(class_="seg", data_version=c, style=f"flex-basis: {100 * q:.2f}%") for c, q in zip(CODES, p)],
                class_="bar",
                role="img",
                aria_label=", ".join(f"P({c}) {pct(q)}" for c, q in zip(CODES, p)),
            ),
            ui.div(*[ui.span(f"{c} {pct(q)}") for c, q in zip(CODES, p)], class_="bar-labels"),
        )
    cells = []
    for rank, i in enumerate(np.argsort(-p)):
        code, top = CODES[i], " top" if rank == 0 else ""
        cells += [
            ui.span(code, class_=f"name{top}", title=VERSIONS[code].title),
            ui.div(ui.div(class_="fill", data_version=code, style=f"width: {100 * p[i]:.2f}%"), class_="track"),
            ui.span(pct(p[i]), class_=f"value{top}"),
        ]
    return ui.div(*cells, class_="prob-rows")


def verdict(p: np.ndarray, truth: str | None = None, same_as: Sequence[str] = ()) -> ui.Tag:
    label = CODES[int(p.argmax())]
    parts = [tag(label), ui.span(f"{pct(p.max())} confident", class_="conf")]
    if truth is not None:
        text, kind = ("✓ correct", "ok") if label == truth else ("= same wording", "same") if label in same_as else ("✗ wrong", "bad")
        parts.append(ui.span(text, class_=f"outcome {kind}"))
    return ui.div(*parts, class_="verdict")


def word_view(ex: Explanation) -> ui.Tag:
    """The cleaned words, each shaded by how far deleting it moves the prediction."""
    if not ex.words:
        return ui.p("Nothing left to read after cleaning.", class_="note")
    chips, top = [], CODES.index(ex.label)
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
    note = [ui.p(f"Only the first {len(ex.words)} words are read.", class_="note")] if ex.truncated else []
    return ui.div(ui.div(ui.HTML(" ".join(chips)), class_="words"), *note)


def shading_key() -> ui.Tag:
    return ui.div(
        *[ui.span(f"toward {c}", class_="w", style="--a:.45", data_version=c) for c in CODES],
        ui.span("unknown word", class_="w unk"),
        ui.span("Word shading shows how much deleting each word would change the prediction. A word is tinted in the "
                "color of the version it points to. Hover a word for numbers.",
                class_="note"),
        class_="key",
    )


def verse_card(row: pd.Series) -> ui.Tag:
    same_as = row["same_as"].split()
    p, cv = row[P_COLS].to_numpy(dtype=float), row[CV_COLS].to_numpy(dtype=float)
    head = ui.div(
        tag(row["version"]),
        ui.span(VERSIONS[row["version"]].title, class_="edition"),
        class_="card-head",
    )
    text = [ui.p(row["display"], class_="scripture")]
    if same_as:
        text.append(ui.p(f"Word for word the same as {join_words(same_as, 'and')} once cleaned, so no model could "
                         "tell them apart here.", class_="note same"))
    if np.isnan(p[0]):
        return ui.div(
            head,
            *text,
            ui.p("This verse is in the sealed test set, so the model's view of it stays hidden until the "
                 "final evaluation.", class_="sealed"),
            class_="vcard",
        )
    if not np.isnan(cv[0]):
        headline = [
            ui.p("Held-out prediction", class_="eyebrow",
                 title="From the cross-validation model that never saw this verse"),
            verdict(cv, row["version"], same_as),
            prob_bar(cv),
            ui.p(f"The {FULL_MODEL}, which was trained on this verse, gives {CODES[int(p.argmax())]} {pct(p.max())}.", class_="note"),
        ]
    elif row["split"] == "test":
        headline = [
            ui.p("Test-set prediction", class_="eyebrow", title=f"The {FULL_MODEL} never saw this verse in training"),
            verdict(p, row["version"], same_as),
            prob_bar(p),
            ui.p(f"This verse was held out as a test verse, so the {FULL_MODEL} never trained on it.", class_="note"),
        ]
    else:
        headline = [
            ui.p("Prediction (the model was trained on this verse)", class_="eyebrow"),
            verdict(p, row["version"], same_as),
            prob_bar(p),
        ]
    return ui.div(
        head,
        *text,
        *headline,
        ui.p(f"Word influence, {FULL_MODEL}", class_="eyebrow"),
        word_view(model.explain(row["display"])),
        class_="vcard",
    )


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
metrics = model.spec.get("metrics") or []
model_line = [ui.span("Model", class_="eyebrow inline"), ui.span(model.name, class_="model-name")]
model_line += [ui.span(f"{100 * m['value']:.1f}% {m['label']}") for m in metrics]
if model.display.get("status") != "final":
    model_line.append(ui.span("preview", class_="pill", title="A stand-in until the final model is chosen"))
banner = [] if model.display.get("status") == "final" else [
    ui.div("Preview: the model behind this page is a stand-in, so its predictions and scores are only placeholders.",
           class_="banner")
]
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
version_list = join_words(
    [f"{'' if chr(39) + 's ' in v.name else 'the '}{v.name} ({v.year})" for v in VERSIONS.values()], "or"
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
    *banner,
    class_="masthead",
)

explore = ui.nav_panel(
    "Look up a verse",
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
    ui.output_ui("verse_cards"),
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


def about_panel() -> ui.Tag:
    score = "; ".join(f"**{100 * m['value']:.1f} %** {m['label']}" for m in metrics) or "no score reported yet"
    sealed = (
        "The test set is sealed until the final model is chosen, so the app reports no test results and "
        "leaves test verses unscored."
        if model.spec.get("test_sealed", True)
        else "The test set has been opened, so test verses show the final model's predictions."
    )
    test_note = "" if model.spec.get("test_sealed", True) else f" Test verses are scored by the {FULL_MODEL}."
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
- Word shading deletes each word in turn and measures the change in the model's log-odds.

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

app_ui = ui.page_fixed(
    ui.head_content(
        ui.tags.link(rel="preconnect", href="https://fonts.gstatic.com", crossorigin=""),
        ui.tags.link(
            rel="stylesheet",
            href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;"
            "0,8..60,600;1,8..60,400&family=Inter:wght@400;500;600&display=swap",
        ),
        ui.tags.style((HERE / "style.css").read_text(encoding="utf-8") + version_colors()),
        ui.tags.meta(name="description", content=f"An interactive Bible version classifier: {join_words(CODES, 'or')}?"),
    ),
    masthead,
    ui.navset_underline(explore, own_text, ui.nav_panel("About", about_panel()), id="tabs"),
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
            go_to(random.choice(MISSES))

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
        cards = [verse_card(by_version[c]) for c in CODES if c in by_version]
        absent = [c for c in CODES if c not in by_version]
        note = [ui.p(f"No matching verse in {join_words(absent, 'or')}.", class_="note")] if absent else []
        cols = 2 if len(CODES) in (2, 4) else 3
        return ui.div(ui.div(*cards, class_="verse-grid", style=f"--cols: {cols}"), *note)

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


app = App(app_ui, server)
