"""KJV or WEB? A Shiny app for exploring the verse classifier.

Runs fully in the browser with Shinylive: predictions come from the NumPy
re-implementation of the Keras model in ``predictor.py``.
"""

from __future__ import annotations

import html
import random
from pathlib import Path

import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

from predictor import Prediction, Predictor

HERE = Path(__file__).parent
REPO_URL = "https://github.com/aksanford/bible_verse_classifier"

predictor = Predictor(HERE / "model")
TEST_ACCURACY = float(np.load(HERE / "model" / "weights.npz")["test_accuracy"])

verses = pd.read_csv(HERE / "data" / "verses.csv.gz", keep_default_na=False, na_values=[])
verses["pred"] = np.where(verses["p_kjv"] >= 0.5, "KJV", "WEB")
verses["correct"] = verses["pred"] == verses["version"]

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

# Verses from translations the model never saw (all public domain).
EXAMPLES = {
    "asv": ("American Standard Version (1901), John 3:16",
            "For God so loved the world, that he gave his only begotten Son, that whosoever believeth on him "
            "should not perish, but have eternal life."),
    "wbt": ("Webster's Bible (1833), John 3:16",
            "For God so loved the world, that he gave his only-begotten Son, that whoever believeth in him, "
            "should not perish, but have everlasting life."),
    "ylt": ("Young's Literal Translation (1862), John 3:16",
            "for God did so love the world, that His Son -- the only begotten -- He gave, that every one who is "
            "believing in him may not perish, but may have life age-during."),
    "bbe": ("Bible in Basic English (1941), John 3:16",
            "For God had such love for the world that he gave his only Son, so that whoever has faith in him "
            "may not come to destruction but have eternal life."),
    "email": ("Not a Bible verse at all",
              "Could you send me the slides before tomorrow's meeting? Thanks so much."),
}

SPLIT_NOTE = {
    "train": ("Seen in training", "The final model was fit on the training and validation verses, so this one is not a fair test."),
    "val": ("Seen in training", "The final model was fit on the training and validation verses, so this one is not a fair test."),
    "test": ("Held-out test verse", "The model never saw this verse (in either version) during training."),
}


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def pct(p: float) -> str:
    """Format a probability, without rounding near-certain values to 100 % or 0 %."""
    if p > 0.999:
        return ">99.9%"
    if p < 0.001:
        return "<0.1%"
    return f"{100 * p:.1f}%"


def confidence_bar(p_kjv: float) -> ui.Tag:
    kjv, web = 100 * p_kjv, 100 * (1 - p_kjv)
    return ui.div(
        ui.div(
            ui.div(class_="seg kjv", style=f"width: {kjv:.2f}%", title=f"P(KJV) = {pct(p_kjv)}"),
            ui.div(class_="seg web", style=f"width: {web:.2f}%", title=f"P(WEB) = {pct(1 - p_kjv)}"),
            class_="bar",
        ),
        ui.div(
            ui.span(ui.span(class_="swatch kjv"), f"KJV {pct(p_kjv)}"),
            ui.span(f"WEB {pct(1 - p_kjv)}", ui.span(class_="swatch web")),
            class_="bar-labels",
        ),
    )


def token_view(pred: Prediction) -> ui.Tag:
    """The cleaned words the model sees, shaded by how much each one moves the prediction."""
    if not pred.tokens:
        return ui.p("No words left after cleaning.", class_="muted")
    chips = []
    for tok, tid, infl, p_wo in zip(pred.tokens, pred.token_ids, pred.influence, pred.p_kjv_without):
        if tid == 1:
            chips.append(
                f'<span class="tok oov" title="Not in the model\'s 10,000-word vocabulary, so it is treated as '
                f'an unknown word">{html.escape(tok)}</span>'
            )
            continue
        alpha = min(1.0, abs(infl) / 1.5) * 0.85
        side = "kjv" if infl > 0 else "web"
        rgb = "236, 70, 71" if side == "kjv" else "37, 125, 224"
        tip = (
            f"Leans {side.upper()}. Without this word, P(KJV) would be {pct(p_wo)} "
            f"instead of {pct(pred.p_kjv)}."
        )
        chips.append(
            f'<span class="tok" style="background: rgba({rgb}, {alpha:.2f})" title="{html.escape(tip)}">'
            f"{html.escape(tok)}</span>"
        )
    extra = [ui.p("Only the first 100 words are used.", class_="muted")] if pred.truncated else []
    return ui.div(ui.HTML(" ".join(chips)), *extra, class_="tokens")


def verdict(pred_label: str, confidence: float, true_label: str | None = None) -> ui.Tag:
    parts = [ui.span(pred_label, class_=f"label {pred_label.lower()}"), ui.span(f"{pct(confidence)} confident", class_="conf")]
    if true_label is not None:
        ok = pred_label == true_label
        parts.append(ui.span("Correct" if ok else "Wrong", class_=f"badge {'ok' if ok else 'bad'}"))
    return ui.div(*parts, class_="verdict")


def legend() -> ui.Tag:
    return ui.p(
        "Word shading shows each word's pull on the prediction: ",
        ui.span("toward KJV", class_="tok", style="background: rgba(236, 70, 71, 0.6)"),
        " ",
        ui.span("toward WEB", class_="tok", style="background: rgba(37, 125, 224, 0.6)"),
        " ",
        ui.span("unknown word", class_="tok oov"),
        ". Hover a word for details.",
        class_="muted legend",
    )


def verse_card(row: pd.Series) -> ui.Tag:
    pred = predictor.predict(row["display"])
    split_title, split_tip = SPLIT_NOTE[row["split"]]
    return ui.card(
        ui.card_header(
            ui.span(row["version"], class_=f"label {row['version'].lower()}"),
            " " + ("King James Version (1769)" if row["version"] == "KJV" else "World English Bible (2020)"),
        ),
        ui.p(row["display"], class_="verse-text"),
        verdict(row["pred"], max(row["p_kjv"], 1 - row["p_kjv"]), row["version"]),
        confidence_bar(row["p_kjv"]),
        ui.h6("What the model sees", class_="section"),
        token_view(pred),
        ui.card_footer(ui.span(split_title, title=split_tip, class_=f"split {row['split']}")),
    )


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
CSS = """
:root { --kjv: #ec4647; --web: #257de0; }
.verse-text { font-family: Georgia, 'Times New Roman', serif; font-size: 1.15rem; line-height: 1.5; }
.verdict { display: flex; align-items: center; gap: .6rem; margin-bottom: .4rem; }
.label { font-weight: 700; padding: .05rem .45rem; border-radius: 4px; color: #fff; }
.label.kjv { background: var(--kjv); } .label.web { background: var(--web); }
.conf { font-size: 1.05rem; }
.badge.ok { background: #e7f6e9; color: #146c2e; } .badge.bad { background: #fdecea; color: #a12622; }
.bar { display: flex; gap: 2px; height: 14px; }
.bar .seg { height: 100%; min-width: 0; } .bar .seg.kjv { background: var(--kjv); border-radius: 4px 0 0 4px; }
.bar .seg.web { background: var(--web); border-radius: 0 4px 4px 0; }
.bar-labels { display: flex; justify-content: space-between; font-size: .85rem; color: #555; margin-top: .2rem; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 .3rem; }
.swatch.kjv { background: var(--kjv); } .swatch.web { background: var(--web); }
.section { margin-top: 1rem; color: #555; text-transform: uppercase; font-size: .75rem; letter-spacing: .05em; }
.tokens { line-height: 2; }
.tok { padding: .1rem .3rem; border-radius: 4px; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .9rem; }
.tok.oov { border: 1px dashed #999; color: #777; }
.muted { color: #666; font-size: .9rem; }
.legend { margin-bottom: 1rem; line-height: 2; }
.split { font-size: .85rem; cursor: help; border-bottom: 1px dotted #999; }
.split.test { color: #146c2e; }
"""

explore = ui.nav_panel(
    "Explore a verse",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("book", "Book", BOOK_CHOICES, selected="43"),
            ui.input_select("chapter", "Chapter", []),
            ui.input_select("verse", "Verse", []),
            ui.input_action_button("random", "Random verse", class_="btn-outline-primary"),
            ui.input_action_button("mistake", "Random test-set mistake", class_="btn-outline-secondary"),
            ui.p(
                "Each verse is shown in both translations with the model's prediction for each one.",
                class_="muted",
            ),
            width=280,
        ),
        ui.output_ui("verse_heading"),
        legend(),
        ui.layout_columns(ui.output_ui("kjv_card"), ui.output_ui("web_card"), col_widths=(6, 6)),
    ),
)

own_text = ui.nav_panel(
    "Try your own text",
    ui.layout_columns(
        ui.card(
            ui.card_header("Paste any text"),
            ui.input_text_area(
                "text", None, value=EXAMPLES["asv"][1], rows=5, width="100%",
                placeholder="Paste a verse from any translation…",
            ),
            ui.p("Or try a verse from a translation the model never saw:", class_="muted"),
            ui.div(
                *[ui.input_action_button(f"ex_{k}", label.split(",")[0], class_="btn-sm btn-outline-secondary") for k, (label, _) in EXAMPLES.items()],
                style="display: flex; flex-wrap: wrap; gap: .4rem;",
            ),
            ui.p(
                "The model only knows two answers, so anything you paste is forced into KJV or WEB. "
                "Translations it never saw tend to split along Early Modern vs. Modern English.",
                class_="muted",
                style="margin-top: 1rem;",
            ),
        ),
        ui.card(
            ui.card_header("Prediction"),
            ui.output_ui("own_result"),
        ),
        col_widths=(5, 7),
    ),
)

about = ui.nav_panel(
    "About",
    ui.div(
        ui.markdown(
            f"""
### Can a small neural network tell which translation a Bible verse comes from?

This app runs a classifier trained to tell the **King James Version (KJV, 1769)** from the
**World English Bible (WEB, 2020)**. It is a feed-forward network: word embeddings (128
dimensions) are averaged, then passed through a 64-unit ReLU layer and a softmax. Because it
averages word vectors, it sees vocabulary but not word order.

* The model in this app was trained on the training and validation verses (80 % + 10 % of the
  verse ids) and scores **{100 * TEST_ACCURACY:.1f} %** on the {(verses['split'] == 'test').sum():,}
  held-out test verses. Exact accuracy varies by about a percentage point between training runs.
* About 2 % of verses read identically in both translations, so no model can do better than a coin
  flip on those.
* Text is cleaned the same way as in training: WEB footnotes and punctuation are removed and
  everything is lower-cased. Words outside the model's 10,000-word vocabulary count as one
  "unknown" token.
* Word shading is a leave-one-out score: each word is removed in turn and the change in the
  model's log-odds is measured.
* Everything runs in your browser with [Shinylive](https://shiny.posit.co/py/docs/shinylive.html).
  The network's weights are evaluated with NumPy, and match the original Keras model to within
  0.0001 on every verse.

Code, data cleaning (R) and the full analysis: [{REPO_URL.removeprefix('https://')}]({REPO_URL}).
"""
        ),
        style="max-width: 760px;",
    ),
)

app_ui = ui.page_navbar(
    explore,
    own_text,
    about,
    title="KJV or WEB?",
    header=ui.tags.style(CSS),
    window_title="KJV or WEB? Bible verse classifier",
)


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #
def server(input, output, session):
    # Chapter/verse to select once the dependent menus refresh; opens on John 3:16.
    pending: dict[str, str] = {"chapter": "3", "verse": "16"}
    filled: dict[str, tuple[str, str] | None] = {"verses_for": None}

    def go_to(verse_id: int) -> None:
        book, rest = divmod(int(verse_id), 1_000_000)
        chapter, verse = divmod(rest, 1_000)
        pending.update(chapter=str(chapter), verse=str(verse))
        if input.book() == str(book):
            _set_chapters(str(book))
        else:
            ui.update_select("book", selected=str(book))

    def _set_chapters(book: str) -> None:
        choices = [str(c) for c in sorted(verses.loc[verses["book"] == int(book), "chapter"].unique())]
        chapter = pending.pop("chapter", None)
        chapter = chapter if chapter in choices else choices[0]
        ui.update_select("chapter", choices=choices, selected=chapter)
        _set_verses(book, chapter)

    def _set_verses(book: str, chapter: str) -> None:
        rows = verses[(verses["book"] == int(book)) & (verses["chapter"] == int(chapter))]
        choices = [str(v) for v in sorted(rows["verse"].unique())]
        verse = pending.pop("verse", None)
        ui.update_select("verse", choices=choices, selected=verse if verse in choices else choices[0])
        filled["verses_for"] = (book, chapter)

    @reactive.effect
    @reactive.event(input.book)
    def _():
        _set_chapters(input.book())

    @reactive.effect
    @reactive.event(input.chapter)
    def _():
        # Skip when the verse menu was already filled for this chapter (e.g. by `go_to`).
        if input.chapter() and filled["verses_for"] != (input.book(), input.chapter()):
            _set_verses(input.book(), input.chapter())

    @reactive.effect
    @reactive.event(input.random)
    def _():
        go_to(random.choice(verses["id"].to_numpy()))

    @reactive.effect
    @reactive.event(input.mistake)
    def _():
        wrong = verses.loc[(verses["split"] == "test") & ~verses["correct"], "id"].to_numpy()
        go_to(random.choice(wrong))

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
            return ui.p("Pick a verse.")
        r = rows.iloc[0]
        identical = rows["display"].nunique() == 1 and len(rows) == 2
        note = [ui.p("Both translations read the same here, so the model can only guess.", class_="muted")] if identical else []
        return ui.div(ui.h4(f"{BOOKS[r['book'] - 1]} {r['chapter']}:{r['verse']}"), *note)

    def _card(version: str):
        rows = current()
        row = rows[rows["version"] == version]
        if row.empty:
            return ui.card(ui.p(f"This verse is not in the {version} data.", class_="muted"))
        return verse_card(row.iloc[0])

    @render.ui
    def kjv_card():
        return _card("KJV")

    @render.ui
    def web_card():
        return _card("WEB")

    for key, (_, text) in EXAMPLES.items():
        def _make(key=key, text=text):
            @reactive.effect
            @reactive.event(input[f"ex_{key}"])
            def _():
                ui.update_text_area("text", value=text)
        _make()

    @render.ui
    def own_result():
        text = input.text().strip()
        if not text:
            return ui.p("Paste some text to get a prediction.", class_="muted")
        pred = predictor.predict(text)
        known = int((pred.token_ids > 1).sum())
        return ui.div(
            verdict(pred.label, pred.confidence),
            confidence_bar(pred.p_kjv),
            ui.p(f"{known} of {len(pred.tokens)} words are in the model's vocabulary.", class_="muted"),
            ui.h6("What the model sees", class_="section"),
            legend(),
            token_view(pred),
        )


app = App(app_ui, server)
