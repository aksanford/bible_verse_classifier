"""KJV or WEB? An interactive front end for the verse classifier.

Runs entirely in the browser with Shinylive. The model behind it is whatever
``scripts/export_app_model.py`` last exported to ``model/``; nothing in this
file is specific to one model.
"""

from __future__ import annotations

import html
import random
from pathlib import Path

import pandas as pd
from shiny import App, reactive, render, ui

from models import Explanation, load_model

HERE = Path(__file__).parent
REPO_URL = "https://github.com/aksanford/bible_verse_classifier"

model = load_model(HERE / "model")
verses = pd.read_csv(HERE / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
# Verses whose held-out prediction is wrong: from cross-validation, or the final model on test verses.
_held_out = verses["p_cv"].where(verses["p_cv"].notna(), verses["p_kjv"].where(verses["split"] == "test"))
MISSES = verses.loc[_held_out.notna() & ((_held_out > 0.5) != (verses["version"] == "KJV")), "id"].unique()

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
VERSION_NAMES = {"KJV": "King James Version, 1769", "WEB": "World English Bible, 2020"}

# Verses from public-domain translations the model never saw.
EXAMPLES = [
    ("ASV", "American Standard Version, 1901",
     "For God so loved the world, that he gave his only begotten Son, that whosoever believeth on him "
     "should not perish, but have eternal life."),
    ("Webster", "Webster's Bible, 1833",
     "For God so loved the world, that he gave his only-begotten Son, that whoever believeth in him, "
     "should not perish, but have everlasting life."),
    ("Young's", "Young's Literal Translation, 1862",
     "for God did so love the world, that His Son -- the only begotten -- He gave, that every one who is "
     "believing in him may not perish, but may have life age-during."),
    ("BBE", "Bible in Basic English, 1941",
     "For God had such love for the world that he gave his only Son, so that whoever has faith in him "
     "may not come to destruction but have eternal life."),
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


def prob_bar(p_kjv: float) -> ui.Tag:
    return ui.div(
        ui.div(
            ui.div(class_="seg kjv", style=f"flex-basis: {100 * p_kjv:.2f}%"),
            ui.div(class_="seg web", style=f"flex-basis: {100 * (1 - p_kjv):.2f}%"),
            class_="bar",
            role="img",
            aria_label=f"P(KJV) {pct(p_kjv)}, P(WEB) {pct(1 - p_kjv)}",
        ),
        ui.div(ui.span(f"KJV {pct(p_kjv)}"), ui.span(f"WEB {pct(1 - p_kjv)}"), class_="bar-labels"),
    )


def verdict(p_kjv: float, truth: str | None = None) -> ui.Tag:
    label = "KJV" if p_kjv >= 0.5 else "WEB"
    parts = [
        ui.span(label, class_=f"tag {label.lower()}"),
        ui.span(f"{pct(max(p_kjv, 1 - p_kjv))} confident", class_="conf"),
    ]
    if truth is not None:
        ok = label == truth
        parts.append(ui.span("✓ correct" if ok else "✗ wrong", class_=f"outcome {'ok' if ok else 'bad'}"))
    return ui.div(*parts, class_="verdict")


def word_view(ex: Explanation) -> ui.Tag:
    """The cleaned words, each shaded by how far deleting it moves the prediction."""
    if not ex.words:
        return ui.p("Nothing left to read after cleaning.", class_="note")
    chips = []
    for word, known, infl, p_wo in zip(ex.words, ex.known, ex.influence, ex.p_kjv_without):
        alpha = min(1.0, abs(infl) / 2.0) * 0.55
        alpha = alpha if alpha >= 0.04 else 0.0  # leave near-neutral words unshaded
        side = "kjv" if infl > 0 else "web"
        tip = f"Without this word: KJV {pct(p_wo)} (now {pct(ex.p_kjv)})"
        if not known:
            tip = "Not in the model's vocabulary. " + tip
        chips.append(
            f'<span class="w{"" if known else " unk"}" style="--a:{alpha:.3f}" data-side="{side}" '
            f'title="{html.escape(tip)}">{html.escape(word)}</span>'
        )
    note = [ui.p(f"Only the first {len(ex.words)} words are read.", class_="note")] if ex.truncated else []
    return ui.div(ui.div(ui.HTML(" ".join(chips)), class_="words"), *note)


def shading_key() -> ui.Tag:
    return ui.div(
        ui.span("toward KJV", class_="w", style="--a:.45", data_side="kjv"),
        ui.span("toward WEB", class_="w", style="--a:.45", data_side="web"),
        ui.span("unknown word", class_="w unk"),
        ui.span("Word shading shows how much deleting each word would change the prediction. Hover a word for numbers.",
                class_="note"),
        class_="key",
    )


def verse_card(row: pd.Series) -> ui.Tag:
    head = ui.div(
        ui.span(row["version"], class_=f"tag {row['version'].lower()}"),
        ui.span(VERSION_NAMES[row["version"]], class_="edition"),
        class_="card-head",
    )
    text = ui.p(row["display"], class_="scripture")
    if pd.isna(row["p_kjv"]):
        return ui.div(
            head,
            text,
            ui.p("This verse is in the sealed test set, so the model's view of it stays hidden until the "
                 "final evaluation.", class_="sealed"),
            class_="vcard",
        )
    if pd.notna(row["p_cv"]):
        headline = [
            ui.p("Held-out prediction", class_="eyebrow",
                 title="From the cross-validation model that never saw this verse"),
            verdict(row["p_cv"], row["version"]),
            prob_bar(row["p_cv"]),
            ui.p(f"The final model, which was trained on this verse, gives KJV {pct(row['p_kjv'])}.", class_="note"),
        ]
    elif row["split"] == "test":
        headline = [
            ui.p("Test-set prediction", class_="eyebrow", title="The final model never saw this verse in training"),
            verdict(row["p_kjv"], row["version"]),
            prob_bar(row["p_kjv"]),
            ui.p("This verse was held out as a test verse, so the final model never trained on it.", class_="note"),
        ]
    else:
        headline = [
            ui.p("Prediction (the model was trained on this verse)", class_="eyebrow"),
            verdict(row["p_kjv"], row["version"]),
            prob_bar(row["p_kjv"]),
        ]
    return ui.div(
        head,
        text,
        *headline,
        ui.p("Word influence, final model", class_="eyebrow"),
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

masthead = ui.div(
    ui.h1("KJV or WEB?"),
    ui.p(
        "A text classifier that reads a Bible verse and guesses which of two English translations it comes from: "
        "the King James Version of 1769 or the World English Bible of 2020. It learns from words and short phrases, "
        "such as archaic forms like ", ui.em("hath"), " and ", ui.em("thou"), " against modern ones like ",
        ui.em("has"), " and ", ui.em("you"), ".",
        class_="lede",
    ),
    ui.div(*model_line, class_="model-line"),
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
            ui.p("Or try John 3:16 from a translation the model never saw:", class_="note"),
            ui.div(*[ui.input_action_button(f"ex{i}", short, class_="btn-chip", title=long)
                     for i, (short, long, _) in enumerate(EXAMPLES)], class_="chips"),
            ui.p("The model knows only two answers, so every text is forced into KJV or WEB.", class_="note"),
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
    return ui.div(
        ui.markdown(
            f"""
### The model

**{model.name}.** {model.display.get('summary', '')}

- Trained on the {model.display.get('trained_on', 'training verses')}: {score}.
- {sealed}
- Under *Look up a verse*, every headline prediction is for a verse the model never trained on. Test verses
  are scored by the final model. Training verses are scored by cross-validation: the model that made the
  prediction was trained on the other four-fifths of the data. The final model has seen those verses, so
  its own figure is shown underneath for comparison.
- Word shading deletes each word in turn and measures the change in the model's log-odds.

### Data and cleaning

The KJV and WEB texts come from the [Bible Corpus](https://www.kaggle.com/datasets/oswinrh/bible) on Kaggle.
Before the model reads a verse, footnotes and punctuation are removed and everything is lowercased, exactly as
in training. Verses that read the same in both translations are left out, since nothing could tell them apart.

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


app_ui = ui.page_fixed(
    ui.head_content(
        ui.tags.link(rel="preconnect", href="https://fonts.gstatic.com", crossorigin=""),
        ui.tags.link(
            rel="stylesheet",
            href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;"
            "0,8..60,600;1,8..60,400&family=Inter:wght@400;500;600&display=swap",
        ),
        ui.tags.style((HERE / "style.css").read_text(encoding="utf-8")),
        ui.tags.meta(name="description", content="An interactive KJV vs. WEB Bible verse classifier."),
    ),
    masthead,
    ui.navset_underline(explore, own_text, ui.nav_panel("About", about_panel()), id="tabs"),
    ui.div(
        ui.a("Source on GitHub", href=REPO_URL, target="_blank"),
        ui.span("KJV and WEB texts are in the public domain (the KJV is under Crown copyright in the UK)."),
        class_="footer",
    ),
    title="KJV or WEB? A Bible translation classifier",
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
        cards = [verse_card(rows[rows["version"] == v].iloc[0]) for v in ("KJV", "WEB") if (rows["version"] == v).any()]
        return ui.div(*cards, class_="two-col")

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
            verdict(ex.p_kjv),
            prob_bar(ex.p_kjv),
            ui.p(f"{sum(ex.known)} of {len(ex.words)} words are in the model's vocabulary.", class_="note"),
            ui.p("Word influence", class_="eyebrow"),
            word_view(ex),
        )


app = App(app_ui, server)
