"""The R cleaning step (r/bible_clean.qmd), re-implemented for text typed into the app.

The model only ever saw text cleaned by R, so pasted text has to go through
the same steps: remove WEB footnotes and HTML entities, lowercase, turn dashes
and hyphens into spaces, then drop every other non-word character
(apostrophes included, so "don't" becomes "dont"). The export script checks
that this gives exactly R's output for every KJV and WEB verse.
"""

from __future__ import annotations

import re

_FOOTNOTE = re.compile(r"\{[^}]*\}")
_ENTITY = re.compile(r"&[a-z]+;")
_DASH = re.compile(r"-+|\u2014")
_NON_WORD = re.compile(r"[^\w\s]|_")


def strip_markup(text: str) -> str:
    """Remove translator footnotes and HTML entities, keeping the punctuation (for display)."""
    return " ".join(_ENTITY.sub("", _FOOTNOTE.sub("", text)).split())


def clean(text: str) -> str:
    """Raw text -> the lowercase, punctuation-free form the models were trained on."""
    text = _DASH.sub(" ", strip_markup(text).lower())
    return " ".join(_NON_WORD.sub("", text).split())
