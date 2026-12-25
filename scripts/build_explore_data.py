"""Work out the numbers of the app's Explore tab that take too long to compute in the browser.

Writes ``data/explore.json.gz`` next to the exported verse table:

* ``giveaways``: for each version, the words the model leans on most. Each word of a sample of verses is
  deleted in turn, and the drop in the log-odds of the verse's true version is averaged over all verses with
  that word;
* ``shared``: how many words each pair of versions has in common, verse by verse (Dice overlap of the words);
* ``words``: in how many verses of each version every common word occurs.

Test verses are left out throughout. ``scripts/export_app_model.py`` runs this after every export; run it by
hand only after changing this file (a few minutes for seven versions):

    python scripts/build_explore_data.py            # or --out-dir outputs/preview
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from explore import DATA_FILE  # noqa: E402
from models import AppModel, load_model  # noqa: E402
from textclean import clean  # noqa: E402

SEED = 7392
MIN_VERSES = 5  # words in fewer verses are left out of the word search


def word_pulls(model: AppModel, texts: list[str], version: str) -> dict[str, list[float]]:
    """For each word, the drop in log-odds of ``version`` when it is deleted, once per occurrence."""
    k, pulls = model.classes.index(version), defaultdict(list)
    for text in texts:
        words = text.split()[: model.max_words]
        z = model.log_odds([" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))], k)
        for word, drop in zip(words, z[0] - z[1:]):
            pulls[word].append(float(drop))
    return pulls


def giveaways(model: AppModel, verses: pd.DataFrame, usage: pd.DataFrame, sample: int, top: int, min_share: float) -> dict:
    """The strongest words of each version, among those in at least ``min_share`` of its sampled verses."""
    out = {}
    unique = verses[verses["same_as"] == ""]
    for i, version in enumerate(model.classes):
        pool = unique.loc[unique["version"] == version, "text"]
        texts = list(pool.sample(min(sample, len(pool)), random_state=SEED))
        pulls = word_pulls(model, texts, version)
        found = Counter(w for t in texts for w in set(t.split()))
        mean = {w: float(np.mean(d)) for w, d in pulls.items() if found[w] >= max(3, min_share * len(texts))}
        best = sorted((w for w in mean if mean[w] > 0 and w in usage.index), key=lambda w: -mean[w])[:top]
        out[version] = [dict(word=w, pull=round(mean[w], 3), here=round(float(usage.loc[w, version]), 5),
                             elsewhere=round(float(usage.loc[w].drop(version).mean()), 5)) for w in best]
        print(f"{version}: " + ", ".join(f"{g['word']} {g['pull']:.1f}" for g in out[version]))
    return out


def shared_words(verses: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Share of words two versions have in common, over the verses that every version has."""
    wide = verses.pivot(index="id", columns="version", values="text")[classes].dropna()
    bags = [[Counter(t.split()) for t in wide[c]] for c in classes]
    size = [sum(b.total() for b in bag) for bag in bags]
    out = np.eye(len(classes))
    for i in range(len(classes)):
        for j in range(i):
            both = sum((a & b).total() for a, b in zip(bags[i], bags[j]))
            out[i, j] = out[j, i] = 2 * both / (size[i] + size[j])
    return out


def build(out_dir: Path, sample: int = 2000, top: int = 8, min_share: float = 0.005) -> None:
    model = load_model(out_dir / "model")
    verses = pd.read_csv(out_dir / "data" / "verses.csv.gz", keep_default_na=False, na_values=[""])
    verses = verses[verses["split"] != "test"].assign(same_as=lambda d: d["same_as"].fillna(""),
                                                      text=lambda d: d["display"].map(clean))
    totals = verses["version"].value_counts().reindex(model.classes)
    counts = {c: Counter(w for t in verses.loc[verses["version"] == c, "text"] for w in set(t.split())) for c in model.classes}
    table = pd.DataFrame(counts, columns=model.classes).fillna(0).astype(int)
    table = table[table.sum(axis=1) >= MIN_VERSES].sort_index()
    data = dict(
        classes=model.classes,
        verses=[int(n) for n in totals],
        shared=shared_words(verses, model.classes).round(4).tolist(),
        giveaways=giveaways(model, verses, table / totals, sample, top, min_share),
        words={w: row for w, row in zip(table.index, table.to_numpy().tolist())},
    )
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out_dir / "data" / DATA_FILE).write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print(f"Wrote {DATA_FILE} ({len(table):,} words)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=APP_DIR)
    parser.add_argument("--sample", type=int, default=2000, help="verses per version for the giveaway words")
    build(**vars(parser.parse_args()))
