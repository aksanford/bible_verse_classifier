# Neural Network Classification of Bible Verses

[![tests](https://github.com/aksanford/bible_verse_classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/aksanford/bible_verse_classifier/actions/workflows/tests.yml)

Can a small neural network tell which English translation a Bible verse comes from?
This project trains a feed-forward network to classify verses as **King James Version (KJV, 1769)** or **World English Bible (WEB, 2020)**, then digs into *what* it learned.

> **KJV:** For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life.
>
> **WEB:** For God so loved the world, that he gave his one and only Son, that whoever believes in him should not perish, but have eternal life.

**Headline result:** **91.24 % test accuracy** on 6,220 held-out verses, with errors split almost evenly between the two classes. The network also places two translations it never saw on the right side of the Early Modern / Modern English divide.

## Results at a glance

| | |
|---|---|
| Test accuracy (final model) | **91.24 %** |
| Best validation accuracy (grid search, 8 epochs) | 90.72 % |
| Worst configuration in the grid | ≈ 89 % (88.75 % in the notebook rerun) |
| Spread across weight-init seeds | 3.6 points between the best and worst seeds plotted in the paper; ≈ 2.9 points across all 4 seeds in the notebook rerun |
| Accuracy on verses with ≥ 8 differing words | ≈ 95–100 % |
| Accuracy on the 676 verses identical in both versions | ≈ 50 % (chance, as expected) |

*Note on the numbers.* The figures above come from the original run reported in the paper, which used the original cleaning script and split. The cleaning has since been revised (see [Revised cleaning](#revised-cleaning-december-2026)); the notebooks and figures have not yet been rerun on the revised data. The committed notebooks are a later rerun, and their numbers differ slightly: 91.14 % test accuracy, 90.66 % best grid validation accuracy, 88.75 % for the worst grid configuration, and best validation accuracies of 0.9027, 0.8992, 0.9053 and 0.8767 across the 4 seeds (a spread of about 2.9 points).

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="420" alt="Confusion matrix on the test set">
</p>

### What the network relies on

Accuracy climbs steeply with the number of words that differ between a verse's KJV and WEB renderings. The median verse differs by 8 words, which is right where accuracy levels off near 100 %.

<p align="center">
  <img src="docs/figures/accuracy_vs_token_difference.png" width="720" alt="Accuracy vs. symmetric token difference">
</p>

The most decisive words are version-exclusive pairs of modern and archaic forms: *yahweh*, *has / hath*, *spoke / spake*, *says / saith*, *ye*, *thou*, *thee*, *thy*, *unto*. Verses containing them are classified with ~0.99 confidence and ~100 % accuracy. (Here *confidence* = |P(KJV) − P(WEB)|, from 0 for a coin flip to 1 for a certain prediction. The reliability diagram uses the winning-class probability instead, (1 + confidence) / 2.) Words used equally by both versions (*solomon*, *law*, *sons*) give the weakest signal.

A UMAP projection of the learned word embeddings shows KJV-only and WEB-only words forming tight, separate clusters, with shared words spread between them:

<p align="center">
  <img src="docs/figures/embeddings_umap.png" width="720" alt="UMAP of word embeddings">
</p>

### Generalising to translations it never saw

Forced to choose KJV or WEB, the model labels most of **Webster's Bible (1833)**, a light modernisation of the KJV, as *KJV*, and most of the **Bible in Basic English (1941)** as *WEB*. That suggests it learned a general Early Modern vs. Modern English axis and not just a list of keywords.

<p align="center">
  <img src="docs/figures/unseen_versions.png" width="560" alt="Predictions on WBT and BBE">
</p>

### Revised cleaning (December 2026)

A review of `r/bible_clean.qmd` after the paper found several problems with the original cleaning and split. All are fixed in the current script:

- **Capitalization.** The original script kept a hand-picked list of `divine_terms` (*He*, *His*, *Thou*, *Lord*, …) capitalized. But neither translation capitalizes pronouns that refer to God: practically every capital *He*, *His*, *Thou* or *Your* is the first word of a verse, sentence or quotation. The KJV has no quotation marks, so speech starts with a capital after a comma, and the WEB opens many sentences with *He* where the KJV has *And he*. So the list mostly recorded sentence structure. A patch for *He*/*His* also lowercased WEB verses based on the matching KJV verse, which only ever changed WEB rows and can't be applied to new text. The revised script **lowercases all text by default**. Capitalization is kept as an option (`keep_case: true`) with rules that avoid the position problem: every sentence start is lowercased, and mid-sentence only a list of divine terms keeps its capital. The list is built from the words the KJV or WEB actually capitalize mid-sentence when referring to God (*God*, *LORD*, *Lord*, *Spirit*, *Most High*, *Hosts*, *Son of Man*, …). Pronouns are not on it, because neither version capitalizes them mid-sentence.
- **Unclassifiable verses.** 694 verses are word-for-word identical in both versions and 4 WEB verses are empty (WEB moves them to footnotes). These are now dropped. In the original split, 73 identical pairs were in the test set, so about 1.2 points of test accuracy were a coin flip.
- **Repeated verses.** Some verses repeat word for word under different ids (Numbers 7, Psalms 14 and 53, Kings/Chronicles). The split is now made on groups of verses that share text, so a copy can't be in training while another is in test (105 test rows were exact copies of training rows before).
- **Stratification.** The original split asked for stratification by book, but because every book is under 10 % of the data, `rsample` warned "Too little data to stratify" and made a random split. The book is now passed as a factor with `pool = 0`, so every book really is split 80/10/10.
- **Punctuation.** All punctuation is now removed in R, apostrophes included, so the text the R script writes is exactly what the model sees.
- **Markup leftovers.** A stray `&gt;` from WEB Psalm titles became the WEB-only token *gt* in 117 verses; WEB's `--` dashes glued words together (*Lordthat*); and WEB's Romans 14:23 contained Romans 14:24-26, which the KJV numbers 16:25-27. Dashes and hyphens are now replaced by spaces, the markup is removed, and the Romans verses are realigned.
- **Checks.** The script now stops if any markup, empty verse, unpaired verse or cross-split duplicate is left.

The revision also fixed a training issue: Keras 3 shuffles the training data in the same order for every seed, and the R output is sorted by version, so the order of rows in the CSV acted like a hidden extra seed. `train_model` now shuffles with the run's seed first, so seeds vary both the initial weights and the order the examples are seen in.

### Does capitalization help?

The default data is lowercase. `scripts/case_experiment.py` tests whether keeping capitals helps, by comparing a lowercasing vectorizer with a case-preserving one on the same text. It trains the tuned configuration on the training split only (8 epochs) under the same 10 seeds and compares validation accuracy. Each cell is the mean of 10 seeds:

| Best validation accuracy | Lowercase | Keep case | Keep case − lowercase |
|---|---|---|---|
| **Original cleaning** (divine-terms list, capitals kept at sentence starts) | 90.20 % | 90.65 % | +0.45 pts, better in 10/10 seeds |
| **Revised cleaning** (`keep_case: true`: sentence starts lowercased, divine terms kept mid-sentence) | 91.24 % | 91.04 % | −0.20 pts, better in 7/10 seeds |

- **With the original list, keeping case helped,** but mostly through sentence position: the WEB starts far more sentences with *He* and *Your*, and the KJV with *Thou*.
- **Once sentence starts are lowercased and only divine terms keep their capital, the gain disappears.** Case won in 7 of 10 seeds, but only by about 0.1 points (median), and two runs were 1 to 3 points worse, so the mean is slightly negative. The decisive divine terms are already distinct words in lowercase anyway (KJV *lord* vs. WEB *yahweh*, *ghost* vs. *spirit*).
- An intermediate version that kept *every* mid-sentence capital gained +0.46 points. That suggests the remaining case signal is WEB house style (*Kingdom*, *Sabbath*, *Mount*, *Tent of Meeting*, *Gospel*), not divine references.
- The revised data scores about 1 point higher, mostly because the verses that are identical in both versions are gone. The validation and test sets differ between the two rows, so this is not a like-for-like comparison of the cleaning itself.
- Accuracy at the last epoch varies a lot from run to run (test SD 2 to 3 points). Mean test accuracy with the revised data is 89.33 % lowercase and 89.12 % keeping case, both trained without the validation data.
- An earlier run on the original data also tried keeping in-word apostrophes and hyphens. That made no difference (+0.04 points).

So the revised pipeline lowercases everything. The `keep_case` option stays in the R script for future case-sensitive models.

Per-run results: [`docs/results/case_experiment_revised_cleaning.csv`](docs/results/case_experiment_revised_cleaning.csv) (this table) and [`docs/results/case_experiment.csv`](docs/results/case_experiment.csv) (the earlier run, before the shuffling fix).

## Approach

**Data.** The [Bible Corpus](https://www.kaggle.com/datasets/oswinrh/bible) on Kaggle provides KJV and WEB, 31,102 aligned verses each (62,204 examples).

**Cleaning.**
- Version-specific markup (WEB footnotes and stray HTML entities, Webster's verse markers, BBE Psalm headers) is removed, and verses missing from one version or identical in both are dropped.
- All punctuation is removed so the model can't become a "colon detector" (KJV has 11,444 colons and WEB has 4,849). Dashes and hyphens become spaces.
- Stop words are kept, because archaic stop words (*thy*, *thou*) and verse-initial *And* differ between the versions.
- Text is lowercased. An option keeps divine terms capitalized mid-sentence (see [Does capitalization help?](#does-capitalization-help)).

> **Note on the original runs.** In the paper's version of the script, R kept a list of capitalized divine terms and in-word apostrophes and hyphens, but the model's `TextVectorization` layer then lowercased everything and stripped all punctuation (Keras's default `lower_and_strip_punctuation`). So capitalization never reached the headline model. The revised script lowercases and removes punctuation itself, so what R writes is what the model sees.

**Splits.** The data is split 80 / 10 / 10 into train, validation and test sets with `rsample::group_initial_split`. Both renderings of a verse, and any verses that repeat the same text, stay in the same split. The split is stratified by book so every split covers Genesis through Revelation. (The paper's original split was meant to be stratified too, but `rsample` silently fell back to a random split; see [Revised cleaning](#revised-cleaning-december-2026).)

**Unseen versions.** Webster's Bible and the Bible in Basic English number some verses differently. The R script uses Webster's `\chapter:verse\` markers to realign both onto KJV verse ids before they are cleaned the same way.

**Model.**

```
TextVectorization (10k vocab, 100 tokens)
  → Embedding (128)
  → GlobalAveragePooling1D
  → Dense (64, ReLU)
  → Dropout (0.4)
  → Dense (2, softmax)
```

The model is trained with Adam (learning rate 1e-3), sparse categorical cross-entropy and a batch size of 32. A 24-configuration grid search covered embedding size, dense units, dropout and learning rate. The final model was refit on train + validation for 10 epochs and evaluated once on the test set.

The full write-up is in the accompanying paper.

## Repository layout

```
├── r/
│   └── bible_clean.qmd   # data cleaning, versification alignment and train/val/test split (R)
├── src/bible_verse_classifier/
│   ├── config.py      # hyperparameters, seeds, paths
│   ├── data.py        # load the cleaned splits; random re-splits for the stability check
│   ├── model.py       # TextVectorization + Keras model builder
│   ├── train.py       # single run, grid search, seed & split sweeps, final fit
│   ├── evaluate.py    # predictions, confidence, token-difference & word-impact analyses
│   └── plots.py       # training curves, confusion matrix, reliability diagram, …
├── scripts/
│   ├── train.py           # train final model, report test metrics, save model
│   └── case_experiment.py # capitalization / punctuation experiment (10 seeds)
├── notebooks/
│   ├── 01_train_and_tune.ipynb      # tuning, seed/split stability, final evaluation
│   └── 02_model_diagnostics.ipynb   # what the model learned, calibration, unseen versions
├── tests/             # unit tests for data loading and splitting
├── docs/figures/      # figures used in this README
├── docs/results/      # per-run results of the capitalization experiments
└── data/              # raw/ and processed/ (not tracked, see below)
```

The project uses two languages. **R** (tidyverse + rsample) handles cleaning and splitting. **Python** (TensorFlow/Keras) handles modelling and analysis. They hand off through the CSVs in `data/processed/`.

## Getting started

```bash
git clone <this repo> && cd bible-verse-classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,dev]"
```

1. **Get the data.** Download `t_kjv.csv`, `t_web.csv`, `t_bbe.csv` and `t_wbt.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/oswinrh/bible) into `data/raw/`.
2. **Clean and split (R).** You need R with the `tidyverse` (dplyr ≥ 1.1), `rsample` and `here` packages, plus Quarto.
   ```bash
   quarto render r/bible_clean.qmd
   ```
   This writes `d_bibles.csv`, `d_trn.csv`, `d_val.csv`, `d_test.csv`, `bbe_cln.csv` and `wbt_cln.csv` to `data/processed/`. The split uses a fixed seed (7392). The revised cleaning changes the split, so to reproduce the paper's exact data use the script at commit `c2f7af8`.
   To also write the case-preserving variant to `data/processed_case/`, run `quarto render r/bible_clean.qmd -P keep_case:true`.
3. **Train and evaluate (Python).**
   ```bash
   python scripts/train.py          # prints test accuracy and saves models/bible_version_classifier.keras
   ```
4. **Explore.** Open the notebooks in `notebooks/`.

Run the tests with `pytest`.

Training runs comfortably on a CPU: the final 10-epoch fit takes about 2 minutes, and the full grid search about 30–35 minutes. Exact numbers will vary a little between runs and TensorFlow versions (see the seed analysis above).

## Limitations and next steps

- Global average pooling throws away word order. An RNN or transformer could pick up syntax as well as vocabulary.
- Capitalization of divine terms did not improve accuracy once sentence-initial capitals were removed (see [above](#does-capitalization-help)). The `keep_case` option is there if a case-sensitive model (for example a transformer) is tried later.
- The notebooks, figures and headline numbers predate the revised cleaning and the shuffling fix, and should be rerun on the new data.
- KJV vs. WEB is a deliberately simple binary framing. The softmax output extends directly to more translations.
- Overall errors are roughly balanced, but the direction of the *high-confidence* errors depends on the random seed. In the paper's run they leaned toward KJV verses predicted as WEB, typically longer KJV verses with no archaic markers. Reruns with other seeds lean the other way.

## License

Code is released under the [MIT License](LICENSE). The data is not redistributed here; download it from Kaggle. The WEB, BBE and Webster's texts are in the public domain, as is the KJV outside the UK (where it is under Crown copyright).
