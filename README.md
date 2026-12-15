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

*Note on the numbers.* The figures above come from the original run reported in the paper. The committed notebooks are a later rerun, and their numbers differ slightly: 91.14 % test accuracy, 90.66 % best grid validation accuracy, 88.75 % for the worst grid configuration, and best validation accuracies of 0.9027, 0.8992, 0.9053 and 0.8767 across the 4 seeds (a spread of about 2.9 points).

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

## Approach

**Data.** The [Bible Corpus](https://www.kaggle.com/datasets/oswinrh/bible) on Kaggle provides KJV and WEB, 31,102 aligned verses each (62,204 examples).

**Cleaning.**
- Punctuation is removed (except apostrophes and hyphens inside words, e.g. *God's*) so the model can't become a "colon detector" (KJV has 11,444 colons and WEB has 4,849).
- Stop words are kept, because archaic stop words (*thy*, *thou*) and verse-initial *And* differ between the versions.
- Text is lower-cased, except for a list of capitalised references to God (*He*, *LORD*, *Redeemer*, …).

> **Note: what actually reaches the model.** The bullets above describe the R cleaning script. The model's `TextVectorization` layer then applies Keras's default standardization (`lower_and_strip_punctuation`), which lowercases everything and strips all punctuation, in-word apostrophes and hyphens included. As a result, the preserved capitalization of divine terms and the in-word apostrophes/hyphens do not reach the model: *LORD* is seen as *lord*, and *God's* as *gods*. Retraining with a case-preserving standardization is a possible next step.

**Splits.** The data is split 80 / 10 / 10 into train, validation and test sets by verse id (`rsample::group_initial_split`), so both renderings of a verse stay in the same split. The split is stratified by book so every split covers Genesis through Revelation.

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
│   └── train.py       # train final model, report test metrics, save model
├── notebooks/
│   ├── 01_train_and_tune.ipynb      # tuning, seed/split stability, final evaluation
│   └── 02_model_diagnostics.ipynb   # what the model learned, calibration, unseen versions
├── tests/             # unit tests for data loading and splitting
├── docs/figures/      # figures used in this README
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
2. **Clean and split (R).** You need R with the `tidyverse` and `rsample` packages, plus Quarto.
   ```bash
   quarto render r/bible_clean.qmd
   ```
   This writes `d_trn.csv`, `d_val.csv`, `d_test.csv`, `bbe_cln.csv` and `wbt_cln.csv` to `data/processed/`. The split uses a fixed seed (7392), so it reproduces the paper's split.
3. **Train and evaluate (Python).**
   ```bash
   python scripts/train.py          # prints test accuracy and saves models/bible_version_classifier.keras
   ```
4. **Explore.** Open the notebooks in `notebooks/`.

Run the tests with `pytest`.

Training runs comfortably on a CPU: the final 10-epoch fit takes about 2 minutes, and the full grid search about 30–35 minutes. Exact numbers will vary a little between runs and TensorFlow versions (see the seed analysis above).

## Limitations and next steps

- Global average pooling throws away word order. An RNN or transformer could pick up syntax as well as vocabulary.
- Capitalization preserved during cleaning is lost at vectorization, because the `TextVectorization` layer uses Keras's default standardization (lowercase and strip punctuation). Training with case preserved would test whether the capitalization of divine terms matters.
- KJV vs. WEB is a deliberately simple binary framing. The softmax output extends directly to more translations.
- Overall errors are roughly balanced, but the direction of the *high-confidence* errors depends on the random seed. In the paper's run they leaned toward KJV verses predicted as WEB, typically longer KJV verses with no archaic markers. Reruns with other seeds lean the other way.

## License

Code is released under the [MIT License](LICENSE). The data is not redistributed here; download it from Kaggle. The WEB, BBE and Webster's texts are in the public domain, as is the KJV outside the UK (where it is under Crown copyright).
