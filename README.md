# Neural Network Classification of Bible Verses

[![tests](https://github.com/aksanford/bible_verse_classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/aksanford/bible_verse_classifier/actions/workflows/tests.yml)

Can a small neural network tell which English translation a Bible verse comes from?
This project trains networks from scratch to classify verses as **King James Version (KJV, 1769)** or **World English Bible (WEB, 2020)**, then digs into *what* they learned.

**[Try it in your browser →](https://aksanford.github.io/bible_verse_classifier/)** Look up any verse, take a guided tour of how the model decides, or play against it. The site runs a [seven-version model](docs/seven_versions.md) (work in progress) entirely on the page; the results below are for the KJV/WEB model.

> **KJV:** For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life.
>
> **WEB:** For God so loved the world, that he gave his one and only Son, that whoever believes in him should not perish, but have eternal life.

## Results

The final model is a tuned 1D convolutional network. It scores **93.81 % on a held-out test set** of 3,027 verses in both versions (KJV recall 91.54 %, WEB recall 96.07 %), in line with its 93.38 % in cross-validation.

Models were compared by 5-fold cross-validation on the training and validation data, before the final model was scored on the test set:

| Model | Cross-validated accuracy |
|---|---|
| Rule: any archaic word (*thee*, *hath*, *-eth*, …) means KJV | 70.92 % |
| Original network: average pooling over word embeddings | 90.80 % |
| Original network + pretrained word vectors (best of 9 variants) | 90.79 % |
| Bidirectional GRU | 92.58 % |
| **Tuned 1D CNN (final model)** | **93.38 %** |
| Tuned NB logistic regression on word and character n-grams | 93.92 % |
| Fine-tuned MacBERTh (BERT pretrained on historical English) | 94.69 % |
| NB logistic regression + MacBERTh, averaged | 95.55 % |

- **Word order is worth about 2 points.** The CNN and the GRU, which see neighbouring words, beat the average-pooling network in every paired run.
- **A linear model is hard to beat.** Logistic regression on n-grams edges out every network trained from scratch. The CNN is the final model because the project is about how a network learns this distinction.
- **The strongest model was set aside.** MacBERTh may have read the KJV during pretraining, so its score may not reflect learning from this data alone.

This began as a class project whose paper reported **91.24 %** test accuracy with the original network. The cleaning and the train/test split have since been revised, so that number is not directly comparable with the ones above.

**[Full results](docs/experiment_results.md)** has every table, confidence interval and caveat, and [the experiment plan](docs/experiment_plan.md) has the design.

## What the network learned

This section looks at the original average-pooling network, trained on the revised data and scored on the validation split (91.60 % accuracy).

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="420" alt="Confusion matrix on the validation set">
</p>

### What the network relies on

Accuracy climbs steeply with the number of words that differ between a verse's KJV and WEB renderings. On the validation split the median verse differs by 8 words, where accuracy is about 94 %; from 10 differing words on it stays between 96 and 99 %. Verses that differ by only 0 or 1 words (after lowercasing and removing punctuation) are classified correctly only about 68 % of the time.

<p align="center">
  <img src="docs/figures/accuracy_vs_token_difference.png" width="720" alt="Accuracy vs. symmetric token difference">
</p>

The most decisive words are version-exclusive pairs of modern and archaic forms: *yahweh*, *has / hath / hast*, *says / saith*, *shalt*, *ye*, *thou*, *thee*, *thy*, *brethren*, and the contractions *dont*, *didnt* and *its* that only WEB uses. Every validation verse containing one of them was classified correctly, with confidence above 0.998. (Here *confidence* = |P(KJV) − P(WEB)|, from 0 for a coin flip to 1 for a certain prediction. The reliability diagram uses the winning-class probability instead, (1 + confidence) / 2.) Words used equally by both versions (*christ*, *hundred*, *solomon*, *priests*) give the weakest signal.

A UMAP projection of the learned word embeddings shows KJV-only and WEB-only words forming tight, separate clusters, with shared words spread between them:

<p align="center">
  <img src="docs/figures/embeddings_umap.png" width="720" alt="UMAP of word embeddings">
</p>

### Generalising to translations it never saw

Forced to choose KJV or WEB, the model labels most of **Webster's Bible (1833)**, a light modernisation of the KJV, as *KJV* (78 %), and most of the **Bible in Basic English (1941)** as *WEB* (80 %). That suggests it learned a general Early Modern vs. Modern English axis and not just a list of keywords.

<p align="center">
  <img src="docs/figures/unseen_versions.png" width="560" alt="Predictions on WBT and BBE">
</p>

## Approach

**Data.** The [Bible Corpus](https://www.kaggle.com/datasets/oswinrh/bible) on Kaggle provides KJV and WEB, 31,102 aligned verses each (62,204 examples).

**Cleaning.**
- Version-specific markup (WEB footnotes and stray HTML entities, Webster's verse markers, BBE Psalm headers) is removed, and verses missing from one version or identical in both are dropped.
- All punctuation is removed so the model can't become a "colon detector" (KJV has 11,444 colons and WEB has 4,849). Dashes and hyphens become spaces.
- Stop words are kept, because archaic stop words (*thy*, *thou*) and verse-initial *And* differ between the versions.
- Text is lowercased. An option keeps divine terms capitalized mid-sentence (see [Does capitalization help?](#does-capitalization-help)).

**Splits.** The data is split 80 / 10 / 10 into train, validation and test sets with `rsample::group_initial_split`. Train + validation are also divided into 5 cross-validation folds with `rsample::group_vfold_cv`, under the same grouping and stratification. Both renderings of a verse, and any verses that repeat the same text, stay in the same split. The split is stratified by book so every split covers Genesis through Revelation. [What changed since the paper](docs/experiment_results.md#revised-cleaning-december-2026) lists the problems this fixed.

**Unseen versions.** Webster's Bible and the Bible in Basic English number some verses differently. The R script uses Webster's `\chapter:verse\` markers to realign both onto KJV verse ids before they are cleaned the same way.

**Final model.**

```
TextVectorization (10k vocab, 100 tokens)
  → Embedding (128)
  → Conv1D (256 filters, width 3) and Conv1D (256 filters, width 5), side by side
  → GlobalMaxPooling1D on each, concatenated
  → Dense (64, ReLU)
  → Dropout (0.4)
  → Dense (2, softmax)
```

It is trained with Adam (learning rate 4.26e-4, batch size 32) and early stopping on a grouped 10 % hold-out. The settings come from a 40-trial Optuna search scored by cross-validation. The original network from the paper has one average-pooling layer in place of the convolutions.

### Does capitalization help?

Not reliably. Keeping capitals gained 0.45 points with the original cleaning, mostly because the two versions start sentences differently. Once sentence starts were lowercased and only divine terms kept their capital, the gain disappeared (−0.20 points), so the pipeline lowercases everything. [Details](docs/experiment_results.md#does-capitalization-help).

## Repository layout

```
├── r/
│   ├── bible_clean.qmd   # data cleaning, versification alignment and train/val/test split (R)
│   └── verse_alignment.csv  # verses that other versions number differently from the KJV
├── src/bible_verse_classifier/
│   ├── config.py      # hyperparameters, seeds, paths
│   ├── data.py        # load the cleaned splits; random re-splits for the stability check
│   ├── model.py       # TextVectorization + Keras model builder
│   ├── train.py       # single run, grid search, seed & split sweeps, final fit
│   ├── evaluate.py    # predictions, confidence, token-difference & word-impact analyses
│   ├── plots.py       # training curves, confusion matrix, reliability diagram, …
│   ├── cv.py          # cross-validation folds, early-stopping hold-out, out-of-fold predictions
│   ├── baselines.py   # linear (TF-IDF, NB-SVM) and shortcut-rule baselines
│   ├── architectures.py # phase 3 variants: avg+max pooling, CNN, BiGRU, extra regularization
│   ├── pretrained.py  # pretrained word vectors (GloVe, fastText, Bible word2vec)
│   ├── embedding_cv.py # phase 2 runner: learned vs pretrained embeddings
│   ├── hf.py          # phase 4: fine-tuning transformers on one fold, resumable
│   ├── versions_cv.py # seven-version CNN: data without shared wording, network, scoring
│   └── passages.py    # phase 6: several verses at once, chapter folds, combining predictions
├── scripts/
│   ├── train.py           # train the paper's original network and report test metrics
│   ├── case_experiment.py # capitalization / punctuation experiment (10 seeds)
│   ├── cv_experiment.py   # cross-validation runs (phases 0, 1 and 3)
│   ├── tune_nbsvm.py, tune_cnn.py  # phase 5 tuning
│   ├── ensemble_cv.py     # phase 5: combine models from their out-of-fold predictions
│   ├── train_final_cnn.py  # final model: tuned CNN on all non-test data, one test look
│   ├── tune_versions_cnn.py, train_versions_cnn.py, versions_linear.py  # seven-version models
│   ├── passage_cv.py, passage_report.py, passage_figure.py  # phase 6: several verses as input
│   ├── export_app_model.py # export a model + verse table for the app
│   └── build_explore_data.py # giveaway words and shared wording for the Explore tab (run by the export)
├── app/               # Shiny app (Shinylive: runs in the browser, deployed to GitHub Pages)
│   ├── app.py, style.css
│   ├── explore.py     # numbers behind the guided tour ("Explore" tab)
│   ├── game.py        # rules of the guessing game ("Beat the model" tab)
│   ├── versions.json, versions.py  # name, year, color and style clue of each version the app can show
│   ├── models.py      # NumPy runtime for linear n-gram models and Keras CNN/pooling networks
│   ├── textclean.py   # the R cleaning rules, for text typed into the app
│   ├── model/         # the exported model (model.json, weights, vocabulary)
│   └── data/          # verse text with held-out and final-model predictions, numbers for the Explore tab
├── notebooks/
│   ├── 01_train_and_tune.ipynb      # tuning, seed/split stability, validation results, CV baselines
│   ├── 02_model_diagnostics.ipynb   # what the model learned, calibration, unseen versions
│   └── colab/                       # Colab notebooks for the embedding and transformer phases
├── tests/             # unit tests for data loading, folds, baselines and the app runtime
├── docs/experiment_results.md  # full results: cleaning, capitalization, cross-validation
├── docs/seven_versions.md      # work in progress: telling seven versions apart
├── docs/passages.md           # phase 6: accuracy against the number of verses given
├── docs/experiment_plan.md     # design of the cross-validation experiment
├── docs/figures/      # figures used in this README
├── docs/results/      # per-run results (capitalization experiments, cv/ for cross-validation)
└── data/              # raw/ and processed/ (not tracked, see below)
```

The project uses two languages. **R** (tidyverse + rsample) handles cleaning and splitting. **Python** (TensorFlow/Keras) handles modelling and analysis. They hand off through the CSVs in `data/processed/`.

## Getting started

```bash
git clone https://github.com/aksanford/bible_verse_classifier && cd bible_verse_classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,dev]"
```

1. **Get the data.** Download `t_kjv.csv`, `t_web.csv`, `t_bbe.csv`, `t_wbt.csv`, `t_asv.csv` and `t_ylt.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/oswinrh/bible) into `data/raw/`. Also copy `t_dby.csv` and `t_ylt.csv` from the archive's `bible_databases-master/` folder into `data/raw/bible_databases-master/` (the top-level copies of these two have verses damaged by spreadsheet software). Then put `BSB.csv`, `Geneva1599.csv` and `Rotherham.csv` from the [scrollmapper collection](https://github.com/scrollmapper/bible_databases/tree/59b18c5af5845728c275d5b7178ad0d024172b1f/formats/csv) into `data/raw/scrollmapper/`.
2. **Clean and split (R).** You need R with the `tidyverse` (dplyr ≥ 1.1), `rsample` and `here` packages, plus Quarto.
   ```bash
   quarto render r/bible_clean.qmd
   ```
   This writes `d_bibles.csv`, `d_trn.csv`, `d_val.csv`, `d_test.csv`, `folds.csv`, `bbe_cln.csv` and `wbt_cln.csv` to `data/processed/`, plus `asv_cln.csv` and `ylt_cln.csv` (extra unlabelled text for training word vectors). The split uses a fixed seed (7392) and the folds another (2412). The revised cleaning changes the split, so to reproduce the paper's exact data use the script at commit `c2f7af8`.
   It also writes all seven versions (KJV, WEB, ASV, BBE, DBY, WBT, YLT) aligned to the KJV verse ids, for future work: `all_versions.csv` (one row per verse and version) and `all_versions_wide.csv` (one row per verse, one column per version). Both carry the existing `split` and `fold` of each verse, so a verse in the test set stays a test verse in every version. `grp` links verses that share their exact wording in any version, and `repeats_test` marks the ones outside the test set that are linked to a test verse; leave those out when training on more than KJV and WEB. Where a version divides or orders verses differently, its text is moved to the KJV verse with the same content, following the list in `r/verse_alignment.csv`. Text is empty where a version has no matching verse. The Darby (DBY) source file contains a different, modern translation for the whole book of Judges, so DBY has no Judges. The ASV source file has footnotes from the printed edition in its text (16 whole verses and parts of three others, such as Acts 8:37); they are removed from these tables.
   `ten_versions.csv` and `ten_versions_wide.csv` have the same layout and add the Berean Standard Bible (BSB), the Geneva Bible of 1599 (GNV, in its original spelling) and Rotherham's Emphasised Bible (RHM). Splits and folds are the same. `grp` and `repeats_test` are worked out again over all ten, so use the ones from the table you train on.
   To also write the case-preserving variant to `data/processed_case/`, run `quarto render r/bible_clean.qmd -P keep_case:true`.
3. **Compare models by cross-validation (Python).**
   ```bash
   python scripts/cv_experiment.py  # B0 and the phase 0 baselines; results in outputs/cv/
   python scripts/cv_experiment.py --runs B0ES I1full I1min2 I2bigram I3char  # phase 1
   python scripts/cv_experiment.py --runs A1avgmax A2cnn A3bigru T1reg       # phase 3
   ```
   `scripts/train.py` refits the original model on train + validation and scores the test set. The final model has already been scored on that test set, so compare any new model by cross-validation instead.
4. **Explore.** Open the notebooks in `notebooks/`.
5. **Train the final model and update the app.** The final model is the tuned CNN. `scripts/train_final_cnn.py` trains it on all non-test data with the cross-validated recipe (seed 62095, early stopping on a grouped 10 % hold-out) and scores it once on the test set. The app in `app/` runs whichever model was last exported to `app/model/`.
   ```bash
   python scripts/train_final_cnn.py    # writes models/final_cnn/ and docs/results/final_cnn_test.json
   python scripts/export_app_model.py --name "Tuned CNN" --status final --unseal-test \
       --metric "test accuracy" 0.9381 --metric "5-fold cross-validated accuracy" 0.9338 \
       keras models/final_cnn/final_cnn.keras --oof docs/results/cv/oof/cnn_28_*.csv.gz
   shiny run app/app.py                 # preview locally (pip install -e ".[app]")
   ```
   `export_app_model.py nbsvm` exports a linear n-gram model instead.
   The export checks that the app's NumPy runtime matches the original model on every verse and that the Python cleaning matches R's. Test verses are listed without predictions until `--unseal-test` is passed. The `app` workflow publishes the app to GitHub Pages with [Shinylive](https://shiny.posit.co/py/docs/shinylive.html) on pushes to `main` that touch `app/`.

### Using the app with more versions

The app is a general Bible version classifier. It takes its versions from the exported model, so a model of three or more versions needs no change to the app code: the title text, verse pages, probability bars, word shading, examples, Results page (confusion matrix from the held-out predictions), guided Explore tab and About page all follow the model's `classes`. The app bundled here runs a seven-version candidate: a tuned CNN with a phrase table, cross-validated but not yet scored on the test set.

1. **Check the version list.** `app/versions.json` already has all seven versions from the dataset. Any other version needs an entry there (name, year, color, style clue, sample verse), a raw file in `data/raw/`, and rows in `all_versions.csv`.
2. **Train.** `load_version_splits(["KJV", "WEB", "ASV"])` in `data.py` returns the same train/val/test verses for any set of versions, leaving out the `repeats_test` verses. Save an end-to-end Keras model as `train_final_cnn.py` does (string input, softmax output), with a `metrics.json` next to it that lists the versions in output order: `{"classes": ["KJV", "WEB", "ASV"]}`. For held-out predictions, give `--oof` files with `id`, `version`, `fold` and one `p_<version>` column per version (`cv.oof_frame` writes only `p_KJV` so far). The network can use Embedding, Conv1D, pooling, Concatenate, Dense and Dropout layers. It can also come with a phrase table (`phrases.txt` and `phrase_weights.npz`), whose weights are added to its logits.
3. **Export and look at it locally**, without touching the bundled app:
   ```bash
   python scripts/export_app_model.py --out-dir outputs/preview --name "New CNN" \
       keras models/new_cnn/model.keras --oof outputs/new_cnn/oof_*.csv.gz
   APP_BUNDLE=outputs/preview shiny run app/app.py    # PowerShell: $env:APP_BUNDLE="outputs/preview"; shiny run app/app.py
   ```
   `--half-precision` after `keras ...` halves the size of the weights, which helps with large vocabularies. Until `--status final` is passed, the app says that its model is a stand-in (or, with `--status candidate`, tuned but not final), and test verses stay unscored without `--unseal-test`. To see the layout before a model exists, `nbsvm --versions KJV WEB ASV BBE` in place of the `keras ...` part fits a quick linear stand-in.
4. **Publish** by exporting without `--out-dir`, with `--status final`, and merging to `main`.

The *Beat the model* tab is a five-round guessing game: visitors name the version of a verse, and see what the model answered from the same words and why. The model plays with its held-out predictions, narrowed down to the versions on offer. Sealed test verses never come up, and neither do openings that read the same in two of those versions. The levels are listed at the top of `app/game.py`; one is offered when the model knows all of its versions, next to a level with every version.

Some verses read exactly the same in two versions once cleaned, which caps the accuracy any model can reach. KJV and Webster (WBT) share 38 % of their verses and KJV and ASV 13 %; every other pair is under 10 %. The app marks these verses and does not count them as misses.

Run the tests with `pytest`.

Training runs comfortably on a CPU: the final 10-epoch fit takes about 2 minutes, and the full grid search about 30–35 minutes. Exact numbers will vary a little between runs and TensorFlow versions (see [the seed analysis](docs/experiment_results.md#the-papers-results)).

## Limitations and next steps

- KJV vs. WEB is a deliberately simple two-way choice. All seven versions in the dataset, and three more, are now cleaned and aligned, ready for a classifier that covers more of them.
- Short verses, and verses that differ by only a word or two, stay hard: there is little for any model to go on. Several verses together are much easier: in cross-validation the KJV/WEB network goes from 93.1 % with one verse to 99.2 % with three ([details](docs/passages.md)).
- The test set has now been used, so further models can only be compared by cross-validation.
- The figures above describe the original network, not the final CNN.

## License

Code is released under the [MIT License](LICENSE). The data is not redistributed here; download it from the sources above. The WEB, BBE, Webster's, Berean Standard, Geneva and Rotherham texts are in the public domain, as is the KJV outside the UK (where it is under Crown copyright).
