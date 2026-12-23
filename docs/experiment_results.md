# Experiment results

The full record behind the [README](../README.md): the paper's numbers, what changed in the data cleaning, and every model comparison. The design of the cross-validation experiment is in [`experiment_plan.md`](experiment_plan.md).

- [The paper's results](#the-papers-results)
- [Revised cleaning](#revised-cleaning-december-2026)
- [Does capitalization help?](#does-capitalization-help)
- [Cross-validation experiment](#cross-validation-experiment-december-2026): [baselines](#phase-0-baselines), [inputs](#phase-1-inputs), [embeddings](#phase-2-pretrained-word-embeddings), [architecture](#phase-3-architecture-and-training), [transformers](#phase-4-fine-tuned-transformers), [tuning and combining](#phase-5-tuning-and-combining)
- [Final model](#final-model)

## The paper's results

These numbers are from the original cleaning and split, where the "final model" was the original average-pooling network.

| | |
|---|---|
| Test accuracy (final model, 6,220 verses) | **91.24 %** |
| Best validation accuracy (grid search, 8 epochs) | 90.72 % |
| Worst configuration in the grid | ≈ 89 % (88.75 % in the notebook rerun) |
| Spread across weight-init seeds | 3.6 points between the best and worst seeds plotted in the paper; ≈ 2.9 points across all 4 seeds in the notebook rerun |
| Accuracy on verses with ≥ 8 differing words | ≈ 95–100 % |
| Accuracy on the 676 verses identical in both versions | ≈ 50 % (chance, as expected) |

*Note on the numbers.* The table comes from the original run reported in the paper, which used the original cleaning script and split. The cleaning has since been revised (see [Revised cleaning](#revised-cleaning-december-2026)), which drops the identical verses and changes the split, so these numbers are not directly comparable with the new ones. The notebooks and the README's figures have been rerun on the revised data. Because the new test set is sealed, they report the **validation** split instead (the original model, trained on the training split only). In the rerun every configuration of the grid search reached a best validation accuracy between 91.42 % and 91.75 %, and the four weight-init seeds ranged from 91.11 % to 91.73 %, so the revised data makes the network much less sensitive to its settings. Trained for exactly 8 epochs, the seed-62095 model ended at only 87.77 % because its last epoch tipped toward WEB (KJV recall 76 %). With early stopping it stopped at epoch 11 at **91.60 %** validation accuracy (KJV recall 90 %, WEB recall 93 %), and that model is the one behind the README's figures.

Overall errors are roughly balanced, but the direction of the *high-confidence* errors depends on the random seed. In the paper's run they leaned toward KJV verses predicted as WEB, typically longer KJV verses with no archaic markers. Reruns with other seeds lean the other way. In the December rerun on the revised data (validation split) they leaned toward KJV again, 61 KJV verses predicted as WEB against 23 the other way.

## Revised cleaning (December 2026)

A review of `r/bible_clean.qmd` after the paper found several problems with the original cleaning and split. All are fixed in the current script:

- **Capitalization.** The original script kept a hand-picked list of `divine_terms` (*He*, *His*, *Thou*, *Lord*, …) capitalized. But neither translation capitalizes pronouns that refer to God: practically every capital *He*, *His*, *Thou* or *Your* is the first word of a verse, sentence or quotation. The KJV has no quotation marks, so speech starts with a capital after a comma, and the WEB opens many sentences with *He* where the KJV has *And he*. So the list mostly recorded sentence structure. A patch for *He*/*His* also lowercased WEB verses based on the matching KJV verse, which only ever changed WEB rows and can't be applied to new text. The revised script **lowercases all text by default**. Capitalization is kept as an option (`keep_case: true`) with rules that avoid the position problem: every sentence start is lowercased, and mid-sentence only a list of divine terms keeps its capital. The list is built from the words the KJV or WEB actually capitalize mid-sentence when referring to God (*God*, *LORD*, *Lord*, *Spirit*, *Most High*, *Hosts*, *Son of Man*, …). Pronouns are not on it, because neither version capitalizes them mid-sentence.
- **Unclassifiable verses.** 694 verses are word-for-word identical in both versions and 4 WEB verses are empty (WEB moves them to footnotes). These are now dropped. In the original split, 73 identical pairs were in the test set, so about 1.2 points of test accuracy were a coin flip.
- **Repeated verses.** Some verses repeat word for word under different ids (Numbers 7, Psalms 14 and 53, Kings/Chronicles). The split is now made on groups of verses that share text, so a copy can't be in training while another is in test (105 test rows were exact copies of training rows before).
- **Stratification.** The original split asked for stratification by book, but because every book is under 10 % of the data, `rsample` warned "Too little data to stratify" and made a random split. The book is now passed as a factor with `pool = 0`, so every book really is split 80/10/10.
- **Punctuation.** All punctuation is now removed in R, apostrophes included, so the text the R script writes is exactly what the model sees.
- **Markup leftovers.** A stray `&gt;` from WEB Psalm titles became the WEB-only token *gt* in 117 verses; WEB's `--` dashes glued words together (*Lordthat*); and WEB's Romans 14:23 contained Romans 14:24-26, which the KJV numbers 16:25-27. Dashes and hyphens are now replaced by spaces, the markup is removed, and the Romans verses are realigned.
- **Checks.** The script now stops if any markup, empty verse, unpaired verse or cross-split duplicate is left.

The revision also fixed a training issue: Keras 3 shuffles the training data in the same order for every seed, and the R output is sorted by version, so the order of rows in the CSV acted like a hidden extra seed. `train_model` now shuffles with the run's seed first, so seeds vary both the initial weights and the order the examples are seen in.

## Does capitalization help?

> **Note on the original runs.** In the paper's version of the script, R kept a list of capitalized divine terms and in-word apostrophes and hyphens, but the model's `TextVectorization` layer then lowercased everything and stripped all punctuation (Keras's default `lower_and_strip_punctuation`). So capitalization never reached the headline model. The revised script lowercases and removes punctuation itself, so what R writes is what the model sees.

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

Per-run results: [`docs/results/case_experiment_revised_cleaning.csv`](results/case_experiment_revised_cleaning.csv) (this table) and [`docs/results/case_experiment.csv`](results/case_experiment.csv) (the earlier run, before the shuffling fix).

## Cross-validation experiment (December 2026)

A single validation split of about 6,100 rows gives an accuracy with a standard error of about 0.4 points, and the network moves by a point or more between seeds, so most differences between the paper's 24 grid configurations were within noise. Model comparison now uses **5-fold cross-validation on train + validation**, with the test set frozen (its ids and their SHA-256 are in [`docs/results/cv/`](results/cv/)) and scored once, by the final chosen model (see [Final model](#final-model)). The full plan, from baselines through pretrained embeddings, CNN/GRU variants, fine-tuned transformers (including [MacBERTh](https://huggingface.co/emanjavacas/MacBERTh), pretrained on English from 1450 to 1950) and a final ensemble, is in [`docs/experiment_plan.md`](experiment_plan.md).

- **Folds** are drawn in R, with the same rules as the split: whole text groups go to one fold, and folds are stratified by book. R writes them to `data/processed/folds.csv`.
- **Early stopping** is used for every network after the B0 reference: each training fold holds out a grouped 10 % to decide when to stop (patience 2, best weights restored), so the scoring fold is never used for that.
- **Out-of-fold predictions** are saved for every run, so ensembles, calibration and error analysis need no retraining.

### Phase 0: baselines

Mean accuracy over the 5 folds (and 2 seeds for the network). *Rule-undecided* is the accuracy on the 78 % of verses with no archaic marker (*thee*, *thou*, *ye*, *hath*, *-eth*, …), where the rule below can only guess.

| Run | Model | CV accuracy (SD) | Rule-undecided verses |
|---|---|---|---|
| L3 | NB-SVM on word 1–3 grams | **93.63 %** (0.47) | 92.11 % |
| L1 | TF-IDF word 1–2 grams + logistic regression | 92.57 % (0.24) | 91.01 % |
| L2 | TF-IDF character 2–5 grams + linear SVM | 91.02 % (0.17) | 88.81 % |
| B0 | Original network, fixed 8 epochs | 90.44 % (1.17) | 88.10 % |
| R3 | Archaic-marker rule, plus "yahweh" → WEB | 70.96 % (0.23) | 63.35 % |
| R1 | Archaic-marker rule: any marker → KJV | 70.92 % (0.25) | 63.35 % |
| R2 | Verse length only | 51.49 % (0.28) | 52.00 % |

- **Untuned linear models beat the original network** by 1 to 3 points, and vary far less across folds. The later phases test whether a tuned or pretrained network can close that gap.
- **The archaic-marker rule is precise but decides little:** it fires on 43 % of KJV verses and under 1 % of WEB verses, so it gets about 71 % overall. Verse length carries no signal.
- In an earlier B0 run on preliminary folds, 7 of 10 runs reached their best validation accuracy before the fixed 8th epoch, which is why every later network uses early stopping.

### Phase 1: inputs

The original network with early stopping (B0ES), and four changes to what it reads. Five folds × 2 seeds each; *wins* counts the 10 paired runs (same fold and seed) in which a variant beat B0ES.

| Run | Input | CV accuracy (SD) | Median | Wins vs B0ES | Rule-undecided |
|---|---|---|---|---|---|
| I2bigram | Words + word bigrams (30k tokens) | 91.39 % (2.43) | **92.35 %** | 8 / 10 | 89.66 % |
| I1full | Whole training vocabulary (no 10k cap) | 90.98 % (0.60) | 91.21 % | 8 / 10 | 88.80 % |
| B0ES | Original input, early stopping | 90.80 % (0.42) | 90.61 % | | 88.64 % |
| I1min2 | Whole vocabulary minus words seen once | 90.45 % (1.46) | 90.99 % | 5 / 10 | 88.26 % |
| I3char | Words + character trigrams | 88.09 % (2.19) | 88.84 % | 0 / 10 | 85.44 % |

- **Early stopping alone** lifts the original network from 90.44 % to 90.80 % and cuts its spread across runs from 1.17 to 0.42 points.
- **Word bigrams help most when they work:** 92.1 to 92.8 % on folds 1 to 4, about 1.3 points above B0ES. But both fold-5 runs fell to 85.1 % and 89.2 % after stopping at epochs 2 and 6, so the mean gain is only 0.6 points and not yet a clear win. They go forward to the next phases with a stability fix (more patience or a lower learning rate) to test.
- **Keeping the whole vocabulary** gains about 0.2 points; dropping words seen once does not help.
- **Character trigrams hurt** in every run (−2.7 points on average), probably because the average pooling now averages over about five times as many tokens, most of them shared by both versions, which dilutes the decisive words.
- Every network is still 2 to 3 points behind the NB-SVM baseline.

SD in both tables is across all runs (5 folds, × 2 seeds for the networks). Under the plan's [selection rules](experiment_plan.md#selection-rules), a change is kept only if its paired difference from the current best has a 95 % interval that excludes zero. Over the 10 fold × seed pairs (approximate, since the two seeds share folds):

| Run | Difference vs B0ES | 95 % interval | Kept? |
|---|---|---|---|
| I2bigram | +0.59 | −1.07 to +2.25 | Not yet: retest with a stability fix |
| I1full | +0.18 | −0.19 to +0.55 | No: within noise, so the simpler 10k cap stays |
| I1min2 | −0.35 | −1.27 to +0.57 | No |
| I3char | −2.72 | −4.13 to −1.31 | No: reliably worse |

So the network goes into phase 2 with its original input and early stopping, and bigrams stay on the list as a candidate.

### Phase 2: pretrained word embeddings

The original network (10k words, early stopping) with its embedding layer initialised from pretrained word vectors, either frozen or fine-tuned. Run on the laptop, 5 folds × 2 seeds, each paired with P0 (the same network learned from scratch, on the same machine, fold and seed). *Coverage* is the share of each fold's vocabulary that the vector table contains.

| Run | Embeddings | CV accuracy (SD) | vs P0, 95 % interval | Wins | Coverage |
|---|---|---|---|---|---|
| P5 | P4 vectors, fine-tuned, + a learned 32-dimension embedding | 90.79 % (0.70) | +0.76 (−0.55 to +2.06) | 6 / 10 | 99.96 % |
| P4-ft | word2vec trained on each fold's training verses + ASV + YLT, fine-tuned | 90.66 % (0.78) | +0.62 (−0.41 to +1.65) | 7 / 10 | 99.96 % |
| P3-ft | fastText Common Crawl 300d, fine-tuned | 90.36 % (1.42) | +0.33 (−0.62 to +1.28) | 6 / 10 | 93.84 % |
| P1-ft | GloVe 6B 300d (Wikipedia + Gigaword), fine-tuned | 90.32 % (1.24) | +0.29 (−0.33 to +0.90) | 6 / 10 | 80.45 % |
| P2-ft | GloVe 840B 300d (Common Crawl), fine-tuned | 90.14 % (1.31) | +0.10 (−0.71 to +0.91) | 4 / 10 | 94.38 % |
| P0 | Learned from scratch (reference) | 90.03 % (1.72) | | | |
| P3-frz | fastText, frozen | 87.18 % (0.56) | −2.86 (−4.07 to −1.64) | 1 / 10 | 93.84 % |
| P2-frz | GloVe 840B, frozen | 86.12 % (0.63) | −3.91 (−5.30 to −2.53) | 1 / 10 | 94.38 % |
| P4-frz | Bible word2vec, frozen | 85.40 % (0.48) | −4.64 (−5.95 to −3.32) | 0 / 10 | 99.96 % |
| P1-frz | GloVe 6B, frozen | 83.65 % (0.56) | −6.38 (−7.78 to −4.98) | 0 / 10 | 80.45 % |

- **Pretrained vectors don't help.** Every fine-tuned table lands within noise of learning from scratch. The Bible-trained word2vec does best, alone (P4-ft) or beside a learned embedding (P5), but neither interval excludes zero, and most of their lead comes from one weak P0 run (fold 4, seed 62095, 85.8 %): without that pair both gains shrink to about +0.2 points. P5 is not better than P4-ft either (+0.13, −0.51 to +0.78).
- **Frozen vectors cost 3 to 6 points.** General-purpose vectors don't encode which version a word belongs to; fine-tuning recovers 3 to 7 points over the frozen version of the same table in every run.
- **Coverage doesn't predict accuracy.** GloVe 6B misses a fifth of the vocabulary yet fine-tunes as well as tables that cover 94 to 100 % of it, because the network relearns the decisive words anyway.
- **Early stopping is fragile with patience 2.** In 12 of the 60 fine-tuned or from-scratch runs the network stopped after its first or second epoch, and those runs scored 85.8 to 90.1 %. P0 has three of them, which is why it averages 90.03 % here against 90.80 % for the identical B0ES in the cloud (the difference is within noise). Phase 5 should test more patience or a lower learning rate.
- One departure from the plan: P3 used the plain `crawl-300d-2M.vec` table instead of the subword `.bin` (the laptop has too little RAM for it), so words missing from the table get no vector.
- The P4 and P5 rows are a rerun. In the first run, gensim 4.4.0 treated a word2vec dot product of exactly −1.0 as an error (it printed `our_dot_float` warnings and used 0.0 instead), which happened a few times per training. The rerun patched that in memory and logged no warnings; P4-ft moved from 90.46 % to 90.66 % and P5 from 89.82 % to 90.79 %, and the conclusion did not change.

So the network keeps its learned embeddings, and pretrained word vectors drop out of phase 5.

### Phase 3: architecture and training

Four changes to the network itself, on the original input (10k words) with early stopping, 5 folds × 2 seeds, each paired with B0ES on the same fold and seed.

| Run | Change | CV accuracy (SD) | vs B0ES, 95 % interval | Wins | Rule-undecided |
|---|---|---|---|---|---|
| A2cnn | 1D CNN: 64 filters each of width 2, 3 and 4, global max pooling | **92.95 %** (0.30) | +2.15 (+1.83 to +2.47) | 10 / 10 | 91.25 % |
| A3bigru | Bidirectional GRU(64), padding masked | 92.58 % (0.28) | +1.78 (+1.51 to +2.05) | 10 / 10 | 90.89 % |
| A1avgmax | Average and max pooling, concatenated | 91.29 % (0.35) | +0.49 (+0.04 to +0.94) | 7 / 10 | 89.11 % |
| B0ES | Original network, early stopping (from phase 1) | 90.80 % (0.42) | | | 88.64 % |
| T1reg | AdamW (weight decay 1e-4), SpatialDropout 0.2, label smoothing 0.05 | 90.51 % (1.05) | −0.29 (−0.97 to +0.39) | 4 / 10 | 88.34 % |

- **Word order is worth about 2 points.** Both models that see neighbouring words beat the average-pooling network in every run, and both are steadier across folds and seeds than B0ES.
- **The CNN beats the BiGRU** by 0.37 points (95 % interval +0.06 to +0.67, 7 of 10 runs) and trains about 3 times faster (75 s vs 224 s per run), so it is the ground-up model carried into tuning.
- **Max pooling alongside the average** gives a small gain whose interval only just excludes zero.
- **Extra regularization does not help.** Early stopping already stops overfitting, and the added terms make runs less stable (one run fell to 88.1 %).
- The CNN peaks fast (best epoch 2 on average, against 5.6 for B0ES). It still trails the untuned NB-SVM by about 0.7 points, and is below it on every fold.

These runs were compared with B0ES because phase 2 had not finished when phase 3 ran; since phase 2 found no gain from pretrained vectors, B0ES is still the right reference.

### Phase 4: fine-tuned transformers

Pretrained transformers fine-tuned on Colab (T4 GPU), with early stopping on the same grouped 10 % hold-out of each training fold, one seed (62095). Each model was screened on fold 1 at learning rates 2e-5, 3e-5 and 5e-5, and the two best models ran all 5 folds at their best rate (3e-5 for both).

| Run | Model | CV accuracy (SD) | vs tuned NB-SVM | Wins | Fold-1 screening (2e-5 / 3e-5 / 5e-5) |
|---|---|---|---|---|---|
| F3 | [MacBERTh](https://huggingface.co/emanjavacas/MacBERTh) (BERT-base pretrained on English from 1450 to 1950) | **94.69 %** (0.33) | +0.77 | 5 / 5 | 94.55 / 94.86 / 94.15 % |
| F1 | BERT-base uncased | 94.04 % (0.36) | +0.12 | 3 / 5 | 94.03 / 94.13 / 93.74 % |
| F2 | RoBERTa-base | fold 1 only | | | 93.18 / 93.18 / 93.87 % |

- **MacBERTh is the best single model so far.** It beats the tuned NB-SVM (below) on every fold, by 0.57 to 0.96 points, and edges out the NB-SVM + CNN average by 0.17 points (better on all 5 folds, by 0.04 to 0.34). A model pretrained on historical English beats the modern-English BERT by 0.65 points.
- **Caveats.** The learning rate was chosen on fold 1, which is also in the mean; on folds 2 to 5 alone MacBERTh averages 94.64 %. Each model has one seed. MacBERTh's pretraining corpus includes early modern printed books, which may include the KJV itself; that is unlabelled exposure to the text, not label leakage, but it may favour it here and has not been checked.
- **BERT's numbers are approximate.** When the Trainer reloaded BERT's best checkpoint on folds 2 to 5, it skipped the LayerNorm weights (the checkpoint stores them under the old `gamma`/`beta` names), so those layers kept their last-step values. MacBERTh and RoBERTa were not affected. `hf.py` now reloads the best checkpoint with `from_pretrained`, which maps the old names.
- **Not run:** ModernBERT (F2b) and bert_1760_1900 (F3b), both in the plan.
- **Cost.** About 8 minutes per fold on a T4 and 109 million parameters, against seconds on a CPU for the NB-SVM. It cannot run in the in-browser app.

### Phase 5: tuning and combining

Every phase-5 number is on the same 5 folds.

| Model | CV accuracy (SD) | Rule-undecided |
|---|---|---|
| NB-SVM + MacBERTh, probabilities averaged | **95.55 %** (0.38) | 94.40 % |
| NB-SVM + CNN + MacBERTh, weighted (weights picked on the other folds) | 95.56 % (0.36) | 94.40 % |
| NB-SVM + CNN + MacBERTh, probabilities averaged | 95.36 % (0.35) | 94.15 % |
| CNN + MacBERTh, probabilities averaged | 95.18 % (0.27) | 93.92 % |
| Fine-tuned MacBERTh (phase 4, 1 seed) | 94.69 % (0.33) | 93.30 % |
| NB-SVM + tuned CNN, probabilities averaged (2 CNN seeds) | 94.52 % (0.28) | 93.09 % |
| NB-SVM + tuned CNN, probabilities averaged (1 CNN seed) | 94.47 % (0.27) | 93.03 % |
| Tuned NB-SVM (L3tuned): word 1–4 grams + character 2–5 grams | 93.92 % (0.30) | 92.32 % |
| Tuned CNN (A2tuned): 256 filters of width 3 and 5, lr 4.3e-4 | 93.38 % (0.25) | 91.77 % |

- **The NB-SVM gains 0.29 points from tuning** (a 144-setting grid; best: minimum count 2, α 0.5, C 1), mostly from adding character n-grams. Choosing the setting for each fold on the other four folds only gives 93.87 %, so the tuning is not overfitting the folds.
- **The CNN gains 0.43 points from tuning** (40 Optuna trials; the top 3 confirmed with a second seed). Eleven trials landed within 0.3 points of the best, so it looks close to its ceiling. Early-stopping patience 4 or 6 gave identical results to patience 2: the tuned CNN's hold-out loss never improves after epoch 2 or 3.
- **Averaging the NB-SVM and CNN beats either alone on every fold** (+0.55 points over the NB-SVM). The two disagree on 5.3 % of verses and split those about evenly. Equal weights are best, and stacking adds nothing.
- **Averaging the NB-SVM and MacBERTh is the best result so far: 95.55 %.** It beats MacBERTh alone on every fold (+0.76 to +1.07 points) and the NB-SVM + CNN average on every fold (+0.91 to +1.12). Equal weights are best and stacking adds nothing.
- **Not done:** tuning the other linear models, and confirming the shortlist with 5 seeds and a second fold partition.
- **The CNN adds nothing once MacBERTh is in.** A three-way equal average (95.36 %) is worse than the pair, and the weights chosen on the other folds give the CNN only 0.1, for 95.56 %, within noise of the pair. MacBERTh's caveats above (learning rate picked on fold 1, one seed) carry over.

## Final model

**The final model is the tuned CNN (A2tuned).** Its test accuracy is **93.81 %** on 6,054 test rows (KJV recall 91.54 %, WEB recall 96.07 %); its cross-validation accuracy was 93.38 %.

- **Why not MacBERTh, or an ensemble with it?** The project demonstrates how a network learns to tell the versions apart from scratch. MacBERTh and the other transformers were pretrained on large text collections that plausibly include the KJV or other biblical text, so part of their skill may come from pretraining rather than from this training data. That exposure has not been confirmed, but it is enough reason to keep them out of the final product. They are also too large for the in-browser app.
- **Why not the NB-SVM?** It scores 0.54 points higher than the CNN in cross-validation (93.92 % against 93.38 %), and beats it on every fold, so it remains the stronger model on this task. The CNN was chosen because the project is about neural networks. Despite the name, `fit_predict_nbsvm` fits a logistic regression on the naive-Bayes-scaled n-gram features (sometimes called NB-LR), not an SVM.
- **Recipe**, fixed in [`scripts/train_final_cnn.py`](../scripts/train_final_cnn.py) before the test was scored: phase 5 trial 28 settings (embedding 128, Conv1D with 256 filters of width 3 and 5, global max pooling, dense 64, dropout 0.4, Adam at learning rate 4.26e-4, batch 32, 10,000-word vocabulary, 100 tokens), trained on the whole train + validation pool with the usual early stopping (a grouped 10 % hold-out, patience 2, best weights restored), seed 62095. It stopped after 4 epochs (best epoch 2) and took about 2 minutes on a CPU.
- **How clean the test score is.** The test set was scored once for this model and is now spent. It had been scored once before, by the capitalization experiment above, which looked at the original network's test accuracy, not at any model compared in this experiment. Result: [`docs/results/final_cnn_test.json`](results/final_cnn_test.json).

Per-fold results: [`phase0_results.csv`](results/cv/phase0_results.csv), [`phase1_results.csv`](results/cv/phase1_results.csv), [`phase2_results.csv`](results/cv/phase2_results.csv), [`phase3_results.csv`](results/cv/phase3_results.csv), [`phase4_results.csv`](results/cv/phase4_results.csv) and the `phase5_*` files in `docs/results/cv/`. Out-of-fold predictions of the tuned NB-SVM, tuned CNN and MacBERTh are in [`docs/results/cv/oof/`](results/cv/oof/); rebuild the ensembles with `python scripts/ensemble_cv.py --nbsvm docs/results/cv/oof --cnn docs/results/cv/oof --macberth docs/results/cv/oof`. Reproduce with `python scripts/cv_experiment.py` (add `--runs B0ES I1full I1min2 I2bigram I3char` for phase 1, or `--runs A1avgmax A2cnn A3bigru T1reg` for phase 3). The phases that need large downloads or a GPU (pretrained word vectors, transformer fine-tuning) run on Google Colab with [`notebooks/colab/`](../notebooks/colab/); they save to Google Drive after every fold and resume after a dropped session.
