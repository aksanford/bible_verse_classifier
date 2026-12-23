# Experiment plan: best accuracy on held-out verses

Andrew Sanford, December 2026. Status: complete. Final model: the tuned CNN (A2tuned), 93.81% test accuracy (93.38% CV); the test set has now been used.

## Summary

Freeze the test set from the revised cleaning output and never touch it until the end, and replace the single validation split with 5-fold grouped, book-stratified cross-validation on the remaining data. Cross-validation does not raise accuracy by itself. It makes the choice between models trustworthy, and the 5 fold models can be averaged into an ensemble that usually beats any single model.

Why it matters here: the validation set is about 6,200 rows, so a single accuracy near 91% carries a standard error of about 0.36 points, and seed-to-seed spread in the case experiment was 0.5 to 1.5 points. Most of the differences the original grid search ranked (24 configs within about 1 point) are inside that noise. Five folds use all 56,000 train + val rows for scoring and pair every comparison on identical folds.

The plan compares the ground-up network against linear models, pretrained word embeddings and fine-tuned pretrained transformers, each tuned on the same folds. It runs in six phases on the cleaned data: baselines, input representation, embeddings (learned vs pretrained), ground-up architecture and training, alternative pretrained models, then a per-family search and a final ensemble scored once on test.

## Results so far

Phase 0 is done: untuned linear models already beat the original network by 1 to 3 points, and the archaic-word rule decides only 22% of verses. All numbers are mean 5-fold CV accuracy on the revised data, using the folds written by R; the test set has not been scored.

| Run | Model | CV accuracy (SD) | Accuracy on rule-undecided verses |
| --- | --- | --- | --- |
| L3 | NB-SVM, word 1–3 grams | 93.63% (0.47) | 92.11% |
| L1 | TF-IDF word 1–2 grams + logistic regression | 92.57% (0.24) | 91.01% |
| L2 | TF-IDF character 2–5 grams + linear SVM | 91.02% (0.17) | 88.81% |
| B0 | Original network, 8 epochs (2 seeds) | 90.44% (1.17) | 88.10% |
| R3 | Archaic-word rule + "yahweh" → WEB | 70.96% (0.23) | 63.35% |
| R1 | Archaic-word rule | 70.92% (0.25) | 63.35% |
| R2 | Verse length only | 51.49% (0.28) | 52.00% |

The rule fires on 43% of KJV verses and 0.7% of WEB verses, so it is precise but leaves 78% of verses undecided. Adding "yahweh" barely helps: those verses are almost all already undecided-and-WEB. Length carries no signal. The linear models are untuned defaults, so the gap is a floor; B0 also varies far more across seeds and folds than the linear models do.

**Phase 1 (inputs) is done.** All runs use early stopping; 5 folds × 2 seeds; wins = paired runs beating B0ES.

| Run | Input | CV accuracy (SD) | Median | Wins vs B0ES |
| --- | --- | --- | --- | --- |
| I2bigram | Words + word bigrams | 91.39% (2.43) | 92.35% | 8 / 10 |
| I1full | Whole vocabulary | 90.98% (0.60) | 91.21% | 8 / 10 |
| B0ES | Original input, early stopping | 90.80% (0.42) | 90.61% | |
| I1min2 | Whole vocabulary minus words seen once | 90.45% (1.46) | 90.99% | 5 / 10 |
| I3char | Words + character trigrams | 88.09% (2.19) | 88.84% | 0 / 10 |

Early stopping alone adds 0.36 points over B0 and cuts the spread from 1.17 to 0.42. Bigrams gain about 1.3 points on folds 1–4 but two fold-5 runs collapsed after stopping at epochs 2 and 6, so they are not yet a clear win under the selection rules; carry them forward with a stability fix (patience 3 or a lower learning rate). Character trigrams hurt in every run. Every network is still 2–3 points behind NB-SVM.

SD in both tables is across all runs (5 folds, × 2 seeds for the networks).

**Paired test against B0ES** (mean difference over the 10 fold × seed pairs, 95% t interval; the two seeds share folds, so the interval is approximate):

| Run | Difference vs B0ES | 95% interval | Kept? |
| --- | --- | --- | --- |
| I2bigram | +0.59 | −1.07 to +2.25 | Not yet: retest with a stability fix |
| I1full | +0.18 | −0.19 to +0.55 | No: within noise, keep the simpler 10k cap |
| I1min2 | −0.35 | −1.27 to +0.57 | No |
| I3char | −2.72 | −4.13 to −1.31 | No: reliably worse |

No input change clears the selection rule, so the network goes into phase 2 with its original input and early stopping. Bigrams stay on the list because they won 8 of 10 pairs; only the fold-5 collapses keep them from a clear win.

**Phase 2 (embeddings) is done.** Run on the laptop, 5 folds × 2 seeds, each run paired with P0 (learned from scratch) on the same machine, fold and seed.

| Run | Embeddings | CV accuracy (SD) | vs P0, 95% interval | Wins | Coverage |
| --- | --- | --- | --- | --- | --- |
| P5 | P4-ft + learned 32-dim embedding | 90.79% (0.70) | +0.76 (−0.55 to +2.06) | 6 / 10 | 99.96% |
| P4-ft | Bible word2vec (fold's training verses + ASV + YLT), fine-tuned | 90.66% (0.78) | +0.62 (−0.41 to +1.65) | 7 / 10 | 99.96% |
| P3-ft | fastText crawl-300d-2M (.vec), fine-tuned | 90.36% (1.42) | +0.33 (−0.62 to +1.28) | 6 / 10 | 93.84% |
| P1-ft | GloVe 6B 300d, fine-tuned | 90.32% (1.24) | +0.29 (−0.33 to +0.90) | 6 / 10 | 80.45% |
| P2-ft | GloVe 840B 300d, fine-tuned | 90.14% (1.31) | +0.10 (−0.71 to +0.91) | 4 / 10 | 94.38% |
| P0 | Learned from scratch | 90.03% (1.72) | | | |
| P3-frz | fastText, frozen | 87.18% (0.56) | −2.86 (−4.07 to −1.64) | 1 / 10 | 93.84% |
| P2-frz | GloVe 840B, frozen | 86.12% (0.63) | −3.91 (−5.30 to −2.53) | 1 / 10 | 94.38% |
| P4-frz | Bible word2vec, frozen | 85.40% (0.48) | −4.64 (−5.95 to −3.32) | 0 / 10 | 99.96% |
| P1-frz | GloVe 6B, frozen | 83.65% (0.56) | −6.38 (−7.78 to −4.98) | 0 / 10 | 80.45% |

No pretrained table clears the selection rule: fine-tuned vectors are all within noise of learning from scratch, and frozen ones cost 3 to 6 points. The Bible word2vec leads (P5 +0.76, P4-ft +0.62), but both gains shrink to about +0.2 without P0's one weak pair (fold 4, seed 62095), and P5 is no better than P4-ft (+0.13, −0.51 to +0.78). Coverage does not predict accuracy (GloVe 6B covers 80% and fine-tunes as well as the others). So the ground-up network keeps learned embeddings and pretrained vectors drop out of phase 5.

In 12 of the 60 fine-tuned or from-scratch runs, training stopped after epoch 1 or 2 and scored 85.8 to 90.1%. P0 has three of them, which is why it (90.03%) sits below the identical B0ES from the cloud (90.80%, difference within noise), and it makes patience a phase 5 setting to test. P3 used `crawl-300d-2M.vec`, not the subword `.bin` (laptop RAM). P4 and P5 are from a rerun: in the first run gensim 4.4.0 treated a word2vec dot product of exactly −1.0 as an error and used 0.0 instead (the `our_dot_float` warnings); the rerun patched this in memory, logged no warnings, and left the conclusion unchanged.

**Phase 3 (ground-up model and training) is done.** Original input (10k words), early stopping, 5 folds × 2 seeds, each run paired with B0ES on the same fold and seed. Phase 2 had not finished, so B0ES is the reference (and phase 2 found nothing to replace it).

| Run | Change | CV accuracy (SD) | vs B0ES, 95% interval | Wins | Rule-undecided |
| --- | --- | --- | --- | --- | --- |
| A2cnn | 1D CNN, 64 filters × kernels 2–4, global max pool | 92.95% (0.30) | +2.15 (+1.83 to +2.47) | 10 / 10 | 91.25% |
| A3bigru | BiGRU(64), padding masked | 92.58% (0.28) | +1.78 (+1.51 to +2.05) | 10 / 10 | 90.89% |
| A1avgmax | Average + max pooling | 91.29% (0.35) | +0.49 (+0.04 to +0.94) | 7 / 10 | 89.11% |
| T1reg | AdamW 1e-4, SpatialDropout 0.2, label smoothing 0.05 | 90.51% (1.05) | −0.29 (−0.97 to +0.39) | 4 / 10 | 88.34% |

The CNN and BiGRU both clear the selection rule against B0ES, gaining about 2 points from local word order, and both are steadier across runs. The CNN beats the BiGRU by 0.37 points (+0.06 to +0.67) and is about 3 times faster (75 s vs 224 s per run), so the CNN is the ground-up family taken into phase 5 tuning. Avg + max pooling just clears the rule but is well behind the CNN. T1 regularization does not help on top of early stopping. The CNN stops early (best epoch 2 on average) and is still about 0.7 points below the untuned NB-SVM on every fold.

**Phase 4 (fine-tuned transformers) is done.** Colab T4, one seed, early stopping on the grouped 10% hold-out; each model screened on fold 1 at lr 2e-5 / 3e-5 / 5e-5, then the best two models on 5 folds at 3e-5.

| Run | Model | CV accuracy (SD) | vs tuned NB-SVM (per fold) | Fold-1 screening |
| --- | --- | --- | --- | --- |
| F3 | MacBERTh | 94.69% (0.33) | +0.77 (5 / 5 folds) | 94.55 / 94.86 / 94.15% |
| F1 | BERT-base uncased | 94.04% (0.36) | +0.12 (3 / 5) | 94.03 / 94.13 / 93.74% |
| F2 | RoBERTa-base | screening only | | 93.18 / 93.18 / 93.87% |

MacBERTh is the best single model and beats the NB-SVM + CNN average by 0.17 points (5 / 5 folds). Caveats: the learning rate was picked on fold 1 (folds 2–5 alone: 94.64%); one seed; MacBERTh's historical pretraining corpus may contain the KJV (unchecked); BERT folds 2–5 were scored with LayerNorm weights left at their last-step values because the Trainer's best-checkpoint reload skipped the old `gamma`/`beta` keys (fixed in `hf.py` by reloading with `from_pretrained`), so F1 is approximate. ModernBERT (F2b) and bert_1760_1900 (F3b) were not run.

**Phase 5 (tuning and ensembles), done.**

| Model | CV accuracy (SD) | Notes |
| --- | --- | --- |
| NB-SVM + MacBERTh, averaged | **95.55%** (0.38) | best so far; beats MacBERTh alone (+0.76 to +1.07) and NB-SVM + CNN on all 5 folds; equal weights best, stacking no better |
| NB-SVM + CNN + MacBERTh | 95.56% weighted (CNN weight 0.1), 95.36% equal average | the CNN adds nothing once MacBERTh is in |
| CNN + MacBERTh, averaged | 95.18% (0.27) | |
| NB-SVM + tuned CNN, averaged | 94.47% (0.27), 94.52% with 2 CNN seeds | beats NB-SVM on all 5 folds; equal weights best, stacking no better |
| Tuned NB-SVM (L3tuned) | 93.92% (0.30) | word 1–4 + char 2–5 grams, min count 2, α 0.5, C 1; leave-one-fold-out selection 93.87% |
| Tuned CNN (A2tuned) | 93.38% (0.25) | 40 Optuna trials, top 3 confirmed with a 2nd seed; patience 4 or 6 identical to 2 |

Not done: tuning the other linear models and the shortlist confirmation.

**Final model (decided by Andrew, 2026-12-23): the tuned CNN.** Test accuracy 93.81% on 6,054 rows (KJV recall 91.54%, WEB recall 96.07%), scored once with the recipe in `scripts/train_final_cnn.py` (trial 28 settings, trained on all of train + val with early stopping, seed 62095). The transformers and the ensembles that use them were set aside because they may have seen the KJV or other biblical text in pretraining (plausible, not confirmed), which does not fit a project about networks learning the distinction from scratch. The tuned NB-SVM (a logistic regression on NB-scaled n-grams, despite the name) remains 0.54 points better than the CNN in CV. The capitalization experiment had already scored this test set once, for the original network.

## Evaluation design

The test set is frozen before any modelling and scored exactly once, at the end. Everything else is decided by cross-validation inside train + val.

**Text normalization (decided).** Every run in this experiment uses fully lowercased text with all capitalization and punctuation removed. The code keeps a switch for case and punctuation handling, such as a `case_mode` option in the R cleaning and a matching `standardize` setting in Python, defaulting to lowercase, so cased runs can be added later without rewriting anything. Cased variants are out of scope for this run.

**Test set.** Use the test ids from the revised split in `data/processed`, not the paper's original ones. The revised split drops identical KJV/WEB verses, groups by text and is properly book-stratified, so it differs from the paper's. Freeze those ids (save the list, with a checksum, in the repo) before any modelling and never re-draw them. Results are therefore not directly comparable with the paper's 91.24%, so B0 re-measures the original model on the new split as the reference.

**Folds.** 5-fold stratified group k-fold over train + val (about 11,000 rows per fold):

- Group key: the cleaning thread's text group, so both versions of a verse and any verbatim duplicates (Psalm 14/53, Numbers 7, Kings/Chronicles) always land in the same fold.
- Stratify by book, matching the original split's design.
- Since R owns the split, R writes a `fold` column (1 to 5, or `test`) next to `id`. Python reads it, so the qmd documents the whole data path. `sklearn.model_selection.StratifiedGroupKFold` is the Python fallback.

**No leakage inside a fold.** Anything fitted on data is fitted on the fold's training part only: the `TextVectorization` vocabulary, TF-IDF weights, and any Bible-trained word vectors.

**Early stopping is the default for every neural run after B0.** In B0, 7 of 10 runs peaked before the fixed 8th epoch, and stopping at the best epoch would have added about 0.3 points on average. So every ground-up, pretrained-embedding, ablation, learning-curve, tuning and transformer run uses early stopping without peeking at the scoring fold:

- Inside each training fold, hold out a grouped 10% (by text group, stratified by book) as the early-stopping set. The fold's validation part is used only for scoring.
- Keras networks: up to 30 epochs, monitor early-stopping-set loss, patience 2, restore best weights. Epochs are no longer a tuned hyperparameter; patience may be.
- Transformers: evaluate on the early-stopping set every half epoch, up to 4 epochs, and keep the best checkpoint (saved to Drive on Colab).
- Every run logs the epoch it stopped at. The final refit on all train + val uses the median stopped epoch from CV, since it has no held-out set to stop on.
- B0 stays at a fixed 8 epochs as the record of the original method.

**Secondary held-out checks**, reported alongside the main number but never used for selection:

- Leave-books-out: 5 folds grouped by book (Law, History, Wisdom/Poetry, Prophets, New Testament balanced across folds). This tests verses whose neighbours were never seen, which is harder than the main task.
- Unseen versions: WBT and BBE, processed by the same `clean_text()` as KJV and WEB.

## Experiment phases

Each phase keeps the winner of the previous one and changes one family of choices, all scored on the same 5 folds. Phases 0 to 3 use 2 seeds per config; only the shortlist gets more. The ground-up network, the linear models and the pretrained models are all treated as full contenders, each tuned before they are compared.

| Phase | Run ID | Change | Why it might help | Cost per config (5 folds) |
| --- | --- | --- | --- | --- |
| 0 Baselines | B0 | Current model and settings on cleaned, lowercase data (8 epochs) | Reference point for every later gain | \~7 min CPU |
| 0 Baselines | L1 | TF-IDF word 1–2 grams + logistic regression | Sets the bar every other model has to beat | seconds |
| 0 Baselines | L2 | TF-IDF character 2–5 grams + linear SVM | Archaic endings (-eth, -est, thee/thou) are character patterns | < 1 min |
| 0 Baselines | L3 | NB-SVM on word 1–3 grams | Strong classic text-classification baseline | seconds |
| 1 Inputs | I1 | Vocabulary 10k vs full (\~14k) vs min count 2 | 10k cap may drop rare but decisive words | \~7 min each |
| 1 Inputs | I2 | Word bigrams into the embedding bag (`ngrams=2`, fastText style) | Average pooling ignores word order; bigrams recover some of it | \~10 min |
| 1 Inputs | I3 | Character-trigram or WordPiece branch beside words | Handles words never seen in training | \~15 min |
| 2 Embeddings | P1–P5 | Pretrained word vectors instead of learned ones (see Embedding comparison) | Gives rare words a meaning learned from far more text | \~7–10 min each |
| 3 Ground-up model | A1 | Average + max pooling concatenated | Keeps one strong cue such as "thee" from being averaged away | \~7 min |
| 3 Ground-up model | A2 | 1D CNN (kernels 2–4, global max pool) | Learns short phrases directly | \~15 min |
| 3 Ground-up model | A3 | BiGRU(64) | Full word order; slowest ground-up candidate | \~40 min |
| 3 Training | T1 | AdamW weight decay, SpatialDropout on embeddings, label smoothing 0.05 (early stopping is already on for all runs) | Regularization beyond early stopping; B0 peaked before epoch 8 in 7 of 10 runs, so it overfits quickly | +0–20% |
| 4 Alternatives | S1 | Frozen sentence-embedding model (for example all-MiniLM or all-mpnet) + logistic regression | Cheap use of a pretrained encoder, no fine-tuning | \~30–60 min CPU, once |
| 4 Alternatives | F1 | Fine-tune BERT-base uncased | Pretrained ceiling; its uncased vocabulary matches the lowercase input | \~1 h GPU |
| 4 Alternatives | F2 | Fine-tune RoBERTa-base or ModernBERT-base on the same lowercase text | Stronger recent encoders; subwords cover archaic forms | \~1 h GPU each |
| 4 Alternatives | F3 | Fine-tune [MacBERTh](https://huggingface.co/emanjavacas/MacBERTh), a BERT-base pretrained on historical English from 1450 to 1950 ([paper](https://aclanthology.org/2021.nlp4dh-1.4/)) | Already knows archaic forms (thee, -eth, early modern spelling) that modern-web models see rarely; [bert\_1760\_1900](https://huggingface.co/khosseini/bert_1760_1900) is a fallback if it fails to load | \~1 h GPU |
| 5 Tune | H1 | Separate search for each family (budgets in Tuning every family) | Each model is compared at its best, not at defaults | see Compute |
| 5 Ensemble | E1 | Average the 5 fold models; also average the best ground-up, linear and pretrained models | Different models make different errors | free after H1 |

Cost figures assume about 85 seconds per 8-epoch run, measured in the case experiment on a cloud CPU; treat them as rough.

**Error analysis between phases.** After phases 0 and 2, look at the 50 most confident errors and accuracy by KJV/WEB token difference (the existing `accuracy_vs_token_difference` figure). Verses that differ by one or two tokens set a practical ceiling, and that ceiling is worth stating in the write-up.

### Shortcut baselines

Three deliberately simple baselines show how much of the task a few surface cues solve. They run in seconds on the same folds:

| ID | Baseline | What it shows |
| --- | --- | --- |
| R1 | Rule: contains thee, thou, thy, thine, ye, hath, doth or a word ending in -eth or -est → KJV, else WEB | How far archaic vocabulary alone goes |
| R2 | Logistic regression on verse length (word count) only | Whether length differences leak the label |
| R3 | Contains "yahweh" → WEB (combined with R1) | Size of the single-word giveaway in Old Testament verses |

Every model's accuracy is also reported on the **rule-undecided subset**: verses where R1 finds no archaic marker. That is where the models really differ, and it makes the teaching contrast with the network concrete.

### Learning curves and ablations

**Learning curves.** Train the tuned network, the best linear model and the best transformer on 10%, 25%, 50%, 75% and 100% of each training fold (sampled by text group), scored on the full fold validation part. For the transformer, run fractions on 2 folds only to save Colab time. This shows whether more data would help each family.

**Ablations of the ground-up network.** Starting from the tuned network, remove one piece at a time and re-run 5-fold CV with 2 seeds:

| ID | Ablation | Question it answers |
| --- | --- | --- |
| N1 | No hidden layer (averaged embeddings straight to softmax, a linear model) | What does the hidden layer add? |
| N2 | No dropout | How much does regularization matter here? |
| N3 | Embedding size 8, 32, 128, 256 | How much capacity do word vectors need? |
| N4 | Random frozen embeddings (only the dense layers learn) | How much comes from learning the embeddings? |

### Embedding comparison

Each embedding source is tested in the ground-up network (and in A2 if the CNN wins phase 3), frozen and fine-tuned, on the lowercase text. Coverage, the share of the training vocabulary found in each table, is logged with every run.

| ID | Embeddings | Notes |
| --- | --- | --- |
| P0 | Learned from scratch (current) | The baseline every row is compared with |
| P1 | GloVe 6B 300d (Wikipedia + Gigaword) | Uncased, matches the lowercase input; archaic words may be missing |
| P2 | GloVe 840B 300d (Common Crawl) | Cased table looked up with lowercase words; much larger vocabulary |
| P3 | fastText crawl-300d-2M-subword | Subword vectors give a vector for any word, including "begat" or "saith" |
| P4 | word2vec or fastText trained on Bible text: the fold's training verses plus ASV and YLT | Domain-specific; no labels used. WBT and BBE are left out because they are the unseen-version test |
| P5 | Best of P1–P4 concatenated with a learned 32-dimension embedding | Pretrained meaning plus version-specific signal |

If cased runs are added later, P2 and P3 (cased tables) and a cased BERT are the natural places to test capitalization.

### Tuning every family

| Family | Search | Budget |
| --- | --- | --- |
| Linear (L1–L3) | Grid: regularization C, n-gram range, min document frequency | \~60 configs, minutes |
| Ground-up network (best of phases 1–3) | Optuna: embedding size, dense units and layers, dropout, learning rate, weight decay, batch size, pooling | 40 trials |
| CNN or GRU (if within 1 SE of the best) | Optuna: filters or units, kernel sizes, dropout, learning rate | 20 trials |
| Pretrained-embedding network (best of P1–P5) | Optuna: frozen vs fine-tuned, dense layers, dropout, learning rate | 20 trials |
| Fine-tuned transformers (F1–F3) | Grid on fold 1: learning rate 2e-5 / 3e-5 / 5e-5, up to 4 epochs with early stopping, then 5 folds for the best | \~9 configs screened per model |

## Selection rules

A change is kept only if it wins on paired folds by more than the noise, and the test set plays no part in any decision.

- **Score:** mean accuracy over 5 folds × seeds, with the standard deviation across folds. Use the accuracy at the early-stopped epoch, not the best epoch seen on the scoring fold.
- **Paired comparison:** compare a candidate with the current best fold by fold on identical folds and seeds, and report the mean difference with a 95% interval. Keep the change only if the interval excludes zero; otherwise keep the simpler model.
- **One-standard-error rule** for the final pick: among configs within one standard error of the best, take the smallest or fastest.
- **Shortlist confirmation:** re-run the top 3 configs with 5 seeds and a second 5-fold partition (different fold seed) before choosing.
- **Final model:** compare (a) the 5-fold ensemble, averaging softmax outputs, and (b) one refit on all train + val for the median early-stopped epoch count. Choose between them on CV, then score the chosen one on test once.
- **Reporting:** test accuracy with a 95% interval from a bootstrap that resamples text groups (not rows); CV mean ± SD; leave-books-out and WBT/BBE results; and the paper's 91.24% for context only, since it was measured on a different split; B0 on the new split is the real reference.

**Cost and calibration, reported for every family's best model:** accuracy, parameter count, training time, saved model size, inference time per 1,000 verses, and expected calibration error with a reliability plot (the app shows probabilities, so they should mean what they say). Whether the in-browser app can run the model is noted beside it, so the choice of the app's model weighs accuracy against what the app can run.

## Compute and where to run

The plan is roughly 23 CPU hours plus 7 to 11 GPU hours (including about 3 CPU hours and 1 to 2 GPU hours for learning curves and ablations). Short phases fit the cloud; long CPU phases can run on the laptop (Dell Inspiron 5510, no usable GPU) overnight or in Colab; all transformer fine-tuning goes to Colab.

| Phase | Approx. runs | Approx. time | Where |
| --- | --- | --- | --- |
| 0 Baselines | 2 NN fold-sets × 2 seeds + 3 linear | \~30 min | Cloud |
| 1 Inputs | \~5 configs × 2 seeds | \~1.5 h | Cloud or laptop |
| 2 Embeddings | \~10 embedding × frozen/fine-tuned combinations × 2 seeds | \~2–3 h | Laptop (vector downloads are 1–6 GB each) |
| 3 Ground-up model and training | \~4 configs × 2 seeds | \~2.5 h | Laptop |
| 4 Alternatives | S1 once; F1–F3 screened on 1 fold, best 2 on 5 folds | \~1 h CPU + 6–9 h GPU | Colab free tier T4, one fold per session, over several days |
| 5 Tune, confirm, ensemble | \~140 trials across families + shortlist confirmation | \~12 h | Laptop, over 2 nights |

This cloud sandbox can't download GloVe, fastText vectors or Hugging Face models (those hosts are blocked here), so phases 2 and 4 run in Colab (or phase 2 on the laptop). Colab also needs the processed CSVs uploaded or synced from Google Drive.

The runner appends one CSV row per (config, fold, seed) as it finishes and skips rows already present, like the case-experiment script, so an interrupted run resumes where it stopped. On the laptop it uses the Anaconda base environment with `PYTHONPATH=src`.

**Out-of-fold predictions are saved for every run:** one file per (config, seed) holding each verse's id, fold, true label and predicted probabilities. Ensembles, stacking, the rule-undecided subset, calibration and error analysis are then computed from these files without retraining, which matters most for the Colab runs.

## Future directions

These are out of scope for this run, kept for a follow-up experiment aimed at a tool that works on any archaic or modern English translation.

- **Train on more versions, labelled archaic vs modern.** Use KJV, ASV and YLT as archaic against WEB as modern, so the model learns style rather than KJV's wording.
- **Leave-one-version-out evaluation.** Train without one version and test on it, for each of WBT, BBE, ASV and YLT, as the headline generalization score.
- **Out-of-Bible test set.** A few hundred passages of public-domain archaic prose (Book of Common Prayer, Pilgrim's Progress, Shakespeare) against modern English.
- **Hard counterfactual examples.** KJV verses with the easy markers modernized (thee → you, hath → has, -eth → -s) as extra training data, forcing subtler cues.
- **Stacking.** Combine NB-SVM, the tuned network and the best transformer from their saved per-verse predictions, with no retraining.
- **Accuracy vs input length, and a passage mode.** Measure accuracy by verse length and let the app average over several sentences.
- **An "unsure" answer.** Let the tool abstain near 50% probability and report accuracy against coverage.

## Dependencies and deliverables

Model runs wait for the revised R cleaning, but the harness can be built and dry-run on today's data now.

**Needed from the cleaning work:** final lowercase tokens from R with all punctuation removed, read with `standardize=None`, and the case switch kept in the code; identical pairs and empty rows dropped; text-group, book-stratified split whose test ids are frozen from data/processed; a `fold` column for train + val; WBT and BBE through the same `clean_text()`.

**Built (December 2026):**

- [x] `src/bible_verse_classifier/cv.py`: fold loading and checks, early-stopping hold-out, per-fold training, out-of-fold predictions
- [x] `scripts/cv_experiment.py`: B0, B0 with early stopping, L1–L3 and R1–R3, resumable CSV output
- [x] Fold column written by R (`data/processed/folds.csv`), plus ASV and YLT text for P4
- [x] Tests: no text group in two folds, both versions in one fold, test ids never in a fold
- [x] Colab notebooks for phases 2 and 4 (`notebooks/colab/`), resumable from Google Drive
- [x] B0 and phase 0 run on the R folds (`docs/results/cv/phase0_results.csv`)
- [x] Phase 1 run on the R folds (`docs/results/cv/phase1_results.csv`)
- [x] Phase 2 run on the laptop (`docs/results/cv/phase2_results.csv`)
- [x] Phase 3 run on the R folds (`docs/results/cv/phase3_results.csv`, `architectures.py`; PR #6)

**Write-up deliverables:** per-phase results in `docs/results/cv/`, comparison plots in the notebooks, and a README section on the CV design and the final held-out result.

**Open questions**

- Decided: Colab free tier. Fine-tuning runs one fold per session with mixed precision and 128-token inputs, saving checkpoints and per-fold predictions to Drive, so a dropped session or an exhausted daily GPU quota loses at most one fold. If quota runs short, F2 drops to one model (RoBERTa-base) and the screening grid shrinks to 3 learning rates at 3 epochs.
- Framing (to revisit after results): the write-up stays a demo of how a basic feed-forward network works, with every other method reported as a comparison, and the model that does best on CV is the one put forward as the tool. If that is a transformer, the in-browser Shinylive app can't run it as-is (the app evaluates the network in NumPy because TensorFlow doesn't run in the browser), so the app will keep the best model it can run and say so, naming the stronger model and its accuracy (decided).
