# Phase 6: giving the model more than one verse

Does a longer passage improve the prediction, and is it worth training a network on passages? Both networks were tested: the final KJV/WEB CNN and the seven-version CNN with phrase weights ([`seven_versions.md`](seven_versions.md)). December 2026.

**Every number here is from cross-validation.** Neither test set was scored.

## Answer

- **More verses help a lot, the first few most.** KJV/WEB goes from 93.1 % with one verse to 99.2 % with three. Seven versions go from 69.8 % to 84.1 % with three and 92.1 % with ten.
- **No new network is needed.** Adding up single-verse predictions does as well as any network trained on passages.
- **With seven versions, correct the sum.** A small regression on top takes ten verses from 92.1 % to 95.4 %.

![Accuracy against the number of verses given](figures/accuracy_vs_verses.png)

## Adding up single-verse predictions

The held-out predictions of the existing networks, combined over consecutive verses. "Added up" multiplies the verses' probabilities (adds their logarithms). All rows start from the same passages: three verses are the first three of the ten.

| Verses | KJV/WEB, added up | Seven, added up | Seven, corrected (95 % interval) | Seven: best possible |
|---|---|---|---|---|
| 1 | 93.1 % | 69.8 % | 70.5 % (69.6 to 71.4) | 87.2 % |
| 2 | 97.9 % | 79.8 % | 81.2 % (80.4 to 82.0) | 96.7 % |
| 3 | 99.2 % | 84.1 % | 86.0 % (85.2 to 86.7) | 98.4 % |
| 5 | 99.8 % | 88.5 % | 91.2 % (90.6 to 91.9) | 99.5 % |
| 10 | 99.98 % | 92.1 % | 95.4 % (95.0 to 95.8) | 99.9 % |

Based on 4,404 KJV/WEB and 15,366 seven-version passages. On the 5,534 seven-version passages that run to twenty verses, the corrected sum reaches 97.9 %. "Best possible" is below 100 % because some passages read the same in two versions; that nearly disappears by three verses.

**Why a correction helps.** The seven-version network leans away from the KJV and Webster's when verses are close, probably because it never trains on wording that versions share. For one verse that costs little, but the same lean is added again with every verse. The correction is a logistic regression on the summed log-probabilities, always fitted on other chapters. At ten verses it lifts KJV recall from 69 to 90 % and Webster's from 86 to 96 %, and costs ASV 5 points and Darby 2. It also makes the confidence honest: the average gap between confidence and accuracy falls from 5.7 to 1.0 points. KJV/WEB has no such lean and gains nothing.

**Other ways to combine** (ten verses, seven versions): averaging the probabilities 91.0 %, majority vote 88.0 %, trusting the single most confident verse 86.9 %.

**Neighbouring verses are worth less than scattered ones.** Ten verses drawn at random from a version give 97.2 % where ten consecutive ones give 92.1 % (both added up), because verses in one passage tend to mislead the model in the same way.

## Training on passages

Each network was trained twice with the same settings: on single verses only, and on single verses plus, every epoch, all chapters cut into random runs of 2 to 10 verses. A passage was then given either verse by verse (added up) or joined into one text. Whole chapters were held out here, so no verse near a scored passage was trained on.

Seven versions, all with the correction:

| Verses | Trained on verses, added up | Trained on verses, joined | Trained on passages, added up | Trained on passages, joined |
|---|---|---|---|---|
| 1 | **69.7 %** | n/a | 69.1 % | n/a |
| 3 | **85.1 %** | 85.0 % | 84.8 % | 84.8 % |
| 5 | **90.1 %** | 89.9 % | **90.1 %** | 89.7 % |
| 10 | **94.6 %** | 93.8 % | 94.4 % | 93.2 % |

- **Training on passages brought no gain at any length.** At ten verses, the passage-trained network reading joined text is 1.35 points worse (95 % interval 1.00 to 1.76, worse on all five folds).
- **Without the correction, joining the text beats adding up** (93.1 against 91.2 % at ten verses, trained on verses), because one long text applies the lean once instead of ten times. The corrected sum is better than both.
- **KJV/WEB says the same.** Every variant is within 0.4 points of adding up at every length, and all reach at least 99.9 % with ten verses.
- **Holding out whole chapters costs about 1 point** (94.6 against 95.4 % at ten verses), so the first table is slightly optimistic for chapters the model has never seen in any version.

## Caveats

- One seed per run, so differences under about half a point may be noise.
- Passages step over sealed test verses, so about one verse in ten is missing from them.
- The correction was fitted separately for each passage length. An app would need one that covers all lengths.
- The training passages leave out wording shared between versions, as all training here does, so they have more gaps than the scored ones.
- KJV/WEB verses that read the same in both versions are not in the folds, so its passages are slightly easier than real ones.
- The passage-trained KJV/WEB runs use the final network's settings without its 10,000-word limit.

## Reproduce

```bash
python scripts/passage_cv.py --task kjv_web --workers 4    # about 15 minutes on 4 CPU cores
python scripts/passage_cv.py --task seven --workers 4      # about 80 minutes; the same command resumes
python scripts/passage_report.py training --task seven     # tables; also --task kjv_web
python scripts/passage_report.py pooling --task kjv_web --oof docs/results/cv/oof/cnn_28_seed62095_fold*.csv.gz
python scripts/passage_report.py pooling --task seven --oof <predictions of 3a95b84c>/*_fold*.csv.gz
python scripts/passage_figure.py
```

The seven-version predictions come from `scripts/tune_versions_cnn.py folds`. Tables, with every rule, interval and per-version recall: [`phase6_pooling_seven.csv`](results/cv/phase6_pooling_seven.csv), [`phase6_pooling_kjv_web.csv`](results/cv/phase6_pooling_kjv_web.csv), [`phase6_training_seven.csv`](results/cv/phase6_training_seven.csv), [`phase6_training_kjv_web.csv`](results/cv/phase6_training_kjv_web.csv).
