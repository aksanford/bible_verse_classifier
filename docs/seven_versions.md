# Telling seven Bible versions apart

The final KJV/WEB network extended to all seven versions in `all_versions.csv`: King James (KJV), Webster's (WBT), American Standard (ASV), Darby (DBY), Young's Literal (YLT), Basic English (BBE) and World English (WEB). December 2026.

**Status: not final.** Every number here is from cross-validation. The test set has not been scored for these models.

**Data note.** These models were trained and scored before footnotes were removed from the ASV text (16 whole verses, of which 11 are in the training and validation data, and parts of three others). The current `all_versions.csv` therefore has slightly fewer ASV verses than they used.

## Result

Mean over the five folds.

| Model | Unique wording | All verses | Mean recall per version | Seeds |
|---|---|---|---|---|
| **CNN with phrase weights** | **78.1 %** | **68.4 %** | 75.4 % | 2 |
| Linear model (naive-Bayes-weighted 1 to 3-word phrases, logistic regression) | 76.9 % | 67.0 % | 74.0 % | n/a |
| Best plain CNN | 75.6 to 75.9 % | 66.3 to 66.6 % | 72.9 to 73.3 % | 2 |
| Always guess the most common version | 17.3 % | 14.3 % | 14.3 % | n/a |

"Unique wording" leaves out verses that read exactly the same in two or more versions. On all verses, no model can score above **89.9 %**, because such a verse could have come from any version that shares it. If naming any version with that exact wording counts as right, the CNN with phrase weights scores 74.3 % on all verses.

Averaging predictions raises unique-wording accuracy further: 78.6 % for two seeds of the phrase network, 78.8 % for the phrase network plus the linear model. These are reference points, not the proposed model.

## Verses with the same wording

About 45 % of KJV verses and 42 % of Webster's match another version word for word, against 23 % for ASV, 10 % for Darby and 1 to 5 % for the others. So:

- **Training** uses only wording found in a single version, and one copy of each. That is about 123,000 verses per fold (fewer for KJV and Webster's than for the others).
- **Scoring** covers every verse, with and without the shared ones.
- Verses that share wording stay in one fold, and verses that repeat a test verse are left out, as set by `grp` and `repeats_test` in `r/bible_clean.qmd`.

## Where it goes wrong

Share of each version's uniquely worded verses that the phrase network assigns to each version (%, one seed):

| True version | KJV | WBT | ASV | DBY | YLT | BBE | WEB |
|---|---|---|---|---|---|---|---|
| KJV | **57.6** | 6.3 | 20.5 | 9.4 | 3.5 | 0.3 | 2.3 |
| WBT | 2.8 | **66.0** | 8.5 | 11.7 | 4.5 | 0.7 | 5.8 |
| ASV | 8.0 | 6.3 | **60.0** | 16.5 | 5.7 | 0.4 | 3.1 |
| DBY | 3.4 | 6.1 | 13.6 | **63.0** | 7.2 | 1.1 | 5.6 |
| YLT | 0.6 | 1.2 | 2.0 | 3.4 | **91.2** | 0.5 | 1.2 |
| BBE | 0.0 | 0.1 | 0.0 | 0.2 | 0.2 | **98.9** | 0.5 |
| WEB | 0.3 | 1.8 | 1.1 | 3.2 | 1.5 | 1.2 | **91.0** |

- **Two groups.** Young's, Basic English and World English have their own style: 94 % right together. KJV, Webster's, ASV and Darby are close relatives: 62 % right.
- **Small differences are the limit.** Where a verse differs from its nearest relative by at most one word, accuracy is 51 %. Beyond eight words it is above 93 % (12,000-verse sample, counting words found in one text and not the other).
- **The confidence is meaningful.** Verses given over 90 % probability are right 98.5 % of the time, and those are 47 % of the uniquely worded verses.

## How the network was built

Both networks read word embeddings through parallel convolutions of 1, 2, 3 and 5 words (128 filters each), max pooling (plus average pooling in the plain CNN), a 256-unit dense layer and a softmax. The pooled features also reach the output layer directly.

The **phrase weights** add one learned weight per version for every word, word pair and word triple seen at least three times in training (about 437,000). The network adds the weights of a verse's phrases to its scores before the softmax. They start at a tenth of each phrase's naive-Bayes log-count ratio and are trained together with the CNN.

What each step brought on fold 1 (one seed, so differences under about 0.5 points may be noise):

| Step | Unique wording |
|---|---|
| Final KJV/WEB network, retrained for seven versions | 71.4 % |
| + several kernel sizes, direct path to the output, decaying learning rate | 73.0 to 73.2 % |
| + word dropout (random training words replaced by "unknown") | 74.1 % |
| + 256-wide embeddings, more spatial dropout | 74.6 % |
| Best of 16 random settings run on a laptop (plain CNN) | 75.9 % |
| + phrase weights | 77.4 % |
| + slower, longer training with phrases seen three times or more | 77.8 % |

No gain from: average pooling alone (66 to 69 %), an extra context convolution, putting all versions of a verse in the same batch, averaging the weights over training steps, or more filters.

Settings were chosen on fold 1. The phrase network averages 78.1 % on the other four folds, so that choice did not inflate its score.

## Reproduce

```bash
# Search on fold 1, then score a configuration on all folds. Interrupted runs resume with the same command.
python scripts/tune_versions_cnn.py search --trials 60 --workers 4
python scripts/tune_versions_cnn.py folds --top 3 --seeds 62095 122197

python scripts/versions_linear.py --C 0.3                       # linear baseline
python scripts/train_versions_cnn.py --config-id 3a95b84c        # fit on all non-test data and save for the app
```

Every run is in [`versions_cnn_runs.csv`](results/cv/versions_cnn_runs.csv) (`3a95b84c` is the phrase network, `2ae5c4bc` the plain CNN) and [`versions_linear_runs.csv`](results/cv/versions_linear_runs.csv). One fold takes about 20 minutes on one CPU thread.
