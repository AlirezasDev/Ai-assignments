# Spam Detection (Bag of Words and Multinomial Naive Bayes)

A Multinomial Naive Bayes spam filter written from scratch with a count-based Bag-of-Words representation, using only the Python standard library, NumPy, pandas, and Matplotlib.

The notebook covers duplicate removal, stratified splitting, text normalization and tokenization, training-only vocabulary building, class priors, Laplace smoothing, log-probability scoring with log-sum-exp normalization, validation tuning for `alpha`, error analysis, and per-message log-likelihood-ratio explanations.

## Results (`emails.csv`, `seed = 42`)

Removing 33 exact duplicates from 5,728 messages leaves 5,695 emails (4,327 `ham`, 1,368 `spam`), split 80/20 with stratification into 4,556 train and 1,139 test examples.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.7594 | 0.0000 | 0.0000 | 0.0000 |
| Unsmoothed NB ($\alpha = 0$) | 0.8718 | 0.9776 | 0.4781 | 0.6422 |
| Multinomial NB ($\alpha = 1.0$, test) | 0.9886 | 0.9815 | 0.9708 | 0.9761 |
| Multinomial NB ($\alpha = 0.5$, tuned, test) | 0.9886 | 0.9815 | 0.9708 | 0.9761 |
| Multinomial NB ($\alpha = 1.0$, train) | 0.9952 | 0.9811 | 0.9991 | 0.9900 |

- Test confusion counts at $\alpha = 1.0$: `TP = 266`, `TN = 860`, `FP = 5`, `FN = 8` (1,126 / 1,139 correct).
- Validation grid search picked $\alpha = 0.5$ (`val F1 = 0.9909`, `val accuracy = 0.9956`) without looking at the test set.
- Vocabulary size at `min_count = 1`: 33,648 terms (test OOV rate: 1.80%).

## Plots

### Dataset overview and message lengths
![Dataset distribution and message lengths](assets/dataset_overview.png)

### Test confusion matrix
![Test confusion matrix](assets/confusion_matrix.png)

### Smoothing effect and validation tuning
![Effect of Laplace smoothing](assets/smoothing_effect.png)
![Validation metrics over alpha](assets/alpha_validation.png)

### Indicative words and posterior confidence
![Strongest spam and ham indicators](assets/indicative_words.png)
![Posterior confidence distribution](assets/posterior_confidence.png)

## Files

- [SpamDetection.ipynb](SpamDetection.ipynb): completed and executed notebook (58 code cells, 0 errors, all 12 test groups passing).
- [emails.csv](emails.csv): 5,728 labeled `ham`/`spam` emails (~8.5 MB).
- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf): walkthrough of each module and test group.
- [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf): full results, error examples, and answers to the notebook questions.
- [assets/](assets/): PNG charts extracted from the notebook outputs.
- [requirements.txt](requirements.txt): `notebook`, `numpy`, `pandas`, `matplotlib`.

## Run

From `hw3_logic_probability/02_spam_detection/`:

```bash
pip install -r requirements.txt
jupyter notebook SpamDetection.ipynb
```

Keep `emails.csv` next to the notebook and run **Kernel -> Restart & Run All**.
