# Spam Detection with Bag of Words and Multinomial Naive Bayes

A from-scratch **Multinomial Naive Bayes** e-mail spam classifier built using a count-based **Bag-of-Words (BoW)** representation — no ready-made tokenizers, vectorizers, classifiers, or metric utilities.

Covers the complete probabilistic ML pipeline: duplicate cleaning and stratified splitting, text normalization and tokenization, training-only vocabulary construction, class priors and Laplace-smoothed word likelihoods, log-probability numerical stability (log-sum-exp), validation-based hyperparameter tuning (`alpha`), error analysis, and per-message log-likelihood-ratio explanations.

---

## Key Results (`emails.csv`, `seed = 42`)

After removing **33 exact duplicates** from **5,728** messages, the cleaned dataset (**5,695** emails: 4,327 `ham`, 1,368 `spam`) is split 80/20 (stratified): **4,556** train / **1,139** test.

### Held-Out Test Performance

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.7594 | 0.0000 | 0.0000 | 0.0000 |
| Unsmoothed NB ($\alpha = 0$) | 0.8718 | 0.9776 | 0.4781 | 0.6422 |
| **Multinomial NB ($\alpha = 1.0$, test)** | **0.9886** | **0.9815** | **0.9708** | **0.9761** |
| **Multinomial NB ($\alpha = 0.5$, tuned, test)** | **0.9886** | **0.9815** | **0.9708** | **0.9761** |
| Multinomial NB ($\alpha = 1.0$, train) | 0.9952 | 0.9811 | 0.9991 | 0.9900 |

- Test confusion matrix at $\alpha = 1.0$: **`TP = 266`, `TN = 860`, `FP = 5`, `FN = 8`** (1,126 / 1,139 correct).
- Validation grid search selected **$\alpha = 0.5$** (`val F1 = 0.9909`, `val accuracy = 0.9956`) without touching the test set.
- Vocabulary at `min_count = 1`: **33,648** terms (test OOV rate: **1.80%**).

---

## Visual Diagnostics

### Dataset Overview & Message Lengths
![Dataset distribution and message lengths](assets/dataset_overview.png)

### Test Confusion Matrix
![Test confusion matrix](assets/confusion_matrix.png)

### Effect of Laplace Smoothing & Validation Tuning
![Effect of Laplace smoothing](assets/smoothing_effect.png)
![Validation metrics over alpha](assets/alpha_validation.png)

### Most Indicative Words & Posterior Confidence
![Strongest spam and ham indicators](assets/indicative_words.png)
![Posterior confidence distribution](assets/posterior_confidence.png)

---

## Files

| File | Description |
|---|---|
| [SpamDetection.ipynb](SpamDetection.ipynb) | Completed and executed notebook (58 code cells, 0 errors, all 12 test groups passing). |
| [emails.csv](emails.csv) | Dataset of 5,728 labeled `ham`/`spam` emails (~8.5 MB). |
| [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf) | From-scratch design walkthrough covering preprocessing, BoW, probability estimation, numerical stability, metrics, and explainability. |
| [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf) | Full experimental analysis, error inspection, and answers to all notebook questions and reflections. |
| [assets/](assets/) | Extracted PNG visualizations referenced by the report and this README. |
| [requirements.txt](requirements.txt) | Python dependencies (`notebook`, `numpy`, `pandas`, `matplotlib`). |

---

## How to Run

From inside the `hw3_logic_probability/02_spam_detection/` directory:

```bash
pip install -r requirements.txt
jupyter notebook SpamDetection.ipynb
```

Keep `emails.csv` next to `SpamDetection.ipynb` and run **Kernel → Restart & Run All**.
