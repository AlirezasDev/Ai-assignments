# Spam Detection with Bag of Words and Multinomial Naive Bayes

## Implementation Report

**Course:** Artificial Intelligence - Probability  
**Practical assignment:** Spam Detection  
**Notebook:** `SpamDetection.ipynb`  
**Dataset:** `emails.csv`  
**Date:** 15 November 2026

## 1. Objective and constraints

The assignment implements a binary e-mail classifier from first principles. Each message is mapped to either `ham` (legitimate e-mail) or `spam` (unwanted or fraudulent e-mail). The classifier is a **Multinomial Naive Bayes** model using a count-based Bag-of-Words representation.

The required learning, vectorization, probability estimation, prediction, and metric calculations are implemented directly. The notebook does not call a ready-made tokenizer, vectorizer, Naive Bayes classifier, or metric implementation. It uses only the permitted Python standard library, NumPy, pandas, and Matplotlib for the required work.

## 2. Dataset preparation and baseline

`load_dataset` reads the CSV columns `text` and `spam`, converts label `0` to `ham` and label `1` to `spam`, fills missing message text with an empty string, and returns the two normalized columns required by the notebook. Exact duplicate messages are removed before splitting. The supplied stratified split function creates reproducible, disjoint training and test partitions using `SEED = 42` and a test fraction of 20%.

The majority-class baseline is implemented from training labels only. It selects the most frequent class (alphabetical order breaks ties), predicts that class for every test message, and returns its test accuracy. This provides a necessary reference for the imbalanced dataset.

## 3. Text normalization and tokenization

`normalize_text` applies the exact preprocessing rules specified in Task 2:

1. `None` is treated as an empty string.
2. Text is converted to lowercase.
3. Every consecutive run of characters outside `a-z` and `0-9` is replaced with one space.
4. Leading and trailing spaces are removed.

`tokenize` splits the normalized text on whitespace. It returns an empty list for empty or punctuation-only messages, preserves token order, and keeps repetitions. It does not remove stop words or perform stemming, lemmatization, or spelling correction.

## 4. Vocabulary and Bag of Words

`build_vocabulary` counts token occurrences over the supplied tokenized training messages, applies `min_count`, sorts the retained terms alphabetically, and assigns indices from zero. The vocabulary is therefore deterministic and is built from training data only. At prediction time it remains fixed; tokens not present in it are ignored.

The notebook implements three vectorization functions:

- `bow_vector` returns an integer count vector for one message.
- `bow_matrix` returns a matrix with one count vector per message, including the correct shape for an empty message collection.
- `binary_bow_vector` converts count values to binary presence/absence values.

Repeated terms increase entries in the count representation; binary BoW records only whether a token occurs.

## 5. Probability estimation

### 5.1 Class priors

`estimate_class_priors` validates the labels and estimates each prior by relative frequency:

$$
\hat P(c) = \frac{N_c}{N}.
$$

The function returns an entry for each requested class, including `0.0` if a class is absent from the supplied labels.

### 5.2 Word counts and unsmoothed likelihoods

`count_words_per_class` adds each message's BoW vector to the vector belonging to its label. The resulting entry $N_{w,c}$ is the number of occurrences of word $w$ in messages of class $c$. `total_words_per_class` sums these vectors.

`unsmoothed_word_probabilities` estimates:

$$
\hat P(w\mid c) = \frac{N_{w,c}}{N_c^{(words)}}.
$$

It raises an error when a class has no counted words, because the denominator would be zero.

### 5.3 Laplace smoothing

`smoothed_word_probabilities` implements additive smoothing:

$$
\hat P_\alpha(w\mid c) =
\frac{N_{w,c}+\alpha}{N_c^{(words)}+\alpha |V|}.
$$

Negative $\alpha$, an empty vocabulary, and a zero denominator are rejected. A positive $\alpha$ gives every word in the fixed vocabulary a nonzero likelihood in every class, preventing an unseen in-vocabulary word from forcing the entire class likelihood to zero.

## 6. Numerical stability and posterior probabilities

`safe_log` converts probabilities to floating-point values, rejects negative entries, initializes the result to negative infinity, and calls `log` only on positive entries. Thus, true zeros become `-inf` without generating a logarithm-of-zero warning.

`direct_score` implements the direct product for small worked examples. `log_score` implements the equivalent additive score:

$$
\operatorname{score}(c) = \log P(c) +
\sum_{w:x_w>0} x_w\log P(w\mid c).
$$

Only positive-count positions are included, avoiding the undefined numerical expression $0\times(-\infty)$. `posterior_from_log_scores` applies the log-sum-exp normalization by subtracting the maximum score before exponentiation. It raises an error if every class score is negative infinity and also handles positive-infinity ties explicitly.

## 7. Multinomial Naive Bayes model

`MultinomialNaiveBayes.fit` connects the earlier components into one training procedure. It validates the input lengths and smoothing value, tokenizes the training texts, builds the training-only vocabulary, estimates priors, counts words by class, computes smoothed word probabilities, and stores their logarithms in the fixed `self.classes` order. The method returns `self` and supports refitting by replacing the learned attributes.

The model stores:

- `vocabulary_` - token-to-index mapping;
- `class_priors_` - estimated class priors;
- `word_counts_` - class-specific token counts;
- `word_probs_` - smoothed class-conditional probabilities;
- `log_priors_` and `log_word_probs_` - logarithmic parameters used for inference;
- `is_fitted_` - fitted-state flag.

`_check_fitted` prevents prediction before training.

## 8. Prediction interface

`class_log_scores` tokenizes one new message, creates its count vector using the frozen vocabulary, and computes one log score per class. `predict_one` selects the class with the largest score; ties are resolved by the first class in `model.classes`. `predict` applies that function to a list of messages. `predict_proba_one` converts the log scores to normalized posterior probabilities.

This arrangement ensures that one-message prediction and batch prediction use the same preprocessing and scoring rules. Unknown words are ignored as specified in the assignment.

## 9. Evaluation metrics

`confusion_counts` computes TP, TN, FP, and FN with a configurable positive class and validates equal input lengths. The notebook then computes:

$$
\begin{aligned}
\text{Accuracy} &= \frac{TP+TN}{TP+TN+FP+FN},\\
\text{Precision} &= \frac{TP}{TP+FP},\\
\text{Recall} &= \frac{TP}{TP+FN},\\
F_1 &= \frac{2PR}{P+R}.
\end{aligned}
$$

As required by the specification, any metric with a zero denominator is set to `0.0`. The confusion-matrix plot uses actual classes as rows and predicted classes as columns.

## 10. Indicative words and per-message explanations

`top_indicative_words` ranks vocabulary terms using the log-likelihood ratio:

$$
r_w = \log P(w\mid\text{spam}) - \log P(w\mid\text{ham}).
$$

It filters by total class count, then returns the terms with the largest ratios as spam indicators and the smallest ratios as ham indicators. Alphabetical ordering resolves ties.

`explain_prediction` returns one row for each in-vocabulary token present in a message. The contribution is $x_w r_w$, and rows are sorted by absolute contribution. The identity

$$
\operatorname{score}(spam)-\operatorname{score}(ham)
= \log\frac{P(spam)}{P(ham)} + \sum_w x_w r_w
$$

makes the explanation consistent with the classifier's score difference.

## 11. Verification and execution

All 12 provided test groups passed in the final top-to-bottom notebook run. The checks cover input validation, deterministic vocabulary construction, count and binary vectors, priors, class word counts, unsmoothed and smoothed probabilities, safe logarithms, posterior normalization, model fitting, prediction, evaluation metrics, indicative-word ranking, and per-message explanations.

The completed notebook preserves the supplied test cells and includes the outputs from a full execution. The optional error-inspection cell also displays three additional misclassified test messages, including both false-positive and false-negative examples.

To reproduce the work, keep `SpamDetection.ipynb` and `emails.csv` in the same directory, install the permitted dependencies if needed, and run **Kernel → Restart & Run All**. The random seed remains `42`.
