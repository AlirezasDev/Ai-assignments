# Spam Detection with Bag of Words and Multinomial Naive Bayes

## Output Analysis Report and Answers to the Notebook Questions

**Course:** Artificial Intelligence - Probability  
**Practical assignment:** Spam Detection  
**Dataset:** `emails.csv`  
**Random seed:** `42`  
**Date:** 15 November 2026

## 1. Dataset and experimental setup

The supplied CSV contains **5,728** messages: 4,360 ham (76.12%) and 1,368 spam (23.88%). The notebook identifies **33 exact duplicate messages** and reports no duplicate text with conflicting labels. After duplicate removal, 5,695 messages remain: 4,327 ham and 1,368 spam.

The split is stratified and uses 80% for training and 20% for testing:

| Partition | Ham | Spam | Total | Spam share |
|---|---:|---:|---:|---:|
| Training | 3,462 | 1,094 | 4,556 | 24.01% |
| Test | 865 | 274 | 1,139 | 24.06% |
| Cleaned dataset | 4,327 | 1,368 | 5,695 | 24.02% |

The split is disjoint and reproducible with seed 42. All learned vocabulary and model parameters are derived from training messages. The test set is used for final evaluation and error analysis.

![Dataset distribution and message lengths](assets/dataset_overview.png)

## 2. Text and vocabulary statistics

The training partition contains 1,123,979 token occurrences: 889,527 in ham messages and 234,452 in spam messages. The training vocabulary at `min_count=1` contains **33,648** terms. Increasing the minimum count reduces its size while retaining much of the token mass:

| `min_count` | Vocabulary size | Training token coverage |
|---:|---:|---:|
| 1 | 33,648 | 100.00% |
| 2 | 20,085 | 98.79% |
| 5 | 10,934 | 96.63% |
| 10 | 7,138 | 94.40% |

There are 13,563 singleton terms (40.3% of the vocabulary). On the test partition, 4,744 of 263,800 token occurrences are out of vocabulary, an OOV rate of **1.80%**. Those tokens are ignored by the assignment's representation.

A dense 64-bit integer matrix for all training messages would contain 153,300,288 entries and occupy about 1.23 GB. In the 200-message sample, 99.63% of matrix entries are zero and the average message has 124.6 nonzero entries. This demonstrates why sparse representations are attractive for larger corpora, although the assignment explicitly implements dense NumPy vectors for clarity.

## 3. Baseline and learned priors

The training class priors are:

$$
P(ham)=0.7599,\qquad P(spam)=0.2401.
$$

The majority-class baseline always predicts ham. On the test set it correctly classifies all 865 ham messages and misses all 274 spam messages:

| Baseline test counts | Value |
|---|---:|
| TP | 0 |
| TN | 865 |
| FP | 0 |
| FN | 274 |
| Accuracy | 0.7594 |
| Precision | 0.0000 |
| Recall | 0.0000 |
| F1 | 0.0000 |

The baseline's 75.94% accuracy is not useful spam detection. It is a direct consequence of class imbalance and shows why accuracy must be considered alongside precision, recall, and F1.

## 4. Naive Bayes performance on the test set

The initial model uses `alpha=1.0` and `min_count=1`. It predicts 271 test messages as spam and 868 as ham. Its test confusion counts are TP=266, TN=860, FP=5, FN=8. The majority baseline has TP=0, TN=865, FP=0, FN=274; the training-set model has TP=1,093, TN=3,441, FP=21, FN=1.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| NB test | 0.9886 | 0.9815 | 0.9708 | 0.9761 |
| Baseline | 0.7594 | 0.0000 | 0.0000 | 0.0000 |
| NB train | 0.9952 | 0.9811 | 0.9991 | 0.9900 |

The test accuracy is 98.86%, and the model detects 266 of 274 spam messages. It makes 5 false-positive errors and 8 false-negative errors. Training and test metrics are close, though training recall is higher; the held-out test results are the more relevant estimate of performance on unseen messages.

![Test confusion matrix](assets/confusion_matrix.png)

## 5. Smoothing and numerical stability

### 5.1 Effect of smoothing

The unsmoothed model (`alpha=0`) has many zero word probabilities. In the test set, 289 messages receive `-inf` scores for both classes and 828 receive `-inf` for exactly one class. Because the tie rule selects ham, zero-frequency evidence can suppress spam recall severely. The Laplace model has TP=266, TN=860, FP=5, FN=8; the unsmoothed model has TP=131, TN=862, FP=3, FN=143.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Laplace (alpha=1) | 0.9886 | 0.9815 | 0.9708 | 0.9761 |
| Unsmoothed (alpha=0) | 0.8718 | 0.9776 | 0.4781 | 0.6422 |

Smoothing changes recall from 47.81% to 97.08% and F1 from 0.6422 to 0.9761. Precision remains high in both models, but the unsmoothed model misses 143 spam messages instead of 8.

The smoothing plot illustrates how positive pseudocounts move estimated word probabilities away from zero.

![Effect of Laplace smoothing](assets/smoothing_effect.png)

### 5.2 Selecting alpha on validation data

The notebook creates a validation split from the training partition, evaluates the following grid, selects the best validation F1, and then retrains on all training data. The test set is not used to select alpha.

| Alpha | Validation accuracy | Precision | Recall | F1 | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.9945 | 1.0000 | 0.9772 | 0.9885 | 0 | 5 |
| 0.01 | 0.9934 | 0.9908 | 0.9817 | 0.9862 | 2 | 4 |
| 0.1 | 0.9945 | 0.9908 | 0.9863 | 0.9886 | 2 | 3 |
| 0.5 | **0.9956** | 0.9909 | **0.9909** | **0.9909** | 2 | 2 |
| 1.0 | 0.9945 | 0.9908 | 0.9863 | 0.9886 | 2 | 3 |
| 2.0 | 0.9912 | 0.9907 | 0.9726 | 0.9816 | 2 | 6 |
| 5.0 | 0.9638 | 1.0000 | 0.8493 | 0.9185 | 0 | 33 |
| 10.0 | 0.9023 | 1.0000 | 0.5936 | 0.7450 | 0 | 89 |

The best validation F1 is **0.9909 at alpha=0.5**. Small-to-moderate values produce relatively similar validation scores, while large values make the class-conditional distributions too close to uniform and substantially reduce recall. The final model, trained on the full training partition with alpha=0.5, achieves the same rounded test metrics as the alpha=1 model: accuracy 0.9886, precision 0.9815, recall 0.9708, and F1 0.9761.

![Validation metrics over alpha](assets/alpha_validation.png)

## 6. Indicative words and dataset-specific signals

The log-likelihood ratio is

$$
r_w=\log P(w\mid spam)-\log P(w\mid ham).
$$

Positive values favor spam; negative values favor ham. The strongest spam indicators at `min_total_count=5` include `viagra`, `projecthoneypot`, `stationery`, `squirrelmail`, `macromedia`, `sex`, `paypal`, `ebay`, `photoshop`, and `2005`. Some terms are recognizable promotional or fraud-related cues, but many are tied to the source collection, its mail servers, products, or its historical period.

The strongest ham indicators are dominated by `enron`, `ect`, `kaminski`, `vince`, `crenshaw`, `stinson`, `hou`, and other names or codes. These reflect a particular corporate e-mail archive rather than universal properties of legitimate e-mail. Common terms such as `the` and `to` have ratios close to zero and therefore carry little class-discriminative information even when their raw frequencies are high.

![Strongest spam and ham indicators](assets/indicative_words.png)

## 7. Error analysis and confidence

The alpha=1 test predictions contain **1,126 correct classifications, 5 false positives, and 8 false negatives**. Examples of false positives include legitimate messages about New York Federal Reserve research, a USAEE conference update, and an MS150 charity ride. These contain links, technical terms, or promotional-looking wording that overlap with spam indicators. False negatives include a call for papers for a technical conference, a power-trading course invitation, and a focus-group recruitment message; their vocabulary overlaps with legitimate business or conference mail in the training set.

The notebook's posterior histogram shows that **95.6%** of test messages have posterior probability below $10^{-6}$ or above $1-10^{-6}$. This is a strong-confidence distribution, but the existence of confidently misclassified messages shows that a high posterior is not a guarantee of correctness. The model's conditional-independence assumption, corpus-specific word weights, and lack of phrase/context representation can lead to overconfident errors.

![Posterior confidence distribution](assets/posterior_confidence.png)

## 8. Answers to the notebook questions

### Task 1 - Dataset and classification

**Q1.1 - Class imbalance.** The training set contains 1,094 spam messages among 4,556 total, so the spam fraction is $1094/4556\approx0.2401$, or 24.01%. The majority baseline's test accuracy is $865/1139\approx0.7594$, or 75.94%. An accuracy near 76% can be achieved without reading any message because the baseline always predicts ham. It never detects spam, so its spam recall is zero.

**Q1.2 - Stratification.** Stratification keeps train and test class proportions close to those of the full dataset. With only 5 spam messages among 50, an unstratified random split can place very few spam examples in the test partition, making precision and recall unstable; a partition can even contain no examples of one class. If training contains no spam, the learned spam prior may be zero and spam-specific word probabilities cannot be learned. Stratification is not a substitute for more data, but it reduces avoidable class imbalance between partitions.

### Task 2 - Normalization and tokenization

**Q2.1 - Empty tokens.** Returning `['free', '', 'prize']` for `free,,prize` violates the normalization rule that a run of non-alphanumeric characters becomes one separator and that whitespace splitting creates no empty tokens. The correct normalized string is `free prize`. An empty token would become a meaningless vocabulary entry, consume a feature position, and accumulate artificial counts.

**Reflection 2.** Lowercasing and removing punctuation discards capitalization, repeated exclamation marks, currency symbols, and some formatting information. These features can indicate urgency, shouting, prices, or URLs; for example, `URGENT!!! CLAIM $500 NOW` loses some visual emphasis during normalization.

### Task 3 - Vocabulary

**Q3.1 - Data leakage.** The vocabulary is part of the learned representation and must use training messages only. Including test text reveals future input terms and can change which terms enter the vocabulary or survive `min_count`, even when labels are hidden. It is also unrealistic because future deployment messages are not known at training time.

**Q3.2 - Deterministic indices.** Sorting ensures the same token always receives the same index. `list(set(tokens))` can yield different orders in separate processes. If index 12 represents `free` at training but `meeting` at inference, the model will apply the probability of the wrong word to that feature and silently corrupt predictions.

**Q3.3 - Unknown token.** `cryptocurrency` is ignored if it is not in the frozen vocabulary, so its information is lost from the vector and score. An `<UNK>` feature requires an extra training rule, such as mapping rare training words to `<UNK>`; without such a rule, no training counts exist from which to estimate its class-conditional probability.

**Reflection 3.** A frozen vocabulary does not automatically learn new spellings or terms introduced by spammers. A deployed filter should monitor OOV frequency and errors, periodically retrain using newly labelled messages, or introduce a consistently trained unknown-word bucket.

### Task 4 - Bag of Words

**Q4.1 - Same vector, different meaning.** `the dog bites the man` and `the man bites the dog` have the same token counts but different subjects and meanings. BoW discards word order, so any classifier receiving only these vectors must give both messages the same prediction.

**Q4.2 - Counts versus binary.** Ten occurrences of `free` produce a count feature of 10 and a binary feature of 1. Count BoW allows repeated words to accumulate evidence, while binary BoW caps the feature at one and is less sensitive to deliberate repetition.

**Reflection 4.** Many spam messages contain repeated lexical cues such as `free`, `click`, `offer`, `money`, and `unsubscribe`. Frequencies can capture these patterns without understanding complete sentence structure, making BoW a useful and interpretable baseline.

### Task 5 - Class priors

**Q5.1 - Priors.** Priors represent class base rates before considering the words. Replacing the empirical prior with a uniform prior makes the decision depend only on $P(\mathbf{x}\mid c)$. Since spam is about 24% of training data, a uniform prior raises its relative weight to 50% and tends to produce more spam predictions.

**Q5.2 - Missing class.** If $P(c)=0$, then $P(c\mid\mathbf{x})=0$ for every message because the Bayesian numerator is zero. That is not necessarily reasonable; a class may be absent only because the sample is small. Word smoothing does not fix a zero class prior; prior smoothing or representative training examples are needed.

**Reflection 5.** Even a good word model can fail if the deployed inbox has a different spam base rate. Moving a model from a mixed archive to an internal university mailbox or a public sign-up address can make its old prior inappropriate.

### Task 6 - Word likelihoods

**Q6.1 - Discriminative words.** A word can have high probability in one class and still be unhelpful if it is similarly frequent in the other class. The likelihood ratio $P(w\mid spam)/P(w\mid ham)$, or log ratio $r_w$, measures discrimination. Positive values favor spam, negative values favor ham, and values near zero provide little evidence.

**Q6.2 - Zero-frequency effect.** If one present word has zero likelihood for a class, the full product for that class becomes zero regardless of the other words. If both classes have zero likelihood, both log scores are $-\infty$ and the tie rule selects ham. In the test set, 410 messages contain a word with zero unsmoothed probability under ham and 996 contain a word with zero unsmoothed probability under spam.

**Reflection 6.** Word probabilities describe the frequencies in this particular corpus. General promotional patterns may transfer, but company names, people, mail servers, products, and dates can be peculiar to the source archive and its time period.

### Task 7 - Laplace smoothing

**Q7.1 - Zero-frequency problem.** A word absent from one class receives estimated probability zero. Since Naive Bayes multiplies word likelihoods, a single zero factor collapses the entire class likelihood and can outweigh every other feature.

**Q7.1 - Effect of alpha.** As $\alpha\to0$, smoothed probabilities approach observed relative frequencies. As $\alpha\to\infty$, each word approaches $1/|V|$. Frequent words lose mass relative to the uniform distribution, while rare or unseen words gain mass. With very large alpha, word distributions become almost identical across classes, so predictions mostly follow the prior and tend toward ham in this dataset.

**Q7.2 - Is smoothing inventing data?** Smoothing adds pseudocounts; it does not claim that unseen words were observed. A finite sample cannot prove that an event is impossible. A small positive probability is more robust than exactly zero because one missing observation no longer nullifies an entire class likelihood.

**Q7.3 - Out-of-vocabulary tokens.** Smoothing handles words absent from a class but present in the training vocabulary. It does not handle a token such as `cryptocurrency` that is absent from the vocabulary altogether; that token is ignored unless an explicit `<UNK>` policy is used.

**Reflection 7.** Small alpha trusts empirical training frequencies more. Larger alpha gives greater influence to the uniform pseudocount assumption and reduces class-specific differences; excessive smoothing washes out useful evidence.

### Task 8 - Log probabilities

**Q8.1 - Numerical magnitude.** For 300 tokens each having probability approximately $10^{-4}$, the direct product is $(10^{-4})^{300}=10^{-1200}$. Its log is $-1200\ln10\approx-2763.10$, ignoring the prior. The smallest positive float64 is about $4.94\times10^{-324}$, so the product is far below the representable range and underflows to zero for both classes.

**Q8.2 - Argmax and logarithms.** For positive probabilities, $\log S_c=\log P(c)+\sum_w x_w\log P(w\mid c)$. Since log is strictly increasing, it preserves ordering and the argmax. Any strictly increasing transform preserves argmax. The function $-\log z$ is strictly decreasing and reverses the ordering; it should be minimized, not maximized, to select the original largest probability.

**Q8.3 - Logs do not repair zero probability.** Since $\log0=-\infty$, a class with a present zero-likelihood word receives a log score of $-\infty$. If both classes receive this score, they tie and the first class (`ham`) is selected. Smoothing, not the logarithm, addresses zero-frequency estimates.

**Q8.4 - Smoothing versus logs.** Laplace smoothing fixes zero estimates caused by words absent from a class's finite training sample. Without it, one zero factor makes a class product zero. Log probabilities fix floating-point underflow caused by multiplying many tiny positive probabilities. Without logs, long-message products can become 0.0 for both classes. These are different problems, so the two techniques complement one another.

**Reflection 8.** Products of many small conditional probabilities also appear in hidden Markov models, Bayesian networks, sequence models, and probabilistic language models. Summing logarithms keeps these computations stable while preserving the ranking of alternatives.

### Task 11 - Evaluation and model selection

**Q11.1 - Confusion counts and error costs.** TP is spam correctly flagged; TN is ham correctly accepted; FP is ham incorrectly flagged as spam; FN is spam incorrectly accepted as ham. For a personal inbox that automatically quarantines messages, FP can be especially costly because it may hide important legitimate mail. In phishing or malware screening, FN may be more costly because a dangerous message is allowed through.

**Q11.2 - Baseline comparison.** The majority baseline has TP=0, TN=865, FP=0, FN=274. Its precision is 0, recall is 0, and F1 is 0 by the assignment's convention, despite 75.94% accuracy. Naive Bayes achieves 98.86% accuracy, 98.15% precision, 97.08% recall, and 97.61% F1. Accuracy alone would conceal the baseline's total failure to detect spam.

**Q11.3 - Validation and test leakage.** Alpha is selected on validation data so the test partition remains an independent final estimate. Trying many alpha values on the test set and reporting the best causes selection bias: random details of the test sample influence the chosen value and the best observed test score becomes optimistic. Across the validation grid, accuracy ranged 0.9023-0.9956, precision 0.9907-1.0000, recall 0.5936-0.9909, and F1 0.7450-0.9909. The best validation F1 was 0.9909 at alpha=0.5; large values 5 and 10 degraded recall and F1 considerably. The final test F1 at alpha=0.5 was 0.9761.

**Reflection 11.** Precision is the first value I would watch if the filter automatically moves mail out of the inbox, because false positives can hide important messages. Recall should also be monitored to ensure excessive spam is not being missed. The appropriate balance depends on whether the system labels, quarantines, or deletes messages.

### Task 12 - Error analysis and model interpretation

**Q12.1 - Distribution shift.** Some top spam indicators (`viagra`, `paypal`, `ebay`) reflect broad promotional or fraud-related patterns. Others (`projecthoneypot`, `squirrelmail`, `mailwisconsin`, `qmail`, `vnbl`, and `2005`) are tied to specific servers, products, or the historical period of this dataset. The strongest ham indicators are dominated by `enron`, `ect`, employee names such as `kaminski`, `vince`, and `crenshaw`, and organizational codes such as `hou`; these reflect the source archive rather than universal ham characteristics. On a university or another company's mail, precision may fall if legitimate local vocabulary overlaps with learned spam terms, while recall may fall if new spam campaigns use different words, products, or domains. This should be tested on a separate labelled sample from the target organization, never used for training or tuning, and measured with precision, recall, F1, and calibration. A temporal experiment should also train on earlier labelled mail and test on later mail.

**Q12.2 - Limitations of BoW.** (1) **Word order:** `the dog bites the man` and `the man bites the dog` have identical counts but different meaning. (2) **Negation/context:** `This offer is free` and `This offer is not free` share most tokens, and the unigram model cannot represent the scope of `not` reliably. (3) **Phrases:** `click here` is not modeled as a phrase, so a message warning `do not click here` can still receive positive evidence from `click` and `here`. (4) **Misspellings:** the first spam example includes `suqgestions`, `statlonery`, and `iogo`; these do not match correctly spelled `suggestions`, `stationery`, and `logo`. (5) **OOV words:** a new token such as `cryptocurrency` is ignored if it was not in the training vocabulary.

## 9. Overall conclusion

The implementation follows the assignment's from-scratch requirements and every provided test group passes. On the supplied held-out test set, the tuned Multinomial Naive Bayes model achieves high precision and recall and substantially outperforms the majority baseline. However, its learned word indicators reveal strong corpus-specific signals, and the confidence/error analysis demonstrates why a single random split is not enough to establish performance in a different organization or time period. A deployment should use representative, continuously updated data and monitor false positives, false negatives, calibration, and distribution shift.
