# Bayesian Network for Commute Arrival Prediction

A data-driven **Bayesian Network** implemented from scratch in Python (using only `numpy`, `pandas`, and the Python standard library — no probabilistic programming or BN libraries) to model daily commute arrival times (`6AM`, `7AM`, `8AM`).

Covers the full pipeline: causal DAG specification and cycle validation (Kahn's algorithm), CPT parameter learning with Laplace smoothing, exact inference via chain-rule factorization, empirical row-by-row counting, and four approximate inference algorithms (**prior sampling**, **rejection sampling**, **likelihood weighting**, and **Gibbs sampling**).

---

## Network Structure

The DAG contains **8 categorical variables**, **9 directed edges**, and **4 root nodes** (`day_type`, `weather`, `bedtime`, `car_trouble`), trained on **10,000 complete observations** from [commute_data.csv](commute_data.csv).

![Learned Bayesian Network Structure](bayesian_network.png)

| Node | Parents | States | CPT Configurations |
|---|---|---|---:|
| `day_type` | *(root)* | `Weekday`, `Weekend` | 1 |
| `weather` | *(root)* | `Clear`, `Rainy`, `Snowy` | 1 |
| `bedtime` | *(root)* | `Early`, `Normal`, `Late` | 1 |
| `car_trouble` | *(root)* | `No`, `Yes` | 1 |
| `wake_time` | `day_type`, `bedtime` | `Early`, `Normal`, `Late` | 6 |
| `traffic` | `day_type`, `weather` | `Low`, `Mid`, `High` | 6 |
| `commute_time` | `weather`, `car_trouble`, `traffic` | `Short`, `Medium`, `Long` | 18 |
| `arrival_hour` | `wake_time`, `commute_time` | `6AM`, `7AM`, `8AM` | 9 |

**Topological order (Kahn's algorithm):**
`day_type → weather → bedtime → car_trouble → traffic → wake_time → commute_time → arrival_hour`

---

## Key Components

| File | Description |
|---|---|
| [bayes_net.py](bayes_net.py) | Defines `STRUCTURE`, validates the DAG with `topological_order()`, computes exploratory `conditional_table()` via `pd.crosstab`, learns Laplace-smoothed CPTs (`alpha = 1.0`) with `fit_cpt()`, and saves the model to `bayes_net.json`. |
| [inference.py](inference.py) | Loads `bayes_net.json`, implements exact `joint_probability()` (chain rule) and `empirical()` row-by-row counting, and compares both on three queries (prediction, diagnosis, and sparse evidence). |
| [sampling.py](sampling.py) | Implements `prior_sampling`, `rejection_sampling`, `likelihood_weighting`, and `gibbs_sampling` (`burn_in = 200`, Markov-blanket updates) and benchmarks them against exact enumeration. |
| [bayes_net.json](bayes_net.json) | Learned Bayesian network serialized to JSON. |
| [commute_data.csv](commute_data.csv) | Commute dataset (10,000 rows, 8 categorical columns, no missing values). |
| [bayes_net_output.txt](bayes_net_output.txt) | Captured stdout from `python bayes_net.py`. |
| [inference_output.txt](inference_output.txt) | Captured stdout from `python inference.py`. |
| [sampling_output.txt](sampling_output.txt) | Captured stdout from `python sampling.py`. |
| [bayesian_network.png](bayesian_network.png) | Visualization of the directed acyclic graph. |
| [IMPLEMENTATION_REPORT.pdf](IMPLEMENTATION_REPORT.pdf) | Walkthrough of the graph design, algorithms, and verification. |
| [OUTPUT_ANALYSIS_REPORT.pdf](OUTPUT_ANALYSIS_REPORT.pdf) | Experimental results and answers to all 6 analytical questions. |
| [requirements.txt](requirements.txt) | Minimal Python dependencies (`numpy`, `pandas`). |

---

## Results Summary

### Exact Inference vs. Empirical Counting ([inference_output.txt](inference_output.txt))

| # | Query | Matching Rows (`n`) | Max Abs. Diff | Network Time | CSV Scan Time |
|---|---|---:|---:|---:|---:|
| 1 | `P(arrival_hour \| day_type=Weekday, weather=Rainy, bedtime=Late, wake_time=Late, traffic=High, commute_time=Long)` | 87 | 0.0635 | 0.07 ms | 6.00 ms |
| 2 | `P(car_trouble \| commute_time=Long, weather=Snowy, traffic=High)` | 307 | 0.0054 | 0.89 ms | 3.39 ms |
| 3 | `P(arrival_hour \| day_type=Weekend, weather=Snowy, bedtime=Late, wake_time=Late, car_trouble=No, traffic=High, commute_time=Long)` | 8 | 0.1009 | 0.03 ms | 3.46 ms |

### Approximate Inference by Sampling ([sampling_output.txt](sampling_output.txt))

Query: `P(car_trouble | commute_time=Long, weather=Snowy)` (`20,000` samples, `seed = 1`)
Exact posterior by enumeration: **`No: 0.8697`, `Yes: 0.1303`**

| Method | Samples Used | Estimate (`No`) | Estimate (`Yes`) | Max Abs. Error | Runtime |
|---|---:|---:|---:|---:|---:|
| Prior sampling\* | 20,000 | 0.8974 | 0.1026 | 0.0029\* | 318.0 ms |
| Rejection sampling | 1,173 / 20,000 | 0.8696 | 0.1304 | 0.0002 | 286.7 ms |
| Likelihood weighting | 20,000 | 0.8684 | 0.1316 | 0.0014 | 227.8 ms |
| Gibbs sampling (`burn_in=200`) | 20,000 | 0.8696 | 0.1304 | 0.0001 | 702.1 ms |

*\*Prior sampling ignores evidence; its error is measured against the unconditional prior `P(car_trouble)` (`No: 0.9003`, `Yes: 0.0997`).*

---

## How to Run

From inside the `hw4_bayesian_network/bayesian_network/` directory:

```bash
pip install -r requirements.txt

python bayes_net.py     # Builds DAG, learns CPTs, saves bayes_net.json
python inference.py     # Runs exact vs. empirical queries
python sampling.py      # Runs all 4 sampling methods vs. exact enumeration
```

Note that `inference.py` and `sampling.py` only use the Python standard library once `bayes_net.json` exists.

---

## Reports

- **[IMPLEMENTATION_REPORT.pdf](IMPLEMENTATION_REPORT.pdf)** — Graph definition, Kahn's topological sort, Laplace-smoothed CPT learning, exact inference, and sampling algorithms.
- **[OUTPUT_ANALYSIS_REPORT.pdf](OUTPUT_ANALYSIS_REPORT.pdf)** — Query comparisons, sampling benchmarks, timing analysis, and answers to all six analytical questions.
