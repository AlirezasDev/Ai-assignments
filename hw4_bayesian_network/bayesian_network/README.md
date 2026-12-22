# Bayesian Network for Commute Arrival Prediction

A discrete Bayesian Network implemented in Python with only `numpy`, `pandas`, and the standard library (no BN library) to model commute arrival hours (`6AM`, `7AM`, `8AM`).

The scripts cover DAG definition and cycle checking (Kahn's algorithm), CPT learning with Laplace smoothing (`alpha = 1.0`), exact inference via chain-rule factorization, empirical row counting, and four sampling algorithms: prior sampling, rejection sampling, likelihood weighting, and Gibbs sampling.

## Network structure

8 categorical variables, 9 directed edges, and 4 root nodes (`day_type`, `weather`, `bedtime`, `car_trouble`), trained on 10,000 complete rows in [commute_data.csv](commute_data.csv).

![Learned Bayesian Network Structure](bayesian_network.png)

| Node | Parents | States | CPT rows |
|---|---|---|---:|
| `day_type` | (root) | `Weekday`, `Weekend` | 1 |
| `weather` | (root) | `Clear`, `Rainy`, `Snowy` | 1 |
| `bedtime` | (root) | `Early`, `Normal`, `Late` | 1 |
| `car_trouble` | (root) | `No`, `Yes` | 1 |
| `wake_time` | `day_type`, `bedtime` | `Early`, `Normal`, `Late` | 6 |
| `traffic` | `day_type`, `weather` | `Low`, `Mid`, `High` | 6 |
| `commute_time` | `weather`, `car_trouble`, `traffic` | `Short`, `Medium`, `Long` | 18 |
| `arrival_hour` | `wake_time`, `commute_time` | `6AM`, `7AM`, `8AM` | 9 |

Topological order (Kahn's algorithm):
`day_type -> weather -> bedtime -> car_trouble -> traffic -> wake_time -> commute_time -> arrival_hour`

## Results

### Exact inference vs. empirical counting ([inference_output.txt](inference_output.txt))

| # | Query | Matched rows (`n`) | Max abs. diff | Network time | CSV scan time |
|---|---|---:|---:|---:|---:|
| 1 | `P(arrival_hour \| day_type=Weekday, weather=Rainy, bedtime=Late, wake_time=Late, traffic=High, commute_time=Long)` | 87 | 0.0635 | 0.07 ms | 6.00 ms |
| 2 | `P(car_trouble \| commute_time=Long, weather=Snowy, traffic=High)` | 307 | 0.0054 | 0.89 ms | 3.39 ms |
| 3 | `P(arrival_hour \| day_type=Weekend, weather=Snowy, bedtime=Late, wake_time=Late, car_trouble=No, traffic=High, commute_time=Long)` | 8 | 0.1009 | 0.03 ms | 3.46 ms |

### Approximate inference ([sampling_output.txt](sampling_output.txt))

Query: `P(car_trouble | commute_time=Long, weather=Snowy)` with 20,000 samples and `seed = 1`.
Exact posterior by enumeration: `No: 0.8697`, `Yes: 0.1303`.

| Method | Samples used | Estimate (`No`) | Estimate (`Yes`) | Max abs. error | Runtime |
|---|---:|---:|---:|---:|---:|
| Prior sampling* | 20,000 | 0.8974 | 0.1026 | 0.0029* | 318.0 ms |
| Rejection sampling | 1,173 / 20,000 | 0.8696 | 0.1304 | 0.0002 | 286.7 ms |
| Likelihood weighting | 20,000 | 0.8684 | 0.1316 | 0.0014 | 227.8 ms |
| Gibbs sampling (`burn_in=200`) | 20,000 | 0.8696 | 0.1304 | 0.0001 | 702.1 ms |

*Prior sampling ignores the evidence, so its error is compared against the unconditional prior `P(car_trouble)` (`No: 0.9003`, `Yes: 0.0997`).*

## Files

- [bayes_net.py](bayes_net.py): DAG definition, Kahn's topological sort, exploratory conditional tables, Laplace-smoothed CPT learning, and JSON export.
- [inference.py](inference.py): exact `joint_probability`, three queries, and empirical row counting.
- [sampling.py](sampling.py): prior, rejection, likelihood weighting, and Gibbs sampling compared against exact enumeration.
- [bayes_net.json](bayes_net.json): saved learned network.
- [commute_data.csv](commute_data.csv): 10,000-row dataset.
- [bayes_net_output.txt](bayes_net_output.txt), [inference_output.txt](inference_output.txt), [sampling_output.txt](sampling_output.txt): saved stdout outputs.
- [bayesian_network.png](bayesian_network.png): graph diagram.
- [IMPLEMENTATION_REPORT.pdf](IMPLEMENTATION_REPORT.pdf) and [OUTPUT_ANALYSIS_REPORT.pdf](OUTPUT_ANALYSIS_REPORT.pdf): implementation walkthrough, output tables, and answers to the 6 assignment questions.
- [requirements.txt](requirements.txt): `numpy` and `pandas`.

## Run

From `hw4_bayesian_network/bayesian_network/`:

```bash
pip install -r requirements.txt

python bayes_net.py
python inference.py
python sampling.py
```

Once `bayes_net.json` is generated, `inference.py` and `sampling.py` only need the Python standard library.
