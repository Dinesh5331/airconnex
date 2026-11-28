# AirConnex: Flight Connection Risk Classifier

AirConnex estimates whether a passenger can make a connecting flight within one
airport, and classifies the connection as **Safe**, **Tight** or **Risky**. It
covers 50 airports, using a table of terminal-to-terminal walking times.

> **Note:** all connection data in this project is simulated. It is a learning
> and demonstration project and must not be used for real travel decisions.

## Contents

- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Dataset](#dataset)
- [MLOps architecture](#mlops-architecture)
- [Model performance](#model-performance)
- [A/B testing](#ab-testing)
- [Deployment](#deployment)
- [Monitoring](#monitoring)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## How it works

The time left over after a transfer is:

```
margin = connection window - arrival delay
         - (walking + security + immigration + congestion + baggage)
```

| Margin (minutes)           | Class | Encoded |
|----------------------------|-------|:-------:|
| 30 or more                 | Safe  | 2       |
| 10 to 29                   | Tight | 1       |
| Below 10 (incl. negative)  | Risky | 0       |

| Component   | Assumed time                                                         |
|-------------|----------------------------------------------------------------------|
| Walking     | Quickest route in the terminal table; 5 min within the same terminal |
| Security    | 20 min x crowd multiplier                                            |
| Immigration | 30 min x crowd multiplier, international connections only            |
| Congestion  | 15 min at peak hours, 8 min midday, 3 min otherwise                  |
| Baggage     | 10 min                                                               |

The crowd multiplier is 0.8, 1.0 or 1.5, depending on departure hour, weekday
and whether the airport is a major hub. Peak hours are 06:00-10:59 and
17:00-21:59.

All of this is defined in one place, [`connection_rules.py`](connection_rules.py),
so the dataset labels and the predictor always agree.

**Example:** Dubai (DXB), Terminal 1 to Terminal 2, international, departing
Saturday at 14:30 with a 150-minute window and no delay. The transfer needs
15 + 30 + 45 + 8 + 10 = 108 minutes, leaving a 42-minute margin: **Safe**.

## Getting started

Developed with Python 3.11.

```bash
git clone https://github.com/Dinesh5331/airconnex.git
cd airconnex
python -m venv myenv
```

Activate the environment:

```bash
# Windows (PowerShell)
myenv\Scripts\Activate.ps1

# macOS / Linux
source myenv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

| Task                                     | Command                              |
|------------------------------------------|--------------------------------------|
| Train, evaluate and gate the models      | `python -m mlops.train`              |
| Start the web service                    | `python serve.py`                    |
| Send simulated traffic to it             | `python -m mlops.simulate_traffic`   |
| Report the A/B result and drift          | `python -m mlops.monitor`            |
| Check a connection (interactive)         | `python predict.py`                  |
| Regenerate the dataset                   | `python generate_dataset.py`         |
| Train and evaluate Random Forest         | `python random_forest.py`            |
| Train and evaluate XGBoost               | `python xg_boost.py`                 |
| Run the tests (after training)           | `python -m unittest discover -p "test_*.py"` |

`predict.py` asks for the airport, terminals, arrival and departure times,
delay and whether the connection is international. Its verdict comes from the
rule above; a Random Forest estimate is shown alongside for comparison.

## Dataset

[`connections_dataset.csv`](connections_dataset.csv) is produced by
`generate_dataset.py` with a fixed random seed (42).

| Property       | Value                           |
|----------------|---------------------------------|
| Rows           | 5,000 (100 per airport)         |
| Airports       | 50                              |
| Missing values | None                            |
| Safe           | 2,664 (53.3%)                   |
| Tight          | 435 (8.7%)                      |
| Risky          | 1,901 (38.0%)                   |

| Column                | Description                                    |
|-----------------------|------------------------------------------------|
| `airport`             | IATA code of the connecting airport            |
| `arrival_terminal`    | Terminal the inbound flight arrives at         |
| `departure_terminal`  | Terminal the onward flight leaves from         |
| `terminal_distance_m` | Distance between the two terminals             |
| `connection_time_min` | Scheduled connection window (10-240)           |
| `arrival_delay_min`   | Inbound delay                                  |
| `walk_time_min`       | Walking or transit time between terminals      |
| `is_international`    | 1 if immigration applies                       |
| `departure_hour`      | Hour of onward departure (0-23)                |
| `day_of_week`         | 0 = Monday                                     |
| `is_major_airport`    | 1 for major hubs                               |
| `time_margin_min`     | Spare time after the transfer                  |
| `risk_label`          | Target: 0 Risky, 1 Tight, 2 Safe               |

The models use the seven columns from `connection_time_min` to
`is_major_airport`. `time_margin_min` is excluded because the label is derived
directly from it.

## MLOps architecture

```
connections_dataset.csv
        |
  validate -> preprocess -> tune (5-fold CV) -> test once -> release gate
                                                                |
                                      models/: champion + challenger
                                                                |
GitHub push -> CI (train, gate, test) -> Render -> web service (A/B split)
                                                                |
                                       prediction log -> A/B and drift report
```

| Stage               | Implementation                                                          |
|---------------------|-------------------------------------------------------------------------|
| Configuration       | [`params.json`](params.json): seed, grids, gate, A/B split              |
| Data validation     | Training stops on missing columns or values, or labels breaking the rule |
| Preprocessing       | [`mlops/features.py`](mlops/features.py), saved inside each model       |
| Experiment tracking | `reports/experiments.csv` and `reports/metrics.json`                    |
| Model registry      | `models/registry.json`: champion, challenger and data hash              |
| Release gate        | Test macro F1 at least 0.85 and Tight recall at least 0.70              |
| CI                  | [`.github/workflows/ci.yml`](.github/workflows/ci.yml)                  |
| CD                  | [`render.yaml`](render.yaml): deploys after CI passes                   |

**Preprocessing:** usable window (window minus delay), slack after walking,
security and immigration crowd levels, peak, midday and Friday-Sunday flags,
cyclical departure hour, then standard scaling.

**Class imbalance:** three options were compared for each model, applied to
training folds only. Best cross-validated macro F1:

| Model               | None  | Class weights | Random oversampling |
|---------------------|:-----:|:-------------:|:-------------------:|
| XGBoost             | 0.991 | 0.990         | 0.991               |
| Random Forest       | 0.982 | 0.979         | 0.983               |
| Logistic Regression | 0.977 | 0.970         | 0.973               |

Weighting and resampling made little difference. The gain on the Tight class
came mainly from the engineered features.

**Regularization** (chosen by cross-validation):

| Model               | Selected settings                                               |
|---------------------|-----------------------------------------------------------------|
| XGBoost             | `max_depth=5`, `reg_alpha=0.5`, `reg_lambda=1`, `subsample=0.8` |
| Random Forest       | `max_depth=14`, `min_samples_leaf=1`                            |
| Logistic Regression | L2 penalty, `C=100`                                             |

## Model performance

Scores are on a held-out 20% test split (1,000 rows).

| Model                      | Risky F1 | Tight F1 | Safe F1 | Macro F1 | Weighted F1 | Accuracy |
|----------------------------|:--------:|:--------:|:-------:|:--------:|:-----------:|:--------:|
| XGBoost (champion)         | 0.995    | 0.977    | 1.000   | 0.991    | 0.996       | 0.996    |
| Random Forest (challenger) | 0.995    | 0.960    | 0.997   | 0.984    | 0.993       | 0.993    |
| Logistic Regression        | 0.993    | 0.943    | 0.995   | 0.977    | 0.990       | 0.990    |
| Baseline XGBoost           | 0.968    | 0.726    | 0.976   | 0.890    | 0.951       | 0.952    |
| Baseline Random Forest     | 0.962    | 0.563    | 0.957   | 0.827    | 0.925       | 0.931    |

The baselines (`xg_boost.py`, `random_forest.py`) use the seven raw columns and
default settings.

**Near the class boundaries** (within 5 minutes of the 10 or 30 minute
threshold, among 20,000 newly generated rows): XGBoost 95.8%, Random Forest
92.8%, Logistic Regression 87.6%.

**Fixed example cases** (DXB, Terminal 1 to 2, international, Saturday):

| Case                       | Margin | Expected | Champion  | Challenger |
|----------------------------|:------:|----------|-----------|------------|
| Clearly impossible         | -63    | Risky    | Risky     | Risky      |
| Long delay eats the window | -48    | Risky    | Risky     | Risky      |
| Just short                 | -8     | Risky    | Risky     | Risky      |
| Tight, low end             | 12     | Tight    | **Risky** | Tight      |
| Tight, middle              | 20     | Tight    | Tight     | **Safe**   |
| Tight, high end            | 27     | Tight    | Tight     | **Safe**   |
| Just safe                  | 32     | Safe     | **Tight** | Safe       |
| Comfortably safe           | 112    | Safe     | Safe      | Safe       |

The models still miss some cases that high averages hide. For this reason the
service's `risk` field always comes from the exact rule, and the model estimate
is reported separately. The crowd-level features were added after seeing early
failures on these cases, so they are not unseen test data.

These scores measure how well a model copies a rule on simulated data. They are
not accuracy on real flights.

## A/B testing

**Offline:** champion and challenger are compared on the same test rows. The
champion alone was right 4 times and the challenger alone once (McNemar
p = 0.375; 95% interval for the macro F1 difference: -0.018 to 0.002). The
difference is not significant.

**Online:** the service assigns each `unit_id` to one model by a stable hash
(50/50 by default). In a local run of 1,000 simulated requests, agreement with
the rule was 99.2% for both arms (p = 1.0), so the champion is kept. A winner is
only called with at least 200 requests per arm. Promotion is a manual decision.

## Deployment

The service is configured for [Render](https://render.com) using its Python
runtime, so no Docker is needed.

1. Sign in to Render and connect this GitHub repository.
2. Choose **New > Blueprint**; Render reads `render.yaml`.
3. The build installs dependencies, trains the models and applies the gate.
4. Later pushes to `main` deploy once CI passes.

API example:

```bash
curl -X POST https://<your-service>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"airport":"DXB","arrival_terminal":"T1","departure_terminal":"T2",
       "connection_time_min":150,"arrival_delay_min":0,"departure_hour":14,
       "day_of_week":5,"is_international":true,"unit_id":"user-1"}'
```

| Endpoint        | Purpose                |
|-----------------|------------------------|
| `GET /`         | Web form               |
| `POST /predict` | Prediction             |
| `GET /health`   | Status and model names |
| `GET /metrics`  | Live A/B counts        |

The service has no authentication or rate limiting.

## Monitoring

Each prediction is written as one JSON line to `logs/predictions.jsonl` and to
standard output. `python -m mlops.monitor <log-file>` reports the A/B result and
input drift (population stability index, alert above 0.2).

On Render's free plan local files are lost on restart, so download the logs from
the dashboard. Real connection outcomes are not collected; models are scored
against the rule.

## Project structure

```
airconnex/
├── connection_rules.py              Timing assumptions, labels, terminal routing
├── generate_dataset.py              Builds the simulated dataset
├── connections_dataset.csv          Simulated dataset
├── Airport_Terminal_Distances.csv   Terminal-to-terminal distances and times
├── predict.py                       Interactive connection checker
├── random_forest.py                 Random Forest training and evaluation
├── xg_boost.py                      XGBoost training and evaluation
├── serve.py                         Web service with A/B routing
├── web/index.html                   Web form
├── mlops/                           Features, training, evaluation, monitoring
├── params.json                      Pipeline configuration
├── render.yaml                      Cloud deployment blueprint
├── .github/workflows/ci.yml         CI pipeline
├── test_connections.py              Rule and dataset tests
├── test_mlops.py                    Pipeline and service tests
├── requirements.txt                 Pinned dependencies
└── requirements-deploy.txt          Adds the production web server
```

The following files belong to an earlier pipeline and are **not used**:
`fetch_terminal_flights.py`, `preprocessing1.ipynb`, `eda.ipynb`,
`aviation_combined_dataset.csv`, `cleaned_dataset_before_encoding.csv` and
`preprocessing1.csv`. Their labels were assigned before the connection times
were generated, and their rows describe single flights, not connections.

## Limitations

- Connections, delays and all processing times are simulated or assumed.
- The source of the terminal distance table is not recorded.
- ATL, DOH, MCO and ZRH contain terminal groups with no listed route between
  them; the predictor reports that it cannot assess those pairs.
- `predict.py` uses the current date for the weekday, so the same inputs can
  give a different result on another day.
- Cross-airport connections are not supported.
