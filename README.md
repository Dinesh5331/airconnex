# Flight connection risk (simulation)

Classifies a same-airport flight connection as Risky, Tight or Safe.

**The data is simulated.** Nothing here was measured from real connections, so
do not use the result for real travel decisions.

## How it works

`margin = connection window - arrival delay - (walking + security + immigration + congestion + baggage)`

| Margin (minutes) | Label |
|---|---|
| 30 or more | Safe (2) |
| 10 to 29 | Tight (1) |
| below 10, including negative | Risky (0) |

The timings and thresholds are assumptions, defined only in
`connection_rules.py`. Terminal distances come from
`Airport_Terminal_Distances.csv`, whose source is not recorded.

The predictor's verdict is this rule. The Random Forest and XGBoost scripts
learn to approximate it; their accuracy is not accuracy on real flights.

## Run

```
pip install -r requirements.txt
python generate_dataset.py
python predict.py
python random_forest.py
python xg_boost.py
python -m unittest test_connections
```

## Old pipeline (not used any more)

`fetch_terminal_flights.py`, `preprocessing1.ipynb`, `eda.ipynb`,
`aviation_combined_dataset.csv`, `cleaned_dataset_before_encoding.csv` and
`preprocessing1.csv` are kept for reference only. Their labels were assigned
first and the connection times generated to fit them, and their rows are single
flights, not connections.
