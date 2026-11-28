"""
Build connections_dataset.csv: SIMULATED same-airport connections.

Terminal pairs and walk times come from Airport_Terminal_Distances.csv. Times,
delays and the international flag are random. Labels come from
connection_rules.py. No row describes a real flight or a real outcome.
"""

import random

import pandas as pd

import connection_rules as rules


ROWS_PER_AIRPORT = 100
SEED = 42


def generate(rows_per_airport=ROWS_PER_AIRPORT, seed=SEED):
    rng = random.Random(seed)
    rows = []
    for iata, graph in sorted(rules.load_terminal_graphs().items()):
        terminals = sorted(graph)
        pairs = [
            (a, b)
            for a in terminals
            for b in terminals
            if rules.transfer_walk(graph, a, b) is not None
        ]
        for _ in range(rows_per_airport):
            arrival, departure = rng.choice(pairs)
            walk_min, distance_m = rules.transfer_walk(graph, arrival, departure)

            connection_min = rng.randint(10, 240)
            # Mostly on time or slightly late, with a tail of long delays.
            delay_min = 0 if rng.random() < 0.4 else min(int(rng.expovariate(1 / 30)), 240)
            hour = rng.randrange(24)
            day = rng.randrange(7)
            international = int(rng.random() < 0.5)
            major = int(iata in rules.MAJOR_AIRPORTS)

            breakdown = rules.time_breakdown(walk_min, international, hour, day, major)
            margin = rules.time_margin(connection_min, delay_min, breakdown)

            rows.append(
                {
                    "airport": iata,
                    "arrival_terminal": arrival,
                    "departure_terminal": departure,
                    "terminal_distance_m": distance_m,
                    "connection_time_min": connection_min,
                    "arrival_delay_min": delay_min,
                    "walk_time_min": walk_min,
                    "is_international": international,
                    "departure_hour": hour,
                    "day_of_week": day,
                    "is_major_airport": major,
                    "time_margin_min": margin,
                    "risk_label": rules.risk_label(margin),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    df.to_csv(rules.DATASET_PATH, index=False)
    print(f"Wrote {len(df):,} simulated rows to {rules.DATASET_PATH}")
    print(df["risk_label"].map(rules.RISK_LABELS).value_counts().to_string())
