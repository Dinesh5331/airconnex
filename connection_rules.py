"""
The single definition of how a connection is timed and labelled.

generate_dataset.py, predict.py and the model scripts all import from here, so
the labels in the dataset and the predictor's verdict cannot drift apart.

All timings below are assumptions for a simulation. They are not measured data.
"""

import heapq
import os

import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DISTANCES_PATH = os.path.join(BASE_DIR, "Airport_Terminal_Distances.csv")
DATASET_PATH = os.path.join(BASE_DIR, "connections_dataset.csv")

MAJOR_AIRPORTS = {"LAX", "JFK", "LHR", "CDG", "DXB", "SIN", "AMS", "FRA", "ORD"}

SAME_TERMINAL_WALK_MIN = 5  # gate to gate inside one terminal
SECURITY_BASE_MIN = 20
IMMIGRATION_BASE_MIN = 30  # international connections only
BAGGAGE_MIN = 10
CROWD_MULTIPLIER = {"low": 0.8, "medium": 1.0, "high": 1.5}

# Minimum spare minutes for each class. Anything below TIGHT_MARGIN is Risky.
SAFE_MARGIN = 30
TIGHT_MARGIN = 10
RISK_LABELS = {0: "RISKY", 1: "TIGHT", 2: "SAFE"}

FEATURES = [
    "connection_time_min",
    "arrival_delay_min",
    "walk_time_min",
    "is_international",
    "departure_hour",
    "day_of_week",  # 0 = Monday
    "is_major_airport",
]


def is_peak_hour(hour):
    return 6 <= hour <= 10 or 17 <= hour <= 21


def crowd_level(hour, day_of_week, is_major, immigration=False):
    score = 2 if is_peak_hour(hour) else 1 if 10 < hour < 17 else 0
    if is_major:
        score += 0.5
    if day_of_week in (4, 5, 6):
        score += 0.5
    if immigration:
        score += 0.3

    if score < 0.75:
        return "low"
    if score < 1.75:
        return "medium"
    return "high"


def time_breakdown(walk_min, is_international, departure_hour, day_of_week, is_major):
    """Minutes needed for each step of the transfer."""
    security = crowd_level(departure_hour, day_of_week, is_major)
    immigration = crowd_level(departure_hour, day_of_week, is_major, immigration=True)
    return {
        "walking": walk_min,
        "security": round(SECURITY_BASE_MIN * CROWD_MULTIPLIER[security]),
        "immigration": (
            round(IMMIGRATION_BASE_MIN * CROWD_MULTIPLIER[immigration])
            if is_international
            else 0
        ),
        "congestion": (
            15 if is_peak_hour(departure_hour) else 8 if 10 < departure_hour < 17 else 3
        ),
        "baggage": BAGGAGE_MIN,
    }


def time_margin(connection_min, arrival_delay_min, breakdown):
    return connection_min - arrival_delay_min - sum(breakdown.values())


def risk_label(margin_min):
    if margin_min >= SAFE_MARGIN:
        return 2
    if margin_min >= TIGHT_MARGIN:
        return 1
    return 0


def load_terminal_graphs(path=DISTANCES_PATH):
    """{iata: {terminal: {neighbour: (walk_min, distance_m)}}}, both directions."""
    graphs = {}
    for row in pd.read_csv(path).to_dict("records"):
        graph = graphs.setdefault(row["IATA Code"].strip().upper(), {})
        start = row["Terminal From"].strip()
        end = row["Terminal To"].strip()
        edge = (int(row["Walk Time (min)"]), int(row["Distance (m)"]))
        graph.setdefault(start, {})[end] = edge
        graph.setdefault(end, {})[start] = edge
    return graphs


def transfer_walk(graph, start, end):
    """
    Quickest (walk_min, distance_m) between two terminals, adding up listed
    segments where there is no direct row. None if the table has no route.
    """
    if start == end:
        return SAME_TERMINAL_WALK_MIN, 0

    queue = [(0, 0, start)]
    visited = set()
    while queue:
        minutes, metres, terminal = heapq.heappop(queue)
        if terminal == end:
            return minutes, metres
        if terminal in visited:
            continue
        visited.add(terminal)
        for neighbour, (walk, distance) in graph[terminal].items():
            heapq.heappush(queue, (minutes + walk, metres + distance, neighbour))
    return None
