"""Run with: python -m unittest test_connections"""

import unittest
from datetime import datetime, timedelta

import pandas as pd

import connection_rules as rules
from generate_dataset import generate
from predict import assess, resolve_terminal_input


GRAPHS = rules.load_terminal_graphs()


def check(airport, arrival_terminal, departure_terminal, window, delay=0, international=True):
    arrival = datetime(2026, 5, 4, 12, 0)
    return assess(GRAPHS[airport], airport, arrival_terminal, departure_terminal,
                  arrival, arrival + timedelta(minutes=window), delay, international)


class ConnectionTests(unittest.TestCase):
    def test_predictor_agrees_with_every_dataset_label(self):
        for row in pd.read_csv(rules.DATASET_PATH).to_dict("records"):
            # Monday 2026-05-04 plus day_of_week gives the row's weekday.
            departure = datetime(2026, 5, 4 + row["day_of_week"], row["departure_hour"])
            result = assess(
                GRAPHS[row["airport"]], row["airport"],
                row["arrival_terminal"], row["departure_terminal"],
                departure - timedelta(minutes=row["connection_time_min"]), departure,
                row["arrival_delay_min"], row["is_international"],
            )
            self.assertEqual(result["label"], row["risk_label"])
            self.assertEqual(result["margin"], row["time_margin_min"])

    def test_committed_dataset_matches_generator(self):
        pd.testing.assert_frame_equal(pd.read_csv(rules.DATASET_PATH), generate())

    def test_impossible_connection_is_risky(self):
        result = check("DXB", "Terminal 1", "Terminal 2", window=10)
        self.assertLess(result["margin"], 0)
        self.assertEqual(result["label"], 0)

    def test_longer_delay_never_improves_the_label(self):
        labels = [check("DXB", "Terminal 1", "Terminal 2", 180, delay)["label"]
                  for delay in range(0, 181, 5)]
        self.assertEqual(labels, sorted(labels, reverse=True))

    def test_class_boundaries(self):
        margins = [-1, 9, 10, 29, 30]
        self.assertEqual([rules.risk_label(m) for m in margins], [0, 0, 1, 1, 2])

    def test_walk_adds_up_segments(self):
        graph = GRAPHS["ATL"]
        self.assertEqual(rules.transfer_walk(graph, "Concourse A", "Concourse C"), (16, 1200))

    def test_missing_route_is_not_guessed(self):
        self.assertIsNone(check("ATL", "Concourse A", "Terminal South (Main)", 180))

    def test_ambiguous_terminal_is_rejected(self):
        self.assertIsNone(resolve_terminal_input("C", sorted(GRAPHS["MCO"])))
        self.assertEqual(resolve_terminal_input("t2", sorted(GRAPHS["DXB"])), "Terminal 2")


if __name__ == "__main__":
    unittest.main()
