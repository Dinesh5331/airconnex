"""
Flight connection checker for a connection within one airport.

The verdict comes from the rule in connection_rules.py, the same rule that
labels the training data. A Random Forest estimate is shown for comparison
only. Timings are simulated assumptions: do not rely on this for real travel.
"""

import re
from datetime import date, datetime, timedelta

import pandas as pd

import connection_rules as rules
from random_forest import train_random_forest


SEP = "=" * 65


def normalize_lookup_value(value):
    if value is None:
        return "UNKNOWN"
    text = re.sub(r"\s+", " ", str(value).strip().upper())
    return text or "UNKNOWN"


def compact_token(value):
    return re.sub(r"[^A-Z0-9]", "", normalize_lookup_value(value))


def terminal_aliases(name):
    aliases = {normalize_lookup_value(name), compact_token(name)}
    normalized = normalize_lookup_value(name)
    directional_tokens = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}

    for prefix, pattern in [
        ("T", r"\bTERMINAL\s+([A-Z0-9]+)\b"),
        ("C", r"\bCONCOURSE\s+([A-Z0-9]+)\b"),
        ("P", r"\bPIER\s+([A-Z0-9]+)\b"),
    ]:
        match = re.search(pattern, normalized)
        if match:
            token = match.group(1)
            aliases.add(token)
            aliases.add(f"{prefix}{token}")
            aliases.add(f"{prefix}_{token}")
            if token in directional_tokens:
                aliases.add(directional_tokens[token])

    return {alias for alias in aliases if alias}


def resolve_terminal_input(user_input, available_terminals):
    """Return the one terminal the input names, or None if unknown or ambiguous."""
    normalized_input = normalize_lookup_value(user_input)
    for terminal in available_terminals:
        if normalized_input == normalize_lookup_value(terminal):
            return terminal

    input_aliases = terminal_aliases(user_input)
    matches = [
        terminal
        for terminal in available_terminals
        if input_aliases.intersection(terminal_aliases(terminal))
    ]
    compact_input = compact_token(user_input)
    if not matches and len(compact_input) >= 2:
        matches = [t for t in available_terminals if compact_input in compact_token(t)]
    return matches[0] if len(matches) == 1 else None


def ask_str(prompt, valid, default):
    while True:
        raw = input(f"  {prompt}  (default={default}): ").strip().upper() or default
        if raw in valid:
            return raw
        print(f"    [!] Valid options: {', '.join(sorted(valid))}")


def ask_time(prompt, default):
    while True:
        raw = input(f"  {prompt} [HH:MM]  (default={default}): ").strip() or default
        try:
            return datetime.strptime(raw, "%H:%M").time()
        except ValueError:
            print("    [!] Please enter time in HH:MM format (e.g. 14:35)")


def ask_int(prompt, lo, hi, default):
    while True:
        raw = input(f"  {prompt} [{lo}-{hi}]  (default={default}): ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("    [!] Please enter a whole number.")
            continue
        if lo <= value <= hi:
            return value
        print(f"    [!] Enter a value between {lo} and {hi}.")


def ask_terminal(prompt, available_terminals):
    while True:
        resolved = resolve_terminal_input(input(f"  {prompt}: "), available_terminals)
        if resolved:
            print(f"    --> {resolved}")
            return resolved
        print("    [!] Unknown or ambiguous terminal. Options:")
        print(f"    [!] {', '.join(available_terminals)}")


def assess(graph, airport, arrival_terminal, departure_terminal, arrival, departure,
           delay_min, is_international):
    """Apply the rule to one connection. None if there is no terminal route."""
    walk = rules.transfer_walk(graph, arrival_terminal, departure_terminal)
    if walk is None:
        return None

    features = {
        "connection_time_min": int((departure - arrival).total_seconds() // 60),
        "arrival_delay_min": delay_min,
        "walk_time_min": walk[0],
        "is_international": int(is_international),
        "departure_hour": departure.hour,
        "day_of_week": departure.weekday(),
        "is_major_airport": int(airport in rules.MAJOR_AIRPORTS),
    }
    breakdown = rules.time_breakdown(
        walk[0], is_international, departure.hour, departure.weekday(),
        features["is_major_airport"],
    )
    margin = rules.time_margin(features["connection_time_min"], delay_min, breakdown)
    return {
        "features": features,
        "breakdown": breakdown,
        "margin": margin,
        "label": rules.risk_label(margin),
    }


def main():
    graphs = rules.load_terminal_graphs()

    print(f"\n{SEP}\n  FLIGHT CONNECTION CHECKER (simulation, not real travel advice)\n{SEP}")
    print(f"\n  Supported airports: {', '.join(sorted(graphs))}\n")

    airport = ask_str("Layover airport IATA code", valid=set(graphs), default="DXB")
    graph = graphs[airport]
    terminals = sorted(graph)
    print(f"  Terminals: {', '.join(terminals)}\n")

    arrival_terminal = ask_terminal("Arriving at terminal", terminals)
    departure_terminal = ask_terminal("Departing from terminal", terminals)
    arrival_time = ask_time("Scheduled arrival time", default="12:00")
    delay_min = ask_int("Arrival delay in minutes", 0, 1440, default=0)
    days = ask_int("Days after arrival that the connection departs", 0, 14, default=0)
    departure_time = ask_time("Scheduled departure time", default="14:30")
    is_international = ask_str("International connection? (Y/N)", {"Y", "N"}, default="N") == "Y"

    # Both times are local to the same airport, so no time zone conversion.
    arrival = datetime.combine(date.today(), arrival_time)
    departure = datetime.combine(date.today() + timedelta(days=days), departure_time)
    if departure < arrival:
        departure += timedelta(days=1)

    result = assess(graph, airport, arrival_terminal, departure_terminal,
                    arrival, departure, delay_min, is_international)
    if result is None:
        print("\n  Cannot assess: the distance table has no route between these terminals.\n")
        return

    features = result["features"]
    margin = result["margin"]
    print(f"\n{SEP}")
    print(f"  Connection window : {features['connection_time_min']} min "
          f"(departing {departure:%a %H:%M})")
    print(f"  Arrival delay     : {delay_min} min")
    for step, minutes in result["breakdown"].items():
        print(f"  {step.capitalize():<18}: {minutes} min")
    print(f"  Time margin       : {margin} min")
    print(SEP)

    if margin < 0:
        print(f"\n  NOT POSSIBLE: short by {-margin} minutes.")
    else:
        print(f"\n  {rules.RISK_LABELS[result['label']]}: {margin} spare minutes.")

    model = train_random_forest()["model"]
    probabilities = model.predict_proba(pd.DataFrame([features], columns=rules.FEATURES))[0]
    print("\n  Random Forest estimate of the same rule (comparison only):")
    for class_id, probability in zip(model.classes_, probabilities):
        print(f"    {rules.RISK_LABELS[int(class_id)]:5s}  {probability * 100:5.1f}%")
    print()


if __name__ == "__main__":
    main()
