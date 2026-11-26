"""
E5-B: Controlled Temporal and Sequence Deviation Validation

Five controlled scenarios:
A. Normal execution
B. Missing activity
C. Out-of-order execution
D. Temporal delay with valid activity sequence
E. Combined deviations

The reference Petri net is discovered exclusively from
normal scenario A.

The original event log, Notebook 03 and source implementation
are not modified.
"""

import os
import pandas as pd
import numpy as np
import pm4py

from src.process_mining.event_log_utils import df_to_eventlog
from src.process_mining.conformance_checker import (
    discover_petri_net,
    token_replay_conformance,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OUTPUT_DIR = "reproducibility/E5_process_conformance"

EXPECTED_SEQUENCE = [
    "ingest",
    "validate",
    "train",
    "eval",
    "deploy",
]

REPETITIONS = 20

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 1. Generate controlled scenarios
# --------------------------------------------------

SCENARIOS = {
    "A_Normal": {
        "activities": [
            ("ingest", 0),
            ("validate", 5),
            ("train", 10),
            ("eval", 15),
            ("deploy", 20),
        ],
    },

    "B_Missing_Activity": {
        "activities": [
            ("ingest", 0),
            ("train", 10),
            ("eval", 15),
            ("deploy", 20),
        ],
    },

    "C_Out_Of_Order": {
        "activities": [
            ("ingest", 0),
            ("train", 10),
            ("validate", 15),
            ("eval", 20),
            ("deploy", 25),
        ],
    },

    "D_Temporal_Delay_Only": {
        "activities": [
            ("ingest", 0),
            ("validate", 5),
            ("train", 40),
            ("eval", 45),
            ("deploy", 50),
        ],
    },

    "E_Combined_Deviation": {
        "activities": [
            ("ingest", 0),
            ("eval", 15),
            ("deploy", 20),
            ("train", 70),
        ],
    },
}


def generate_controlled_log():

    rows = []

    base_time = pd.Timestamp("2026-01-01 00:00:00")

    for scenario, config in SCENARIOS.items():

        for repetition in range(REPETITIONS):

            case_id = f"{scenario}_run_{repetition + 1}"

            # Keep case timestamps separate for clarity.
            case_start = base_time + pd.Timedelta(
                days=list(SCENARIOS).index(scenario),
                minutes=repetition * 60,
            )

            for activity, offset in config["activities"]:

                rows.append({
                    "caseID": case_id,
                    "activity": activity,
                    "timestamp": case_start + pd.Timedelta(
                        minutes=offset
                    ),
                    "scenario": scenario,
                })

    df = pd.DataFrame(rows)

    return df.sort_values(
        ["caseID", "timestamp"]
    ).reset_index(drop=True)


controlled_df = generate_controlled_log()

print("=" * 65)
print("E5-B: CONTROLLED TEMPORAL CONFORMANCE VALIDATION")
print("=" * 65)

print("\nPM4Py version:", pm4py.__version__)
print("Event count:", len(controlled_df))
print("Case count:", controlled_df["caseID"].nunique())


# --------------------------------------------------
# 2. Reproduce original lightweight metric
# --------------------------------------------------

def compute_process_deviations(df):

    df = df.sort_values(["caseID", "timestamp"])

    results = []

    for case_id, group in df.groupby("caseID"):

        activities = list(group["activity"])
        times = list(group["timestamp"])

        missing_count = len(
            set(EXPECTED_SEQUENCE) - set(activities)
        )

        extra_count = len([
            a for a in activities
            if a not in EXPECTED_SEQUENCE
        ])

        idxs = [
            activities.index(a)
            for a in EXPECTED_SEQUENCE
            if a in activities
        ]

        out_of_order = int(
            idxs != sorted(idxs)
        )

        train_delay = 0.0

        if (
            "ingest" in activities
            and "train" in activities
        ):

            ingest_time = times[
                activities.index("ingest")
            ]

            train_time = times[
                activities.index("train")
            ]

            train_delay = (
                train_time - ingest_time
            ).total_seconds() / 60.0

        deviation_score = (
            missing_count
            + extra_count
            + out_of_order
            + int(train_delay > 30)
        )

        results.append({
            "caseID": case_id,
            "missing_activities": missing_count,
            "extra_activities": extra_count,
            "out_of_order": out_of_order,
            "train_delay_min": round(train_delay, 2),
            "deviation_score": deviation_score,
        })

    return pd.DataFrame(results)


deviation_df = compute_process_deviations(
    controlled_df
)


# --------------------------------------------------
# 3. Discover reference model from scenario A only
# --------------------------------------------------

normal_case_ids = controlled_df.loc[
    controlled_df["scenario"] == "A_Normal",
    "caseID"
].unique()

normal_df = controlled_df[
    controlled_df["caseID"].isin(normal_case_ids)
].copy()

normal_log = df_to_eventlog(normal_df)

print("\nDiscovering reference model using scenario A...")

net, im, fm = discover_petri_net(normal_log)

print("Reference model discovered successfully.")
print("Places:", len(net.places))
print("Transitions:", len(net.transitions))
print("Arcs:", len(net.arcs))


# --------------------------------------------------
# 4. Token-based replay for all scenarios
# --------------------------------------------------

replay_records = []

for scenario in SCENARIOS:

    subset = controlled_df[
        controlled_df["scenario"] == scenario
    ].copy()

    event_log = df_to_eventlog(subset)

    replay = token_replay_conformance(
        event_log,
        net,
        im,
        fm,
    )

    if len(replay) != len(event_log):
        raise RuntimeError(
            f"Replay count mismatch: {scenario}"
        )

    for trace, result in zip(event_log, replay):

        replay_records.append({
            "caseID": trace.attributes["concept:name"],
            "trace_is_fit": result["trace_is_fit"],
            "trace_fitness": result["trace_fitness"],
            "missing_tokens": result["missing_tokens"],
            "remaining_tokens": result["remaining_tokens"],
        })


replay_df = pd.DataFrame(replay_records)


# --------------------------------------------------
# 5. Combine results
# --------------------------------------------------

results_df = (
    controlled_df[["caseID", "scenario"]]
    .drop_duplicates()
    .merge(deviation_df, on="caseID")
    .merge(replay_df, on="caseID")
)

results_df["replay_deviation"] = (
    1.0 - results_df["trace_fitness"]
)

results_df["lightweight_flag"] = (
    results_df["deviation_score"] >= 1
)

results_df["replay_flag"] = (
    ~results_df["trace_is_fit"]
)


# --------------------------------------------------
# 6. Scenario-level summary
# --------------------------------------------------

summary = (
    results_df
    .groupby("scenario")
    .agg(
        cases=("caseID", "count"),
        mean_deviation_score=("deviation_score", "mean"),
        lightweight_detected=("lightweight_flag", "sum"),
        mean_trace_fitness=("trace_fitness", "mean"),
        non_fitting_traces=("replay_flag", "sum"),
        mean_missing_tokens=("missing_tokens", "mean"),
        mean_remaining_tokens=("remaining_tokens", "mean"),
    )
    .reset_index()
)

print("\nSCENARIO RESULTS")
print(summary.to_string(index=False))


# --------------------------------------------------
# 7. Examine temporal-only scenario
# --------------------------------------------------

temporal_df = results_df[
    results_df["scenario"] == "D_Temporal_Delay_Only"
]

print("\nTEMPORAL-ONLY SCENARIO")
print(
    temporal_df[
        [
            "caseID",
            "train_delay_min",
            "deviation_score",
            "trace_fitness",
            "trace_is_fit",
            "missing_tokens",
            "remaining_tokens",
        ]
    ].head(5).to_string(index=False)
)

print("\nTemporal-only lightweight detections:",
      temporal_df["lightweight_flag"].sum())

print("Temporal-only PM4Py non-fitting traces:",
      temporal_df["replay_flag"].sum())


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

event_path = os.path.join(
    OUTPUT_DIR,
    "e5b_controlled_event_log.csv",
)

case_path = os.path.join(
    OUTPUT_DIR,
    "e5b_case_level_results.csv",
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "e5b_scenario_summary.csv",
)

controlled_df.to_csv(event_path, index=False)
results_df.to_csv(case_path, index=False)
summary.to_csv(summary_path, index=False)

print("\nSaved:")
print(event_path)
print(case_path)
print(summary_path)

print("\nE5-B completed.")
