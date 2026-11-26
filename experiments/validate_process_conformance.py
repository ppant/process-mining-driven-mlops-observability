"""
E5: Process Conformance Validation

Objectives:
1. Reproduce the original lightweight process deviation metric
   from Notebook 03, Cells 6-8.
2. Discover a reference Petri net using normal cases only.
3. Evaluate normal and post-injection cases using PM4Py
   token-based replay.
4. Compare lightweight deviations with token-replay conformance.

Original data and notebooks are not modified.
"""

import os
import sys
import pandas as pd
import numpy as np
import pm4py

from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.process_mining.event_log_utils import (
    df_to_eventlog,
)

from src.process_mining.conformance_checker import (
    discover_petri_net,
    token_replay_conformance,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_CSV = "data/synthetic_pipeline_event_log.csv"

OUTPUT_DIR = "reproducibility/E5_process_conformance"

EXPECTED_SEQUENCE = [
    "ingest",
    "validate",
    "train",
    "eval",
    "deploy",
]

NORMAL_CASE_MAX = 140

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 1. Load original event log
# --------------------------------------------------

print("=" * 65)
print("E5: PROCESS CONFORMANCE VALIDATION")
print("=" * 65)

print("\nPM4Py version:", pm4py.__version__)

pipeline_df = pd.read_csv(INPUT_CSV)

pipeline_df["timestamp"] = pd.to_datetime(
    pipeline_df["timestamp"]
)

pipeline_df = pipeline_df.sort_values(
    ["caseID", "timestamp"]
)

print("\nEvent log shape:", pipeline_df.shape)

print("Unique cases:", pipeline_df["caseID"].nunique())


# --------------------------------------------------
# 2. Reproduce original lightweight metric
#    Exactly as Notebook 03, Cell 6
# --------------------------------------------------

def compute_process_deviations(df):

    df = df.sort_values(["caseID", "timestamp"])

    results = []

    for case_id, g in df.groupby("caseID"):

        activities = list(g["activity"])
        times = list(g["timestamp"])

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
    pipeline_df
)

print("\nLightweight deviation calculation completed.")

print(
    "Cases with deviation score >= 1:",
    (deviation_df["deviation_score"] >= 1).sum()
)


# --------------------------------------------------
# 3. Identify normal and post-injection cohorts
# --------------------------------------------------

case_numbers = (
    deviation_df["caseID"]
    .str.extract(r"run_(\d+)")[0]
    .astype(int)
)

deviation_df["case_number"] = case_numbers

deviation_df["cohort"] = np.where(
    deviation_df["case_number"] <= NORMAL_CASE_MAX,
    "Normal",
    "Post-injection",
)

normal_df = pipeline_df[
    pipeline_df["caseID"].isin(
        deviation_df.loc[
            deviation_df["cohort"] == "Normal",
            "caseID"
        ]
    )
].copy()

post_injection_df = pipeline_df[
    pipeline_df["caseID"].isin(
        deviation_df.loc[
            deviation_df["cohort"] == "Post-injection",
            "caseID"
        ]
    )
].copy()

print("\nCohort sizes:")
print(deviation_df["cohort"].value_counts())


# --------------------------------------------------
# 4. Discover reference Petri net using normal cases
# --------------------------------------------------

print("\nDiscovering reference process model...")

normal_log = df_to_eventlog(normal_df)

net, im, fm = discover_petri_net(normal_log)

print("Reference model discovery successful.")

print("Places:", len(net.places))
print("Transitions:", len(net.transitions))
print("Arcs:", len(net.arcs))


# --------------------------------------------------
# 5. Token-based replay
# --------------------------------------------------

def replay_cases(label, subset):

    print(f"\nRunning token replay: {label}")

    event_log = df_to_eventlog(subset)

    replay_results = token_replay_conformance(
        event_log,
        net,
        im,
        fm,
    )

    if len(replay_results) != len(event_log):
        raise RuntimeError(
            f"Replay count mismatch for {label}"
        )

    records = []

    for trace, replay in zip(
        event_log,
        replay_results
    ):

        case_id = trace.attributes["concept:name"]

        records.append({
            "caseID": case_id,
            "trace_is_fit": replay.get(
                "trace_is_fit"
            ),
            "trace_fitness": replay.get(
                "trace_fitness"
            ),
            "missing_tokens": replay.get(
                "missing_tokens"
            ),
            "remaining_tokens": replay.get(
                "remaining_tokens"
            ),
            "consumed_tokens": replay.get(
                "consumed_tokens"
            ),
            "produced_tokens": replay.get(
                "produced_tokens"
            ),
            "transitions_with_problems": len(
                replay.get(
                    "transitions_with_problems",
                    []
                )
            ),
        })

    result_df = pd.DataFrame(records)

    print("Replayed traces:", len(result_df))

    print(
        "Mean trace fitness:",
        result_df["trace_fitness"].mean()
    )

    print(
        "Non-fitting traces:",
        (~result_df["trace_is_fit"]).sum()
    )

    return result_df


normal_replay_df = replay_cases(
    "Normal",
    normal_df
)

post_replay_df = replay_cases(
    "Post-injection",
    post_injection_df
)

replay_df = pd.concat(
    [normal_replay_df, post_replay_df],
    ignore_index=True
)


# --------------------------------------------------
# 6. Combine lightweight and replay measurements
# --------------------------------------------------

results_df = deviation_df.merge(
    replay_df,
    on="caseID",
    how="inner",
    validate="one_to_one",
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

print("\nCombined case-level results:", results_df.shape)


# --------------------------------------------------
# 7. Group-level summary
# --------------------------------------------------

summary = (
    results_df
    .groupby("cohort")
    .agg(
        cases=("caseID", "count"),
        mean_deviation_score=("deviation_score", "mean"),
        median_deviation_score=("deviation_score", "median"),
        lightweight_anomalies=("lightweight_flag", "sum"),
        mean_trace_fitness=("trace_fitness", "mean"),
        median_trace_fitness=("trace_fitness", "median"),
        non_fitting_traces=("replay_flag", "sum"),
        mean_missing_tokens=("missing_tokens", "mean"),
        mean_remaining_tokens=("remaining_tokens", "mean"),
    )
    .reset_index()
)

print("\nGROUP SUMMARY")
print(summary.to_string(index=False))


# --------------------------------------------------
# 8. Association between the two measures
# --------------------------------------------------

rho, p_value = spearmanr(
    results_df["deviation_score"],
    results_df["replay_deviation"],
)

print("\nSPEARMAN CORRELATION")
print("Correlation:", rho)
print("P-value:", p_value)


# --------------------------------------------------
# 9. Agreement analysis
# --------------------------------------------------

# These are agreement statistics between two different
# operational definitions, not ground-truth accuracy.

cm = confusion_matrix(
    results_df["replay_flag"],
    results_df["lightweight_flag"],
    labels=[False, True],
)

print("\nAGREEMENT MATRIX")
print("Rows: PM4Py replay flag")
print("Columns: Lightweight flag")
print(cm)

agreement_precision = precision_score(
    results_df["replay_flag"],
    results_df["lightweight_flag"],
    zero_division=0,
)

agreement_recall = recall_score(
    results_df["replay_flag"],
    results_df["lightweight_flag"],
    zero_division=0,
)

agreement_f1 = f1_score(
    results_df["replay_flag"],
    results_df["lightweight_flag"],
    zero_division=0,
)

print("\nAGREEMENT METRICS")
print("Precision:", agreement_precision)
print("Recall:", agreement_recall)
print("F1:", agreement_f1)


# --------------------------------------------------
# 10. Save outputs
# --------------------------------------------------

results_path = os.path.join(
    OUTPUT_DIR,
    "e5_case_level_results.csv",
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "e5_cohort_summary.csv",
)

results_df.to_csv(
    results_path,
    index=False,
)

summary.to_csv(
    summary_path,
    index=False,
)

agreement = pd.DataFrame(
    cm,
    index=[
        "PM4Py_Fitting",
        "PM4Py_NonFitting",
    ],
    columns=[
        "Lightweight_Normal",
        "Lightweight_Deviation",
    ],
)

agreement_path = os.path.join(
    OUTPUT_DIR,
    "e5_agreement_matrix.csv",
)

agreement.to_csv(agreement_path)

print("\nSaved:")
print(results_path)
print(summary_path)
print(agreement_path)

print("\nE5 diagnostic experiment completed.")
