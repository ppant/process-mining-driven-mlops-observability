import os
import sys
import json
import time
import numpy as np
import pandas as pd

# Make project root importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run_demo import generate_synthetic_timeseries
from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift
from src.causal_drift.evaluation_metrics import (
    precision_recall_f1,
    root_cause_explainability_index,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEEDS = [11, 22, 33, 44, 55]

DRIFT_AT = 400
TRUE_CAUSES = {"f0"}

HIDDEN = (64, 32)
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 100
PERM_REPEATS = 40

OUTPUT_DIR = os.path.join(ROOT, "reproducibility", "E1_pilot")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def calculate_feature_metrics(predicted, actual):
    predicted = set(predicted)
    actual = set(actual)

    tp = len(predicted & actual)
    fp = len(predicted - actual)
    fn = len(actual - predicted)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1, tp, fp, fn


def main():

    # Fixed synthetic dataset for all five runs
    df, drift_at = generate_synthetic_timeseries(
        T=600,
        n_feats=4,
        drift_at=DRIFT_AT
    )

    feature_names = ["f0", "f1", "f2", "f3"]
    X = df[feature_names].values
    y = df["target"].values

    results = []

    print("\nE1: Five-run abrupt drift pilot")
    print("Fixed dataset; varying MLP random seeds")
    print("-" * 60)

    for seed in SEEDS:

        start_time = time.perf_counter()

        # PELT segmentation
        pelt = PELTDetector(
            model="rbf",
            penalty=8,
            min_size=30
        )

        breakpoints = pelt.detect(X)
        segments = pelt.get_segments()

        detected_breakpoints = [
            bp for bp in breakpoints if bp < len(X)
        ]

        # Change-point evaluation
        det_precision, det_recall, det_f1 = precision_recall_f1(
            [drift_at],
            detected_breakpoints,
            tol=0
        )

        # MLP feature attribution
        engine = MLPCausalDrift(
            hidden=HIDDEN,
            lr=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            perm_repeats=PERM_REPEATS,
            perm_seed=seed
        )

        reports = engine.analyze_segments(
            segments,
            X,
            y,
            feature_names=feature_names,
            alpha=0.05
        )

        # Identify the report corresponding to the
        # detected boundary nearest to the true drift.
        candidate_reports = []

        for report in reports:
            pair = report["segment_pair"]
            boundary = segments[pair[0]][1]
            distance = abs(boundary - drift_at)

            candidate_reports.append((distance, report))

        candidate_reports.sort(key=lambda item: item[0])

        if candidate_reports and candidate_reports[0][0] <= 5:

            selected_report = candidate_reports[0][1]

            predicted_causes = [
                item["feature"]
                for item in selected_report["features"]
                if item["flag"]
            ]

            selected_pair = selected_report["segment_pair"]

            print("\nFeature attribution diagnostics:")

            for item in selected_report["features"]:
                print(
                    f"  {item['feature']}: "
                    f"p={item['p_value']:.3e}, "
                    f"median_diff={item['median_diff']:.6f}, "
                    f"flag={item['flag']}"
                )

        else:
            selected_report = None
            predicted_causes = []
            selected_pair = None

        # Feature-level evaluation
        feat_p, feat_r, feat_f1, tp, fp, fn = (
            calculate_feature_metrics(
                predicted_causes,
                TRUE_CAUSES
            )
        )

        rcei = root_cause_explainability_index(
            predicted_causes,
            TRUE_CAUSES
        )

        elapsed = time.perf_counter() - start_time

        result = {
            "seed": seed,
            "breakpoints": json.dumps(detected_breakpoints),
            "segments": json.dumps(segments),
            "detected_pair": str(selected_pair),
            "detection_precision": det_precision,
            "detection_recall": det_recall,
            "detection_f1": det_f1,
            "predicted_features": json.dumps(predicted_causes),
            "feature_precision": feat_p,
            "feature_recall": feat_r,
            "feature_f1": feat_f1,
            "feature_tp": tp,
            "feature_fp": fp,
            "feature_fn": fn,
            "rcei": rcei,
            "execution_seconds": elapsed
        }

        results.append(result)

        print(f"\nSeed: {seed}")
        print(f"Breakpoints: {detected_breakpoints}")
        print(f"Predicted features: {predicted_causes}")
        print(f"Detection F1: {det_f1:.3f}")
        print(f"Feature F1: {feat_f1:.3f}")
        print(f"RCEI: {rcei:.3f}")
        print(f"Execution time: {elapsed:.2f}s")

    # Save individual run results
    results_df = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "e1_pilot_results.csv"
    )

    results_df.to_csv(csv_path, index=False)

    # Descriptive summary across the five runs
    metric_columns = [
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "feature_precision",
        "feature_recall",
        "feature_f1",
        "rcei",
        "execution_seconds"
    ]

    summary = results_df[metric_columns].agg(
        ["mean", "std"]
    ).T

    summary_path = os.path.join(
        OUTPUT_DIR,
        "e1_pilot_summary.csv"
    )

    summary.to_csv(summary_path)

    print("\n" + "=" * 60)
    print("E1 PILOT COMPLETED")
    print("=" * 60)
    print("\nResults:")
    print(results_df[[
        "seed",
        "breakpoints",
        "predicted_features",
        "detection_f1",
        "feature_f1",
        "rcei"
    ]].to_string(index=False))

    print("\nMean and standard deviation:")
    print(summary)

    print(f"\nSaved results: {csv_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
