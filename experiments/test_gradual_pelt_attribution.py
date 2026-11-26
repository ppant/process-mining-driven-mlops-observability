import os
import ast
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from src.causal_drift.mlp_causality import MLPCausalDrift


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_FILE = "data/gradual_drift/gradual_drift_datasets.csv"
BREAKPOINT_FILE = (
    "reproducibility/E4_gradual_drift/e4_pelt_results.csv"
)

MODEL_SEEDS = [11, 22, 33]
FEATURE_NAMES = ["f0", "f1", "f2", "f3"]

OUTPUT_DIR = "reproducibility/E4_gradual_drift"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)
breakpoint_df = pd.read_csv(BREAKPOINT_FILE)

results = []
mse_results = []


# --------------------------------------------------
# Dataset-wise attribution
# --------------------------------------------------

for _, bp_row in breakpoint_df.iterrows():

    dataset_seed = int(bp_row["dataset_seed"])
    segments = ast.literal_eval(bp_row["segments"])

    print("\n" + "=" * 65)
    print(f"Dataset seed: {dataset_seed}")
    print("PELT segments:", segments)
    print("=" * 65)

    dataset = df[
        df["dataset_seed"] == dataset_seed
    ].sort_values("time_index")

    X = dataset[FEATURE_NAMES].values
    y = dataset["target"].values

    for model_seed in MODEL_SEEDS:

        print(f"\nModel seed: {model_seed}")

        engine = MLPCausalDrift(
            hidden=(64, 32),
            lr=1e-3,
            batch_size=64,
            epochs=100,
            perm_repeats=40,
            perm_seed=model_seed
        )

        segment_importances = []

        # Train and evaluate each PELT segment
        for segment_id, (start, end) in enumerate(segments):

            X_segment = X[start:end]
            y_segment = y[start:end]

            X_train, X_test, y_train, y_test = train_test_split(
                X_segment,
                y_segment,
                test_size=0.30,
                random_state=model_seed,
                shuffle=True
            )

            model_dict = engine.fit_segment(
                X_train,
                y_train
            )

            predictions = engine.predict(
                model_dict,
                X_test
            )

            test_mse = np.mean(
                (predictions - y_test) ** 2
            )

            importance = engine.permutation_importance_distribution(
                model_dict,
                X_test,
                y_test
            )

            segment_importances.append(importance)

            mse_results.append({
                "dataset_seed": dataset_seed,
                "model_seed": model_seed,
                "segment_id": segment_id,
                "segment_start": start,
                "segment_end": end,
                "segment_size": end - start,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "test_mse": test_mse
            })

            print(
                f"Segment {segment_id} [{start},{end}): "
                f"size={end-start}, MSE={test_mse:.6f}"
            )

        # Compare adjacent segments
        for pair_idx in range(len(segments) - 1):

            before_segment = pair_idx
            after_segment = pair_idx + 1

            for feature_idx, feature_name in enumerate(FEATURE_NAMES):

                before = segment_importances[before_segment][feature_idx]
                after = segment_importances[after_segment][feature_idx]

                median_before = np.median(before)
                median_after = np.median(after)

                results.append({
                    "dataset_seed": dataset_seed,
                    "model_seed": model_seed,
                    "segment_pair": f"{before_segment}->{after_segment}",
                    "feature": feature_name,
                    "importance_before": median_before,
                    "importance_after": median_after,
                    "importance_difference": (
                        median_after - median_before
                    )
                })


# --------------------------------------------------
# Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)
mse_df = pd.DataFrame(mse_results)

results_df.to_csv(
    f"{OUTPUT_DIR}/e4_pelt_attribution_results.csv",
    index=False
)

mse_df.to_csv(
    f"{OUTPUT_DIR}/e4_pelt_attribution_mse.csv",
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

summary = results_df.groupby(
    ["segment_pair", "feature"]
).agg(
    mean_before=("importance_before", "mean"),
    mean_after=("importance_after", "mean"),
    mean_difference=("importance_difference", "mean"),
    std_difference=("importance_difference", "std"),
    negative_changes=(
        "importance_difference",
        lambda x: (x < 0).sum()
    ),
    positive_changes=(
        "importance_difference",
        lambda x: (x > 0).sum()
    ),
    total_runs=("importance_difference", "count")
)

summary.to_csv(
    f"{OUTPUT_DIR}/e4_pelt_attribution_summary.csv"
)

print("\n" + "=" * 75)
print("E4-C PELT SEGMENT ATTRIBUTION SUMMARY")
print("=" * 75)

print(summary.round(6))

print("\nSegment MSE summary:")
print(
    mse_df.groupby("segment_id")["test_mse"]
    .agg(["mean", "std", "min", "max"])
    .round(6)
)

print("\nResults saved to:", OUTPUT_DIR)
