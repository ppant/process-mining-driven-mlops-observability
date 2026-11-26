import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_SEEDS = list(range(101, 111))
MODEL_SEEDS = [11, 22, 33]

T = 600
N_FEATURES = 4
DRIFT_AT = 400

FEATURE_NAMES = ["f0", "f1", "f2", "f3"]


# --------------------------------------------------
# Independent synthetic dataset generator
# --------------------------------------------------

def generate_dataset(seed):

    rng = np.random.default_rng(seed)

    X = rng.normal(size=(T, N_FEATURES))

    # Apply intervention to f0
    X[DRIFT_AT:, 0] += 2.5

    # Recalculate target using modified features
    target = (
        2 * np.sin(X[:, 0])
        + 0.6 * (X[:, 1] ** 2)
        + 0.01 * np.arange(T)
    )

    return X, target


# --------------------------------------------------
# Experiment
# --------------------------------------------------

results = []
breakpoint_results = []

for dataset_seed in DATASET_SEEDS:

    print(f"\n{'=' * 55}")
    print(f"Dataset seed: {dataset_seed}")
    print(f"{'=' * 55}")

    X, y = generate_dataset(dataset_seed)

    # PELT segmentation
    detector = PELTDetector(
        model="rbf",
        penalty=8,
        min_size=30
    )

    breakpoints = detector.detect(X[:, 0])
    segments = detector.get_segments()

    detected_boundary = (
        breakpoints[0]
        if len(breakpoints) > 1
        else None
    )

    breakpoint_results.append({
        "dataset_seed": dataset_seed,
        "breakpoints": str(breakpoints),
        "segments": str(segments),
        "detected_boundary": detected_boundary,
        "boundary_correct": detected_boundary == DRIFT_AT
    })

    print("Breakpoints:", breakpoints)
    print("Segments:", segments)

    if len(segments) != 2:
        print("Unexpected segmentation. Skipping attribution.")
        continue

    if detected_boundary != DRIFT_AT:
        print("Expected drift boundary not detected. Skipping attribution.")
        continue

    # Three model/split repetitions per dataset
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

            print(
                f"Segment {segment_id}: "
                f"test MSE={test_mse:.6f}"
            )

        # Compare held-out importance distributions
        for feature_idx, feature_name in enumerate(FEATURE_NAMES):

            before = segment_importances[0][feature_idx]
            after = segment_importances[1][feature_idx]

            median_before = np.median(before)
            median_after = np.median(after)

            results.append({
                "dataset_seed": dataset_seed,
                "model_seed": model_seed,
                "feature": feature_name,
                "importance_before": median_before,
                "importance_after": median_after,
                "importance_difference": median_after - median_before
            })


# --------------------------------------------------
# Save results
# --------------------------------------------------

output_dir = "reproducibility/E3_independent_datasets"
os.makedirs(output_dir, exist_ok=True)

results_df = pd.DataFrame(results)
breakpoints_df = pd.DataFrame(breakpoint_results)

results_df.to_csv(
    f"{output_dir}/e3_importance_results.csv",
    index=False
)

breakpoints_df.to_csv(
    f"{output_dir}/e3_breakpoint_results.csv",
    index=False
)


# --------------------------------------------------
# Aggregate results
# --------------------------------------------------

if not results_df.empty:

    summary = results_df.groupby("feature").agg(
        mean_before=("importance_before", "mean"),
        std_before=("importance_before", "std"),
        mean_after=("importance_after", "mean"),
        std_after=("importance_after", "std"),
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
        f"{output_dir}/e3_importance_summary.csv"
    )

    print("\nE3 importance summary:")
    print(summary.round(6))

print("\nBreakpoint detection summary:")
print(breakpoints_df.to_string(index=False))

print("\nResults saved to:", output_dir)
