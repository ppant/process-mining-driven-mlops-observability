import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from src.causal_drift.mlp_causality import MLPCausalDrift


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_FILE = "data/gradual_drift/gradual_drift_datasets.csv"

DATASET_SEEDS = list(range(201, 211))
MODEL_SEEDS = [11, 22, 33]

FEATURE_NAMES = ["f0", "f1", "f2", "f3"]

PRE_START, PRE_END = 0, 350
POST_START, POST_END = 450, 600

OUTPUT_DIR = "reproducibility/E4_gradual_drift"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

results = []
mse_results = []


# --------------------------------------------------
# Experiment
# --------------------------------------------------

for dataset_seed in DATASET_SEEDS:

    print(f"\n{'=' * 55}")
    print(f"Dataset seed: {dataset_seed}")
    print(f"{'=' * 55}")

    dataset = df[df["dataset_seed"] == dataset_seed]
    dataset = dataset.sort_values("time_index")

    regimes = {
        "pre": dataset[
            (dataset["time_index"] >= PRE_START)
            & (dataset["time_index"] < PRE_END)
        ],
        "post": dataset[
            (dataset["time_index"] >= POST_START)
            & (dataset["time_index"] < POST_END)
        ]
    }

    regime_importances = {}

    # Three model/split repetitions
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

        regime_importances[model_seed] = {}

        for regime_name, regime_data in regimes.items():

            X = regime_data[FEATURE_NAMES].values
            y = regime_data["target"].values

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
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

            regime_importances[model_seed][regime_name] = importance

            mse_results.append({
                "dataset_seed": dataset_seed,
                "model_seed": model_seed,
                "regime": regime_name,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "test_mse": test_mse
            })

            print(
                f"{regime_name}: "
                f"train={len(X_train)}, "
                f"test={len(X_test)}, "
                f"MSE={test_mse:.6f}"
            )

        # Compare held-out importance distributions
        for feature_idx, feature_name in enumerate(FEATURE_NAMES):

            before = regime_importances[model_seed]["pre"][feature_idx]
            after = regime_importances[model_seed]["post"][feature_idx]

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

results_df = pd.DataFrame(results)
mse_df = pd.DataFrame(mse_results)

results_df.to_csv(
    f"{OUTPUT_DIR}/e4_importance_results.csv",
    index=False
)

mse_df.to_csv(
    f"{OUTPUT_DIR}/e4_test_mse_results.csv",
    index=False
)


# --------------------------------------------------
# Aggregate results
# --------------------------------------------------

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
    f"{OUTPUT_DIR}/e4_importance_summary.csv"
)

print("\n" + "=" * 65)
print("E4-B IMPORTANCE SUMMARY")
print("=" * 65)
print(summary.round(6))

print("\nE4-B TEST MSE SUMMARY")
print(
    mse_df.groupby("regime")["test_mse"]
    .agg(["mean", "std", "min", "max"])
    .round(6)
)

print("\nResults saved to:", OUTPUT_DIR)
