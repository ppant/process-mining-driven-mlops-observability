import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift


# --------------------------------------------------
# 1. Load controlled dataset
# --------------------------------------------------

df = pd.read_csv(
    "data/controlled_drift/controlled_drift_timeseries.csv"
)

feature_names = ["f0", "f1", "f2", "f3"]

X = df[feature_names].values
y = df["target"].values


# --------------------------------------------------
# 2. Detect segments
# --------------------------------------------------

detector = PELTDetector(
    model="rbf",
    penalty=8,
    min_size=30
)

breakpoints = detector.detect(X[:, 0])
segments = detector.get_segments()

print("Detected breakpoints:", breakpoints)
print("Detected segments:", segments)


# --------------------------------------------------
# 3. Out-of-sample experiment
# --------------------------------------------------

seeds = list(range(11, 31))

results = []

for seed in seeds:

    print(f"\nRunning seed: {seed}")

    engine = MLPCausalDrift(
        hidden=(64, 32),
        lr=1e-3,
        batch_size=64,
        epochs=100,
        perm_repeats=40,
        perm_seed=seed
    )

    segment_importances = []

    for segment_id, (start, end) in enumerate(segments):

        X_segment = X[start:end]
        y_segment = y[start:end]

        X_train, X_test, y_train, y_test = train_test_split(
            X_segment,
            y_segment,
            test_size=0.30,
            random_state=seed,
            shuffle=True
        )

        # Train only on training observations
        model_dict = engine.fit_segment(X_train, y_train)

        # Evaluate on held-out observations
        train_predictions = engine.predict(model_dict, X_train)
        test_predictions = engine.predict(model_dict, X_test)

        train_mse = np.mean((train_predictions - y_train) ** 2)
        test_mse = np.mean((test_predictions - y_test) ** 2)

        # Calculate permutation importance on held-out data
        importance = engine.permutation_importance_distribution(
            model_dict,
            X_test,
            y_test
        )

        segment_importances.append(importance)

        print(
            f"Segment {segment_id}: "
            f"train MSE={train_mse:.6f}, "
            f"test MSE={test_mse:.6f}"
        )

    # Compare held-out importance across segments
    for feature_idx, feature_name in enumerate(feature_names):

        before = segment_importances[0][feature_idx]
        after = segment_importances[1][feature_idx]

        median_before = np.median(before)
        median_after = np.median(after)

        results.append({
            "seed": seed,
            "feature": feature_name,
            "importance_before": median_before,
            "importance_after": median_after,
            "importance_difference": median_after - median_before
        })


# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_dir = "reproducibility/E2_out_of_sample_20run"
import os
os.makedirs(output_dir, exist_ok=True)

results_df.to_csv(
    f"{output_dir}/out_of_sample_results.csv",
    index=False
)


# --------------------------------------------------
# 5. Aggregate results
# --------------------------------------------------

summary = results_df.groupby("feature").agg(
    before_mean=("importance_before", "mean"),
    before_std=("importance_before", "std"),
    after_mean=("importance_after", "mean"),
    after_std=("importance_after", "std"),
    difference_mean=("importance_difference", "mean"),
    difference_std=("importance_difference", "std")
)

summary.to_csv(
    f"{output_dir}/out_of_sample_summary.csv"
)

print("\nOut-of-sample importance summary:")
print(summary.round(6))

print("\nResults saved to:", output_dir)
