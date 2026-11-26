import numpy as np
import pandas as pd

from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift


# Load controlled dataset
df = pd.read_csv(
    "data/controlled_drift/controlled_drift_timeseries.csv"
)

features = ["f0", "f1", "f2", "f3"]
X = df[features].values
y = df["target"].values


# Detect segments
detector = PELTDetector(
    model="rbf",
    penalty=8,
    min_size=30
)

detector.detect(X[:, 0])
segments = detector.get_segments()

print("Segments:", segments)


# Initialize existing MLP implementation
engine = MLPCausalDrift(
    hidden=(64, 32),
    lr=1e-3,
    batch_size=64,
    epochs=100,
    perm_repeats=40,
    perm_seed=11
)


# Calculate importance distributions independently
importance_distributions = []

for idx, (start, end) in enumerate(segments):

    X_segment = X[start:end]
    y_segment = y[start:end]

    model_dict = engine.fit_segment(X_segment, y_segment)

    importance = engine.permutation_importance_distribution(
        model_dict,
        X_segment,
        y_segment
    )

    importance_distributions.append(importance)

    print(f"\nSegment {idx}: ({start}, {end})")
    print(f"Training MSE: {model_dict['train_loss']:.6f}")

    for i, feature in enumerate(features):
        values = importance[i]

        print(
            f"{feature}: "
            f"median={np.median(values):.6f}, "
            f"mean={np.mean(values):.6f}, "
            f"std={np.std(values):.6f}, "
            f"min={np.min(values):.6f}, "
            f"max={np.max(values):.6f}"
        )


# Compare segment-level importance
print("\nImportance comparison: Segment 1 - Segment 0")

for i, feature in enumerate(features):

    before = importance_distributions[0][i]
    after = importance_distributions[1][i]

    median_before = np.median(before)
    median_after = np.median(after)

    print(
        f"{feature}: "
        f"before={median_before:.6f}, "
        f"after={median_after:.6f}, "
        f"difference={median_after - median_before:.6f}"
    )
