import numpy as np
import pandas as pd

from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift


# 1. Load controlled dataset
df = pd.read_csv(
    "data/controlled_drift/controlled_drift_timeseries.csv"
)

feature_names = ["f0", "f1", "f2", "f3"]

X = df[feature_names].values
y = df["target"].values


# 2. PELT segmentation
detector = PELTDetector(
    model="rbf",
    penalty=8,
    min_size=30
)

breakpoints = detector.detect(X[:, 0])
segments = detector.get_segments()

print("\nDetected breakpoints:")
print(breakpoints)

print("\nDetected segments:")
print(segments)


# 3. MLP-based feature attribution
engine = MLPCausalDrift(
    hidden=(64, 32),
    lr=1e-3,
    batch_size=64,
    epochs=100,
    perm_repeats=40,
    perm_seed=11
)

reports = engine.analyze_segments(
    segments,
    X,
    y,
    feature_names=feature_names,
    alpha=0.05
)


# 4. Display results
print("\nFeature attribution results:")

for report in reports:
    print(f"\nSegment pair: {report['segment_pair']}")
    print(f"Drift detected: {report['drift']}")

    for feature in report["features"]:
        print(
            f"{feature['feature']}: "
            f"p={feature['p_value']:.6e}, "
            f"median_diff={feature['median_diff']:.6f}, "
            f"flag={feature['flag']}"
        )
