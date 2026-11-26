"""
run_demo.py
-------------
End-to-end demo for Process-Aware MLOps (Causal Drift Detection).
Implements:
 - Synthetic time-series generation
 - PELT segmentation
 - MLP-based causal drift detection (Permutation + Wilcoxon)
 - Visualization of segmentation and feature importances

Outputs:
  data/synthetic_sales_timeseries.csv
  figures/segmentation_f0.png
  figures/importance_heatmap.png
  figures/drift_summary.txt
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.causal_drift.pelt_detector import PELTDetector
from src.causal_drift.mlp_causality import MLPCausalDrift
from src.causal_drift.evaluation_metrics import (
    precision_recall_f1,
    root_cause_explainability_index,
)

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
sns.set(style="whitegrid")
ROOT = os.getcwd()
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)

# ---------------------------------------------------------------------
# Synthetic Data Generator
# ---------------------------------------------------------------------
def generate_synthetic_timeseries(T=600, n_feats=4, drift_at=400):
    """
    Generate synthetic time-series data with one feature drifting after 'drift_at'.
    """
    np.random.seed(0)
    X = np.random.normal(size=(T, n_feats))
    target = 2 * np.sin(X[:, 0]) + 0.6 * (X[:, 1] ** 2) + 0.01 * np.arange(T)

    # Inject drift: feature f0 and target shift
    X[drift_at:, 0] += 2.5
    target[drift_at:] += 2.5

    idx = pd.date_range("2023-01-01", periods=T, freq="h")
    df = pd.DataFrame(X, index=idx, columns=[f"f{i}" for i in range(n_feats)])
    df["target"] = target
    df.to_csv(os.path.join(ROOT, "data", "synthetic_sales_timeseries.csv"))
    return df, drift_at


# ---------------------------------------------------------------------
# Main Demo
# ---------------------------------------------------------------------
def main():
    df, drift_at = generate_synthetic_timeseries()
    print(f"Synthetic data generated with drift at index {drift_at}")

    # ---------------- PELT Segmentation ----------------
    X = df[[c for c in df.columns if c != "target"]].values
    pelt = PELTDetector(model="rbf", penalty=8, min_size=30)
    bkps = pelt.detect(X)
    segs = pelt.get_segments()
    print(f"Detected {len(segs)} segments -> breakpoints: {bkps}")

        # ---------------- Improved Segmentation Plot ----------------
    plt.rcParams.update({"font.size": 12})

    plt.figure(figsize=(8, 4))

    # Time series
    plt.plot(df.index, df["f0"], linewidth=1.2, color="#2C5AA0", label="Feature f0")

    # True injected drift
    true_drift_time = df.index[drift_at]
    plt.axvline(
        true_drift_time,
        color="red",
        linestyle="--",
        linewidth=2,
        label="True Drift",
    )

    # Detected breakpoints
    first = True
    # Detect boundary corresponding to true drift
    detected_time = None

    # Remove final boundary (end of signal)
    detected_breakpoints = [bp for bp in bkps if bp < len(df)]

    # Plot only meaningful detected drift (exclude final point)
    for bp in detected_breakpoints:
        if abs(bp - drift_at) < 5:  # small tolerance
            detected_time = df.index[bp]
            plt.axvline(
                detected_time,
                color="black",
                linestyle="-",
                linewidth=1.8,
                label="Detected Drift",
            )
            break

    plt.xlabel("Time")
    plt.ylabel("Feature Value")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(ROOT, "figures", "segmentation_f0.png"),
        dpi=300,
    )
    plt.close()

    # ---------------- MLP + Permutation + Wilcoxon ----------------
    engine = MLPCausalDrift(
        hidden=(64, 32),
        lr=1e-3,
        batch_size=64,
        epochs=100,
        perm_repeats=40,
    )

    drift_reports = engine.analyze_segments(
        segs,
        X,
        df["target"].values,
        feature_names=[c for c in df.columns if c != "target"],
        alpha=0.05,
    )

    # Save drift summary
    drift_file = os.path.join(ROOT, "figures", "drift_summary.txt")
    with open(drift_file, "w") as fh:
        for r in drift_reports:
            fh.write(str(r) + "\n")
    print(f"Drift analysis complete. Summary written to {drift_file}")

    # ---------------- Median Permutation Importance Heatmap ----------------
    medians = []
    for (s, e) in segs:
        if e - s < 10:
            medians.append([np.nan] * (X.shape[1]))
            continue
        mdict = engine.fit_segment(X[s:e], df["target"].values[s:e])
        dist = engine.permutation_importance_distribution(
            mdict, X[s:e], df["target"].values[s:e]
        )
        medians.append(list(np.median(dist, axis=1)))
    med = np.vstack(medians)

    # ---------------- Improved Heatmap ----------------
    vmin = np.nanmin(med)
    vmax = np.nanmax(med)

    plt.rcParams.update({"font.size": 12})

    plt.figure(figsize=(7, 4))

    feature_names = [c for c in df.columns if c != "target"]
    xticks = ["Pre-Drift", "Post-Drift"]


    ax= sns.heatmap(
        med.T,
        yticklabels=feature_names,
        xticklabels=xticks,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": "Median Permutation Importance"},
        linewidths=0.3,
        linecolor="white",
    )


    plt.xlabel("Segments")
    plt.ylabel("Features", fontsize=11)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)

    plt.tight_layout()

    heatmap_path = os.path.join(ROOT, "figures", "importance_heatmap.png")
    plt.savefig(heatmap_path, dpi=300)
    plt.close()

    print(f"Saved heatmap to {heatmap_path}")


    # ---------------- Evaluation Example ----------------
    # True drift between segment containing drift_at and next
    true_segment = next(i for i, (s, e) in enumerate(segs) if s <= drift_at < e)
    true_pair = (true_segment, true_segment + 1)
    detected_pairs = [r["segment_pair"] for r in drift_reports if r["drift"]]
    prec, rec, f1 = precision_recall_f1([true_pair], detected_pairs, tol=0)
    print(f"Precision={prec:.2f}, Recall={rec:.2f}, F1={f1:.2f}")

    # Root Cause Explainability Index (RCEI)
    detected_feats = []
    for r in drift_reports:
        if r["segment_pair"] == true_pair and r["drift"]:
            detected_feats = [f["feature"] for f in r["features"] if f["flag"]]
    true_causes = ["f0"]
    rcei = root_cause_explainability_index(detected_feats, true_causes)
    print(f"RCEI={rcei:.2f}")

    print("\nDemo finished successfully.")
    print(f"Artifacts saved in: {os.path.join(ROOT, 'figures')} and {os.path.join(ROOT, 'data')}")


if __name__ == "__main__":
    main()
