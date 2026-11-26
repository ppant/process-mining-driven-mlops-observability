import numpy as np
import pandas as pd
from pathlib import Path

# Experiment configuration
T = 600
N_FEATURES = 4

DRIFT_START = 350
DRIFT_END = 450
DRIFT_MAGNITUDE = 2.5

DATASET_SEEDS = range(201, 211)

OUTPUT_DIR = Path("data/gradual_drift")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_gradual_dataset(seed):
    rng = np.random.default_rng(seed)

    # Generate independent features
    X = rng.normal(size=(T, N_FEATURES))

    # Gradual linear drift in f0
    drift_fraction = np.clip(
        (np.arange(T) - DRIFT_START)
        / (DRIFT_END - DRIFT_START),
        0,
        1
    )

    drift_component = DRIFT_MAGNITUDE * drift_fraction

    X[:, 0] += drift_component

    # Recalculate target from modified features
    target = (
        2 * np.sin(X[:, 0])
        + 0.6 * (X[:, 1] ** 2)
        + 0.01 * np.arange(T)
    )

    df = pd.DataFrame(
        X,
        columns=[f"f{i}" for i in range(N_FEATURES)]
    )

    df["target"] = target
    df["time_index"] = np.arange(T)
    df["drift_fraction"] = drift_fraction
    df["drift_component"] = drift_component
    df["dataset_seed"] = seed

    return df


# Generate independent datasets
all_datasets = []

for seed in DATASET_SEEDS:
    df = generate_gradual_dataset(seed)
    all_datasets.append(df)

    print(
        f"Generated dataset seed={seed}, "
        f"shape={df.shape}"
    )

# Save combined dataset
combined = pd.concat(all_datasets, ignore_index=True)

output_file = OUTPUT_DIR / "gradual_drift_datasets.csv"
combined.to_csv(output_file, index=False)

print("\nE4 dataset generation completed.")
print(f"Total datasets: {len(DATASET_SEEDS)}")
print(f"Total observations: {len(combined)}")
print(f"Drift interval: [{DRIFT_START}, {DRIFT_END}]")
print(f"Maximum shift: {DRIFT_MAGNITUDE}")
print(f"Saved to: {output_file}")
