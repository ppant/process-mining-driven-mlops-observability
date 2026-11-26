import numpy as np
import pandas as pd
from pathlib import Path


def generate_controlled_drift(T=600, n_feats=4, drift_at=400):
    """
    Controlled drift scenario:
    - Generate normally distributed features.
    - Apply a +2.5 shift to f0 after drift_at.
    - Recalculate the target using the modified features.
    - Do not inject an independent target shift.
    """
    np.random.seed(0)

    X = np.random.normal(size=(T, n_feats))

    # Inject drift into f0 first
    X[drift_at:, 0] += 2.5

    # Recalculate target using the modified features
    target = (
        2 * np.sin(X[:, 0])
        + 0.6 * (X[:, 1] ** 2)
        + 0.01 * np.arange(T)
    )

    data = pd.DataFrame(
        X,
        columns=[f"f{i}" for i in range(n_feats)]
    )
    data["target"] = target
    data["timestamp"] = pd.date_range(
        start="2023-01-01",
        periods=T,
        freq="h"
    )

    return data


if __name__ == "__main__":
    output_dir = Path("data/controlled_drift")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_controlled_drift()

    output_file = output_dir / "controlled_drift_timeseries.csv"
    df.to_csv(output_file, index=False)

    print(f"Generated controlled drift dataset: {output_file}")
    print(f"Shape: {df.shape}")
    print("Drift location: index 400")
    print("Intervention: f0 shifted by +2.5")
    print("Independent target shift: None")	
