import pandas as pd
from pathlib import Path

from src.causal_drift.pelt_detector import PELTDetector

DATA_FILE = Path(
    "data/gradual_drift/gradual_drift_datasets.csv"
)

OUTPUT_DIR = Path("reproducibility/E4_gradual_drift")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

results = []

for seed, group in df.groupby("dataset_seed"):

    group = group.sort_values("time_index")

    X = group[["f0", "f1", "f2", "f3"]].values

    detector = PELTDetector(
        model="rbf",
        penalty=8,
        min_size=30
    )

    breakpoints = detector.detect(X[:, 0])
    segments = detector.get_segments()

    results.append({
        "dataset_seed": seed,
        "breakpoints": str(breakpoints),
        "segments": str(segments),
        "number_of_breakpoints": len(breakpoints) - 1
    })

    print(f"\nDataset seed: {seed}")
    print("Breakpoints:", breakpoints)
    print("Segments:", segments)


results_df = pd.DataFrame(results)

output_file = OUTPUT_DIR / "e4_pelt_results.csv"
results_df.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("E4-A PELT SUMMARY")
print("=" * 60)

print("Datasets:", len(results_df))
print(
    "Average number of internal breakpoints:",
    results_df["number_of_breakpoints"].mean()
)
print(
    "Minimum:",
    results_df["number_of_breakpoints"].min()
)
print(
    "Maximum:",
    results_df["number_of_breakpoints"].max()
)

print("\nResults saved to:", output_file)
