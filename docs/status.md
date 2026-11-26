# Project Status

This repository contains the implementation and experimental artifacts associated with:

**Process Mining Driven Observability for Self-Adaptive MLOps Pipelines**

## Current Repository Scope

The repository contains the implementation and artifacts for:

- PELT-based segmentation
- MLP-based non-linear causal drift analysis
- Feature-level drift attribution
- Synthetic MLOps pipeline event-log analysis
- Process deviation scoring
- Drift-process alignment
- Experimental figures and summaries

## Main Components

```text
src/causal_drift/
    pelt_detector.py
    mlp_causality.py
    evaluation_metrics.py

src/process_mining/
    event_log_utils.py
    conformance_checker.py

run_demo.py
process_mining_demo.py
```

## Experimental Artifacts

```text
data/synthetic_pipeline_event_log.csv

figures/segmentation_f0.png
figures/importance_heatmap.png
figures/deviation_score_drift_alignment.png
figures/drift_summary.txt
```

## Reproducibility

The repository provides:

```text
environment.yml
setup_env_mac.sh
```

for environment setup.

The local experiments use synthetic data and do not require access to the proprietary enterprise environment described in the industrial case study.

## Paper Alignment

The repository artifacts correspond to the causal drift, process analysis, and process-aware observability experiments described in the paper.
The industrial Azure ML case study described in the paper uses enterprise infrastructure and data that are not distributed with this repository.

## Documentation

Additional documentation supporting reproduction and interpretation of the experiments is available in `docs/`:

- [`docs/reproducibility.md`](docs/reproducibility.md) — Environment setup and step-by-step instructions for reproducing the experiments.
- [`docs/experimental_artifacts.md`](docs/experimental_artifacts.md) — Description of datasets, generated artifacts, analysis outputs, and experiment results.
- [`docs/figures.md`](docs/figures.md) — Mapping between generated figures and the figures/results reported in the paper.
- [`docs/status.md`](docs/status.md) —  Implementation status of the repository.