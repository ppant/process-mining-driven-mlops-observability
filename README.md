# Process Mining Driven Observability for Self-Adaptive MLOps Pipelines

This repository contains the implementation and experimental artifacts accompanying the research paper:

**Process Mining Driven Observability for Self-Adaptive MLOps Pipelines**

The work presents a process-mining-driven observability framework that combines:

- PELT-based change-point detection
- MLP-based non-linear causal drift detection
- Feature-level drift attribution
- MLOps pipeline event-log analysis
- Process deviation analysis
- Drift-process alignment
- MAPE-K-based adaptive control

The objective is to connect data/model-level concept drift with the operational behavior of MLOps pipelines.

The paper describes the framework, experimental design, results, limitations, and industrial case study. This repository provides the reproducible research implementation and experimental artifacts associated with the work.

## 1. Framework Overview

The framework treats an MLOps pipeline as an event-driven process and combines data-level drift analysis with process-level execution analysis.

```text
                    +----------------------+
                    |    Time-Series Data  |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    |   PELT Segmentation  |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    | MLP-Based Non-Linear |
                    |   Causal Modeling   |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    | Drift Detection and |
                    | Feature Attribution |
                    +----------+-----------+
                               |
                               | Drift Boundary
                               v
                    +----------------------+
                    | Drift-Process        |
                    | Alignment            |
                    +----------+-----------+
                               ^
                               |
             +-----------------+------------------+
             |                                    |
             |                                    |
+------------+-------------+          +-----------+------------+
| MLOps Pipeline Event Log |          | Process Deviation     |
|                          |          | Analysis               |
| Ingest                   |          | Missing stages         |
| Validate                 |          | Order violations       |
| Train                    |          | Training delays        |
| Evaluate                 |          |                        |
| Deploy                   |          | Deviation score        |
+--------------------------+          +------------------------+
                               |
                               v
                    +----------------------+
                    | Process-Aware        |
                    | Observability        |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    | Adaptive Control      |
                    | MAPE-K                |
                    +----------------------+
```

The architecture in the paper consists of a log collection layer, process analysis, causal drift detection, adaptive control, and visualization/knowledge components.

## 2. Repository Structure

```text
process-mining-driven-mlops-observability/
├── data/                  # Synthetic time-series and pipeline event-log data
├── docs/                  # Reproducibility, artifact and figure documentation
├── experiments/           # Additional controlled and validation experiments
├── figures/               # Generated figures, summaries and result tables
├── notebooks/             # Drift and process-mining notebooks
├── reproducibility/       # Experiment-specific result artifacts
├── src/
│   ├── causal_drift/      # PELT and MLP-based drift analysis
│   └── process_mining/    # Event-log and conformance utilities
├── draw/                  # Editable architecture diagram and exports
├── run_demo.py
├── process_mining_demo.py
├── requirements.txt
├── setup_env_mac.sh
├── LICENSE
└── README.md
```

The repository contains the code and synthetic artifacts available at the time of release. It does not include the proprietary manufacturing data, internal company event logs, or enterprise Azure ML configuration used in the industrial case study.

## 3. Environment

The codebase was developed for Python 3.10. A macOS Conda setup helper is included:

```bash
bash setup_env_mac.sh
conda activate process-aware-mlops
```

The script installs the main scientific, drift-detection, MLP and process-mining dependencies. Alternatively, install the pinned packages listed in `requirements.txt` in a Python 3.10 environment.

Dependency resolution can vary by operating system and package availability. The environment setup has not been verified on every platform. Azure ML-specific packages are listed in `requirements.txt` for reference; the local synthetic demonstrations do not require access to the organization's Azure ML environment.

## 4. Reproduction Workflow

The main experimental workflow can be reproduced in the following order:

```text
01_generate_synthetic_data.ipynb
              |
              v
02_detect_drift_MLP_PELT.ipynb
              |
              v
03_process_mining_PM4Py.ipynb

```

The corresponding script-based demonstrations are:

```bash
python run_demo.py
python process_mining_demo.py
```

A detailed reproduction procedure is provided in:

```text
docs/reproducibility.md
```

## 5. Causal Drift Detection

The causal drift component uses a two-stage approach.

### Stage 1: PELT segmentation

The time series is segmented using the Pruned Exact Linear Time (PELT) algorithm.

```text
Time Series
     |
     v
PELT
     |
     +---- Segment 1
     |
     +---- Segment 2
     |
     +---- ...
```

### Stage 2: MLP-based causal modeling

Within each segment, MLP-based models are used to learn relationships between input variables and selected performance targets.

Changes in the learned relationships are evaluated using feature importance and statistical comparison.

The implementation includes:

```text
src/causal_drift/pelt_detector.py
src/causal_drift/mlp_causality.py
src/causal_drift/evaluation_metrics.py
```

The workflow produces both a detected drift boundary and feature-level information that can be used to interpret the detected change.

## 6. Process-Level Analysis

The process component works with MLOps pipeline event logs.

The event representation follows the structure described in the paper:

```text
caseID
activity
timestamp
performer
metrics
metadata
```

A pipeline execution can contain activities such as:

```text
Ingest
   |
Validate
   |
Train
   |
Evaluate
   |
Deploy
```

The process-level analysis considers lightweight operational deviations including:

- missing stages
- execution-order violations
- training delays

These indicators are combined into a process deviation score.

The synthetic pipeline event log is stored under:

```text
data/synthetic_pipeline_event_log.csv
```

Process-mining utilities are located under:

```text
src/process_mining/
```

## 7. Drift-Process Alignment

The process-aware part of the experiment aligns detected drift boundaries with pipeline execution timestamps.

```text
                       Detected Drift
                             |
                             v
Time  -------------------------------------------------->

       Pre-Drift                     Post-Drift
          |                              |
          v                              v
   Pipeline Runs                 Pipeline Runs
          |                              |
          v                              v
Deviation Score                Deviation Score
          \                              /
           \                            /
            +------ Comparison --------+
```

This makes it possible to examine whether changes detected at the data/model level are accompanied by changes in pipeline execution behavior.

The generated alignment figure is:

```text
figures/deviation_score_drift_alignment.png
```

The paper reports that pre-drift executions have a deviation score of zero, while post-drift executions show a broader range of deviations.

## 8. Generated Experimental Artifacts

The `figures/` directory contains the main generated artifacts used in the paper.

### Segmentation

```text
figures/segmentation_f0.png
```

Shows the synthetic time series, injected drift, and PELT-detected change point.

### Feature importance

```text
figures/importance_heatmap.png
```

Shows median permutation importance across pre-drift and post-drift segments.

### Drift summary

```text
figures/drift_summary.txt
```

Contains the textual summary produced by the drift analysis.

### Drift-process alignment

```text
figures/deviation_score_drift_alignment.png
```

Shows process deviation scores before and after the detected drift boundary.

## 9. Notebooks

### 01_generate_synthetic_data.ipynb

Generates the synthetic data used for the controlled drift experiment.

### 02_detect_drift_MLP_PELT.ipynb

Demonstrates:

```text
Time-Series Data
       |
       v
PELT Segmentation
       |
       v
MLP-Based Modeling
       |
       v
Permutation Importance
       |
       v
Statistical Comparison
       |
       v
Drift Attribution
```

### 03_process_mining_PM4Py.ipynb

Loads and analyzes the synthetic MLOps pipeline event log using PM4Py and the repository's process-mining utilities.

## 10. Relationship to the Paper

| Paper component | Repository artifact |
|---|---|
| PELT segmentation | `src/causal_drift/pelt_detector.py` |
| MLP-based causal modeling | `src/causal_drift/mlp_causality.py` |
| Evaluation metrics | `src/causal_drift/evaluation_metrics.py` |
| Synthetic drift experiment | `run_demo.py` and notebooks |
| Pipeline event log | `data/synthetic_pipeline_event_log.csv` |
| Process mining | `src/process_mining/` and Notebook 03 |
| Drift-process alignment | Notebook 03 and generated figures |
| Experimental figures | `figures/` |

The framework architecture and experimental workflow correspond to the framework and methodology described in the paper.

## 11. Industrial Azure ML Case Study

The paper also presents an industrial manufacturing sales-forecasting case study.

That environment uses enterprise infrastructure including Azure Machine Learning, Azure Data Factory, MLflow, Azure Container Registry, and Azure Kubernetes Service.

The enterprise data and infrastructure used for the industrial case study are not included in this repository.

Consequently:

- the local repository experiments are reproducible using the supplied code and synthetic data
- the industrial case-study environment is described in the paper but is not reproduced locally
- proprietary enterprise data are not distributed with this repository

The industrial case study should therefore be treated as supporting evidence for the framework rather than as a directly reproducible local experiment.

## 12. Reproducibility Scope

This repository is intended to allow a researcher to reproduce the computational workflow associated with the experimental work presented in the paper.

The reproducible local scope includes:

- synthetic time-series generation
- controlled drift injection
- PELT segmentation
- MLP-based causal modeling
- feature-level drift attribution
- synthetic MLOps event-log generation
- process deviation analysis
- drift-process alignment
- generation of the associated experimental figures and summaries

The industrial Azure ML environment and proprietary manufacturing data are outside the local reproducibility scope.

## 13. Paper

**Process Mining Driven Observability for Self-Adaptive MLOps Pipelines**

This repository accompanies the research paper and contains the implementation and experimental artifacts used to support the reported analysis.


## 14. Public-release scope and limitations

This repository is a release of the codebase and artifacts currently available to the authors. It is provided to support inspection and reproduction of the included synthetic experiments; it should not be interpreted as a complete reproduction package for the proprietary industrial case study.

The repository does not distribute:
- manufacturing sales data or other company-confidential datasets;
- internal enterprise event logs, credentials, connection strings or deployment configuration;
- proprietary Azure ML resources or production pipeline artifacts.

The included scripts and notebooks are research artifacts. Their execution may require environment-specific adjustments. Results in the paper that depend on the industrial Azure ML development environment cannot be independently reproduced from this public repository alone.
