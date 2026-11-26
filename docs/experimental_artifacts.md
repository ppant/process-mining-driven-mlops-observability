# Experimental Artifacts

This document describes the experimental artifacts contained in the repository and their relationship to the research paper.

## 1. Experimental Components

The local experimental implementation contains two main analytical components:

```text
                Experimental Data
                       |
          +------------+------------+
          |                         |
          v                         v
   Causal Drift Analysis      Process Analysis
          |                         |
          v                         v
   PELT + MLP                 Event Logs
          |                         |
          v                         v
 Drift Attribution          Deviation Metrics
          |                         |
          +------------+------------+
                       |
                       v
             Drift-Process Alignment
                       |
                       v
           Process-Aware Observability
```

## 2. Synthetic Drift Experiment

The synthetic time-series experiment provides a controlled setting in which drift is introduced at a known point.

The purpose is to evaluate whether the causal drift pipeline can:

- identify the change point
- compare behavior across segments
- identify changes in feature importance
- provide feature-level attribution for the detected drift

The main implementation is available through:

```text
run_demo.py
```

and:

```text
notebooks/01_generate_synthetic_data.ipynb
notebooks/02_detect_drift_MLP_PELT.ipynb
```

## 3. PELT Segmentation

The time series is segmented using PELT.

```text
Input Time Series
       |
       v
      PELT
       |
       +---- Pre-Drift Segment
       |
       +---- Post-Drift Segment
```

The detected segmentation is visualized in:

```text
figures/segmentation_f0.png
```

## 4. MLP-Based Causal Drift Analysis

Within each segment, MLP-based models are used to learn relationships between variables.

Feature importance is then compared between segments.

```text
Pre-Drift Data
      |
      v
MLP Model
      |
      v
Feature Importance
      |
      +----------------+
                       |
                       v
                 Compare
                       ^
                       |
      +----------------+
      |
      v
Post-Drift Data
      |
      v
MLP Model
      |
      v
Feature Importance
```

The resulting feature-importance visualization is:

```text
figures/importance_heatmap.png
```

## 5. Process Event Log

The process-level experiment uses a synthetic MLOps pipeline event log.

The event representation includes:

```text
caseID
activity
timestamp
performer
metrics
metadata
```

The pipeline activities represent stages such as:

```text
Ingest
Validate
Train
Evaluate
Deploy
```

The event log is:

```text
data/synthetic_pipeline_event_log.csv
```

## 6. Process Deviation Analysis

The process analysis identifies lightweight deviations in pipeline execution.

The current experimental indicators are:

```text
Missing stages
Execution-order violations
Training delays
```

These are aggregated into a process deviation score.

The approach is deliberately lightweight and implementation-independent compared with formal Petri-net conformance measures.

## 7. Drift-Process Alignment

The detected drift boundary is mapped to pipeline execution timestamps.

Pipeline executions are separated into:

```text
Pre-Drift
Post-Drift
```

The corresponding process deviation scores are then compared.

```text
Drift Boundary
      |
      v
+----------------------+----------------------+
|      Pre-Drift      |      Post-Drift      |
+----------------------+----------------------+
          |                       |
          v                       v
   Deviation Scores        Deviation Scores
          |                       |
          +-----------+-----------+
                      |
                      v
                  Analysis
```

The resulting artifact is:

```text
figures/deviation_score_drift_alignment.png
```

## 8. Main Experimental Figures

| Artifact | Purpose |
|---|---|
| `segmentation_f0.png` | Synthetic time series and PELT change-point detection |
| `importance_heatmap.png` | Pre-drift/post-drift feature importance |
| `deviation_score_drift_alignment.png` | Process deviations before and after drift |
| `drift_summary.txt` | Textual drift-analysis summary |

## 9. Relation to Reported Paper Results

The paper reports comparative detection and recovery results and an industrial case study in addition to the synthetic and process-level experiments.

The local repository artifacts primarily support the computational workflow for:

- causal drift detection
- feature-level attribution
- process-level deviation analysis
- drift-process alignment

The enterprise Azure ML case study uses proprietary infrastructure and data and is therefore not reproduced from the local synthetic artifacts.

## 10. Interpretation

The central experimental observation is that concept drift can be viewed not only as a change in data or model behavior, but also in relation to changes in pipeline execution behavior.

The process-aware analysis therefore provides an additional operational context for detected drift.

The experimental results reported in the paper show a broader range of process deviation scores after the detected drift boundary than before it.
