# Reproducibility Guide

This document provides the step-by-step procedure for reproducing the computational experiments associated with:

**Process Mining Driven Observability for Self-Adaptive MLOps Pipelines**

The procedure focuses on the local, reproducible experimental artifacts contained in this repository.

## 1. Environment

The experiments use a Conda environment based on Python 3.10.

Create the environment:

```bash
bash setup_env_mac.sh
```

Activate:

```bash
conda activate process-aware-mlops
```

Verify:

```bash
python --version
```

Verify the principal dependencies:

```bash
python -c "import numpy, pandas, scipy, sklearn, matplotlib, ruptures, pm4py; print('Environment OK')"
```

If the environment already exists:

```bash
# Re-run the setup script if you need to install the listed dependencies.
```

## 2. Start From a Clean Checkout

```bash
git clone <repository-url>
cd process-aware-mlops
```

Then create and activate the environment as described above.

## 3. Run the Causal Drift Demonstration

Run:

```bash
python run_demo.py
```

The demonstration performs the main causal drift workflow:

```text
Synthetic Data
      |
      v
PELT Segmentation
      |
      v
MLP Causal Analysis
      |
      v
Permutation Importance
      |
      v
Drift Evaluation
      |
      v
Figures and Summary
```

Expected artifacts are written under:

```text
data/
figures/
```

Important generated files include:

```text
figures/segmentation_f0.png
figures/importance_heatmap.png
figures/drift_summary.txt
```

## 4. Run the Process-Mining Demonstration

Run:

```bash
python process_mining_demo.py
```

The process-mining demonstration works with the synthetic MLOps pipeline event log.

The event log is stored under:

```text
data/synthetic_pipeline_event_log.csv
```

The event data represent pipeline executions that can be analyzed for operational deviations.

## 5. Run the Notebooks

Start Jupyter:

```bash
jupyter notebook
```

Execute the notebooks in the following conceptual order:

```text
01_generate_synthetic_data.ipynb
        |
        v
02_detect_drift_MLP_PELT.ipynb
        |
        v
03_process_mining_PM4Py.ipynb
        |
        v
04_observability_framework_integration.ipynb
```

The notebooks provide a more granular view of the individual experimental stages than the end-to-end scripts.

## 6. Verify the Drift Experiment

The synthetic experiment contains an injected drift boundary.

The segmentation result should be inspected using:

```text
figures/segmentation_f0.png
```

The feature attribution result should be inspected using:

```text
figures/importance_heatmap.png
```

The textual drift summary is available in:

```text
figures/drift_summary.txt
```

## 7. Verify the Process Analysis

The process analysis uses:

```text
data/synthetic_pipeline_event_log.csv
```

The analysis considers:

```text
Missing stages
Execution-order violations
Training delays
```

These indicators are combined into a process deviation score.

## 8. Verify Drift-Process Alignment

The process-aware experiment aligns drift boundaries with pipeline execution timestamps.

The resulting figure is:

```text
figures/deviation_score_drift_alignment.png
```

The figure should be inspected to compare process deviation behavior before and after the detected drift boundary.

## 9. Reproduction Boundary

The local experiments do not require access to the proprietary manufacturing environment described in the paper.

The industrial case study uses enterprise Azure ML infrastructure and enterprise data that are not distributed in this repository.

Therefore, the following distinction should be maintained:

```text
Repository
   |
   +-- Reproducible local experiments
   |      |
   |      +-- Synthetic data
   |      +-- Drift detection
   |      +-- Process analysis
   |      +-- Drift-process alignment
   |
   +-- Industrial case study
          |
          +-- Enterprise Azure ML environment
          +-- Proprietary manufacturing data
          +-- Not distributed
```

## 10. Reproducibility Checklist

Before considering the local reproduction complete, verify:

```text
[ ] Conda environment created
[ ] Python version verified
[ ] Required dependencies imported successfully
[ ] run_demo.py executes
[ ] Synthetic drift output generated
[ ] segmentation_f0.png generated
[ ] importance_heatmap.png generated
[ ] drift_summary.txt generated
[ ] Synthetic pipeline event log available
[ ] process_mining_demo.py executes
[ ] Notebook 03 process analysis executes
[ ] Drift-process alignment output generated
```


## 11. Scope and limitations

The repository includes the synthetic datasets and scripts currently available for public release. It does not include proprietary manufacturing data, internal enterprise logs, Azure ML credentials, or production deployment artifacts. The industrial case study in the paper therefore cannot be reproduced from this repository alone.

The supplied code is released as research material. Depending on the local Python, operating-system and dependency versions, minor environment adjustments may be necessary.
