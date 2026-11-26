#!/usr/bin/env bash
set -euo pipefail

# ------------------ Enable conda in this non-interactive shell ------------------
if ! command -v conda >/dev/null 2>&1; then
  echo "❌ 'conda' not found on PATH. Open a terminal where conda is available (base env)."
  exit 1
fi

# Initialize conda for bash in this process
eval "$(conda shell.bash hook)" || {
  # Fallback to sourcing conda.sh via conda info --base
  CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [ -n "${CONDA_BASE:-}" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_BASE/etc/profile.d/conda.sh"
  else
    echo "❌ Could not initialize conda. Try: source \"\$(conda info --base)/etc/profile.d/conda.sh\" and re-run."
    exit 1
  fi
}

# ------------------ Create and activate env ------------------
ENV_NAME="process-aware-mlops"
PY_VER="3.10"

if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "ℹ️  Conda env '${ENV_NAME}' already exists."
else
  echo "=== Creating conda env '${ENV_NAME}' (Python ${PY_VER}) ==="
  conda create -y -n "${ENV_NAME}" "python=${PY_VER}"
fi

echo "=== Activating env '${ENV_NAME}' ==="
conda activate "${ENV_NAME}"

# Prevent user-site from leaking packages
export PYTHONNOUSERSITE=1

echo "=== Upgrading pip & build tools ==="
python -m pip install --upgrade pip wheel setuptools

echo "=== Core scientific stack ==="
python -m pip install numpy pandas scikit-learn scipy matplotlib seaborn tqdm loguru joblib pyyaml

echo "=== Drift detection & time series ==="
python -m pip install ruptures==1.1.9 statsmodels==0.14.3

echo "=== PyTorch (Apple Silicon / CPU wheel; Metal backend optional) ==="
python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cpu

echo "=== Process mining stack ==="
# Graphviz binaries + python wrapper via conda-forge (ARM64-friendly)
conda install -y -c conda-forge graphviz python-graphviz networkx=3.3
# pm4py via pip (conda lacks osx-arm64 build)
python -m pip install pm4py==2.7.11.12

echo "=== Viz & explainability ==="
python -m pip install shap plotly dash

echo "=== Jupyter kernel ==="
python -m pip install notebook jupyterlab ipykernel
python -m ipykernel install --user --name "${ENV_NAME}" --display-name "Process-Aware MLOps"

echo "=== Verifying key packages ==="
python - <<'PY'
import sys, site
print("Interpreter:", sys.executable)
print("User site enabled:", site.ENABLE_USER_SITE)
import torch, ruptures, pm4py, networkx, graphviz
print("Torch:", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
print("ruptures:", ruptures.__version__)
print("pm4py:", pm4py.__version__)
import networkx as nx
print("networkx:", nx.__version__)
print("graphviz(py):", graphviz.__version__)
print("✅ Environment setup complete.")
PY

echo
echo "To start working next time:"
echo "    conda activate ${ENV_NAME}"
