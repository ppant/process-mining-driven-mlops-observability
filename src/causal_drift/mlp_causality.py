# src/causal_drift/mlp_causality.py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple, Dict, Any, List
from sklearn.utils import shuffle
from scipy.stats import wilcoxon
import copy
import random

# set seeds for reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

class SimpleMLP(nn.Module):
    def __init__(self, n_in, hidden=(64,32), activation=nn.ReLU):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

class MLPCausalDrift:
    """
    Train MLP per segment and compute bootstrapped permutation importance distributions.
    Compare adjacent segments with Wilcoxon signed-rank test.
    """

    def __init__(self,
                 hidden=(64,32),
                 lr=1e-3,
                 batch_size=64,
                 epochs=200,
                 device=None,
                 perm_repeats=50,
                 perm_seed=0):
        seed_everything(perm_seed)
        self.hidden = hidden
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.perm_repeats = perm_repeats

    def fit_segment(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Train an MLP on (X,y) and return model and training info.
        X: (T, F), y: (T,)
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n_in = X.shape[1]
        model = SimpleMLP(n_in, hidden=self.hidden).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        best_model = copy.deepcopy(model.state_dict())
        best_loss = float('inf')
        patience = 15
        wait = 0
        for ep in range(self.epochs):
            model.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                out = model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item()) * xb.size(0)
            epoch_loss /= len(ds)
            # simple early stopping
            if epoch_loss < best_loss - 1e-6:
                best_loss = epoch_loss
                best_model = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break
        model.load_state_dict(best_model)
        return {"model": model, "train_loss": best_loss, "n_samples": X.shape[0], "n_features": X.shape[1]}

    def predict(self, model_dict, X: np.ndarray) -> np.ndarray:
        model = model_dict["model"]
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(X.astype(np.float32)).to(self.device)
            out = model(x).cpu().numpy()
        return out

    def permutation_importance_distribution(self, model_dict, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute permutation importance distribution per feature:
         - For each repeat: shuffle a single column in X (copy), predict, compute MSE increase (or absolute error increase).
        Returns: (n_features, n_repeats) numpy array of importances (higher = more important)
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n, f = X.shape
        base_preds = self.predict(model_dict, X)
        base_mse = np.mean((base_preds - y)**2)
        rng = np.random.RandomState(0)
        importances = np.zeros((f, self.perm_repeats), dtype=np.float32)
        for r in range(self.perm_repeats):
            for feat in range(f):
                Xp = X.copy()
                # shuffle single column
                rng.shuffle(Xp[:, feat])
                preds = self.predict(model_dict, Xp)
                mse_p = np.mean((preds - y)**2)
                importances[feat, r] = mse_p - base_mse
        return importances

    def compare_importance_distributions(self, dist_a: np.ndarray, dist_b: np.ndarray, alpha: float = 0.05):
        """
        Compare two importance distributions (f x n_repeats) using Wilcoxon signed-rank per-feature.
        Returns dict with per-feature p-values, effect (median diff), and flag boolean.
        """
        f, ra = dist_a.shape
        results = []
        for feat in range(f):
            a = dist_a[feat, :]
            b = dist_b[feat, :]
            # Wilcoxon requires paired samples; we assume same n repeats -> pair index-wise
            try:
                stat, p = wilcoxon(a, b, zero_method='wilcox', alternative='two-sided')
            except ValueError:
                # fallback if constant arrays
                p = 1.0
            median_diff = np.median(b) - np.median(a)
            # flag if p < alpha AND effect size > small threshold
            flag = (p < alpha) and (abs(median_diff) > 1e-4)
            results.append({"feature_idx": feat, "p_value": float(p), "median_diff": float(median_diff), "flag": bool(flag)})
        return results

    def analyze_segments(self, segments: List[Tuple[int,int]], X_full: np.ndarray, y_full: np.ndarray, feature_names: List[str]=None, alpha: float=0.05):
        """
        For each segment, train model, compute permutation importance distributions.
        Then compare adjacent segments and return drift report.
        segments: list of (start,end) indices (end exclusive).
        """
        seg_models = []
        seg_importances = []
        for (s,e) in segments:
            if e - s < 10:
                seg_models.append(None)
                seg_importances.append(None)
                continue
            Xseg = X_full[s:e]
            yseg = y_full[s:e]
            mdict = self.fit_segment(Xseg, yseg)
            seg_models.append(mdict)
            dist = self.permutation_importance_distribution(mdict, Xseg, yseg)
            seg_importances.append(dist)
        # compare adjacent
        drift_reports = []
        for i in range(len(segments)-1):
            a = seg_importances[i]
            b = seg_importances[i+1]
            if a is None or b is None:
                drift_reports.append({"segment_pair": (i, i+1), "drift": False, "features": []})
                continue
            res = self.compare_importance_distributions(a, b, alpha=alpha)
            # map feature idx to names if available
            feats = []
            for r in res:
                name = (feature_names[r["feature_idx"]] if feature_names else f"f{r['feature_idx']}")
                feats.append({"feature": name, **r})
            drift_flag = any([f["flag"] for f in feats])
            drift_reports.append({"segment_pair": (i, i+1), "drift": bool(drift_flag), "features": feats})
        return drift_reports
