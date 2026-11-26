# src/causal_drift/pelt_detector.py
import numpy as np
import ruptures as rpt
from typing import List, Tuple

class PELTDetector:
    """
    Wrapper for ruptures.Pelt segmentation on multivariate series.
    Input: X shape (T, n_features)
    """

    def __init__(self, model: str = "rbf", penalty: float = 10.0, min_size: int = 30):
        self.model = model
        self.penalty = penalty
        self.min_size = min_size
        self.bkps = None

    def detect(self, X: np.ndarray) -> List[int]:
        """
        Runs PELT; returns breakpoints list (indices). Ruptures returns final bkp == len(X).
        """
        if X.ndim == 1:
            X2 = X.reshape(-1, 1)
        else:
            X2 = X
        algo = rpt.Pelt(model=self.model, min_size=self.min_size).fit(X2)
        bkps = algo.predict(pen=self.penalty)
        # bkps are endpoints (1-based length), convert to 0-based indices if needed
        self.bkps = bkps
        return bkps

    def get_segments(self) -> List[Tuple[int,int]]:
        """
        Convert bkps to (start, end) pairs. end is exclusive (Python slice convention).
        """
        if self.bkps is None:
            return []
        segs = []
        start = 0
        for b in self.bkps:
            end = b
            segs.append((start, end))
            start = end
        return segs
