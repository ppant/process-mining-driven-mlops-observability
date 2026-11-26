# src/causal_drift/evaluation_metrics.py
from typing import Iterable, List, Tuple, Union
import numpy as np
from sklearn.metrics import mean_squared_error

Event = Union[int, Tuple[int, ...]]

def mse(y_true, y_pred):
    return float(mean_squared_error(y_true, y_pred))

def _is_tuple_event(ev):
    return isinstance(ev, (tuple, list))

def _match_event(true_ev: Event, det_ev: Event, tol: int = 0) -> bool:
    """
    Returns True if detected event `det_ev` matches `true_ev`.
    Supports numeric events and tuple events (e.g., (seg_i, seg_j)).
    tol applies to numeric distance for each element when both are tuples.
    """
    if _is_tuple_event(true_ev) and _is_tuple_event(det_ev):
        # element-wise comparison; tolerate tol for numeric elements
        if len(true_ev) != len(det_ev):
            return False
        for a, b in zip(true_ev, det_ev):
            # if elements not numeric, use exact equality
            try:
                if abs(int(a) - int(b)) > tol:
                    return False
            except Exception:
                if a != b:
                    return False
        return True
    elif _is_tuple_event(true_ev) != _is_tuple_event(det_ev):
        # mismatched types -> not a match
        return False
    else:
        # both scalar numeric events (or comparable)
        try:
            return abs(int(det_ev) - int(true_ev)) <= tol
        except Exception:
            # fallback to equality
            return det_ev == true_ev

def precision_recall_f1(true_events: Iterable[Event],
                        detected_events: Iterable[Event],
                        tol: int = 0) -> Tuple[float, float, float]:
    """
    Match true events to detected events with a tolerance window (tol).
    Supports:
      - numeric events (e.g., indices or timestamps)
      - tuple events (e.g., segment pairs like (2,3))
    Returns: (precision, recall, f1)
    """
    true_list = list(true_events)
    det_list = list(detected_events)
    matched_det = set()
    matched_count = 0

    for t in true_list:
        found = False
        for i, d in enumerate(det_list):
            if i in matched_det:
                continue
            if _match_event(t, d, tol=tol):
                matched_det.add(i)
                matched_count += 1
                found = True
                break
        # continue to next true event

    tp = matched_count
    fp = len(det_list) - tp
    fn = len(true_list) - tp

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1

def detection_latency(true_events: Iterable[Event], detected_events: Iterable[Event]):
    """
    For each true_event, find first detected_event after it and return latency list.
    Works only for scalar (numeric) events; for tuple events this returns None values.
    """
    true_list = list(true_events)
    det_list = list(detected_events)
    latencies = []
    # Only handle numeric scalar events
    if any(_is_tuple_event(t) for t in true_list) or any(_is_tuple_event(d) for d in det_list):
        # Not applicable for tuple events -> return list of None
        return [None for _ in true_list]

    for t in true_list:
        after = [d for d in det_list if d >= t]
        if after:
            latencies.append(after[0] - t)
        else:
            latencies.append(None)
    return latencies

def root_cause_explainability_index(found_causes: Iterable[str], true_causes: Iterable[str]) -> float:
    """
    RCEI = |found ∩ true| / |true|
    """
    true_set = set(true_causes)
    if not true_set:
        return 0.0
    found_set = set(found_causes)
    return len(found_set & true_set) / len(true_set)
