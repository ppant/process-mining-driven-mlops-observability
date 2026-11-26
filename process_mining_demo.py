import os
import pandas as pd
import numpy as np
from datetime import timedelta
from src.process_mining.event_log_utils import df_to_eventlog, load_csv_eventlog, find_cases_in_time_window, timestamp_for_index_from_timeseries
from src.process_mining.conformance_checker import discover_petri_net, token_replay_conformance, save_petrinet_visual

import importlib

ROOT = os.getcwd()
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PIPE_CSV = os.path.join(DATA_DIR, "synthetic_pipeline_event_log.csv")
TS_CSV = os.path.join(DATA_DIR, "synthetic_sales_timeseries.csv")  # optional, used for mapping

def generate_synthetic_pipeline_log(T=200, drift_at=140):
    np.random.seed(1)
    rows = []
    case_id = 0
    base_times = pd.date_range("2023-01-01", periods=T, freq="h")
    for i, ts in enumerate(base_times):
        case_id += 1
        cid = f"run_{case_id}"
        activities = ["ingest", "validate", "train", "eval", "deploy"]
        for j, act in enumerate(activities):
            event_time = ts + pd.Timedelta(minutes=5 * j)
            if i >= drift_at and act == "validate" and (np.random.rand() < 0.25):
                continue
            if i >= drift_at and act == "train" and (np.random.rand() < 0.25):
                event_time += pd.Timedelta(minutes=60)
            rows.append({
                "caseID": cid,
                "activity": act,
                "timestamp": event_time.isoformat(),
                "performer": "auto",
                "exec_time_min": float(np.random.rand()*5)
            })
    df = pd.DataFrame(rows)
    df.to_csv(PIPE_CSV, index=False)
    return df

def _is_file_empty(path):
    try:
        return os.path.getsize(path) == 0
    except Exception:
        return True

def summarize_replay(replay):
    if not replay:
        print("No replay results.")
        return
    n = min(8, len(replay))
    print(f"\nFirst {n} trace replay summaries:")
    for i, r in enumerate(replay[:n]):
        tf = r.get("trace_fitness", r.get("fitness", None))
        missing = r.get("missing_tokens", None)
        consumed = r.get("consumed_tokens", None)
        print(f" Trace {i+1}: trace_fitness={tf}, missing_tokens={missing}, consumed_tokens={consumed}")

def heuristics_miner_to_petri(eventlog):
    """
    Try to run Heuristics Miner and convert heuristics net -> petri net.
    Handles common pm4py import path variations.
    Returns (net, im, fm) or raises RuntimeError.
    """
    # try several miner import paths
    heur_apply = None
    try_paths = [
        "pm4py.algo.discovery.heuristics.factory",
        "pm4py.algo.discovery.heuristics_net.factory",
        "pm4py.algo.discovery.heuristics_net",
        "pm4py.algo.discovery.heuristics"
    ]
    for modpath in try_paths:
        try:
            mod = importlib.import_module(modpath)
            heur_apply = getattr(mod, "apply", None)
            if heur_apply:
                break
        except Exception:
            heur_apply = None
    if heur_apply is None:
        raise RuntimeError("Heuristics miner apply() not found in pm4py installation.")

    # run heuristics miner
    hn = heur_apply(eventlog)

    # find conversion function heuristics_net -> petri
    conv_apply = None
    conv_try = [
        "pm4py.algo.conversion.heuristics_net.factory",
        "pm4py.algo.conversion.heuristics_net",
        "pm4py.algo.conversion.heuristics_net.converter",
        "pm4py.algo.conversion.heuristics_net.heuristics_net_to_petri"
    ]
    for cmod in conv_try:
        try:
            mod = importlib.import_module(cmod)
            conv_apply = getattr(mod, "apply", None)
            if conv_apply:
                break
        except Exception:
            conv_apply = None

    if conv_apply is None:
        # Try another path: pm4py.algo.conversion.heuristics_net_to_petri import apply
        try:
            mod = importlib.import_module("pm4py.algo.conversion.heuristics_net_to_petri")
            conv_apply = getattr(mod, "apply", None)
        except Exception:
            conv_apply = None

    if conv_apply is None:
        raise RuntimeError("Heuristics Net -> Petri net conversion not found in pm4py installation.")

    # convert heuristics net to petri net
    result = conv_apply(hn)
    # result may be (net, im, fm) or dict
    if isinstance(result, tuple) and len(result) == 3:
        return result
    if isinstance(result, dict) and "net" in result:
        return result["net"], result["im"], result["fm"]
    # else try to coerce
    try:
        return tuple(result)
    except Exception:
        raise RuntimeError("Unexpected return from heuristics->petri conversion: %r" % (type(result),))

def main():
    # ensure pipeline CSV exists
    regenerate = False
    if not os.path.exists(PIPE_CSV):
        regenerate = True
        print("Pipeline CSV missing -> will generate synthetic log.")
    else:
        if _is_file_empty(PIPE_CSV):
            regenerate = True
            print("Pipeline CSV exists but is empty -> regenerating synthetic log.")
    if regenerate:
        pipe_df = generate_synthetic_pipeline_log()
        print(f"Saved synthetic pipeline event log to {PIPE_CSV} ({len(pipe_df)} rows)")
    else:
        try:
            pipe_df = load_csv_eventlog(PIPE_CSV)
            if pipe_df.shape[0] == 0:
                print("Loaded pipeline CSV but it contains 0 rows -> regenerating.")
                pipe_df = generate_synthetic_pipeline_log()
        except Exception as e:
            print("Error loading pipeline CSV; regenerating. Error:", e)
            pipe_df = generate_synthetic_pipeline_log()

    # convert to EventLog
    elog = df_to_eventlog(pipe_df)
    print("Converted DataFrame to PM4Py EventLog with", len(elog), "cases")

    # 1) try discover_petri_net (Inductive miner + conversion)
    try:
        net, im, fm = discover_petri_net(elog)
        print("Inductive miner returned Petri net.")
    except Exception as e:
        print("Inductive miner discovery failed:", e)
        print("Attempting fallback: Heuristics miner -> convert to Petri net.")
        try:
            net, im, fm = heuristics_miner_to_petri(elog)
            print("Heuristics miner -> Petri net conversion succeeded.")
        except Exception as e2:
            print("Heuristics fallback failed:", e2)
            print("Cannot obtain a Petri net for conformance checking. Exiting.")
            return

    # try to save petri net visualization
    petri_path = os.path.join(FIG_DIR, "petrinet.png")
    saved = save_petrinet_visual(net, im, fm, out_path=petri_path)
    if saved:
        print("Saved Petri net visualization to", petri_path)
    else:
        print("Petri net visualization not saved (see message).")

    # token-replay conformance
    try:
        replay = token_replay_conformance(elog, net, im, fm)
        print("Token-replay conformance finished. Number of traces:", len(replay))
        summarize_replay(replay)
    except Exception as e:
        print("Token-replay failed:", e)

    # mapping to timeseries (optional)
    if os.path.exists(TS_CSV):
        try:
            ts_df = pd.read_csv(TS_CSV, index_col=0, parse_dates=True)
            example_drift_idx = int(len(ts_df) * 0.7)
            drift_ts = timestamp_for_index_from_timeseries(ts_df, example_drift_idx)
            if drift_ts is not None:
                window_start = drift_ts - pd.Timedelta(hours=6)
                window_end = drift_ts + pd.Timedelta(hours=6)
                cases = find_cases_in_time_window(pipe_df, window_start, window_end)
                print(f"Mapping example drift index {example_drift_idx} (ts={drift_ts.isoformat()}) -> found {len(cases)} pipeline cases in +/-6h window")
                if cases:
                    print(" Sample cases:", cases[:8])
        except Exception as e:
            print("Timeseries mapping skipped or failed:", e)

if __name__ == "__main__":
    main()
