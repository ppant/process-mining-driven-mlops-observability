"""
Utilities to convert pandas DataFrame event logs to PM4Py EventLog objects,
and simple helpers to align timestamps with time-series segment indexes.
"""
import pandas as pd
from pm4py.objects.log.obj import EventLog, Trace, Event
from typing import Tuple, List, Optional
import datetime

def df_to_eventlog(df: pd.DataFrame,
                   case_id_col: str = "caseID",
                   activity_col: str = "activity",
                   timestamp_col: str = "timestamp") -> EventLog:
    """
    Convert a pandas dataframe to pm4py EventLog.
    df must contain caseID, activity, timestamp and optional attributes.
    timestamp column will be parsed to pandas datetime.
    """
    df2 = df.copy()
    df2[timestamp_col] = pd.to_datetime(df2[timestamp_col])
    df2 = df2.sort_values([case_id_col, timestamp_col])
    log = EventLog()
    for case_id, group in df2.groupby(case_id_col):
        tr = Trace()
        tr.attributes["concept:name"] = str(case_id)
        for _, row in group.iterrows():
            ev = Event()
            ev["concept:name"] = row[activity_col]
            ev["time:timestamp"] = row[timestamp_col]
            # attach other columns as attributes
            for c in df2.columns:
                if c not in [case_id_col, activity_col, timestamp_col]:
                    ev[c] = row[c]
            tr.append(ev)
        log.append(tr)
    return log

def load_csv_eventlog(path: str,
                      case_id_col: str = "caseID",
                      activity_col: str = "activity",
                      timestamp_col: str = "timestamp",
                      parse_dates: bool = True) -> pd.DataFrame:
    """
    Load an event log CSV into a pandas DataFrame. Does not convert to EventLog.
    """
    df = pd.read_csv(path)
    if parse_dates:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    return df

def find_cases_in_time_window(df: pd.DataFrame,
                              window_start: pd.Timestamp,
                              window_end: pd.Timestamp,
                              case_id_col: str = "caseID",
                              timestamp_col: str = "timestamp") -> List[str]:
    """
    Return list of caseIDs that have at least one event in the given time window.
    """
    df2 = df.copy()
    df2[timestamp_col] = pd.to_datetime(df2[timestamp_col])
    sel = df2[(df2[timestamp_col] >= window_start) & (df2[timestamp_col] <= window_end)]
    return sel[case_id_col].unique().tolist()

def timestamp_for_index_from_timeseries(ts_df: pd.DataFrame, index: int) -> Optional[pd.Timestamp]:
    """
    Convert a numeric index (row index number) into a timestamp from a timeseries df
    which has a DatetimeIndex.
    Returns None if index out of range or index not integer.
    """
    try:
        idx = int(index)
        if idx < 0 or idx >= len(ts_df):
            return None
        return ts_df.index[idx]
    except Exception:
        return None
