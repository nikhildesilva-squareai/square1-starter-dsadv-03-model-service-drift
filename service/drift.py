"""
Drift monitor.

Compare an incoming batch of feature rows against the training **reference**:
  - PSI (Population Stability Index) for categorical / binned features.
  - The KS statistic for continuous features.
Return a per-feature score plus an overall `drifted: true/false` verdict against
documented thresholds (e.g. PSI > 0.2 = moderate, > 0.25 = significant; KS via
its p-value or a chosen cutoff). Tests define the contract for the signatures
and for flagging an obviously shifted column.
"""
from __future__ import annotations

import pandas as pd

# Document your thresholds here and use them in detect_drift.
PSI_THRESHOLD = 0.2
KS_THRESHOLD = 0.1


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between an `expected` (reference) and `actual`
    (incoming) sample.

    TODO:
      - bin `expected` into `bins` quantile buckets; apply the SAME edges to
        `actual`
      - per bucket: (actual% - expected%) * ln(actual% / expected%)
      - guard against zero-count buckets (small epsilon) and sum the buckets
    Return the PSI as a float (higher = more drift).
    """
    raise NotImplementedError("Implement psi")


def detect_drift(reference_df: pd.DataFrame, batch_df: pd.DataFrame) -> dict:
    """Per-feature drift report for `batch_df` vs `reference_df`.

    TODO:
      - for each shared feature, choose PSI (categorical / binned) or KS
        (continuous) and compute a score
      - mark a feature drifted when its score crosses the documented threshold
      - return a dict with at least:
            {"drifted": bool,                       # any feature over threshold
             "features": {name: {"score": float,    # per-feature detail
                                 "metric": "psi"|"ks",
                                 "drifted": bool}}}
    """
    raise NotImplementedError("Implement detect_drift")
