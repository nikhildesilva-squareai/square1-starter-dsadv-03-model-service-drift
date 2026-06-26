"""
Training + loading the prediction model.

Keep it leak-free: do ALL preprocessing inside an sklearn `Pipeline` /
`ColumnTransformer` so encoders are fit on the training split only. Fix the
random seed so the same command reproduces the same artifact, and save a
**reference profile** of the training feature distributions alongside the model
(the drift monitor compares incoming batches against it).

`python -m service.train` should: load data → build + fit the pipeline →
evaluate on a held-out split → serialise the fitted pipeline + reference
profile. Tests define the contract for train_model / load_model.
"""
from __future__ import annotations


def train_model(train_path: str, model_path: str = "model.joblib"):
    """Train the churn pipeline and persist it.

    TODO:
      - load `train_path` (drop `customer_id`); y = `churned`, X = the rest
      - build a leak-free sklearn Pipeline (ColumnTransformer for the numeric +
        categorical columns, then a classifier with predict_proba)
      - split with a FIXED random_state, fit on train, evaluate on the holdout
      - save the fitted pipeline to `model_path` (e.g. joblib.dump)
    Return the fitted pipeline (so callers/tests can predict with it directly).
    """
    raise NotImplementedError("Implement train_model")


def load_model(model_path: str = "model.joblib"):
    """Load and return the fitted pipeline saved by train_model."""
    raise NotImplementedError("Implement load_model")
