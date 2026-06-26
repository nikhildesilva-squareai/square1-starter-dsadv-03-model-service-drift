"""Contract tests — fail against the starter stubs; make them pass."""
import numpy as np
import pandas as pd

from service import psi, detect_drift, train_model


def _reference(n=2000) -> pd.DataFrame:
    """A tiny reference frame: one stable feature + one categorical."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "monthly_spend": rng.normal(60.0, 18.0, n).round(2),
        "plan_tier": rng.choice(["starter", "pro", "business"], n),
    })


def _shifted(n=2000) -> pd.DataFrame:
    """Same schema, but `monthly_spend` is moved hard (mean 60 -> 95)."""
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "monthly_spend": rng.normal(95.0, 18.0, n).round(2),   # obviously shifted
        "plan_tier": rng.choice(["starter", "pro", "business"], n),  # stable
    })


def test_psi_is_low_for_same_distribution():
    """psi(expected, actual) ~ 0 when both samples are the reference."""
    ref = _reference()["monthly_spend"].to_numpy()
    score = psi(ref, ref)
    assert isinstance(score, float)
    assert score < 0.1


def test_detect_drift_flags_obviously_shifted_column():
    """detect_drift(reference_df, batch_df) flags the moved feature and verdict."""
    report = detect_drift(_reference(), _shifted())
    assert report["drifted"] is True
    assert report["features"]["monthly_spend"]["drifted"] is True


def test_train_model_returns_a_fitted_predictor(tmp_path):
    """train_model loads training data and returns something that can predict."""
    csv = tmp_path / "train.csv"
    rng = np.random.default_rng(2)
    n = 600
    tenure = rng.integers(0, 72, n)
    frame = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(n)],
        "tenure_months": tenure,
        "monthly_spend": rng.normal(60, 18, n).round(2),
        "usage_events": rng.poisson(40, n),
        "plan_tier": rng.choice(["starter", "pro", "business"], n),
        "region": rng.choice(["North", "South", "East", "West"], n),
        "signup_channel": rng.choice(["sales_assisted", "partner", "self_serve"], n),
        "churned": (tenure < 24).astype(int),  # trivially learnable
    })
    frame.to_csv(csv, index=False)
    model = train_model(str(csv), model_path=str(tmp_path / "model.joblib"))
    assert hasattr(model, "predict")
