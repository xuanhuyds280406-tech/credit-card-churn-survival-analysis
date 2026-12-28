import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calculating_revenue_and_loss import (
    RevenueConfig,
    calculate_revenue_and_loss,
    clip_probabilities,
    compute_annual_revenue,
    compute_conditional_churn_prob,
    compute_expected_revenue_loss,
    compute_vi,
)


def _write_revenue_config(tmp_path: Path) -> Path:
    """Create a sample revenue_config.json matching project defaults."""
    payload = {
        "config_version": "us_card_v1",
        "market": "US",
        "interchange_rate": 0.018,
        "annual_interest_margin": 0.15,
        "months_per_year": 12.0,
        "max_tenure_train": 56,
        "default_horizons": [3, 6, 9, 12],
    }
    cfg_path = tmp_path / "revenue_config.json"
    cfg_path.write_text(json.dumps(payload), encoding="utf-8")
    return cfg_path


def test_revenue_config_from_json(tmp_path: Path):
    """Verify RevenueConfig loads parameters from JSON properly."""
    cfg = RevenueConfig.from_json(_write_revenue_config(tmp_path))

    assert cfg.interchange_rate == pytest.approx(0.018)
    assert cfg.annual_interest_margin == pytest.approx(0.15)
    assert cfg.months_per_year == pytest.approx(12.0)
    assert cfg.default_horizons == (3, 6, 9, 12)


def test_clip_probabilities_bounds():
    """Verify probabilities outside [0.0, 1.0] are clipped."""
    clipped = clip_probabilities([-0.3, 0.0, 0.25, 1.0, 1.4])
    assert np.allclose(clipped, [0.0, 0.0, 0.25, 1.0, 1.0])


def test_conditional_churn_prob_edge_cases():
    """Verify P_i(h) formula, inversion guard, and zero-denominator guard."""
    s_t = [0.8, 0.5, 0.0]
    s_t_h = [0.6, 0.6, 0.0]
    probs = compute_conditional_churn_prob(s_t, s_t_h)

    assert np.allclose(probs, [0.25, 0.0, 0.0])


def test_customer_example_and_exact_math(tmp_path: Path):
    """Verify annual_revenue, V_i(h), P_i(h), and EL_i(h) against hand math."""
    cfg = RevenueConfig.from_json(_write_revenue_config(tmp_path))

    # Customer A: trans=5000, rev=0 -> annual_rev=90; h=3 -> V=22.5; P=0.5 -> EL=11.25
    # Customer B: trans=20000, rev=2000 -> annual_rev=660; h=3 -> V=165; P=0.2 -> EL=33.0
    df = pd.DataFrame(
        {
            "Total_Trans_Amt": [5000.0, 20000.0],
            "Total_Revolving_Bal": [0.0, 2000.0],
            "s_t": [1.0, 1.0],
            "s_t_3m": [0.5, 0.8],
        },
        index=["cust_a", "cust_b"],
    )
    snapshot = df.copy(deep=True)

    out = calculate_revenue_and_loss(
        df,
        cfg,
        horizons=[3],
        survival_cols_by_horizon={3: ("s_t", "s_t_3m")},
    )

    assert list(out.index) == ["cust_a", "cust_b"]
    assert np.allclose(out["annual_revenue"].to_numpy(), [90.0, 660.0])
    assert np.allclose(out["vi_3m"].to_numpy(), [22.5, 165.0])
    assert np.allclose(out["churn_prob_3m"].to_numpy(), [0.5, 0.2])
    assert np.allclose(out["expected_revenue_loss_3m"].to_numpy(), [11.25, 33.0])
    pd.testing.assert_frame_equal(df, snapshot)


def test_multi_horizon_with_precomputed_probs(tmp_path: Path):
    """Verify multi-horizon calculation using precomputed churn probabilities."""
    cfg = RevenueConfig.from_json(_write_revenue_config(tmp_path))
    annual_rev = compute_annual_revenue([10000.0], [1000.0], cfg)
    assert np.allclose(annual_rev, [330.0])

    df = pd.DataFrame(
        {
            "Total_Trans_Amt": [10000.0],
            "Total_Revolving_Bal": [1000.0],
            "p_3m": [0.1],
            "p_12m": [1.2],  # clipped to 1.0
        },
        index=[42],
    )

    out = calculate_revenue_and_loss(
        df,
        cfg,
        horizons=[3, 12],
        churn_prob_cols_by_horizon={3: "p_3m", 12: "p_12m"},
    )

    assert list(out.index) == [42]
    assert np.allclose(out["vi_3m"].to_numpy(), [82.5])
    assert np.allclose(out["expected_revenue_loss_3m"].to_numpy(), [8.25])
    assert np.allclose(out["vi_12m"].to_numpy(), [330.0])
    assert np.allclose(out["expected_revenue_loss_12m"].to_numpy(), [330.0])


def test_missing_horizon_input_raises(tmp_path: Path):
    """Verify ValueError is raised when neither survival nor prob input exists."""
    cfg = RevenueConfig.from_json(_write_revenue_config(tmp_path))
    df = pd.DataFrame({"Total_Trans_Amt": [1000.0], "Total_Revolving_Bal": [0.0]})

    with pytest.raises(ValueError, match="Missing survival curve pair"):
        calculate_revenue_and_loss(df, cfg, horizons=[6])


def test_standalone_helpers():
    """Verify standalone VI and expected revenue loss helpers."""
    vi_6m = compute_vi([1200.0, 600.0], horizon_months=6.0, months_per_year=12.0)
    el_6m = compute_expected_revenue_loss([0.25, 0.5], vi_6m)

    assert np.allclose(vi_6m, [600.0, 300.0])
    assert np.allclose(el_6m, [150.0, 150.0])