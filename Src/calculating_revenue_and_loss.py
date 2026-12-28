from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ArrayLike = pd.Series | np.ndarray | Sequence[float] | float


@dataclass(frozen=True)
class RevenueConfig:
    """Revenue configuration loaded from revenue_config.json."""

    interchange_rate: float
    annual_interest_margin: float
    months_per_year: float = 12.0
    default_horizons: tuple[int, ...] = (3, 6, 9, 12)

    @classmethod
    def from_json(cls, config_path: str | Path) -> RevenueConfig:
        """Load revenue calculation parameters from a JSON config file."""
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        horizons = tuple(int(h) for h in payload.get("default_horizons", (3, 6, 9, 12)))
        return cls(
            interchange_rate=float(payload["interchange_rate"]),
            annual_interest_margin=float(payload["annual_interest_margin"]),
            months_per_year=float(payload.get("months_per_year", 12.0)),
            default_horizons=horizons,
        )


def clip_probabilities(probs: ArrayLike) -> np.ndarray:
    """Clip survival or churn probabilities to the [0.0, 1.0] range."""
    arr = np.asarray(probs, dtype=float)
    return np.clip(arr, 0.0, 1.0)


def compute_annual_revenue(
    total_trans_amt: ArrayLike,
    total_revolving_bal: ArrayLike,
    config: RevenueConfig,
) -> np.ndarray:
    """Compute annualized revenue from transaction volume and revolving balance."""
    trans_amt = np.asarray(total_trans_amt, dtype=float)
    revolving_bal = np.asarray(total_revolving_bal, dtype=float)
    return (
        trans_amt * config.interchange_rate
        + revolving_bal * config.annual_interest_margin
    )


def compute_vi(
    annual_revenue: ArrayLike,
    horizon_months: float,
    months_per_year: float = 12.0,
) -> np.ndarray:
    """Compute horizon-scaled revenue value V_i = annual_revenue_i * (h / M)."""
    rev = np.asarray(annual_revenue, dtype=float)
    return rev * (float(horizon_months) / float(months_per_year))


def compute_conditional_churn_prob(
    s_at_t: ArrayLike,
    s_at_t_plus_h: ArrayLike,
) -> np.ndarray:
    """Compute clipped P_i(h) = 1 - S_i(t_i + h) / S_i(t_i)."""
    s_curr = np.asarray(s_at_t, dtype=float)
    s_future = np.asarray(s_at_t_plus_h, dtype=float)

    # Default ratio to 1.0 when S_i(t_i) == 0 so churn probability is 0.0 instead of bogus 1.0.
    ratio = np.divide(
        s_future,
        s_curr,
        out=np.ones_like(s_curr, dtype=float),
        where=s_curr > 0.0,
    )
    return clip_probabilities(1.0 - ratio)


def compute_expected_revenue_loss(
    churn_prob_h: ArrayLike,
    vi: ArrayLike,
) -> np.ndarray:
    """Compute expected revenue loss EL_i(h) = P_i(h) * V_i(h)."""
    probs = clip_probabilities(churn_prob_h)
    vi_arr = np.asarray(vi, dtype=float)
    return probs * vi_arr


def calculate_revenue_and_loss(
    df: pd.DataFrame,
    config: RevenueConfig,
    *,
    horizons: Sequence[int] | None = None,
    total_trans_amt_col: str = "Total_Trans_Amt",
    total_revolving_bal_col: str = "Total_Revolving_Bal",
    annual_revenue_col: str | None = None,
    survival_cols_by_horizon: dict[int, tuple[str, str]] | None = None,
    churn_prob_cols_by_horizon: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Compute annual_revenue, V_i(h), P_i(h), and EL_i(h) across horizons."""
    target_horizons = (
        tuple(int(h) for h in horizons)
        if horizons is not None
        else config.default_horizons
    )

    if annual_revenue_col is not None and annual_revenue_col in df.columns:
        annual_revenue = np.asarray(df[annual_revenue_col], dtype=float)
    else:
        annual_revenue = compute_annual_revenue(
            df[total_trans_amt_col],
            df[total_revolving_bal_col],
            config,
        )

    result = pd.DataFrame({"annual_revenue": annual_revenue}, index=df.index)

    for h in target_horizons:
        vi = compute_vi(
            annual_revenue,
            horizon_months=h,
            months_per_year=config.months_per_year,
        )

        if survival_cols_by_horizon and h in survival_cols_by_horizon:
            s_t_col, s_t_h_col = survival_cols_by_horizon[h]
            prob_h = compute_conditional_churn_prob(df[s_t_col], df[s_t_h_col])
        elif churn_prob_cols_by_horizon and h in churn_prob_cols_by_horizon:
            prob_h = clip_probabilities(df[churn_prob_cols_by_horizon[h]])
        else:
            raise ValueError(
                f"Missing survival curve pair or churn probability column for horizon h={h}."
            )

        el = compute_expected_revenue_loss(prob_h, vi)
        result[f"vi_{h}m"] = vi
        result[f"churn_prob_{h}m"] = prob_h
        result[f"expected_revenue_loss_{h}m"] = el

    return result