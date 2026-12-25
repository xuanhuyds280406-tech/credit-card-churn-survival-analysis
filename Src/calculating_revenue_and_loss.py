from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "Configuration" / "revenue_config.json"
)


@dataclass(frozen=True)
class RevenueConfig:
    config_version: str = "us_card_v1"
    market: str = "US"
    interchange_rate: float = 0.018
    annual_interest_margin: float = 0.15
    months_per_year: float = 12.0
    max_tenure_train: int = 56
    default_horizons: tuple[int, ...] = (3, 6, 9, 12)
    notes: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.interchange_rate <= 1.0):
            raise ValueError("interchange_rate must be within [0, 1]")
        if not (0.0 <= self.annual_interest_margin <= 1.0):
            raise ValueError("annual_interest_margin must be within [0, 1]")
        if not np.isfinite(self.months_per_year) or self.months_per_year <= 0:
            raise ValueError("months_per_year must be a finite number > 0")
        if self.max_tenure_train <= 0:
            raise ValueError("max_tenure_train must be > 0")
        if not self.default_horizons or any(h <= 0 for h in self.default_horizons):
            raise ValueError("default_horizons must contain positive integers")


def load_revenue_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> RevenueConfig:
    """Load revenue configuration from a JSON file (supports UTF-8 with or without BOM)."""
    path = Path(config_path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))

    required_keys = {
        "interchange_rate",
        "annual_interest_margin",
        "max_tenure_train",
    }
    missing = sorted(required_keys - set(data.keys()))
    if missing:
        raise ValueError(f"Config file is missing required keys: {missing}")

    return RevenueConfig(
        config_version=str(data.get("config_version", "custom")),
        market=str(data.get("market", "US")),
        interchange_rate=float(data["interchange_rate"]),
        annual_interest_margin=float(data["annual_interest_margin"]),
        months_per_year=float(data.get("months_per_year", 12.0)),
        max_tenure_train=int(data["max_tenure_train"]),
        default_horizons=tuple(int(h) for h in data.get("default_horizons", [3, 6, 9, 12])),
        notes=str(data.get("notes", "")),
    )


def _check_columns(df: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required BankChurners columns: {missing}")


def _validate_non_negative_series(
    values: pd.Series | Iterable[float],
    name: str,
    index: pd.Index | None = None,
    allow_negative: bool = False,
) -> pd.Series:
    """Cast to float, verify finiteness, and reject negative values unless allowed."""
    series = (
        pd.to_numeric(values, errors="raise").astype(float)
        if isinstance(values, pd.Series)
        else pd.Series(list(values), index=index, dtype=float, name=name)
    )

    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains NaN or infinite values")

    neg_mask = series < 0.0
    if neg_mask.any():
        if not allow_negative:
            sample = series.loc[neg_mask].head(5).to_dict()
            raise ValueError(f"{name} must be >= 0 (violations sample: {sample})")
        series = series.clip(lower=0.0)

    return series.rename(name)


def validate_horizon(
    df: pd.DataFrame,
    horizon_months: float,
    max_tenure_train: int,
) -> None:
    """Validate Months_on_book + horizon_months <= max_tenure_train."""
    if not np.isfinite(horizon_months) or horizon_months <= 0:
        raise ValueError("horizon_months must be a finite number > 0")
    _check_columns(df, ("Months_on_book",))

    tenure = _validate_non_negative_series(
        df["Months_on_book"],
        name="Months_on_book",
        index=df.index,
        allow_negative=False,
    )

    if (tenure + float(horizon_months) > float(max_tenure_train)).any():
        raise ValueError(
            f"Some records exceed Months_on_book + horizon <= {max_tenure_train}"
        )


def compute_annual_revenue(
    df: pd.DataFrame,
    config: RevenueConfig,
    allow_negative: bool = False,
) -> pd.Series:
    """Compute 12-month revenue from Total_Trans_Amt and Total_Revolving_Bal."""
    _check_columns(df, ("Total_Trans_Amt", "Total_Revolving_Bal"))

    total_trans_amt = _validate_non_negative_series(
        df["Total_Trans_Amt"],
        name="Total_Trans_Amt",
        index=df.index,
        allow_negative=allow_negative,
    )
    total_revolving_bal = _validate_non_negative_series(
        df["Total_Revolving_Bal"],
        name="Total_Revolving_Bal",
        index=df.index,
        allow_negative=allow_negative,
    )

    annual_revenue = (
        total_trans_amt * config.interchange_rate
        + total_revolving_bal * config.annual_interest_margin
    )
    return annual_revenue.rename("annual_revenue")


def compute_value_at_risk(
    annual_revenue: pd.Series,
    horizon_months: float,
    config: RevenueConfig,
    allow_negative: bool = False,
) -> pd.Series:
    """Compute V_i = annual_revenue_i * (horizon_months / months_per_year)."""
    if not np.isfinite(horizon_months) or horizon_months < 0:
        raise ValueError("horizon_months must be a finite number >= 0")

    rev = _validate_non_negative_series(
        annual_revenue,
        name="annual_revenue",
        index=annual_revenue.index if isinstance(annual_revenue, pd.Series) else None,
        allow_negative=allow_negative,
    )
    return (rev * (float(horizon_months) / config.months_per_year)).rename("value_at_risk")


def compute_conditional_churn_prob(
    survival_at_current: Iterable[float],
    survival_at_horizon: Iterable[float],
    index: pd.Index | None = None,
) -> pd.Series:
    """Compute P_i(h) = 1 - S_i(t_i + h) / S_i(t_i), clipped to [0, 1]."""
    s_t = np.asarray(list(survival_at_current), dtype=float)
    s_th = np.asarray(list(survival_at_horizon), dtype=float)
    if s_t.shape != s_th.shape:
        raise ValueError("survival_at_current and survival_at_horizon must have the same shape")
    if not (np.isfinite(s_t).all() and np.isfinite(s_th).all()):
        raise ValueError("survival_at_current and survival_at_horizon contain NaN or inf")

    s_t = np.clip(s_t, 0.0, 1.0)
    s_th = np.clip(s_th, 0.0, 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s_t > 0.0, s_th / s_t, 0.0)

    prob = np.clip(1.0 - ratio, 0.0, 1.0)
    return pd.Series(prob, index=index, name="churn_prob_horizon")


def compute_expected_revenue_loss(
    df: pd.DataFrame,
    horizon_months: float,
    survival_at_current: Iterable[float],
    survival_at_horizon: Iterable[float],
    config: RevenueConfig | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    strict_horizon: bool = True,
    allow_negative: bool = False,
    require_clientnum: bool = True,
) -> pd.DataFrame:
    """Compute annual_revenue, V_i, P_i(h), and expected_revenue_loss from config."""
    cfg = config if config is not None else load_revenue_config(config_path)

    if require_clientnum:
        _check_columns(df, ("CLIENTNUM",))

    if strict_horizon:
        validate_horizon(
            df, horizon_months=horizon_months, max_tenure_train=cfg.max_tenure_train
        )

    annual_revenue = compute_annual_revenue(df, cfg, allow_negative=allow_negative)
    value_at_risk = compute_value_at_risk(
        annual_revenue,
        horizon_months=horizon_months,
        config=cfg,
        allow_negative=allow_negative,
    )
    churn_prob = compute_conditional_churn_prob(
        survival_at_current=survival_at_current,
        survival_at_horizon=survival_at_horizon,
        index=df.index,
    )
    expected_loss = (churn_prob * value_at_risk).rename("expected_revenue_loss")

    out = pd.DataFrame(index=df.index)
    if "CLIENTNUM" in df.columns:
        out["CLIENTNUM"] = df["CLIENTNUM"]
    if "Months_on_book" in df.columns:
        out["Months_on_book"] = df["Months_on_book"]
    out["horizon_months"] = float(horizon_months)
    out["annual_revenue"] = annual_revenue
    out["value_at_risk"] = value_at_risk
    out["churn_prob_horizon"] = churn_prob
    out["expected_revenue_loss"] = expected_loss
    out["config_version"] = cfg.config_version
    return out


if __name__ == "__main__":
    cfg = load_revenue_config()
    print(f"Loaded config: {cfg.config_version} ({cfg.market}), path={DEFAULT_CONFIG_PATH}")

    sample_df = pd.DataFrame(
        {
            "CLIENTNUM": [708808208, 708808209, 708808210],
            "Months_on_book": [12, 24, 36],
            "Total_Trans_Amt": [4000.0, 10000.0, 0.0],
            "Total_Revolving_Bal": [1000.0, 2000.0, 0.0],
        }
    )

    s_current = [0.90, 0.80, 0.0]
    s_horizon = [0.72, 0.95, 0.0]

    horizon = 6
    result = compute_expected_revenue_loss(
        df=sample_df,
        horizon_months=horizon,
        survival_at_current=s_current,
        survival_at_horizon=s_horizon,
        config=cfg,
        require_clientnum=True,
    )

    # 1) Verify CLIENTNUM is preserved and aligned
    assert "CLIENTNUM" in result.columns
    assert result["CLIENTNUM"].tolist() == [708808208, 708808209, 708808210]

    # 2) Manual formula check for the first customer
    expected_rev_0 = 4000.0 * cfg.interchange_rate + 1000.0 * cfg.annual_interest_margin
    expected_vi_0 = expected_rev_0 * (horizon / cfg.months_per_year)
    expected_ph_0 = 1.0 - (0.72 / 0.90)
    expected_el_0 = expected_ph_0 * expected_vi_0

    assert np.isclose(result.loc[0, "annual_revenue"], expected_rev_0)
    assert np.isclose(result.loc[0, "value_at_risk"], expected_vi_0)
    assert np.isclose(result.loc[0, "churn_prob_horizon"], expected_ph_0)
    assert np.isclose(result.loc[0, "expected_revenue_loss"], expected_el_0)

    # 3) Boundary checks for rows 2 and 3
    assert result.loc[1, "churn_prob_horizon"] == 0.0
    assert result.loc[2, "churn_prob_horizon"] == 1.0
    assert result.loc[2, "expected_revenue_loss"] == 0.0

    # 4) Missing CLIENTNUM guard check (production default)
    no_id_df = sample_df.drop(columns=["CLIENTNUM"])
    try:
        compute_expected_revenue_loss(
            df=no_id_df,
            horizon_months=horizon,
            survival_at_current=s_current,
            survival_at_horizon=s_horizon,
            config=cfg,
            require_clientnum=True,
        )
        raise AssertionError("Expected ValueError when CLIENTNUM is missing")
    except ValueError as exc:
        print(f"CLIENTNUM guard OK: {exc}")

    # Optional: verify override when require_clientnum=False
    result_no_id = compute_expected_revenue_loss(
        df=no_id_df,
        horizon_months=horizon,
        survival_at_current=s_current,
        survival_at_horizon=s_horizon,
        config=cfg,
        require_clientnum=False,
    )
    assert "CLIENTNUM" not in result_no_id.columns

    # 5) Negative value guard check on Total_Trans_Amt
    bad_df = sample_df.copy()
    bad_df.loc[0, "Total_Trans_Amt"] = -50.0
    try:
        compute_annual_revenue(bad_df, cfg)
        raise AssertionError("Expected ValueError for negative Total_Trans_Amt")
    except ValueError as exc:
        print(f"Negative guard OK: {exc}")

    # 6) Upper horizon guard check (36 + 24 = 60 > 56)
    try:
        validate_horizon(sample_df, horizon_months=24, max_tenure_train=cfg.max_tenure_train)
        raise AssertionError("Expected ValueError for horizon exceeding max_tenure_train")
    except ValueError as exc:
        print(f"Horizon guard OK: {exc}")

    print(result.to_string(index=False))
    print("ALL CHECKS PASSED")