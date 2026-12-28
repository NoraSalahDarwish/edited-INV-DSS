"""M1 part 2: annual usage, ABC classification (Pareto / DBV) and demand-pattern characterisation."""
from __future__ import annotations
import numpy as np
import pandas as pd


def annual_usage(wide: pd.DataFrame, items: pd.DataFrame, weeks_per_year: int = 52,
                 window_weeks: int | None = None) -> pd.DataFrame:
    """Annual units and annual EGP usage per SKU.
    Uses the last `window_weeks` weeks (default = weeks_per_year) scaled to a year (x weeks_per_year/window)."""
    w = window_weeks or weeks_per_year
    recent = wide.tail(w)
    units = recent.sum() * (weeks_per_year / len(recent))
    df = items.set_index("sku")[["description", "category", "unit_cost_egp", "supplier_id",
                                 "critical", "seasonal"]].copy()
    df["annual_units"] = units.reindex(df.index).fillna(0.0)
    df["annual_egp"] = df["annual_units"] * df["unit_cost_egp"]
    return df


def abc_classify(usage: pd.DataFrame, cut_a: float = 0.80, cut_b: float = 0.95) -> pd.DataFrame:
    """ABC by cumulative share of annual EGP usage. Editable cut-offs (cumulative fractions).
    An item belongs to A if the cumulative share BEFORE it is < cut_a (so the item that crosses the
    cut-off is still in A)."""
    df = usage.sort_values("annual_egp", ascending=False).copy()
    total = df["annual_egp"].sum()
    df["share"] = df["annual_egp"] / total if total > 0 else 0.0
    df["cum_share"] = df["share"].cumsum()
    before = df["cum_share"] - df["share"]
    df["abc"] = np.where(before < cut_a - 1e-12, "A", np.where(before < cut_b - 1e-12, "B", "C"))
    df["rank"] = np.arange(1, len(df) + 1)
    df["cum_item_share"] = df["rank"] / len(df)
    return df


def demand_pattern(wide: pd.DataFrame, items: pd.DataFrame, slow_mean: float = 1.0,
                   zero_share_slow: float = 0.5, seasonal_ratio: float = 1.8) -> pd.DataFrame:
    """Characterise each SKU (stated rules, applied in this order):
       no-demand : zero total demand in the history
       seasonal  : Item_Master flag = Y, OR peak-month average >= seasonal_ratio x overall average
                   (detected from the data; flag differences are reported in `seasonal_check`)
       slow      : mean < slow_mean units/week OR more than zero_share_slow of weeks have zero demand
       smooth    : everything else
    """
    m = wide.mean()
    sd = wide.std()
    zero = (wide == 0).mean()
    month = wide.groupby(wide.index.month).mean()
    peak_ratio = (month.max() / m.replace(0, np.nan)).fillna(0)
    flag = items.set_index("sku")["seasonal"].eq("Y").reindex(wide.columns).fillna(False)
    detected = (peak_ratio >= seasonal_ratio) & (m >= 3.0)
    out = pd.DataFrame({"mean_wk": m, "sd_wk": sd, "cv": (sd / m.replace(0, np.nan)).fillna(0),
                        "zero_share": zero, "peak_month_ratio": peak_ratio,
                        "seasonal_flag": flag, "seasonal_detected": detected})
    pat = np.where(m == 0, "no-demand",
          np.where(flag | detected, "seasonal",
          np.where((m < slow_mean) | (zero > zero_share_slow), "slow", "smooth")))
    out["pattern"] = pat
    out["seasonal_check"] = np.where(flag & ~detected, "flag=Y but not seen in data",
                             np.where(~flag & detected, "seasonal in data but flag=N", "ok"))
    return out
