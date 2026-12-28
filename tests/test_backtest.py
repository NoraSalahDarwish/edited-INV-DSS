"""Hand-checkable test for the back-test timing. Run:  python tests/test_backtest.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from engine.backtest import _simulate_single_sku

# Demand 10/week, start 20, L = 1 week. Review after week 0 (IP = 10 <= s) orders up to 30.
# The order must miss week 1 and arrive for week 2: 10 left for week 1, so nothing is short.
r = _simulate_single_sku(np.full(3, 10.0), np.full(3, 1), "(R, s, S)", 10, 30, 1, 1, 1.0, start_inv=20)
assert r["fill_rate"] == 1.0
# With only 10 at the start, week 1 must be short (a lead time of one week is not instant delivery).
r = _simulate_single_sku(np.full(3, 10.0), np.full(3, 1), "(R, s, S)", 10, 40, 1, 1, 1.0, start_inv=10)
assert r["total_filled"] == 20, r
# Position exactly at MIN: the legacy rule waits ("below MIN"), (R, s, S) orders (at or below s)
for policy, lines in (("MINMAX", 0), ("(R, s, S)", 1)):
    assert _simulate_single_sku(np.array([5.0]), np.array([1]), policy, 15, 30, 1, 1, 1.0, start_inv=20)["po_lines"] == lines
# Review period: with R = 2 the policy looks only every second week
flat = dict(pack=1, moq=1, unit_cost=1.0, start_inv=40)
n = [_simulate_single_sku(np.full(12, 10.0), np.full(12, 1), "(R, s, S)", 1000, 1010, review_weeks=R, **flat)["po_lines"]
     for R in (1, 1.5, 2, 4)]
assert n == [12, 8, 6, 3], n

# Fair test: the policy is built only from weeks before the test period
import pandas as pd
from engine.backtest import run_holdout_backtest
from engine.eoq import build_plan
from engine.safety_stock import build_safety_stock_plan
from engine.abc import annual_usage, abc_classify
T = {"Item_Master": pd.DataFrame({"sku": ["X"], "description": "x", "category": "c", "supplier_id": "S", "critical": "N",
                                  "seasonal": "N", "unit_cost_egp": 10.0, "pack_size": 1, "min_order_qty": 1,
                                  "shelf_life_days": float("nan"), "current_min": 40, "current_max": 120}),
     "Suppliers": pd.DataFrame({"supplier_id": ["S"], "order_cost_egp": 50.0, "lead_time_mean_days": 14.0,
                                "lead_time_sd_days": 2.0}),
     "Quantity_Discounts": pd.DataFrame({"sku": [], "min_qty": [], "unit_price_egp": []})}
P = {"holding_cost_rate": 0.3, "weeks_per_year": 52, "abc_cutoff_A": 0.8, "abc_cutoff_B": 0.95, "review_period_weeks": 1.0}
wide = pd.DataFrame({"X": [10.0] * 52 + [30.0] * 52}, index=pd.date_range("2024-11-24", periods=104, freq="7D"))
seen = []
def m3_spy(w, *a):
    seen.append(w)
    return build_safety_stock_plan(w, *a)
u = annual_usage(wide, T["Item_Master"], 52); abc = abc_classify(u)
m3 = build_safety_stock_plan(wide, T, P, abc, build_plan(T, P, u))
res = run_holdout_backtest(wide, T, P, abc, m3, build_plan, m3_spy).set_index("policy")
assert len(seen) == 1 and seen[0].index.max() < wide.index[-52] and seen[0]["X"].max() == 10
assert res.loc["New, set on earlier weeks only", "fill_rate"] < res.loc["New, set on the test weeks", "fill_rate"]
assert run_holdout_backtest(wide.tail(60), T, P, abc, m3, build_plan, m3_spy) is None

print("All back-test tests passed.")
