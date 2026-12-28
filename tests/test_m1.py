"""Hand-checkable tests for M1 cleaning and parameters. Run:  python tests/test_m1.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from engine.loader import clean_demand, parameters_dict, parse_month

WEEKS = pd.date_range("2025-01-05", periods=20, freq="7D")          # Sundays


def clean(values, weeks=WEEKS, skus=("X",)):
    d = pd.DataFrame({"week_start": weeks, "sku": "X", "demand_units": values})
    return clean_demand({"Demand_History": d, "Item_Master": pd.DataFrame({"sku": list(skus)})})


# 1) A gap next to a return or a spike is filled from the corrected values
v = [20.0] * 20; v[9], v[10] = np.nan, -20.0
wide, _ = clean(v)
assert wide["X"].iloc[10] == 0 and wide["X"].iloc[9] == 10          # halfway between 20 and 0, not between 20 and -20
v = [10.0] * 20; v[9], v[10] = np.nan, 1000.0
wide, log = clean(v)
assert (wide["X"] == 10).all() and "R5 spike" in set(log["rule"])

# 2) One week dated a day late: moved back, no demand is lost
w = list(WEEKS); w[0] += pd.Timedelta(days=1)
v = list(np.arange(20.0) + 5)
wide, log = clean(v, w)
assert list(wide["X"]) == v and list(wide.index) == list(WEEKS) and "R0 week date" in set(log["rule"])

# 3) SKU without history: zero demand, logged
wide, log = clean([10.0] * 20, skus=("X", "NEW"))
assert (wide["NEW"] == 0).all() and "R6 no history" in set(log["rule"])

# 4) Parameters: percentages converted, missing ones reported
p = parameters_dict({"Parameters": pd.DataFrame({"parameter": ["holding_rate", "target_p2_A"], "value": [0.25, 98]})})
assert p["holding_cost_rate"] == 0.25 and p["target_p2_A"] == 0.98
assert any("target_fill_rate_A" in m for m in p["_warnings"]) and any("target_fill_rate_B" in m for m in p["_warnings"])

# 4b) Targets and snapshot date under the names used in the workbook
from engine.replenishment import default_snapshot_date
names = ["target_fill_rate_A", "target_fill_rate_B", "target_fill_rate_C", "target_fill_rate_critical", "snapshot_date"]
T = {"Parameters": pd.DataFrame({"parameter": names, "value": [0.91, 0.92, 0.93, 0.94, "2026-11-22"]}),
     "Demand_History": pd.DataFrame({"week_start": WEEKS})}
p = parameters_dict(T)
assert [p["target_p2_" + c] for c in ("A", "B", "C", "critical")] == [0.91, 0.92, 0.93, 0.94]
assert not any("fill_rate" in m for m in p["_warnings"])
assert default_snapshot_date(T) == pd.Timestamp("2026-11-22")
T["Parameters"]["value"] = T["Parameters"]["value"].replace("2026-11-22", "soon")
assert default_snapshot_date(T) == WEEKS[-1] + pd.Timedelta(days=7)
assert any("snapshot_date" in m for m in parameters_dict(T)["_warnings"])

# 5) Month formats
m = parse_month(pd.Series(["2026-12", "2026-12-01", "2026-12-15 00:00:00"]))
assert (m == pd.Timestamp("2026-12-01")).all()
print("All M1 tests passed.")
