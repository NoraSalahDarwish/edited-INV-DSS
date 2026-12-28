import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
from engine.loader import load_all
from engine.abc import annual_usage, abc_classify
from engine.eoq import build_plan
from engine.safety_stock import build_safety_stock_plan, safety_stock_tradeoff

src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)
u = annual_usage(wide, tables["Item_Master"], int(params["weeks_per_year"]))
a = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
plan = build_plan(tables, params, u)

m3 = build_safety_stock_plan(wide, tables, params, a, plan)
print("M3 PLAN (%d non-seasonal SKUs)" % len(m3))
print("  Total Safety Stock: EGP %.0f  (%.0f units)" % (m3.ss_egp.sum(), m3.ss_units.sum()))
print("  Total Expected Orders/yr: %.1f" % m3.orders_per_yr.sum())
print("  By control system:", m3.policy.value_counts().to_dict())
print("  By distribution:  ", m3.dist.value_counts().to_dict())
print("\nBy ABC class:")
print(m3.groupby("abc")[["ss_egp", "exp_p2", "orders_per_yr"]].agg(
    {"ss_egp": "sum", "exp_p2": "mean", "orders_per_yr": "sum"}
).round(3).to_string())

cols = ["abc", "critical", "policy", "dist", "mu_w", "mu_PI", "sd_PI", "k", "ss_units", "ss_egp", "s", "S", "exp_p2", "note"]
print("\nTop 10 by safety-stock EGP:")
print(m3.sort_values("ss_egp", ascending=False).head(10)[cols].round(2).to_string())

print("\nTrade-off curve (total safety stock vs. P2 target):")
curve, summary = safety_stock_tradeoff(m3)
print(curve.round(4).to_string(index=False))
print(summary)