import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
from engine.loader import load_all
from engine.abc import annual_usage, abc_classify
from engine.eoq import build_plan
from engine.safety_stock import build_safety_stock_plan
from engine.seasonal import build_seasonal_plans
from engine.replenishment import build_replenishment_recommendations, compute_kpi_dashboard

src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)
u = annual_usage(wide, tables["Item_Master"], int(params["weeks_per_year"]))
a = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
plan = build_plan(tables, params, u)
m3 = build_safety_stock_plan(wide, tables, params, a, plan)
_, sched = build_seasonal_plans(tables, params)

recs = build_replenishment_recommendations(tables, m3, sched)
kpis, by_class = compute_kpi_dashboard(tables, a, m3, recs)

print("M5 KPI DASHBOARD")
for k, v in kpis.items():
    print(f"  {k}: {v}")
print("\nBY ABC CLASS:")
print(by_class.to_string(index=False))
print(f"\nSUNDAY PO RECOMMENDATIONS ({len(recs)} lines):")
if len(recs) > 0:
    print(recs[["supplier_id", "sku", "source", "ip", "s", "S", "order_qty", "line_value_egp", "reason"]].head(20).to_string(index=False))