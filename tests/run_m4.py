import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
from engine.loader import load_all
from engine.seasonal import build_seasonal_plans

src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)

summary, schedule = build_seasonal_plans(tables, params)
print("M4 METHOD COMPARISON (Total across all %d seasonal SKUs)" % summary["sku"].nunique())
print(
    summary.groupby("method")[["n_orders", "ordering_cost", "holding_cost", "total_cost"]]
    .sum()
    .sort_values("total_cost")
    .round(0)
    .to_string()
)

print("\nSAMPLE ORDER-RELEASE SCHEDULE (first 15 planned orders):")
print(schedule.head(15).to_string(index=False))