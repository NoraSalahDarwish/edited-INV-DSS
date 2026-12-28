import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
from engine.loader import load_all
from engine.abc import annual_usage, abc_classify
from engine.eoq import build_plan
from engine.safety_stock import build_safety_stock_plan
from engine.backtest import run_backtest, run_holdout_backtest, run_sensitivity_holding_rate

src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)
u = annual_usage(wide, tables["Item_Master"], int(params["weeks_per_year"]))
a = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
plan = build_plan(tables, params, u)
m3 = build_safety_stock_plan(wide, tables, params, a, plan)

overall, by_class, per_sku = run_backtest(wide, tables, a, m3, n_weeks=52, seed=42)
print("52-WEEK BACK-TEST: OVERALL")
print(overall.round(4).to_string(index=False))

print("\n52-WEEK BACK-TEST: BY ABC CLASS")
print(by_class.round(4).to_string(index=False))

print("\nFAIR TEST: POLICY SET ON EARLIER WEEKS ONLY")
holdout = run_holdout_backtest(wide, tables, params, a, m3, build_plan, build_safety_stock_plan)
print("needs more history" if holdout is None else holdout.round(4).to_string(index=False))

print("\nSENSITIVITY: HOLDING RATE r")
sens = run_sensitivity_holding_rate(wide, tables, params, u, a, build_plan, build_safety_stock_plan)
print(sens.to_string(index=False))