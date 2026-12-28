import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
from engine.loader import load_all
from engine.abc import annual_usage
from engine.eoq import build_plan, compare_limits, adjust_for_limits
src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)
u = annual_usage(wide, tables["Item_Master"], int(params["weeks_per_year"]))
plan = build_plan(tables, params, u)
t = compare_limits(plan, params)
print("BASE PLAN (%d non-seasonal items)" % t["n_items"])
print("  PO lines/yr: %.0f  (limit %d)  ok=%s" % (t["po_lines_per_year"], t["max_po_lines"], t["po_ok"]))
print("  Avg cycle stock: EGP %.0f  (budget %.0f)  ok=%s" % (t["avg_cycle_stock_egp"], t["cycle_budget"], t["budget_ok"]))
print("  Total relevant cost (purchase+order+hold): EGP %.0f" % t["total_relevant_cost"])
print("  Penalty of practical limits vs unconstrained optimum: EGP %.0f" % plan.penalty_egp.sum())
cols = ["supplier_id","D","A","unit_cost","eoq_base","Q","price","orders_per_year","cycle_stock_egp","penalty_pct","note"]
print(plan[plan.has_discount | plan.shelf_life_days.notna()][cols].round(2).to_string())
print(plan.sort_values("penalty_egp", ascending=False).head(8)[cols].round(2).to_string())
adj, info = adjust_for_limits(tables, params, u)
print("\nADJUSTMENT mode=%s mu=%.2f extra cost EGP %.0f" % (info["mode"], info["mu"], info["extra_cost"]))
a = info["adjusted"]
print("  after: PO lines %.0f, cycle stock %.0f, po_ok=%s budget_ok=%s" % (a["po_lines_per_year"], a["avg_cycle_stock_egp"], a["po_ok"], a["budget_ok"]))
