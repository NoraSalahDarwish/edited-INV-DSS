import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from engine.loader import load_all, SchemaError
from engine.abc import annual_usage, abc_classify, demand_pattern
src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NILECOOL_DATA", "")
if not src or not os.path.exists(src):
    sys.exit("Data not found. Pass the .xlsx file or CSV folder as the first argument, "
             "or set NILECOOL_DATA.\nSample data: python tools/make_sample_data.py sample_data")
tables, params, wide, log = load_all(src)
print("weeks", len(wide), "skus", wide.shape[1], "| log rows", len(log))
print(log.groupby("rule").size().to_string())
print(log[log.rule.isin(["R2 duplicate row","R4 negative (return)","R5 spike"])].to_string())
u = annual_usage(wide, tables["Item_Master"], int(params["weeks_per_year"]))
print("annual EGP usage (last 52 wks): %.1f M" % (u.annual_egp.sum()/1e6))
a = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
print(a.abc.value_counts().to_dict(), a.groupby("abc").share.sum().round(3).to_dict())
print(a.head(12)[["description","annual_egp","cum_share","abc"]].to_string())
p = demand_pattern(wide, tables["Item_Master"])
print(p.pattern.value_counts().to_dict()); print(p[p.seasonal_check!="ok"][["mean_wk","peak_month_ratio","seasonal_check"]].to_string())
# bad-file test
bad = {k: v.copy() for k, v in tables.items()}; del bad["Suppliers"]; bad["Item_Master"] = bad["Item_Master"].drop(columns=["unit_cost_egp"])
from engine.loader import validate_schema; print(validate_schema(bad))
