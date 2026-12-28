"""Hand-checkable tests for M2. Run:  python tests\\test_m2.py"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.eoq import eoq, total_cost, optimise_item

# 1) Plain EOQ - CH-1042 (epoxy kit): D=366, A=710, c=420, r=0.30  ->  h=126
#    EOQ = sqrt(2*710*366/126) = sqrt(4124.76) = 64.2 ; with pack 1 the plan buys 64
assert abs(eoq(366, 710, 0.3 * 420) - 64.22) < 0.01
r = optimise_item(366, 710, 0.3, [(1, 420)], pack=1, moq=1)
assert r["Q"] == 64

# 2) Pack-size rounding - D=3143, A=710, c=95, pack=24: EOQ=395.7 -> candidates 384 or 408 -> picks cheaper (384)
r = optimise_item(3143, 710, 0.3, [(1, 95)], pack=24, moq=24)
assert r["Q"] % 24 == 0 and r["Q"] == 384

# 3) All-units discount - MR-1105: D=1185, A=440, tiers 4800 / 4680 (>=50) / 4590 (>=100), r=0.30
tiers = [(1, 4800), (50, 4680), (100, 4590)]
tc = {q: total_cost(q, 1185, 440, 0.3, p) for q, p in [(27, 4800), (50, 4680), (100, 4590)]}
best = min(tc, key=tc.get)
r = optimise_item(1185, 440, 0.3, tiers, pack=1, moq=1)
assert r["Q"] == best == 100, (r, tc)

# 4) Shelf-life cap blocks the cheapest tier - CH-1049: D=1092, 180-day shelf life, cap = 50% -> ~270 units
#    tier 500 (3300) is NOT allowed, so the planner takes tier 200 (3460) instead of 500.
tiers = [(1, 3600), (200, 3460), (500, 3300)]
cap = 1092 / 52 * (180 * 0.5 / 7)
r = optimise_item(1092, 710, 0.3, tiers, pack=1, moq=1, shelf_cap=cap)
assert r["Q"] == 200 and r["cheaper_tier_blocked"]

# 5) Shelf life shorter than MOQ: must still buy the MOQ and flag it
r = optimise_item(10, 500, 0.3, [(1, 100)], pack=12, moq=12, shelf_cap=3)
assert r["Q"] == 12 and r["shelf_forced"]
# 6) EOQ above the shelf-life cap: buy up to the cap, not the MOQ.
#    D=316, A=710, c=100, r=0.30 -> EOQ = sqrt(2*710*316/30) = 122.3 > cap 78.1 -> Q = 78
r = optimise_item(316, 710, 0.3, [(1, 100)], pack=1, moq=1, shelf_cap=78.1)
assert r["Q"] == 78, r
# 7) Limit adjustment must respect BOTH limits, and say so when it cannot
import pandas as pd
from engine.eoq import adjust_for_limits, build_plan
n = 12
T = {"Item_Master": pd.DataFrame({"sku": range(n), "seasonal": "N", "supplier_id": ["S1", "S2"] * 6,
                                  "unit_cost_egp": [50 * (i + 1) for i in range(n)], "pack_size": 1, "min_order_qty": 1,
                                  "shelf_life_days": float("nan")}),
     "Suppliers": pd.DataFrame({"supplier_id": ["S1", "S2"], "order_cost_egp": [100, 5000]}),
     "Quantity_Discounts": pd.DataFrame({"sku": [], "min_qty": [], "unit_price_egp": []})}
U = pd.DataFrame({"annual_units": [300 + 100 * i for i in range(n)]})
P = {"holding_cost_rate": 0.3, "max_po_lines_per_year": 1e9, "warehouse_cycle_stock_budget_egp": 1e12}
_, i0 = adjust_for_limits(T, P, U)
lines, stock = i0["base"]["po_lines_per_year"], i0["base"]["avg_cycle_stock_egp"]
_, one = adjust_for_limits(T, dict(P, max_po_lines_per_year=lines * 0.8), U)
assert one["feasible"] and one["mode"] == "orders" and one["adjusted"]["po_ok"]
tight = one["adjusted"]["avg_cycle_stock_egp"] * 0.97       # just below what the one-limit answer needs
_, two = adjust_for_limits(T, dict(P, max_po_lines_per_year=lines * 0.8, warehouse_cycle_stock_budget_egp=tight), U)
assert two["feasible"] and two["adjusted"]["po_ok"] and two["adjusted"]["budget_ok"] and two["mode"] == "both"
_, no = adjust_for_limits(T, dict(P, max_po_lines_per_year=lines * 0.8, warehouse_cycle_stock_budget_egp=stock * 0.2), U)
assert not no["feasible"]
# 8) Final Q against the plain EOQ: pack rounding costs more, a discount saves
one = dict(T, Item_Master=T["Item_Master"].head(1).assign(pack_size=500))
row = build_plan(one, P, U.head(1)).iloc[0]
assert row["vs_eoq_egp"] > 0 and abs(row["vs_eoq_egp"] - (row["tc_final"] - row["tc_eoq_base"])) < 1e-9
one = dict(T, Item_Master=T["Item_Master"].head(1),
           Quantity_Discounts=pd.DataFrame({"sku": [0], "min_qty": [100], "unit_price_egp": [40.0]}))
assert build_plan(one, P, U.head(1)).iloc[0]["vs_eoq_egp"] < 0

print("All M2 tests passed.")
