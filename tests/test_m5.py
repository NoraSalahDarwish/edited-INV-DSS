"""Hand-checkable tests for the (s, Q) rule. Run:  python tests\\test_m5.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.replenishment import s_q_order_qty

assert s_q_order_qty(ip=30, s=20, Q=50) == 0       # above s: no order
assert s_q_order_qty(ip=20, s=20, Q=50) == 50      # at s: one Q
assert s_q_order_qty(ip=-40, s=20, Q=50) == 100    # deep below s: 2 x Q lifts IP to 60 > 20
assert s_q_order_qty(ip=-30, s=20, Q=50) == 100    # -30 + 50 = 20 is not above s, so 2 x Q

# Small file: REG regular with a discount, SEA seasonal with a discount, NOS without a stock row
import pandas as pd
from engine.loader import _check_sheets_agree
from engine.replenishment import build_replenishment_recommendations, compute_inventory_position

T = {"Item_Master": pd.DataFrame({"sku": ["REG", "SEA", "NOS"], "description": "x", "seasonal": ["N", "Y", "N"],
                                  "supplier_id": "S", "unit_cost_egp": 10.0, "pack_size": 1, "min_order_qty": 1}),
     "Suppliers": pd.DataFrame({"supplier_id": ["S"], "supplier_name": "Sup"}),
     "Quantity_Discounts": pd.DataFrame({"sku": ["REG", "SEA"], "min_qty": 100, "unit_price_egp": 8.0}),
     "Inventory_Status": pd.DataFrame({"sku": ["REG", "SEA"], "on_hand_units": [5, 0], "backorders_units": 0,
                                       "on_order_units": [4, 0]}),
     "Open_POs": pd.DataFrame({"sku": ["REG"], "order_qty": [10]}),
     "Seasonal_Forecast": pd.DataFrame({"sku": ["REG", "SEA"], "month": "2026-12", "forecast_units": 100})}

warn = []
_check_sheets_agree(T, warn)
assert len(warn) == 3
assert list(T["Seasonal_Forecast"]["sku"]) == ["SEA"]                          # REG is not planned twice
assert any("NOS" in m for m in warn) and any("REG (4 in" in m for m in warn)
assert compute_inventory_position(T).loc["REG", "inventory_position"] == 15    # Open_POs (10), not 4

# Unit price follows the quantity really ordered; no safety stock is needed to see the discount
def run(S, sea_qty):
    m3 = pd.DataFrame({"supplier_id": "S", "policy": "(R, s, S)", "abc": "A", "s": 20, "S": S, "Q": 1.0,
                       "ss_units": 0.0, "ss_egp": 0.0}, index=["REG", "NOS"])
    m4 = pd.DataFrame({"sku": ["SEA"], "supplier_id": "S", "method": "WW", "order_qty": sea_qty,
                       "order_release_date": "2026-11-22", "receipt_month": "2026-12"})
    return build_replenishment_recommendations(T, m3, m4, "2026-11-22").set_index("sku")["unit_price_egp"].to_dict()
assert run(S=115, sea_qty=100) == {"REG": 8.0, "SEA": 8.0}                     # order 100: discount tier
assert run(S=114, sea_qty=99) == {"REG": 10.0, "SEA": 10.0}                    # order 99: list price
print("All M5 tests passed.")
