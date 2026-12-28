"""Synthetic NileCool workbook as a CSV folder (the loader accepts a folder of CSVs)."""
import sys, os
import numpy as np, pandas as pd
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
sups = pd.DataFrame({"supplier_id": ["S1", "S2", "S3"], "supplier_name": ["Alpha", "Beta", "Gamma"],
                     "order_cost_egp": [440, 710, 1200], "lead_time_mean_days": [7, 14, 21],
                     "lead_time_sd_days": [2, 4, 6]})
n = 30
skus = [f"SK-{i:03d}" for i in range(n)]
cost = np.round(rng.lognormal(6, 1.2, n), 0) + 20
mean = np.round(rng.lognormal(2, 1.0, n), 1)
mean[-3:] = [0.3, 0.6, 0.0]                      # slow movers + a zero-demand item
seasonal = ["Y" if i in (5, 6) else "N" for i in range(n)]
im = pd.DataFrame({"sku": skus, "description": [f"Item {i}" for i in range(n)], "category": "Parts",
                   "uom": "EA", "unit_cost_egp": cost, "supplier_id": [sups.supplier_id[i % 3] for i in range(n)],
                   "pack_size": [1 if i % 4 else 6 for i in range(n)], "min_order_qty": [1 if i % 4 else 6 for i in range(n)],
                   "shelf_life_days": [np.nan if i % 7 else 180 for i in range(n)],
                   "critical": ["Y" if i in (2, 29) else "N" for i in range(n)], "seasonal": seasonal,
                   "current_min": np.ceil(mean * 2), "current_max": np.ceil(mean * 6) + 1})
weeks = pd.date_range("2024-11-24", periods=104, freq="7D")
dh = pd.DataFrame([(w.strftime("%Y-%m-%d"), s, int(rng.poisson(m))) for w in weeks for s, m in zip(skus, mean)],
                  columns=["week_start", "sku", "demand_units"])
qd = pd.DataFrame({"sku": ["SK-000", "SK-000", "SK-001"], "supplier_id": ["S1", "S1", "S2"],
                   "min_qty": [50, 100, 40], "unit_price_egp": [cost[0] * .97, cost[0] * .95, cost[1] * .96]})
inv = pd.DataFrame({"sku": skus, "on_hand_units": np.round(mean * rng.uniform(0, 4, n)),
                    "backorders_units": [3 if i == 4 else 0 for i in range(n)], "on_order_units": 0})
po = pd.DataFrame({"po_number": ["PO1"], "supplier_id": ["S1"], "sku": ["SK-003"], "order_date": ["2026-11-15"],
                   "order_qty": [10], "expected_receipt_date": ["2026-11-25"]})
months = pd.period_range("2026-12", periods=12, freq="M").astype(str)
sf = pd.DataFrame([(s, m, int(f)) for s in ("SK-005", "SK-006") for m, f in
                   zip(months, 40 + 120 * np.maximum(0, np.sin(np.arange(12) / 12 * 2 * np.pi)))],
                  columns=["sku", "month", "forecast_units"])
par = pd.DataFrame({"parameter": ["holding_cost_rate", "weeks_per_year", "review_period_weeks", "abc_cutoff_A",
                                  "abc_cutoff_B", "target_fill_rate_A", "target_fill_rate_B", "target_fill_rate_C",
                                  "target_fill_rate_critical", "snapshot_date",
                                  "max_po_lines_per_year", "warehouse_cycle_stock_budget_egp"],
                    "value": [0.30, 52, 1, 0.80, 0.95, 0.98, 0.96, 0.93, 0.995, "2026-11-22", 150, 2_000_000]})
for name, df in {"Item_Master": im, "Suppliers": sups, "Demand_History": dh, "Quantity_Discounts": qd,
                 "Inventory_Status": inv, "Open_POs": po, "Seasonal_Forecast": sf, "Parameters": par}.items():
    df.to_csv(os.path.join(out, name + ".csv"), index=False)
print("written", out)
