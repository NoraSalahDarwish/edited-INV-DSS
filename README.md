# NileCool IDSS

**NileCool Inventory Decision Support System (IDSS)** is a Python + Streamlit inventory-management application built as a university inventory-management course project. It turns raw ERP exports into a weekly Sunday-morning replenishment plan, covering data validation and ABC analysis (M1), constrained order quantities (M2), probabilistic safety stock (M3), seasonal lot sizing (M4), purchase-order recommendations with KPI tracking (M5), and a 52-week historical back-test.

---

## Modules & Features

- **M1 — Data Loading, Cleaning, ABC & Demand Patterns** (`engine/loader.py`, `engine/abc.py`)
  - Loads either a multi-sheet `.xlsx` workbook or a folder of CSV files (one CSV per sheet, named `<SheetName>.csv`).
  - Validates required sheets, columns, numeric/date types, SKU uniqueness, positive unit costs, and supplier references.
  - Cleans `Demand_History` with a full audit log: **R0** week dates off the weekly calendar moved to the nearest regular week start, **R1** unknown SKUs removed, **R2** duplicate/conflicting rows removed, **R3** missing values and ERP outage weeks linearly interpolated on a complete 7-day calendar, **R4** negative returns clipped to `0`, **R5** statistical spikes replaced by the local median, and **R6** SKUs without any history taken as zero demand. Returns and spikes are treated before gaps are filled.
  - Computes annualized unit/EGP usage, ABC classification (Pareto / DBV curve) with configurable cutoffs, and SKU demand patterns (`no-demand`, `seasonal`, `slow`, `smooth`) with seasonal flag cross-checks.
- **M2 — Order Quantities & Management Limits** (`engine/eoq.py`)
  - Computes EOQ for non-seasonal SKUs under all-units quantity discounts, pack-size rounding, minimum order quantities (MOQ), and shelf-life caps (default 50% of shelf life), reporting practical-limit cost penalties.
  - Compares plan totals against `max_po_lines_per_year` and `warehouse_cycle_stock_budget_egp`.
  - **Apply management limits to the M2 plan** (sidebar checkbox, on by default) re-optimizes order quantities via a Lagrange shadow order cost and shadow holding rate so that both limits are met, or reports the closest plan if none is found; the adjusted plan then feeds M3–M5 and the back-test.
- **M3 — Safety Stock & Control Systems** (`engine/safety_stock.py`)
  - Assigns control policies per SKU: `(s, Q)` for Class B items; `(R, s, S)` for all others: Class A, critical (`Y`), high ordering-cost (`>= 5000` EGP) and Class C items. Class C does not use a plain `(R, S)` system because, with a weekly review, it would raise a PO line almost every week.
  - Models protection-interval (`L + R`) demand including lead-time variability using Normal loss (`G(k)`) for regular items, Poisson demand for slow movers (`mean < 1` unit/week; with a variable lead time the interval demand is negative binomial, mean `μ(L+R)` and variance `μ(L+R) + μ²σ_L²`), and critical-item floor rules for zero-demand items.
  - Plots total safety-stock value against the aggregate (value-weighted) fill rate for equal P2 targets, and compares it with a simple rule that gives every item the same weeks of supply.
  - Computes fill-rate (`P2`) targets by ABC class with critical-item override and generates a safety-stock vs. fill-rate trade-off curve.
- **M4 — Seasonal Lot Sizing** (`engine/seasonal.py`)
  - Plans the net requirement: the open forecast minus the inventory position at the snapshot date.
  - Evaluates five time-varying lot-sizing methods on `Seasonal_Forecast`: **Wagner-Whitin** (exact DP), **Silver-Meal**, **Least Unit Cost (LUC)**, **Part-Period Balancing (PPB)**, and **Lot-for-Lot (L4L)**.
  - Selects the lowest-cost method per SKU and produces a lead-time-offset order-release schedule. Releases already past due are marked as late.
  - Applies all-units discounts: Wagner-Whitin is solved exactly with the price breaks (for tables with very many breaks, a close approximation), the heuristics run once per price tier, and L4L stays the plain reference. Total cost = ordering + holding - discount saving.
- **M5 — Sunday Replenishment, KPIs & Excel Export** (`engine/replenishment.py`)
  - Computes inventory position (`IP = on_hand + on_order - backorders`, where on order is the total of the open lines in `Open_POs`, or `on_order_units` for items without an open line) and generates supplier-grouped PO recommendations for non-seasonal M3 items and due M4 seasonal releases (rounded to pack size and MOQ). Each line is priced at the discount tier its quantity reaches.
  - Warns when the sheets disagree: on-order quantities, items without a stock row (no order is recommended), and forecasts for items that are not seasonal (ignored).
  - The Sunday snapshot date comes from `snapshot_date` in `Parameters`, or else is one week after the latest `week_start` in `Demand_History` (editable in the sidebar).
  - Displays overall and per-ABC-class KPIs (inventory value, turnover, days of supply, SKUs below `s`, backorders, expected fill rate) and exports recommendations (`PO_Recommendations`, `By_Supplier`, `KPI_By_Class`) to `.xlsx`.
- **52-Week Back-Test & Sensitivity Analysis** (`engine/backtest.py`)
  - Simulates 52 weeks of cleaned demand with common random lead times to compare legacy `current_min`/`current_max` policies against the new M3 policies (overall and by ABC class).
  - Fair test: sets the policy on the weeks before the 52 test weeks only, then simulates it on the same test weeks (needs at least 26 earlier weeks).
  - Runs holding-rate sensitivity across `r in (0.20, 0.25, 0.30, 0.35, 0.40)`.

---

## Input Data Format

The loader accepts either:
1. A single Excel workbook (`.xlsx`) containing the 8 sheets below, or
2. A folder of CSV files—one CSV per sheet, named exactly like the sheet (e.g., `Item_Master.csv`, `Suppliers.csv`, ..., `Parameters.csv`).

### Required Sheets & Columns

Derived from `SCHEMA` in `engine/loader.py`:

| Sheet / CSV Name | Required Columns |
| --- | --- |
| `Item_Master` | `sku`, `description`, `category`, `uom`, `unit_cost_egp`, `supplier_id`, `pack_size`, `min_order_qty`, `shelf_life_days` *(optional)*, `critical`, `seasonal`, `current_min`, `current_max` |
| `Suppliers` | `supplier_id`, `supplier_name`, `order_cost_egp`, `lead_time_mean_days`, `lead_time_sd_days` |
| `Demand_History` | `week_start`, `sku`, `demand_units` |
| `Quantity_Discounts` | `sku`, `supplier_id`, `min_qty`, `unit_price_egp` |
| `Inventory_Status` | `sku`, `on_hand_units`, `backorders_units`, `on_order_units` |
| `Open_POs` | `po_number`, `supplier_id`, `sku`, `order_date`, `order_qty`, `expected_receipt_date` |
| `Seasonal_Forecast` | `sku`, `month`, `forecast_units` |
| `Parameters` | `parameter`, `value` |

### `Parameters` Keys

Keys read by the engine and UI from the `Parameters` sheet:

| Parameter Key | Default / Notes | Used In |
| --- | --- | --- |
| `holding_cost_rate` | `0.30` *(legacy key `holding_rate` is still accepted and normalized)* | `loader.py`, `eoq.py`, `seasonal.py`, `backtest.py`, `app.py` |
| `weeks_per_year` | `52` | `eoq.py`, `app.py`, `tests/run_*.py` |
| `review_period_weeks` | `1.0` | `safety_stock.py`, `backtest.py`, `app.py` |
| `abc_cutoff_A` | `0.80` | `app.py`, `tests/run_*.py` |
| `abc_cutoff_B` | `0.95` | `app.py`, `tests/run_*.py` |
| `target_fill_rate_A` | `0.98` | `safety_stock.py`, `app.py` |
| `target_fill_rate_B` | `0.96` | `safety_stock.py`, `app.py` |
| `target_fill_rate_C` | `0.93` | `safety_stock.py`, `app.py` |
| `target_fill_rate_critical` | `0.995` | `safety_stock.py`, `app.py` |
| `snapshot_date` | The week after the last week in `Demand_History` | `replenishment.py`, `app.py` |
| `max_po_lines_per_year` | Required | `eoq.py` |
| `warehouse_cycle_stock_budget_egp` | Required | `eoq.py` |

A default that is used, or a fraction typed as a percentage (`98` for `0.98`), is reported in a warning.

Blank cells are accepted only in `shelf_life_days` (no limit), `pack_size` and `min_order_qty` (1 is used), `demand_units` (filled by R3) and the three `Inventory_Status` quantities (0). Any other blank number is reported with its location.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the App

```bash
streamlit run app.py
```

Provide input data in any of three ways:
- **Sidebar upload**: upload an `.xlsx` workbook directly.
- **Local path box**: enter a path to an `.xlsx` file or a folder of CSVs.
- **Environment variable**: set `NILECOOL_DATA` before launching Streamlit to pre-fill the local path box (e.g., `NILECOOL_DATA=sample_data streamlit run app.py`).

In the sidebar you can also adjust policy parameters, override the Sunday snapshot date (defaults to `snapshot_date` in `Parameters`), and toggle **Apply management limits to the M2 plan** so the constrained M2 plan flows into M3–M5 and the back-test.

---

## Trying with Sample Data

Generate a synthetic 30-SKU dataset (written as a folder of CSVs matching `SCHEMA`):

```bash
python tools/make_sample_data.py sample_data
```

Then start the app with `streamlit run app.py` and enter `sample_data` in the sidebar path box (or set `NILECOOL_DATA=sample_data`).

---

## Tests

### Standalone Unit Tests (no data required)

```bash
python tests/test_m1.py
python tests/test_m2.py
python tests/test_m3.py
python tests/test_m4.py
python tests/test_m5.py
python tests/test_backtest.py
```

### Data-Driven Pipeline Scripts

Pass the `.xlsx` workbook or CSV folder as the first CLI argument, or set the `NILECOOL_DATA` environment variable:

```bash
python tests/run_m1.py sample_data
python tests/run_m2.py sample_data
python tests/run_m3.py sample_data
python tests/run_m4.py sample_data
python tests/run_m5.py sample_data
python tests/run_backtest.py sample_data
```

---

## Project Structure

```text
NileCool/
├── app.py                     # Streamlit UI (M5, M1–M4, Item Drill-Down, Back-Test & Sensitivity)
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── engine/
│   ├── __init__.py
│   ├── loader.py              # M1: Excel/CSV loading, schema validation, demand cleaning (R1–R5)
│   ├── abc.py                 # M1: Annual usage, ABC (Pareto/DBV) classification, demand patterns
│   ├── eoq.py                 # M2: EOQ, all-units discounts, pack/MOQ/shelf-life, limit adjustment
│   ├── safety_stock.py        # M3: Control policies, Normal/Poisson safety stock, P2 trade-off
│   ├── seasonal.py            # M4: Wagner-Whitin, Silver-Meal, LUC, PPB, L4L, release schedule
│   ├── replenishment.py       # M5: Inventory position, Sunday PO recommendations, KPIs, Excel export
│   └── backtest.py            # 52-week back-test vs legacy MIN/MAX & holding-rate sensitivity
├── tools/
│   └── make_sample_data.py    # Synthetic CSV-folder dataset generator
└── tests/
    ├── test_m1.py             # Cleaning-rule and parameter unit tests (no data needed)
    ├── test_m2.py             # Hand-checkable M2 unit tests (no data needed)
    ├── test_m3.py             # Hand-checkable M3 unit tests (no data needed)
    ├── test_m4.py             # Hand-checkable M4 unit tests (no data needed)
    ├── test_m5.py             # (s, Q) order-rule unit tests (no data needed)
    ├── test_backtest.py       # Lead-time timing test (no data needed)
    ├── run_m1.py              # M1 runner (requires data)
    ├── run_m2.py              # M2 runner (requires data)
    ├── run_m3.py              # M3 runner (requires data)
    ├── run_m4.py              # M4 runner (requires data)
    ├── run_m5.py              # M5 runner (requires data)
    └── run_backtest.py        # Back-test & sensitivity runner (requires data)
```
