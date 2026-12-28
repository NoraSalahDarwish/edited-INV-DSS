"""M1 part 1: load the workbook / CSV folder, validate the schema, clean the demand history.

Nothing here knows any SKU, supplier or value: everything is read from the file.
"""
from __future__ import annotations
import os
import pandas as pd
import numpy as np

# Required sheets -> required columns (the "schema contract" with the ERP export)
SCHEMA = {
    "Item_Master": ["sku", "description", "category", "uom", "unit_cost_egp", "supplier_id",
                    "pack_size", "min_order_qty", "shelf_life_days", "critical", "seasonal",
                    "current_min", "current_max"],
    "Suppliers": ["supplier_id", "supplier_name", "order_cost_egp",
                  "lead_time_mean_days", "lead_time_sd_days"],
    "Demand_History": ["week_start", "sku", "demand_units"],
    "Quantity_Discounts": ["sku", "supplier_id", "min_qty", "unit_price_egp"],
    "Inventory_Status": ["sku", "on_hand_units", "backorders_units", "on_order_units"],
    "Open_POs": ["po_number", "supplier_id", "sku", "order_date", "order_qty",
                 "expected_receipt_date"],
    "Seasonal_Forecast": ["sku", "month", "forecast_units"],
    "Parameters": ["parameter", "value"],
}
NUMERIC = {
    "Item_Master": ["unit_cost_egp", "pack_size", "min_order_qty", "shelf_life_days",
                    "current_min", "current_max"],
    "Suppliers": ["order_cost_egp", "lead_time_mean_days", "lead_time_sd_days"],
    "Demand_History": ["demand_units"],
    "Quantity_Discounts": ["min_qty", "unit_price_egp"],
    "Inventory_Status": ["on_hand_units", "backorders_units", "on_order_units"],
    "Open_POs": ["order_qty"],
    "Seasonal_Forecast": ["forecast_units"],
}
DATES = {"Demand_History": ["week_start"], "Open_POs": ["order_date", "expected_receipt_date"]}
# Numeric cells that may be blank, and what a blank means. Every other blank number is reported.
MAY_BE_BLANK = {
    "shelf_life_days",                                             # no expiry limit
    "pack_size", "min_order_qty",                                  # 1 (the user is told)
    "demand_units",                                                # outage week, filled by rule R3
    "on_hand_units", "backorders_units", "on_order_units",         # 0
}
NOT_NEGATIVE = {"Suppliers": ["order_cost_egp", "lead_time_mean_days", "lead_time_sd_days"],
                "Seasonal_Forecast": ["forecast_units"]}
UNIQUE_KEYS = {"Item_Master": "sku", "Suppliers": "supplier_id", "Inventory_Status": "sku"}
REQUIRED_PARAMS = ["max_po_lines_per_year", "warehouse_cycle_stock_budget_egp"]
PARAM_DEFAULTS = {"holding_cost_rate": 0.30, "weeks_per_year": 52.0, "review_period_weeks": 1.0,
                  "abc_cutoff_A": 0.80, "abc_cutoff_B": 0.95, "target_p2_A": 0.98, "target_p2_B": 0.96,
                  "target_p2_C": 0.93, "target_p2_critical": 0.995}
# Name in the workbook -> name used in the engine. The workbook name wins if both are present.
PARAM_ALIASES = {"holding_rate": "holding_cost_rate",
                 "target_fill_rate_A": "target_p2_A", "target_fill_rate_B": "target_p2_B",
                 "target_fill_rate_C": "target_p2_C", "target_fill_rate_critical": "target_p2_critical"}
FRACTION_PARAMS = [k for k in PARAM_DEFAULTS if k not in ("weeks_per_year", "review_period_weeks")]


class SchemaError(Exception):
    """Raised with a list of plain-language problems; the UI shows them, never a traceback."""
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def read_tables(source) -> dict[str, pd.DataFrame]:
    """`source` = path to .xlsx, path to a folder of CSVs, or an uploaded file object (.xlsx)."""
    try:
        if isinstance(source, (str, os.PathLike)) and os.path.isdir(source):
            out = {}
            for f in os.listdir(source):
                if f.lower().endswith(".csv"):
                    out[os.path.splitext(f)[0]] = pd.read_csv(os.path.join(source, f))
            return out
        return pd.read_excel(source, sheet_name=None)
    except Exception as e:  # unreadable file
        raise SchemaError([f"Could not read the file: {e}"])


def parse_month(col: pd.Series) -> pd.Series:
    """Month column -> first day of the month. Accepts 'YYYY-MM' text, full dates and Excel dates."""
    dt = pd.to_datetime(col.astype(str), errors="coerce", format="mixed")
    return dt.dt.to_period("M").dt.to_timestamp()


def validate_schema(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Return a list of human-readable problems (empty list = OK)."""
    problems = []
    for sheet, cols in SCHEMA.items():
        if sheet not in tables:
            problems.append(f"Missing sheet '{sheet}'.")
            continue
        df = tables[sheet]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            problems.append(f"Sheet '{sheet}' is missing column(s): {', '.join(missing)}.")
            continue
        for c in NUMERIC.get(sheet, []):
            bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
            if bad.any():
                problems.append(f"Sheet '{sheet}', column '{c}': {int(bad.sum())} value(s) are not "
                                f"numbers (e.g. '{df.loc[bad, c].iloc[0]}').")
            blank = df[c].isna()
            if blank.any() and c not in MAY_BE_BLANK:
                problems.append(f"Sheet '{sheet}', column '{c}': {int(blank.sum())} blank cell(s), "
                                f"first for {cols[0]} '{df.loc[blank, cols[0]].iloc[0]}'.")
        for c in DATES.get(sheet, []):
            bad = pd.to_datetime(df[c], errors="coerce").isna() & df[c].notna()
            if bad.any():
                problems.append(f"Sheet '{sheet}', column '{c}': {int(bad.sum())} value(s) are not dates.")
    if not problems:  # referential checks only when the structure is fine
        im, sp = tables["Item_Master"], tables["Suppliers"]
        for sheet, key in UNIQUE_KEYS.items():
            dup = tables[sheet][key][tables[sheet][key].duplicated()]
            if len(dup):
                problems.append(f"{sheet} lists the same {key} more than once: {sorted(set(map(str, dup)))}.")
        for sheet, cs in NOT_NEGATIVE.items():
            for c in cs:
                if (pd.to_numeric(tables[sheet][c]) < 0).any():
                    problems.append(f"Sheet '{sheet}', column '{c}' has negative values.")
        dh = tables["Demand_History"]
        if len(im) == 0:
            problems.append("Item_Master has no items.")
        if len(dh) == 0:
            problems.append("Demand_History has no rows.")
        elif dh["week_start"].isna().any():
            problems.append(f"Demand_History has {int(dh['week_start'].isna().sum())} row(s) with no week_start.")
        if parse_month(tables["Seasonal_Forecast"]["month"]).isna().any():
            problems.append("Seasonal_Forecast has month values that are not dates (expected YYYY-MM).")
        par = tables["Parameters"].set_index("parameter")["value"]
        for k in REQUIRED_PARAMS:
            v = pd.to_numeric(par[par.index == k], errors="coerce")
            if len(v) == 0 or v.isna().any():
                problems.append(f"Parameters needs a number for '{k}'.")
        hr = pd.to_numeric(par[par.index.isin(["holding_cost_rate", "holding_rate"])], errors="coerce")
        if (hr <= 0).any():
            problems.append("Parameters: the holding cost rate must be above zero.")
        unk = set(im["supplier_id"]) - set(sp["supplier_id"])
        if unk:
            problems.append(f"Item_Master uses supplier(s) not in Suppliers: {sorted(unk)}.")
        if (pd.to_numeric(im["unit_cost_egp"]) <= 0).any():
            problems.append("Item_Master has unit costs that are zero or negative.")
    return problems


def snapshot_parameter(tables) -> pd.Timestamp | None:
    """The snapshot_date of the Parameters sheet, or None when it is absent or not a date."""
    p = tables["Parameters"]
    v = p.loc[p["parameter"] == "snapshot_date", "value"]
    if len(v) == 0 or pd.notna(pd.to_numeric(str(v.iloc[-1]), errors="coerce")):
        return None
    d = pd.to_datetime(str(v.iloc[-1]), errors="coerce")
    return None if pd.isna(d) else d.normalize()


def parameters_dict(tables) -> dict:
    """Parameters sheet as a dict. Defaults and corrections are listed in out['_warnings'] for the UI."""
    p = tables["Parameters"].set_index("parameter")["value"]
    out, warn = {}, []
    for k, v in p.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    for alias, name in PARAM_ALIASES.items():
        if alias in out:
            v = out.pop(alias)
            if alias != "holding_rate" or name not in out:   # `holding_rate` is only an old spelling
                out[name] = v
    shown = {name: alias for alias, name in PARAM_ALIASES.items() if alias != "holding_rate"}
    for key, default in PARAM_DEFAULTS.items():
        v = out.get(key)
        label = shown.get(key, key)                          # messages use the workbook's name
        if not isinstance(v, float) or np.isnan(v):
            out[key] = default
            warn.append(f"Parameter '{label}' is missing or not a number: {default:g} is used.")
        elif key in FRACTION_PARAMS and 1.0 < v <= 100.0:
            out[key] = v / 100.0
            warn.append(f"Parameter '{label}' = {v:g} was read as a percentage: {v / 100.0:g} is used.")
    if "snapshot_date" in out and snapshot_parameter(tables) is None:
        warn.append(f"Parameter 'snapshot_date' = {out['snapshot_date']} is not a date: the week after the last "
                    "demand week is used.")
    out["_warnings"] = warn
    return out


def clean_demand(tables, spike_sigma: float = 6.0, spike_ratio: float = 3.0):
    """Clean Demand_History. Returns (clean wide DataFrame weeks x SKUs, log DataFrame).

    Rules (each change is logged with sku / week / old / new / rule). They run in the order
    R0, R1, R2, R4, R5, R3, R6: returns and spikes are treated BEFORE gaps are filled, so a bad value
    next to a gap cannot leak into the filled week.
      R0 Week date off the weekly calendar: moved to the nearest regular week start (the weekday used
         by most rows).
      R1 Unknown SKU (not in Item_Master): row removed.
      R2 Exact duplicate (week, sku): keep one.
      R3 Missing value (ERP outage week, blank cells): filled by linear interpolation between the
         neighbouring weeks of the same SKU (edge weeks: nearest value).  Weeks missing entirely
         from the calendar are re-created as missing first.
      R4 Negative demand (returns booked as negative issues): set to 0 (returns are not demand).
      R5 Spike: a value > mean_rest + spike_sigma*sd_rest AND > spike_ratio*mean_rest (leave-one-out,
         so the spike cannot hide itself): replaced by the median of the 4 weeks on either side.
      R6 SKU in Item_Master without any demand record: demand is taken as zero.
    """
    d = tables["Demand_History"].copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    d["demand_units"] = pd.to_numeric(d["demand_units"], errors="coerce")
    master = set(tables["Item_Master"]["sku"])
    log = []

    def add(rule, sku, week, old, new, note=""):
        log.append({"rule": rule, "sku": sku, "week_start": week, "old_value": old,
                    "new_value": new, "note": note})

    # R0
    d["week_start"] = d["week_start"].dt.normalize()
    usual = int(d["week_start"].dt.weekday.mode().iloc[0])
    off = (d["week_start"].dt.weekday - usual) % 7
    moved = d["week_start"] - pd.to_timedelta(off.where(off <= 3, off - 7), unit="D")
    for old, new in sorted(set(zip(d.loc[off != 0, "week_start"], moved[off != 0]))):
        add("R0 week date", "ALL SKUs", new, None, None, f"week dated {old.date()} moved to {new.date()}")
    d["week_start"] = moved
    # R1
    unk = ~d["sku"].isin(master)
    for _, r in d[unk].iterrows():
        add("R1 unknown SKU", r["sku"], r["week_start"], r["demand_units"], None, "row removed")
    d = d[~unk]
    # R2
    dup = d.duplicated(["week_start", "sku", "demand_units"], keep="first")
    for _, r in d[dup].iterrows():
        add("R2 duplicate row", r["sku"], r["week_start"], r["demand_units"], None, "duplicate removed")
    d = d[~dup]
    # same key but different value -> keep the first, log it
    dup2 = d.duplicated(["week_start", "sku"], keep="first")
    for _, r in d[dup2].iterrows():
        add("R2 conflicting duplicate", r["sku"], r["week_start"], r["demand_units"], None,
            "second record with a different value removed")
    d = d[~dup2]

    wide = d.pivot(index="week_start", columns="sku", values="demand_units")
    # full weekly calendar (missing weeks re-created)
    cal = pd.date_range(wide.index.min(), wide.index.max(), freq="7D")
    wide = wide.reindex(cal)
    wide.index.name = "week_start"
    wide = wide.reindex(columns=sorted(master))          # SKUs with no history become all-NaN

    no_history = [s for s in wide.columns if wide[s].isna().all()]

    # R4
    neg = wide < 0
    for w, s in zip(*np.where(neg)):
        add("R4 negative (return)", wide.columns[s], wide.index[w], wide.iat[w, s], 0, "set to 0")
    wide = wide.clip(lower=0)

    # R5 (missing weeks are ignored)
    for sku in wide.columns:
        x = wide[sku].to_numpy(dtype=float, copy=True)
        n = int((~np.isnan(x)).sum())
        if n < 8:
            continue
        tot, tot2 = np.nansum(x), np.nansum(x ** 2)
        mean_r = (tot - x) / (n - 1)
        var_r = np.maximum((tot2 - x ** 2) / (n - 1) - mean_r ** 2, 0)
        flag = (x > mean_r + spike_sigma * np.sqrt(var_r)) & (x > spike_ratio * mean_r) & (x >= 10)
        for i in np.where(flag)[0]:
            lo, hi = max(0, i - 4), min(len(x), i + 5)
            nb = np.delete(x[lo:hi], i - lo)
            new = float(np.nanmedian(nb)) if (~np.isnan(nb)).any() else float(mean_r[i])
            add("R5 spike", sku, wide.index[i], x[i], new, "replaced by local median")
            wide.iat[i, wide.columns.get_loc(sku)] = new

    # R6
    for sku in no_history:
        add("R6 no history", sku, None, None, 0, "no demand records: demand taken as zero")
        wide[sku] = 0.0

    # R3
    miss = wide.isna()
    all_missing_weeks = miss.all(axis=1)
    for w in wide.index[all_missing_weeks]:
        add("R3 outage week", "ALL SKUs", w, None, "interpolated",
            f"all {int(miss.loc[w].sum())} SKUs blank in this week (ERP outage)")
    for w, s in zip(*np.where(miss & ~all_missing_weeks.values[:, None])):
        add("R3 missing value", wide.columns[s], wide.index[w], None, "interpolated")
    wide = wide.interpolate(axis=0, limit_direction="both")
    return wide, pd.DataFrame(log, columns=["rule", "sku", "week_start", "old_value", "new_value", "note"])


def _names(skus, limit=10) -> str:
    skus = sorted(map(str, skus))
    return ", ".join(skus[:limit]) + (f" and {len(skus) - limit} more" if len(skus) > limit else "")


def _check_sheets_agree(tables, warn: list) -> None:
    """Cross-checks between sheets. Problems are added to `warn`; conflicting forecasts are dropped."""
    im, inv, po, fc = (tables[k] for k in ("Item_Master", "Inventory_Status", "Open_POs", "Seasonal_Forecast"))

    # Seasonal = N with a forecast would be ordered twice (by M3 and by M4): Item_Master decides
    extra = set(fc["sku"]) & set(im.loc[im["seasonal"] != "Y", "sku"])
    if extra:
        warn.append(f"Item(s) with a Seasonal_Forecast but seasonal = N in Item_Master are planned as regular items; "
                    f"the forecast is ignored: {_names(extra)}. Set seasonal = Y to use it.")
        tables["Seasonal_Forecast"] = fc[~fc["sku"].isin(extra)].reset_index(drop=True)

    missing = set(im["sku"]) - set(inv["sku"])
    if missing:
        warn.append(f"No Inventory_Status row for {_names(missing)}: the stock is unknown, so NO order is "
                    "recommended for them. Add their stock to the file.")

    open_qty = po.groupby("sku")["order_qty"].sum()
    status = inv.set_index("sku")["on_order_units"].fillna(0)
    both = pd.DataFrame({"status": status, "po": open_qty.reindex(status.index).fillna(0)})
    both = both[both["status"] != both["po"]]
    if len(both):
        parts = [f"{k} ({a:g} in Inventory_Status, {b:g} in Open_POs)" for k, a, b in both.itertuples()]
        warn.append(f"On-order quantities disagree for {_names(parts)}. Open_POs is used; items without an open PO "
                    "keep the Inventory_Status quantity.")


def load_all(source):
    """Convenience wrapper used by the app: read, validate, clean. Raises SchemaError on bad input."""
    tables = read_tables(source)
    problems = validate_schema(tables)
    if problems:
        raise SchemaError(problems)
    for sheet, cols in NUMERIC.items():
        for c in cols:
            tables[sheet][c] = pd.to_numeric(tables[sheet][c], errors="coerce")
    for sheet, cols in DATES.items():
        for c in cols:
            tables[sheet][c] = pd.to_datetime(tables[sheet][c])
    params = parameters_dict(tables)
    im = tables["Item_Master"]
    for c in ("critical", "seasonal"):
        im[c] = im[c].astype(str).str.strip().str.upper()
    for c in ("pack_size", "min_order_qty"):
        blank = im[c].isna()
        if blank.any():
            params["_warnings"].append(f"Item_Master '{c}' is blank for {', '.join(map(str, im.loc[blank, 'sku']))}: "
                                       "1 is used.")
            im[c] = im[c].fillna(1)
    lost = sorted(set(im.loc[im["seasonal"] == "Y", "sku"]) - set(tables["Seasonal_Forecast"]["sku"]), key=str)
    if lost:
        params["_warnings"].append(f"Seasonal item(s) without a Seasonal_Forecast get no order plan: "
                                   f"{', '.join(map(str, lost))}.")
    _check_sheets_agree(tables, params["_warnings"])
    wide, log = clean_demand(tables)
    return tables, params, wide, log
