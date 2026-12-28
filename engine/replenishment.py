"""M5: Weekly replenishment run, KPI dashboard, and Excel export."""
import io
import math
import pandas as pd

from engine.eoq import price_at, price_tiers
from engine.loader import snapshot_parameter


def _round_to_pack_moq(qty: float, pack: float, moq: float) -> int:
    """Round order quantity up to pack_size and enforce MOQ."""
    if qty <= 0:
        return 0
    pack = max(1.0, float(pack or 1))
    moq = max(1.0, float(moq or 1))
    q = max(qty, moq)
    return int(math.ceil(q / pack) * pack)


def s_q_order_qty(ip: float, s: float, Q: float) -> float:
    """(s, Q) with weekly review: when IP <= s, order the smallest multiple n*Q that lifts IP above s."""
    if ip > s or Q <= 0:
        return 0.0
    n = math.floor((s - ip) / Q) + 1
    return float(n * Q)


def default_snapshot_date(tables: dict) -> pd.Timestamp:
    """snapshot_date from the Parameters sheet; without it, the week after the last week in Demand_History."""
    given = snapshot_parameter(tables)
    if given is not None:
        return given
    last = pd.to_datetime(tables["Demand_History"]["week_start"]).max()
    return (last + pd.Timedelta(days=7)).normalize()


def compute_inventory_position(tables: dict) -> pd.DataFrame:
    """Compute IP = on_hand + on_order - backorders per SKU.
    On order = the open lines of Open_POs; a SKU without open lines keeps its on_order_units.
    load_all warns when the two sheets disagree."""
    status = tables["Inventory_Status"].copy().set_index("sku")
    on_order_po = pd.Series(dtype=float)
    if "Open_POs" in tables and len(tables["Open_POs"]) > 0:
        on_order_po = tables["Open_POs"].groupby("sku")["order_qty"].sum()

    df = status[["on_hand_units", "backorders_units", "on_order_units"]].copy()
    for sku, po_qty in on_order_po.items():
        if sku in df.index:
            df.loc[sku, "on_order_units"] = po_qty

    df = df.fillna(0.0)
    df["inventory_position"] = df["on_hand_units"] + df["on_order_units"] - df["backorders_units"]
    return df


def build_replenishment_recommendations(
    tables: dict,
    m3_df: pd.DataFrame,
    seasonal_schedule: pd.DataFrame,
    snapshot_date: str | None = None,
    lookahead_days: int = 7,
) -> pd.DataFrame:
    """Generate the Sunday-morning purchase recommendations grouped by supplier."""
    ip_df = compute_inventory_position(tables)
    items = tables["Item_Master"].set_index("sku")
    suppliers = tables["Suppliers"].set_index("supplier_id")

    snap = default_snapshot_date(tables) if snapshot_date is None else pd.Timestamp(snapshot_date)
    cutoff = snap + pd.Timedelta(days=lookahead_days)

    tiers = price_tiers(tables)
    recs = []

    def price_for(sku, qty):
        """Unit price of the discount tier that the ordered quantity really reaches."""
        return float(price_at(qty, tiers.get(sku, [(1, float(items.loc[sku, "unit_cost_egp"]))])))

    # 1) Non-seasonal SKUs from M3
    for sku, r in m3_df.iterrows():
        if sku not in items.index or sku not in ip_df.index:
            continue
        item = items.loc[sku]
        sup_id = r["supplier_id"]
        sup_name = suppliers.loc[sup_id, "supplier_name"] if sup_id in suppliers.index else sup_id
        pack = float(item.get("pack_size", 1) or 1)
        moq = float(item.get("min_order_qty", 1) or 1)

        on_hand = float(ip_df.loc[sku, "on_hand_units"])
        on_order = float(ip_df.loc[sku, "on_order_units"])
        backord = float(ip_df.loc[sku, "backorders_units"])
        ip = float(ip_df.loc[sku, "inventory_position"])

        s = float(r["s"])
        S = float(r["S"])
        policy = r["policy"]

        should_order = False
        raw_qty = 0.0
        reason = ""

        if policy == "(s, Q)":
            Q = float(r["Q"])
            raw_qty = s_q_order_qty(ip, s, Q)
            if raw_qty > 0:
                should_order = True
                n = int(round(raw_qty / Q))
                reason = f"IP {ip:.0f} <= s {s:.0f}; order {n} x Q {Q:.0f}"
        elif policy == "(R, S)":
            Ri = max(1, int(round(r["R_weeks"])))
            week = (snap - pd.Timestamp("2024-01-07")).days // 7
            urgent = ip < float(r["mu_w"]) * float(r["L_weeks"])
            if ip < S and (week % Ri == 0 or urgent):
                should_order = True
                raw_qty = S - ip
                why = "early order, stock below lead-time demand" if week % Ri else f"review due (every {Ri} weeks)"
                reason = f"{why}: IP {ip:.0f} < S {S:.0f}; order up to S"
        elif ip <= s:  # (R, s, S)
            should_order = True
            raw_qty = S - ip
            reason = f"IP {ip:.0f} <= s {s:.0f}; order up to S {S:.0f}"

        if should_order and raw_qty > 0:
            order_qty = _round_to_pack_moq(raw_qty, pack, moq)
            unit_price = price_for(sku, order_qty)
            recs.append({
                "supplier_id": sup_id,
                "supplier_name": sup_name,
                "sku": sku,
                "description": item["description"],
                "source": policy,
                "abc": r["abc"],
                "on_hand": on_hand,
                "on_order": on_order,
                "backorders": backord,
                "ip": ip,
                "s": s,
                "S": S,
                "order_qty": order_qty,
                "unit_price_egp": round(unit_price, 2),
                "line_value_egp": round(order_qty * unit_price, 2),
                "reason": reason,
            })

    # 2) Seasonal SKUs from M4 schedule
    if seasonal_schedule is not None and len(seasonal_schedule) > 0:
        sched = seasonal_schedule.copy()
        sched["release_dt"] = pd.to_datetime(sched["order_release_date"])
        due = sched[sched["release_dt"] <= cutoff]
        for _, sr in due.iterrows():
            sku = sr["sku"]
            if sku not in items.index or sku not in ip_df.index:   # stock unknown: load_all warns, no order
                continue
            item = items.loc[sku]
            sup_id = sr["supplier_id"]
            sup_name = suppliers.loc[sup_id, "supplier_name"] if sup_id in suppliers.index else sup_id
            pack = float(item.get("pack_size", 1) or 1)
            moq = float(item.get("min_order_qty", 1) or 1)
            order_qty = _round_to_pack_moq(float(sr["order_qty"]), pack, moq)
            unit_price = price_for(sku, order_qty)
            on_hand = float(ip_df.loc[sku, "on_hand_units"])
            on_order = float(ip_df.loc[sku, "on_order_units"])
            backord = float(ip_df.loc[sku, "backorders_units"])
            ip = float(ip_df.loc[sku, "inventory_position"])

            recs.append({
                "supplier_id": sup_id,
                "supplier_name": sup_name,
                "sku": sku,
                "description": item["description"],
                "source": f"M4 ({sr['method']})",
                "abc": "Seasonal",
                "on_hand": on_hand,
                "on_order": on_order,
                "backorders": backord,
                "ip": ip,
                "s": None,
                "S": None,
                "order_qty": order_qty,
                "unit_price_egp": round(unit_price, 2),
                "line_value_egp": round(order_qty * unit_price, 2),
                "reason": (f"LATE, order now: release was due {sr['order_release_date']} for {sr['receipt_month']}"
                           if pd.Timestamp(sr["order_release_date"]) < snap else
                           f"M4 release {sr['order_release_date']} for {sr['receipt_month']} receipt")
                          + f"; need after stock and open orders (IP {ip:.0f})",
            })

    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).sort_values(["supplier_id", "sku"]).reset_index(drop=True)


def compute_kpi_dashboard(
    tables: dict,
    abc_df: pd.DataFrame,
    m3_df: pd.DataFrame,
    recs_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Compute top-line KPIs and per-class breakdown (turnover, days of supply, fill rate)."""
    ip_df = compute_inventory_position(tables)
    items = tables["Item_Master"].set_index("sku")

    inv_val = 0.0
    skus_on_backorder = int((ip_df["backorders_units"] > 0).sum())
    for sku, row in ip_df.iterrows():
        if sku in items.index:
            inv_val += max(0.0, float(row["on_hand_units"])) * float(items.loc[sku, "unit_cost_egp"])

    below_s = 0
    for sku, r in m3_df.iterrows():
        if sku in ip_df.index and r["policy"] != "(R, S)" and ip_df.loc[sku, "inventory_position"] <= r["s"]:
            below_s += 1

    # By ABC class
    class_rows = []
    for cls in ["A", "B", "C"]:
        cls_skus = abc_df[abc_df["abc"] == cls].index
        cls_usage_egp = float(abc_df.loc[cls_skus, "annual_egp"].sum())
        cls_inv_egp = sum(
            max(0.0, float(ip_df.loc[s, "on_hand_units"])) * float(items.loc[s, "unit_cost_egp"])
            for s in cls_skus if s in ip_df.index and s in items.index
        )
        turnover = cls_usage_egp / cls_inv_egp if cls_inv_egp > 0 else 0.0
        dos = (cls_inv_egp / cls_usage_egp) * 365.0 if cls_usage_egp > 0 else 0.0
        cls_m3 = m3_df[m3_df.index.isin(cls_skus)]
        exp_p2 = float(cls_m3["exp_p2"].mean()) if len(cls_m3) > 0 else 0.0
        class_rows.append({
            "abc": cls,
            "skus": len(cls_skus),
            "inventory_egp": round(cls_inv_egp, 0),
            "annual_usage_egp": round(cls_usage_egp, 0),
            "turnover": round(turnover, 2),
            "days_of_supply": round(dos, 1),
            "expected_fill_rate": round(exp_p2, 4),
        })

    by_class = pd.DataFrame(class_rows)
    total_usage = float(abc_df["annual_egp"].sum()) if "annual_egp" in abc_df.columns else 0.0
    kpis = {
        "total_inventory_egp": round(inv_val, 0),
        "overall_turnover": round(total_usage / inv_val, 2) if inv_val > 0 else 0.0,
        "overall_dos": round((inv_val / total_usage) * 365.0, 1) if total_usage > 0 else 0.0,
        "skus_below_s": below_s,
        "skus_on_backorder": skus_on_backorder,
        "planned_po_lines": int(len(recs_df)),
        "planned_po_value_egp": round(float(recs_df["line_value_egp"].sum()), 0) if len(recs_df) > 0 else 0.0,
        "expected_orders_per_yr": round(float(m3_df["orders_per_yr"].sum()), 1),
    }
    return kpis, by_class


def export_recommendations_excel(recs_df: pd.DataFrame, by_class: pd.DataFrame) -> bytes:
    """Export PO recommendations (with a supplier summary) to an Excel byte buffer."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if len(recs_df) > 0:
            recs_df.to_excel(writer, sheet_name="PO_Recommendations", index=False)
            sup_sum = (
                recs_df.groupby(["supplier_id", "supplier_name"], as_index=False)
                .agg(po_lines=("sku", "count"), total_value_egp=("line_value_egp", "sum"))
            )
            sup_sum.to_excel(writer, sheet_name="By_Supplier", index=False)
        else:
            pd.DataFrame({"message": ["No orders recommended this week."]}).to_excel(
                writer, sheet_name="PO_Recommendations", index=False
            )
        by_class.to_excel(writer, sheet_name="KPI_By_Class", index=False)
    return buf.getvalue()