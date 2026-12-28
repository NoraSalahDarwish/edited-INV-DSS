"""M4: Seasonal items — time-varying lot sizing (Lecture 03)."""
import math
import pandas as pd
import numpy as np

from engine.eoq import price_at, price_tiers
from engine.loader import parse_month
from engine.replenishment import compute_inventory_position, default_snapshot_date


def _calc_plan_cost(demand: list[float], receipts: list[float], A: float, h_m: float) -> tuple[float, float, float]:
    """Return (ordering_cost, holding_cost, total_cost) for a monthly plan."""
    orders = sum(1 for q in receipts if q > 0)
    ord_cost = orders * A
    inv = 0.0
    hold_cost = 0.0
    for d, q in zip(demand, receipts):
        inv = inv + q - d
        if inv > 0:
            hold_cost += inv * h_m
    return ord_cost, hold_cost, ord_cost + hold_cost


def lot_for_lot(demand: list[float], A: float, h_m: float) -> tuple[list[float], float, float, float]:
    receipts = [float(d) for d in demand]
    return receipts, *_calc_plan_cost(demand, receipts, A, h_m)


def wagner_whitin(demand: list[float], A: float, h_m: float) -> tuple[list[float], float, float, float]:
    """Exact optimal dynamic programming lot-sizing algorithm."""
    n = len(demand)
    # dp[t] = min cost to cover periods 0..t-1
    dp = [float("inf")] * (n + 1)
    prev = [0] * (n + 1)
    dp[0] = 0.0

    for j in range(1, n + 1):
        if demand[j - 1] == 0:  # nothing needed in this period: no order has to cover it
            dp[j], prev[j] = dp[j - 1], j - 1
        for i in range(j):
            if demand[i] == 0:  # never place an order in a period without demand
                continue
            # Order placed in period i covers demands i..j-1
            hold = 0.0
            for k in range(i + 1, j):
                hold += demand[k] * (k - i) * h_m
            cost = dp[i] + A + hold
            if cost < dp[j]:
                dp[j] = cost
                prev[j] = i

    receipts = [0.0] * n
    curr = n
    while curr > 0:
        start = prev[curr]
        receipts[start] = sum(demand[start:curr])
        curr = start

    return receipts, *_calc_plan_cost(demand, receipts, A, h_m)


def silver_meal(demand: list[float], A: float, h_m: float) -> tuple[list[float], float, float, float]:
    """Silver-Meal heuristic: minimize average cost per period covered."""
    n = len(demand)
    receipts = [0.0] * n
    i = 0
    while i < n:
        if demand[i] == 0:
            i += 1
            continue
        best_j = i
        hold = 0.0
        best_avg = A / 1.0
        for j in range(i + 1, n):
            hold += demand[j] * (j - i) * h_m
            avg = (A + hold) / (j - i + 1)
            if avg <= best_avg:
                best_avg = avg
                best_j = j
            else:
                break
        receipts[i] = sum(demand[i : best_j + 1])
        i = best_j + 1
    return receipts, *_calc_plan_cost(demand, receipts, A, h_m)


def least_unit_cost(demand: list[float], A: float, h_m: float) -> tuple[list[float], float, float, float]:
    """Least Unit Cost (LUC) heuristic: minimize cost per unit covered."""
    n = len(demand)
    receipts = [0.0] * n
    i = 0
    while i < n:
        if demand[i] == 0:
            i += 1
            continue
        best_j = i
        qty = demand[i]
        hold = 0.0
        best_luc = A / qty
        for j in range(i + 1, n):
            qty += demand[j]
            hold += demand[j] * (j - i) * h_m
            luc = (A + hold) / qty if qty > 0 else float("inf")
            if luc <= best_luc:
                best_luc = luc
                best_j = j
            else:
                break
        receipts[i] = sum(demand[i : best_j + 1])
        i = best_j + 1
    return receipts, *_calc_plan_cost(demand, receipts, A, h_m)


def part_period_balancing(demand: list[float], A: float, h_m: float) -> tuple[list[float], float, float, float]:
    """Part-Period Balancing (PPB) heuristic: stop when cum holding cost crosses A."""
    n = len(demand)
    receipts = [0.0] * n
    target_pp = A / h_m if h_m > 0 else float("inf")
    i = 0
    while i < n:
        if demand[i] == 0:
            i += 1
            continue
        best_j = i
        cum_pp = 0.0
        best_diff = abs(target_pp - cum_pp)
        for j in range(i + 1, n):
            cum_pp += demand[j] * (j - i)
            diff = abs(target_pp - cum_pp)
            if diff <= best_diff:
                best_diff = diff
                best_j = j
            else:
                break
        receipts[i] = sum(demand[i : best_j + 1])
        i = best_j + 1
    return receipts, *_calc_plan_cost(demand, receipts, A, h_m)


METHODS = {
    "Wagner-Whitin": wagner_whitin,
    "Silver-Meal": silver_meal,
    "LUC": least_unit_cost,
    "PPB": part_period_balancing,
    "L4L": lot_for_lot,
}


def discount_plan_cost(demand, receipts, A, r_m, tiers) -> tuple[float, float, float, float]:
    """(ordering, holding, discount saving, total) when the unit price depends on the order quantity.
    r_m = monthly holding rate. Units are used first in, first out, and each unit is carried at the price
    paid for it. Saving = purchase cost at the quantity-1 price minus the real purchase cost.
    total = ordering + holding - saving, so without discounts it is the usual relevant cost."""
    lots, orders, hold, saving = [], 0, 0.0, 0.0             # lots = [units left, price]
    for d, q in zip(demand, receipts):
        if q > 0:
            price = price_at(q + 1e-9, tiers)
            orders += 1
            saving += q * (tiers[0][1] - price)
            lots.append([q, price])
        while d > 1e-9 and lots:
            used = min(d, lots[0][0])
            d -= used
            lots[0][0] -= used
            if lots[0][0] <= 1e-9:
                lots.pop(0)
        hold += sum(u * p for u, p in lots) * r_m
    return orders * A, hold, saving, orders * A + hold - saving


MAX_TOTALS = 2500


def wagner_whitin_discount(demand, A, r_m, tiers) -> list[float]:
    """Exact lot sizing with all-units discounts (dynamic programme on cumulative receipts).
    With discounts an order may stop part-way through a month, so covering whole months is not enough.
    Between two receipts totals that match a cumulative demand, at most one order is not exactly at a price
    break (otherwise units could be shifted between two orders without raising the cost). The totals to
    check are therefore each cumulative demand plus or minus sums of price-break quantities.
    With many breaks that list is cut to MAX_TOTALS by allowing fewer price-break orders in a row; the plan
    is then very good but no longer proven optimal."""
    n, cum = len(demand), np.concatenate([[0.0], np.cumsum(demand)])
    total = cum[-1]
    if total <= 0:
        return [0.0] * n
    breaks = [float(m) for m, _ in tiers if 1 < m <= total]
    sums, found = {0.0}, {round(c, 6) for c in cum}
    for _ in range(n):                                       # one more price-break order in a row each time
        sums = {round(s + b, 6) for s in sums for b in breaks if s + b <= total}
        more = found | {round(c + sign * s, 6) for c in cum for s in sums for sign in (1, -1)
                        if -1e-9 <= c + sign * s <= total + 1e-9}
        if len(more) > MAX_TOTALS:
            break
        found = more
    pos = np.array(sorted(found))
    # carried[x] = sum over the first x units of the month index in which each is used (piecewise linear)
    carried = sum(t * np.clip(pos - cum[t], 0.0, demand[t]) for t in range(n))
    best = np.where(pos >= total - 1e-6, 0.0, np.inf)        # cost to go after the last month
    choice = []
    qty = pos[None, :] - pos[:, None]                        # row: total before, column: total after the order
    price = np.full(qty.shape, float(tiers[0][1]))
    for m, p in tiers:
        price[qty >= m - 1e-6] = p
    list_price = tiers[0][1]
    for t in range(n - 1, -1, -1):
        cost = A - qty * (list_price - price) + r_m * price * ((carried[None, :] - carried[:, None]) - t * qty)
        cost = np.where(qty > 1e-9, cost, np.where(np.abs(qty) <= 1e-9, 0.0, np.inf))
        cost = cost + np.where(pos >= cum[t + 1] - 1e-6, best, np.inf)[None, :]
        pick = np.argmin(cost, axis=1)
        choice.insert(0, pick)
        best = np.where(pos >= cum[t] - 1e-6, cost[np.arange(len(pos)), pick], np.inf)
    i, receipts = int(np.argmin(np.abs(pos))), []
    for t in range(n):
        j = int(choice[t][i])
        receipts.append(float(pos[j] - pos[i]) if j != i else 0.0)
        i = j
    return receipts


def raise_to_break(receipts, min_qty) -> list[float]:
    """Raise each order to min_qty by bringing later receipts forward; the last units keep a smaller order
    when not enough demand is left."""
    q = [float(x) for x in receipts]
    for t in range(len(q)):
        if 0 < q[t] < min_qty and q[t] + sum(q[t + 1:]) >= min_qty:
            need = min_qty - q[t]
            q[t] = float(min_qty)
            for k in range(t + 1, len(q)):
                take = min(need, q[k])
                q[k] -= take
                need -= take
    return q


def plan_with_prices(method: str, demand, A: float, r_m: float, tiers) -> tuple:
    """(receipts, ordering, holding, discount saving, total) of one method, using the discount tiers.
    Wagner-Whitin is solved exactly. The heuristics run once per price tier (holding cost at that price),
    with orders raised to the tier's break, and keep the cheapest result. L4L stays the plain reference."""
    if len(tiers) == 1:
        receipts = METHODS[method](demand, A, r_m * tiers[0][1])[0]
        return receipts, *discount_plan_cost(demand, receipts, A, r_m, tiers)
    if method == "L4L":
        cands = [lot_for_lot(demand, A, r_m)[0]]
    else:
        cands = [wagner_whitin_discount(demand, A, r_m, tiers)] if method == "Wagner-Whitin" else []
        for min_qty, price in tiers:
            plain = METHODS[method](demand, A, r_m * price)[0]
            cands += [plain, raise_to_break(plain, min_qty)]
    plans = [(c, *discount_plan_cost(demand, c, A, r_m, tiers)) for c in cands]
    return min(plans, key=lambda x: x[-1])


SUMMARY_COLUMNS = ["sku", "supplier_id", "method", "n_orders", "ordering_cost", "holding_cost", "discount_saving",
                   "total_cost"]
SCHEDULE_COLUMNS = ["sku", "supplier_id", "method", "receipt_month", "receipt_date", "lead_time_days",
                    "order_release_date", "status", "order_qty", "unit_price_egp", "est_value_egp"]


def net_requirements(months: list, forecast: list[float], position: float, snap: pd.Timestamp) -> list[float]:
    """Forecast still to be covered by new orders, month by month.
    Past months count as zero and the current month counts for its remaining days. The inventory position
    (on hand + on order - backorders) covers the earliest months first; a negative position is added to the
    first open month."""
    net, left = [], position
    for m, f in zip(months, forecast):
        end = m + pd.offsets.MonthBegin(1)
        if end <= snap:
            net.append(0.0)
            continue
        need = f * min(1.0, (end - snap) / (end - m)) - left
        left = max(0.0, -need)
        net.append(max(0.0, need))
    return net


def seasonal_needs(tables: dict, sku: str, snapshot_date=None) -> pd.DataFrame:
    """Month, forecast and net requirement of one seasonal SKU (empty when it has no forecast)."""
    fc = tables["Seasonal_Forecast"]
    fc = fc[fc["sku"] == sku]
    fc = fc.assign(month_dt=parse_month(fc["month"])).sort_values("month_dt")
    snap = default_snapshot_date(tables) if snapshot_date is None else pd.Timestamp(snapshot_date)
    position = float(compute_inventory_position(tables)["inventory_position"].get(sku, 0.0))
    forecast = [float(x) for x in fc["forecast_units"]]
    months = list(fc["month_dt"])
    return pd.DataFrame({"month": months, "forecast_units": forecast,
                         "net_requirement": net_requirements(months, forecast, position, snap)})


def build_seasonal_plans(tables: dict, params: dict, snapshot_date=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run all lot-sizing methods on the net requirements of every SKU in Seasonal_Forecast.
    Returns:
      summary_df: one row per (sku, method) with ordering, holding, discount saving, total cost
      schedule_df: one row per planned receipt under the recommended (lowest-cost) method,
                   with order_release_date shifted back by supplier lead time.
    """
    r = float(params["holding_cost_rate"])
    items = tables["Item_Master"].set_index("sku")
    suppliers = tables["Suppliers"].set_index("supplier_id")
    tiers = price_tiers(tables)
    snap = default_snapshot_date(tables) if snapshot_date is None else pd.Timestamp(snapshot_date)

    summary_rows = []
    schedule_rows = []

    for sku in sorted(tables["Seasonal_Forecast"]["sku"].unique(), key=str):
        if sku not in items.index:
            continue
        item = items.loc[sku]
        sup_id = item["supplier_id"]
        sup = suppliers.loc[sup_id]
        A = float(sup["order_cost_egp"])
        unit_cost = float(item["unit_cost_egp"])
        sku_tiers = tiers.get(sku, [(1, unit_cost)])
        lt_days = int(round(float(sup["lead_time_mean_days"])))

        needs = seasonal_needs(tables, sku, snap)
        months, demand = list(needs["month"]), list(needs["net_requirement"])

        best_method = None
        best_cost = float("inf")
        best_receipts = None

        for mname in METHODS:
            receipts, ord_c, hold_c, saving, tot_c = plan_with_prices(mname, demand, A, r / 12.0, sku_tiers)
            n_orders = sum(1 for q in receipts if q > 0)
            summary_rows.append({
                "sku": sku,
                "supplier_id": sup_id,
                "method": mname,
                "n_orders": n_orders,
                "ordering_cost": ord_c,
                "holding_cost": hold_c,
                "discount_saving": saving,
                "total_cost": tot_c,
            })
            if tot_c < best_cost - 1e-6:
                best_cost = tot_c
                best_method = mname
                best_receipts = receipts

        for m_dt, q in zip(months, best_receipts):
            if q > 0:
                order_qty = int(math.ceil(q - 1e-9))
                price = price_at(order_qty, sku_tiers)
                release_dt = m_dt - pd.Timedelta(days=lt_days)
                schedule_rows.append({
                    "sku": sku,
                    "supplier_id": sup_id,
                    "method": best_method,
                    "receipt_month": m_dt.strftime("%Y-%m"),
                    "receipt_date": m_dt.strftime("%Y-%m-%d"),
                    "lead_time_days": lt_days,
                    "order_release_date": release_dt.strftime("%Y-%m-%d"),
                    "status": "LATE - order now" if release_dt < snap else "planned",
                    "order_qty": order_qty,
                    "unit_price_egp": price,
                    "est_value_egp": round(order_qty * price, 2),
                })

    summary_df = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    schedule_df = pd.DataFrame(schedule_rows, columns=SCHEDULE_COLUMNS)
    return summary_df, schedule_df