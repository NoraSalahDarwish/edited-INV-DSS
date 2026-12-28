"""M2: order quantities for (approximately) level demand  -  Lecture 02.

Notation (as in the lectures):  D annual demand (units/yr), A ordering cost (EGP/order),
r holding rate (1/yr), c unit price (EGP/unit), h = r*c (EGP/unit/yr), Q order quantity.
    TC(Q) = D*c + A*D/Q + r*c*Q/2          EOQ = sqrt(2*A*D / (r*c))
All-units discount: the price c_i applies to ALL units when Q >= min_qty_i.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def eoq(D: float, A: float, h: float) -> float:
    """Classic EOQ. h = r*c is the holding cost per unit per year."""
    return math.sqrt(2.0 * A * D / h) if D > 0 and h > 0 else 0.0


def total_cost(Q: float, D: float, A: float, r: float, price: float) -> float:
    """Annual total relevant cost incl. purchase cost: D*c + A*D/Q + r*c*Q/2."""
    return D * price + A * D / Q + r * price * Q / 2.0


def price_at(Q: float, tiers: list[tuple[float, float]]) -> float:
    """All-units rule: price of the tier with the largest min_qty <= Q. tiers sorted by min_qty."""
    p = tiers[0][1]
    for mq, pr in tiers:
        if Q >= mq:
            p = pr
    return p


def price_tiers(tables) -> dict:
    """{sku: [(min_qty, unit price), ...]} sorted by min_qty and always starting at quantity 1."""
    cost = tables["Item_Master"].set_index("sku")["unit_cost_egp"]
    out = {}
    for sku, g in tables["Quantity_Discounts"].groupby("sku"):
        tiers = sorted(zip(g["min_qty"], g["unit_price_egp"]))
        if tiers[0][0] > 1 and sku in cost.index:
            tiers = [(1, float(cost[sku]))] + tiers
        out[sku] = tiers
    return out


def _round_candidates(q: float, pack: int, lo: float, hi: float) -> list[float]:
    """Pack-size multiples just below / above q, kept inside [lo, hi] (lo = MOQ rounded up to a pack)."""
    pack = max(int(pack), 1)
    out = []
    for m in (math.floor(q / pack), math.ceil(q / pack)):
        v = m * pack
        if lo <= v <= hi:
            out.append(float(v))
    return out


def optimise_item(D, A, r, tiers, pack, moq, shelf_cap=None, extra_order_cost=0.0, r_extra=0.0):
    """Best feasible order quantity for one SKU.

    tiers      : [(min_qty, price), ...] sorted; a single tier (1, c) when no discount exists.
    pack, moq  : pack-size multiple and minimum order quantity.
    shelf_cap  : largest allowed Q (units) from the shelf-life rule, or None.
    extra_order_cost / r_extra : Lagrange penalties used by the limit-adjustment step
                 (a 'shadow' cost per order, or a shadow holding rate) - 0 in the base plan.
    Returns dict(Q, price, tier_note, shelf_binding, moq_binding, ...).
    """
    pack = max(int(pack), 1)
    lo = math.ceil(max(moq, 1) / pack) * pack            # smallest legal quantity
    hi = np.inf if shelf_cap is None else shelf_cap
    hi_eff = hi
    shelf_forced = False
    if hi < lo:                                          # shelf life shorter than MOQ: must still buy MOQ
        hi_eff, shelf_forced = lo, True
    hi_pack = math.floor(hi_eff / pack) * pack if np.isfinite(hi_eff) else np.inf

    Aeff = A + extra_order_cost
    cands = set()
    for mq, pr in tiers:
        h = (r + r_extra) * pr
        q_star = max(eoq(D, Aeff, h), mq)                # tier-feasible optimum (convexity: EOQ or the break)
        # cost is convex in Q, so when q_star is outside [lo, hi] the best legal Q is the nearest bound
        q_star = min(max(q_star, lo), hi_pack)
        cands.update(_round_candidates(q_star, pack, lo, hi_pack))
        # the break itself, rounded UP to a pack so the discount is really earned
        qb = math.ceil(max(mq, 1) / pack) * pack
        if lo <= qb <= hi_pack:
            cands.add(float(qb))
    cands.add(float(lo))
    cands = [q for q in cands if q <= hi_pack or np.isinf(hi_pack)] or [float(lo)]

    def obj(q):
        p = price_at(q, tiers)
        return total_cost(q, D, Aeff, r + r_extra, p)

    Q = min(cands, key=obj)
    price = price_at(Q, tiers)
    # was a cheaper tier excluded by the shelf-life cap?
    cheaper_blocked = any(pr < price and mq > hi_pack for mq, pr in tiers) if np.isfinite(hi_pack) else False
    return {"Q": Q, "price": price, "shelf_forced": shelf_forced, "cheaper_tier_blocked": cheaper_blocked,
            "lo": lo, "hi": hi_pack}


PLAN_COLUMNS = ["sku", "supplier_id", "D", "A", "unit_cost", "pack_size", "moq", "shelf_life_days",
                "shelf_cap_units", "has_discount", "status", "eoq_base", "Q", "price", "orders_per_year",
                "cycle_stock_egp", "tc_final", "tc_eoq_base", "vs_eoq_egp", "vs_eoq_pct", "penalty_egp", "penalty_pct",
                "tc_free_optimum", "note"]


def build_plan(tables, params, usage, shelf_fraction=0.5, r=None, **adj):
    """Order-quantity plan for every NON-seasonal SKU. `usage` comes from engine.abc.annual_usage.
    Returns a per-SKU DataFrame with every intermediate value (for the drill-down)."""
    r = params["holding_cost_rate"] if r is None else r
    wpy = params.get("weeks_per_year", 52)
    im = tables["Item_Master"].set_index("sku")
    sp = tables["Suppliers"].set_index("supplier_id")
    tier_map = price_tiers(tables)
    rows = []
    for sku, it in im.iterrows():
        if str(it["seasonal"]).upper() == "Y":
            continue
        D = float(usage.loc[sku, "annual_units"])
        A = float(sp.loc[it["supplier_id"], "order_cost_egp"])
        c0 = float(it["unit_cost_egp"])
        tiers = tier_map.get(sku, [(1, c0)])
        shelf = it["shelf_life_days"]
        cap = None if pd.isna(shelf) else (D / wpy) * (float(shelf) * shelf_fraction / 7.0)
        row = {"sku": sku, "supplier_id": it["supplier_id"], "D": D, "A": A, "unit_cost": c0,
               "pack_size": it["pack_size"], "moq": it["min_order_qty"], "shelf_life_days": shelf,
               "shelf_cap_units": cap, "has_discount": len(tiers) > 1}
        if D <= 0:
            row.update({"status": "no demand", "Q": 0.0, "price": c0, "eoq_base": 0.0, "orders_per_year": 0.0,
                        "cycle_stock_egp": 0.0, "tc_final": 0.0, "tc_eoq_base": 0.0, "vs_eoq_egp": 0.0,
                        "vs_eoq_pct": 0.0, "penalty_egp": 0.0,
                        "penalty_pct": 0.0, "note": "no demand in history - see M3 min-stock rule"})
            rows.append(row); continue
        base_eoq = eoq(D, A, r * c0)
        res = optimise_item(D, A, r, tiers, it["pack_size"], it["min_order_qty"], cap, **adj)
        Q, p = res["Q"], res["price"]
        tc_final = total_cost(Q, D, A, r, p)
        # textbook EOQ at the list price (free ordering: EOQ -> 0 and only the purchase cost is left)
        tc_base = total_cost(base_eoq, D, A, r, c0) if base_eoq > 0 else D * c0
        # best the item could do with NO practical limits (EOQ in every tier, no pack/MOQ/shelf life)
        tc_free = min(total_cost(max(eoq(D, A, r * pr), mq), D, A, r, price_at(max(eoq(D, A, r * pr), mq), tiers))
                      for mq, pr in tiers)
        notes = []
        if res["shelf_forced"]: notes.append("shelf life shorter than MOQ - MOQ bought, expiry risk")
        if cap is not None and Q >= math.floor(cap) - max(int(it["pack_size"]), 1): notes.append("shelf-life cap binding")
        if res["cheaper_tier_blocked"]: notes.append("cheaper discount tier blocked by shelf life")
        if Q > base_eoq * 1.0001 and len(tiers) > 1 and p < c0: notes.append(f"discount tier taken (price {p:g})")
        if Q > base_eoq * 1.5 and not notes: notes.append("raised by MOQ/pack")
        row.update({"status": "ok", "eoq_base": base_eoq, "Q": Q, "price": p,
                    "orders_per_year": D / Q, "cycle_stock_egp": Q / 2.0 * p,
                    "tc_final": tc_final, "tc_eoq_base": tc_base,
                    # final Q against the plain EOQ: positive = the practical limits cost more,
                    # negative = a quantity discount saves more than they cost
                    "vs_eoq_egp": tc_final - tc_base, "vs_eoq_pct": (tc_final - tc_base) / tc_base,
                    "penalty_egp": tc_final - tc_free, "penalty_pct": (tc_final - tc_free) / tc_free,
                    "tc_free_optimum": tc_free, "note": "; ".join(notes)})
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else PLAN_COLUMNS).set_index("sku")


def plan_totals(plan: pd.DataFrame) -> dict:
    ok = plan[plan["status"] == "ok"]
    return {"po_lines_per_year": float(ok["orders_per_year"].sum()),
            "avg_cycle_stock_egp": float(ok["cycle_stock_egp"].sum()),
            "total_relevant_cost": float(ok["tc_final"].sum()),
            "n_items": int(len(ok))}


def compare_limits(plan, params) -> dict:
    t = plan_totals(plan)
    t["max_po_lines"] = params["max_po_lines_per_year"]
    t["cycle_budget"] = params["warehouse_cycle_stock_budget_egp"]
    t["po_ok"] = t["po_lines_per_year"] <= t["max_po_lines"]
    t["budget_ok"] = t["avg_cycle_stock_egp"] <= t["cycle_budget"]
    return t


def adjust_for_limits(tables, params, usage, shelf_fraction=0.5, r=None):
    """If the base plan breaks a limit, find a low-cost way to meet BOTH limits (exchange-curve / Lagrange idea):
       - too many PO lines        -> add a shadow cost `mu` to every order (ordering looks dearer, Q grows);
       - cycle stock over budget  -> add a shadow holding rate `nu` (Q shrinks).
    For a given nu, mu is the smallest value that meets the PO-line limit; nu is then the smallest value that
    also meets the budget. Each item keeps its real pack/MOQ/shelf/discount rules.
    Returns (plan, info). info["feasible"] is False when no such plan was found; the base plan is then returned
    and info["best"] holds the totals of the closest plan (it meets the PO-line limit if that is possible)."""
    base = build_plan(tables, params, usage, shelf_fraction, r)
    lim = compare_limits(base, params)
    info = {"base": lim, "adjusted": lim, "mode": "none", "mu": 0.0, "nu": 0.0, "extra_cost": 0.0,
            "feasible": True, "best": lim}
    if lim["po_ok"] and lim["budget_ok"]:
        return base, info

    def run(mu, nu):
        plan = build_plan(tables, params, usage, shelf_fraction, r, extra_order_cost=mu, r_extra=nu)
        return plan, compare_limits(plan, params)

    def meet_lines(nu):
        """Smallest mu that meets the PO-line limit at this nu -> (mu, plan, limits)."""
        plan, t = run(0.0, nu)
        if t["po_ok"]:
            return 0.0, plan, t
        lo, hi = 0.0, 1000.0
        plan, t = run(hi, nu)
        while not t["po_ok"] and hi < 1e8:
            lo, hi = hi, hi * 4
            plan, t = run(hi, nu)
        if not t["po_ok"]:
            return hi, plan, t
        while hi - lo > max(0.01, 1e-4 * hi):
            mid = (lo + hi) / 2
            pm, tm = run(mid, nu)
            if tm["po_ok"]:
                hi, plan, t = mid, pm, tm
            else:
                lo = mid
        return hi, plan, t

    nu = 0.0
    mu, plan, t = meet_lines(0.0)
    if t["po_ok"] and not t["budget_ok"]:
        lo, step = 0.0, 0.1
        while step <= 100.0:
            cand = meet_lines(step)
            if cand[2]["po_ok"] and cand[2]["budget_ok"]:
                nu, (mu, plan, t) = step, cand
                for _ in range(8):
                    mid = (lo + nu) / 2
                    cand = meet_lines(mid)
                    if cand[2]["po_ok"] and cand[2]["budget_ok"]:
                        nu, (mu, plan, t) = mid, cand
                    else:
                        lo = mid
                break
            if cand[2]["po_ok"] and cand[2]["avg_cycle_stock_egp"] < t["avg_cycle_stock_egp"]:
                mu, plan, t = cand
            lo, step = step, step * 4
    info["best"] = t
    if not (t["po_ok"] and t["budget_ok"]):
        info["feasible"] = False
        return base, info
    info.update({"mode": "both" if mu > 0 and nu > 0 else "orders" if mu > 0 else "holding", "mu": mu, "nu": nu,
                 "adjusted": t, "extra_cost": t["total_relevant_cost"] - lim["total_relevant_cost"]})
    return plan, info
