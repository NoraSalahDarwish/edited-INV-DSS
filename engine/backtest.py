"""Validation: 52-week back-test comparing legacy MIN/MAX vs. the new (R, s, S) and (s, Q) policies."""
import math
import numpy as np
import pandas as pd

from engine.abc import abc_classify, annual_usage
from engine.replenishment import s_q_order_qty


def _round_to_pack_moq(qty: float, pack: float, moq: float) -> int:
    if qty <= 0:
        return 0
    pack = max(1.0, float(pack or 1))
    moq = max(1.0, float(moq or 1))
    q = max(qty, moq)
    return int(math.ceil(q / pack) * pack)


def _simulate_single_sku(
    demands: np.ndarray,
    lead_times_weeks: np.ndarray,
    policy_type: str,
    s_or_min: float,
    S_or_max: float,
    pack: float,
    moq: float,
    unit_cost: float,
    start_inv: float,
    Q: float = 0.0,
    review_weeks: float = 1.0,
) -> dict:
    """Week-by-week simulation for one SKU using pre-drawn lead times.
    review_weeks = R: orders are placed only every R weeks (R = 1.5 gives gaps of 1 and 2 weeks in turn)."""
    n_weeks = len(demands)
    on_hand = float(start_inv)
    backorders = 0.0
    # pipeline: list of (arrival_week, qty)
    pipeline: list[tuple[int, float]] = []

    total_demand = 0.0
    total_filled = 0.0
    inv_snapshots = []
    po_lines = 0

    for t in range(n_weeks):
        # 1) Receive orders due on or before week t
        arrived = sum(q for w, q in pipeline if w <= t)
        pipeline = [(w, q) for w, q in pipeline if w > t]
        on_hand += arrived

        # 2) Clear existing backorders first
        if backorders > 0 and on_hand > 0:
            cleared = min(on_hand, backorders)
            on_hand -= cleared
            backorders -= cleared

        # 3) Serve this week's demand
        d = float(demands[t])
        total_demand += d
        filled_now = min(on_hand, d)
        total_filled += filled_now
        on_hand -= filled_now
        short = d - filled_now
        if short > 0:
            backorders += short

        inv_snapshots.append(max(0.0, on_hand) * unit_cost)

        # 4) Sunday review (every R weeks): compute IP and place order if triggered
        if math.floor((t + 1) / review_weeks) == math.floor(t / review_weeks):
            continue
        on_order = sum(q for _, q in pipeline)
        ip = on_hand + on_order - backorders

        order_qty = 0
        if policy_type == "(s, Q)":
            order_qty = _round_to_pack_moq(s_q_order_qty(ip, s_or_min, Q), pack, moq)
        elif ip < s_or_min or (ip == s_or_min and policy_type != "MINMAX"):
            # (R, s, S) orders at or below s; the legacy rule orders only BELOW MIN
            order_qty = _round_to_pack_moq(S_or_max - ip, pack, moq)

        if order_qty > 0:
            po_lines += 1
            lt_w = int(lead_times_weeks[t])
            # The review follows week t's demand, i.e. it is the Sunday that opens week t+1.
            # A lead time of lt_w weeks therefore ends at the start of week t+1+lt_w.
            pipeline.append((t + 1 + lt_w, float(order_qty)))

    fill_rate = (total_filled / total_demand) if total_demand > 0 else 1.0
    avg_inv_egp = float(np.mean(inv_snapshots)) if inv_snapshots else 0.0
    return {
        "total_demand": total_demand,
        "total_filled": total_filled,
        "fill_rate": fill_rate,
        "avg_inv_egp": avg_inv_egp,
        "po_lines": po_lines,
    }


def run_backtest(
    wide: pd.DataFrame,
    tables: dict,
    abc_df: pd.DataFrame,
    m3_df: pd.DataFrame,
    n_weeks: int = 52,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Simulate legacy MIN/MAX vs. new M3 policies over the last n_weeks of cleaned demand.
    Returns (summary_overall, summary_by_class, per_sku_df).
    """
    rng = np.random.default_rng(seed)
    hist = wide.tail(n_weeks)
    items = tables["Item_Master"].set_index("sku")
    suppliers = tables["Suppliers"].set_index("supplier_id")
    abc_map = abc_df["abc"].to_dict() if "abc" in abc_df.columns else {}

    rows = []
    for sku, r in m3_df.iterrows():
        if sku not in hist.columns or sku not in items.index:
            continue
        item = items.loc[sku]
        sup = suppliers.loc[r["supplier_id"]]
        demands = hist[sku].astype(float).to_numpy()
        pack = float(item.get("pack_size", 1) or 1)
        moq = float(item.get("min_order_qty", 1) or 1)
        unit_cost = float(item["unit_cost_egp"])
        abc_cls = abc_map.get(sku, "C")

        # Common random lead times (in weeks, min 1 week) for both policies
        lt_mean_d = float(sup["lead_time_mean_days"])
        lt_sd_d = float(sup["lead_time_sd_days"])
        lt_days = np.clip(rng.normal(lt_mean_d, lt_sd_d, size=n_weeks), 1.0, None)
        lt_weeks = np.maximum(1, np.round(lt_days / 7.0)).astype(int)

        # Legacy MIN/MAX
        leg_min = float(item["current_min"])
        leg_max = float(item["current_max"])
        leg = _simulate_single_sku(
            demands, lt_weeks, "MINMAX", leg_min, leg_max, pack, moq, unit_cost, start_inv=leg_max
        )

        # New M3 policy, reviewed every R weeks (the legacy rule stays weekly, as the company runs it)
        new_s = float(r["s"])
        new_S = float(r["S"])
        new = _simulate_single_sku(
            demands, lt_weeks, r["policy"], new_s, new_S, pack, moq, unit_cost, start_inv=new_S,
            Q=float(r["Q"]), review_weeks=float(r.get("R_weeks", 1.0)),
        )

        rows.append({
            "sku": sku,
            "abc": abc_cls,
            "supplier_id": r["supplier_id"],
            "policy_new": r["policy"],
            "demand": leg["total_demand"],
            "filled_legacy": leg["total_filled"],
            "fill_rate_legacy": leg["fill_rate"],
            "avg_inv_egp_legacy": leg["avg_inv_egp"],
            "po_lines_legacy": leg["po_lines"],
            "filled_new": new["total_filled"],
            "fill_rate_new": new["fill_rate"],
            "avg_inv_egp_new": new["avg_inv_egp"],
            "po_lines_new": new["po_lines"],
        })

    cols = ["sku", "abc", "supplier_id", "policy_new", "demand", "filled_legacy", "fill_rate_legacy",
            "avg_inv_egp_legacy", "po_lines_legacy", "filled_new", "fill_rate_new", "avg_inv_egp_new", "po_lines_new"]
    per_sku = pd.DataFrame(rows, columns=cols).set_index("sku")

    def _agg(df: pd.DataFrame, label: str) -> dict:
        tot_d = float(df["demand"].sum())
        return {
            "group": label,
            "skus": len(df),
            "fill_rate_legacy": (df["filled_legacy"].sum() / tot_d) if tot_d > 0 else 1.0,
            "fill_rate_new": (df["filled_new"].sum() / tot_d) if tot_d > 0 else 1.0,
            "avg_inv_egp_legacy": float(df["avg_inv_egp_legacy"].sum()),
            "avg_inv_egp_new": float(df["avg_inv_egp_new"].sum()),
            "po_lines_legacy": int(df["po_lines_legacy"].sum()),
            "po_lines_new": int(df["po_lines_new"].sum()),
        }

    overall = pd.DataFrame([_agg(per_sku, "ALL")])
    by_class = pd.DataFrame([_agg(per_sku[per_sku["abc"] == c], c) for c in ["A", "B", "C"]])
    return overall, by_class, per_sku


MIN_FIT_WEEKS = 26


def run_holdout_backtest(wide, tables, params, abc_df, m3_df, build_plan_fn, build_m3_fn,
                         n_weeks: int = 52, seed: int = 42) -> pd.DataFrame | None:
    """Fair test of the new policy. The main back-test sets the policy on the same weeks it is tested on.
    Here ABC, Q, s and S come only from the weeks BEFORE the test period (at most the last 52 of them), and
    are then simulated on the same test weeks with the same lead times.
    Returns one row per policy (overall and fill rate by class), or None when fewer than MIN_FIT_WEEKS exist
    before the test period."""
    fit = wide.iloc[:-n_weeks]
    if len(fit) < MIN_FIT_WEEKS:
        return None
    u = annual_usage(fit, tables["Item_Master"], int(params["weeks_per_year"]))
    abc_fit = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
    m3_fit = build_m3_fn(fit, tables, params, abc_fit, build_plan_fn(tables, params, u))
    # classes in the report are the current ones for all rows, so the same items are compared
    known = run_backtest(wide, tables, abc_df, m3_df, n_weeks, seed)
    blind = run_backtest(wide, tables, abc_df, m3_fit, n_weeks, seed)
    rows = []
    for label, (overall, by_class, _), side in (("Legacy MIN/MAX", known, "legacy"),
                                                ("New, set on the test weeks", known, "new"),
                                                ("New, set on earlier weeks only", blind, "new")):
        o = overall.iloc[0]
        rows.append({"policy": label, "fill_rate": o[f"fill_rate_{side}"], "avg_inv_egp": o[f"avg_inv_egp_{side}"],
                     "po_lines": int(o[f"po_lines_{side}"]),
                     **{f"fill_{c}": f for c, f in zip(by_class["group"], by_class[f"fill_rate_{side}"])}})
    return pd.DataFrame(rows)


def run_sensitivity_holding_rate(
    wide: pd.DataFrame,
    tables: dict,
    params: dict,
    u: pd.DataFrame,
    abc_df: pd.DataFrame,
    build_plan_fn,
    build_m3_fn,
    rates=(0.20, 0.25, 0.30, 0.35, 0.40),
    seed: int = 42,
) -> pd.DataFrame:
    """Re-run M2 -> M3 -> back-test across holding rates r."""
    out = []
    for r in rates:
        p = dict(params)
        p["holding_cost_rate"] = r
        plan = build_plan_fn(tables, p, u)
        m3 = build_m3_fn(wide, tables, p, abc_df, plan)
        overall, _, _ = run_backtest(wide, tables, abc_df, m3, seed=seed)
        row = overall.iloc[0]
        out.append({
            "holding_rate": r,
            "fill_rate_new": round(row["fill_rate_new"], 4),
            "avg_inv_egp_new": round(row["avg_inv_egp_new"], 0),
            "po_lines_new": int(row["po_lines_new"]),
        })
    return pd.DataFrame(out)