"""Streamlit UI for the NileCool Inventory Decision Support System (IDSS)."""
import os
import tempfile
import altair as alt
import pandas as pd
import streamlit as st

from engine.loader import load_all, SchemaError
from engine.abc import annual_usage, abc_classify, demand_pattern
from engine.eoq import build_plan, compare_limits, adjust_for_limits
from engine.safety_stock import build_safety_stock_plan, safety_stock_tradeoff
from engine.seasonal import build_seasonal_plans, seasonal_needs
from engine.replenishment import (
    build_replenishment_recommendations,
    default_snapshot_date,
    compute_inventory_position,
    compute_kpi_dashboard,
    export_recommendations_excel,
)
from engine.backtest import run_backtest, run_holdout_backtest, run_sensitivity_holding_rate

st.set_page_config(
    page_title="NileCool IDSS",
    page_icon="📦",
    layout="wide",
)

st.title("NileCool Appliances — Inventory Decision Support System")
st.caption("Sunday-morning replenishment tool & analytics (M1–M5 + 52-week back-test)")

# --- Sidebar: Upload & Parameters ---
with st.sidebar:
    st.header("1. Data Input")
    uploaded = st.file_uploader("Upload ERP Excel workbook (.xlsx)", type=["xlsx"])
    default_path = st.text_input(
        "Or local path (.xlsx file or folder of CSVs)",
        value=os.environ.get("NILECOOL_DATA", ""),
        help="Set the NILECOOL_DATA environment variable to pre-fill this box.",
    )

src_path = None
tmp_file = None
if uploaded is not None:
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp_file.write(uploaded.getvalue())
    tmp_file.close()
    src_path = tmp_file.name
elif default_path and os.path.exists(default_path):
    src_path = default_path

if not src_path:
    st.info("Upload an `.xlsx` workbook in the sidebar (or enter a valid local path) to begin. "
            "No data yet? Run `python tools/make_sample_data.py sample_data` and enter `sample_data` as the path.")
    st.stop()

try:
    tables, base_params, wide, log = load_all(src_path)
except SchemaError as e:
    st.error("The file cannot be used yet. Please correct the following and load it again:\n\n"
             + "\n".join(f"- {p}" for p in e.problems))
    st.stop()
except Exception as e:
    st.error(f"Failed to load workbook: {e}")
    st.stop()
finally:
    if tmp_file and os.path.exists(tmp_file.name):
        try:
            os.unlink(tmp_file.name)
        except OSError:
            pass

for msg in base_params["_warnings"]:
    st.warning(msg)

with st.sidebar:
    st.header("2. Policy Parameters")
    r_val = st.slider("Holding rate (r / yr)", 0.10, 0.50, float(base_params["holding_cost_rate"]), 0.01)
    R_file = float(base_params["review_period_weeks"])
    R_val = st.number_input("Review period R (weeks)", min_value=min(1.0, R_file), max_value=max(4.0, R_file), value=R_file, step=0.5)
    abc_a = st.slider("ABC Cutoff A", 0.60, 0.90, float(base_params.get("abc_cutoff_A", 0.80)), 0.01)
    abc_b = st.slider("ABC Cutoff B", 0.85, 0.99, float(base_params.get("abc_cutoff_B", 0.95)), 0.01)
    p2_a = st.slider("Target P2 — Class A", 0.90, 0.999, float(base_params.get("target_p2_A", 0.98)), 0.005)
    p2_b = st.slider("Target P2 — Class B", 0.85, 0.995, float(base_params.get("target_p2_B", 0.96)), 0.005)
    p2_c = st.slider("Target P2 — Class C", 0.80, 0.99, float(base_params.get("target_p2_C", 0.93)), 0.005)
    p2_crit = st.slider("Target P2 — Critical (Y)", 0.95, 0.999, float(base_params.get("target_p2_critical", 0.995)), 0.001)
    snap_date = st.date_input("Snapshot Date", value=default_snapshot_date(tables).date(),
                              help="Taken from snapshot_date in the Parameters sheet, or the week after the last demand week.")
    apply_limits = st.checkbox("Apply management limits to the M2 plan", value=True,
                               help="If the base plan breaks the PO-line limit or the cycle-stock budget, "
                                    "re-optimise it to meet both limits at a low extra cost. "
                                    "The adjusted plan then feeds M3, M5 and the back-test.")

params = dict(base_params)
params.update({
    "holding_cost_rate": r_val,
    "review_period_weeks": R_val,
    "abc_cutoff_A": abc_a,
    "abc_cutoff_B": abc_b,
    "target_p2_A": p2_a,
    "target_p2_B": p2_b,
    "target_p2_C": p2_c,
    "target_p2_critical": p2_crit,
})


def plan_fn(tables_, params_, usage_):
    """M2 plan used by the sensitivity run: same limit setting as the main plan."""
    if apply_limits:
        return adjust_for_limits(tables_, params_, usage_)[0]
    return build_plan(tables_, params_, usage_)


# --- Run Pipeline ---
try:
    wpy = int(params["weeks_per_year"])
    u = annual_usage(wide, tables["Item_Master"], wpy)
    abc_df = abc_classify(u, params["abc_cutoff_A"], params["abc_cutoff_B"])
    pat_df = demand_pattern(wide, tables["Item_Master"])
    eoq_plan = build_plan(tables, params, u)
    limits = base_limits = compare_limits(eoq_plan, params)
    adj_info = None
    if apply_limits and not (limits["po_ok"] and limits["budget_ok"]):
        eoq_plan, adj_info = adjust_for_limits(tables, params, u)
        limits = adj_info["adjusted"]
    m3_df = build_safety_stock_plan(wide, tables, params, abc_df, eoq_plan)
    m4_summary, m4_schedule = build_seasonal_plans(tables, params, snapshot_date=str(snap_date))
    recs_df = build_replenishment_recommendations(tables, m3_df, m4_schedule, snapshot_date=str(snap_date))
    kpis, by_class = compute_kpi_dashboard(tables, abc_df, m3_df, recs_df)
except Exception as e:  # buyers get a message, not a traceback; the details stay available for support
    st.error("The calculation stopped because of an unexpected value in the data. "
             "Please send the details below to the support team.")
    with st.expander("Technical details"):
        st.exception(e)
    st.stop()

# --- Tabs ---
tabs = st.tabs([
    "Sunday Replenishment (M5)",
    "Data & ABC (M1)",
    "Order Quantities (M2)",
    "Safety Stock (M3)",
    "Seasonal Plans (M4)",
    "Item Drill-Down",
    "Back-Test & Sensitivity",
])

# TAB 1: M5 Dashboard & PO Recommendations
with tabs[0]:
    st.subheader("Key Performance Indicators")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Inventory Value", f"EGP {kpis['total_inventory_egp']:,.0f}")
    c2.metric("Turnover / yr", f"{kpis['overall_turnover']:.2f}x")
    c3.metric("Days of Supply", f"{kpis['overall_dos']:.1f} d")
    c4.metric("SKUs Below s", kpis["skus_below_s"])
    c5.metric("SKUs on Backorder", kpis["skus_on_backorder"])

    st.markdown("#### Performance by ABC Class")
    st.dataframe(by_class, width="stretch", hide_index=True)

    st.markdown(f"#### Recommended Purchase Orders ({kpis['planned_po_lines']} lines | EGP {kpis['planned_po_value_egp']:,.0f})")
    if len(recs_df) > 0:
        excel_bytes = export_recommendations_excel(recs_df, by_class)
        st.download_button(
            label="Download PO Recommendations (.xlsx)",
            data=excel_bytes,
            file_name=f"NileCool_POs_{snap_date}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.dataframe(recs_df, width="stretch", hide_index=True)
    else:
        st.success("No replenishment orders are required this week.")

# TAB 2: M1 Data Quality & ABC
with tabs[1]:
    st.subheader("Data Cleaning Log")
    if len(log) > 0:
        st.write(log.groupby("rule").size().rename("count").to_frame())
        with st.expander("View detailed cleaning log"):
            st.dataframe(log, width="stretch", hide_index=True)
    else:
        st.success("No data-quality issues detected.")

    st.subheader("ABC Classification & Pareto (DBV) Curve")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(
            abc_df.groupby("abc")[["annual_egp", "share"]].sum().round(3),
            width="stretch",
        )
    with c2:
        pareto_plot = abc_df.reset_index()[["cum_share"]].copy()
        pareto_plot.index = range(1, len(pareto_plot) + 1)
        st.line_chart(pareto_plot, width="stretch")

    st.subheader("Demand Patterns")
    st.dataframe(pat_df, width="stretch")

# TAB 3: M2 Order Quantities
with tabs[2]:
    st.subheader("Plan Totals vs. Management Limits")
    c1, c2, c3 = st.columns(3)
    c4, c5, _ = st.columns(3)
    c1.metric("PO Lines / yr", f"{limits['po_lines_per_year']:.0f}", delta=f"limit {limits['max_po_lines']}")
    c2.metric("Avg Cycle Stock", f"EGP {limits['avg_cycle_stock_egp']:,.0f}", delta=f"budget {limits['cycle_budget']:,.0f}")
    c3.metric("Total Relevant Cost", f"EGP {limits['total_relevant_cost']:,.0f}")
    c4.metric("Final Q vs. Plain EOQ", f"EGP {eoq_plan['vs_eoq_egp'].sum():+,.0f}",
              help="Annual cost of the final quantities minus the cost of the plain EOQ at list price. "
                   "Negative: the quantity discounts save more than the practical limits cost.")
    c5.metric("Practical-Limit Penalty", f"EGP {eoq_plan['penalty_egp'].sum():,.0f}",
              help="Annual cost of the final quantities minus the best cost without pack, MOQ, shelf-life and "
                   "management limits (discounts included).")

    broken = [name for name, ok in (("PO-line limit", base_limits["po_ok"]),
                                    ("cycle-stock budget", base_limits["budget_ok"])) if not ok]
    if adj_info is not None and not adj_info["feasible"]:
        best = adj_info["best"]
        st.error(f"No plan was found that meets both limits with the current pack, MOQ and shelf-life rules. "
                 f"The closest one needs {best['po_lines_per_year']:,.0f} PO lines / yr (limit "
                 f"{best['max_po_lines']:,.0f}) and EGP {best['avg_cycle_stock_egp']:,.0f} of cycle stock (budget "
                 f"{best['cycle_budget']:,.0f}). The base plan is kept; raise a limit or relax the rules.")
    elif adj_info is not None:
        st.success(f"Plan adjusted: both limits are met. Shadow cost per order EGP {adj_info['mu']:,.2f}, "
                   f"shadow holding rate {adj_info['nu']:.3f}, extra annual cost "
                   f"EGP {adj_info['extra_cost']:,.0f} vs. the base plan.")
    elif broken:
        st.warning(f"The base plan breaks the {' and the '.join(broken)}. "
                   "Tick **Apply management limits** in the sidebar to adjust it.")

    st.dataframe(eoq_plan.round(2), width="stretch")

# TAB 4: M3 Safety Stock
with tabs[3]:
    st.subheader("Safety Stock & Reorder Points — (R, s, S) and (R, S)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Safety Stock (EGP)", f"EGP {m3_df['ss_egp'].sum():,.0f}")
    c2.metric("Total Safety Stock (units)", f"{m3_df['ss_units'].sum():,.0f}")
    c3.metric("Expected Orders / yr", f"{m3_df['orders_per_yr'].sum():,.1f}")

    st.dataframe(m3_df.round(3), width="stretch")

    st.subheader("Safety-Stock vs. Fill-Rate Trade-Off Curve")
    to_df, to_sum = safety_stock_tradeoff(m3_df)
    if len(to_df) == 0:
        st.info("This file has no regular (non-seasonal) items.")
    else:
        st.caption("Fill rate = share of demand value served from the shelf, over all regular items. "
                   "Equal time supply = every item keeps the same number of weeks of demand as safety stock.")
        plan_pt = pd.DataFrame([{"rule": "Current plan", "setting": "class and critical targets",
                                 "total_ss_egp": to_sum["plan_ss_egp"], "agg_fill_rate": to_sum["plan_fill_rate"]}])
        enc = dict(
            x=alt.X("total_ss_egp:Q", title="Total safety stock (EGP)", axis=alt.Axis(format=",.0f")),
            y=alt.Y("agg_fill_rate:Q", title="Aggregate fill rate", axis=alt.Axis(format=".1%"),
                    scale=alt.Scale(zero=False)),
            color=alt.Color("rule:N", title=None, legend=alt.Legend(orient="top"), scale=alt.Scale(
                domain=["Equal fill-rate target", "Equal time supply", "Current plan"],
                range=["#3987e5", "#d95926", "#199e70"])),
            tooltip=["rule", "setting", alt.Tooltip("total_ss_egp:Q", format=",.0f"),
                     alt.Tooltip("agg_fill_rate:Q", format=".2%")],
        )
        st.altair_chart(alt.Chart(to_df).mark_line(point=True).encode(order="total_ss_egp:Q", **enc)
                        + alt.Chart(plan_pt).mark_point(size=160, filled=True, shape="diamond").encode(**enc),
                        width="stretch")
        if to_sum["weeks_needed"] is not None:
            st.write(f"The current plan reaches {to_sum['plan_fill_rate']:.2%} with EGP {to_sum['plan_ss_egp']:,.0f} of "
                     f"safety stock. With the same time supply for every item, the same fill rate needs "
                     f"{to_sum['weeks_needed']:.1f} weeks for each item, or EGP {to_sum['weeks_ss_egp']:,.0f}.")
        with st.expander("Trade-off data"):
            st.dataframe(to_df.round(4), width="stretch", hide_index=True)

# TAB 5: M4 Seasonal Plans
with tabs[4]:
    if len(m4_summary) == 0:
        st.info("This file has no seasonal forecast, so there are no seasonal plans.")
    else:
        st.caption("Plans cover the forecast that is still open after stock on hand, open orders and backorders. "
                   "They do not include safety stock for forecast errors.")
        st.subheader("Method Comparison Across Seasonal SKUs")
        comp = (
            m4_summary.groupby("method")[["n_orders", "ordering_cost", "holding_cost", "discount_saving", "total_cost"]]
            .sum()
            .sort_values("total_cost")
            .round(0)
        )
        st.dataframe(comp, width="stretch")
        st.caption("Total cost = ordering + holding - discount saving (against the price for one unit). "
                   "It can be negative when the discounts save more than ordering and holding cost.")
        st.bar_chart(comp[["total_cost"]], width="stretch")

        st.subheader("Recommended Order-Release Schedule")
        st.dataframe(m4_schedule, width="stretch", hide_index=True)

# TAB 6: Item Drill-Down
with tabs[5]:
    st.subheader("Single-SKU Drill-Down")
    items_ix = tables["Item_Master"].set_index("sku")
    sku_sel = st.selectbox("Select SKU", sorted(items_ix.index, key=str))
    item_info = items_ix.loc[sku_sel]
    sup_info = tables["Suppliers"].set_index("supplier_id").loc[item_info["supplier_id"]]
    is_seasonal = item_info["seasonal"] == "Y"

    if is_seasonal:
        st.markdown(f"**{sku_sel} — {item_info['description']}** (Seasonal, Class `{abc_df.loc[sku_sel, 'abc']}`, "
                    "planned by M4)")
        A_s, c_s = float(sup_info["order_cost_egp"]), float(item_info["unit_cost_egp"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Order Cost (A)", f"EGP {A_s:,.0f}")
        c2.metric("Unit Cost (c)", f"EGP {c_s:,.2f}")
        c3.metric("Holding / unit / month (h)", f"EGP {params['holding_cost_rate'] * c_s / 12:,.2f}",
                  help="h = r x c / 12")
        c4.metric("Lead Time (days)", f"{sup_info['lead_time_mean_days']:.0f}")
    else:
        r3 = m3_df.loc[sku_sel]
        r2 = eoq_plan.loc[sku_sel]
        st.markdown(f"**{sku_sel} — {item_info['description']}** (`{r3['policy']}`, Class `{r3['abc']}`, Dist: `{r3['dist']}`)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Weekly Mean (μ)", f"{r3['mu_w']:.2f}")
        c2.metric("Weekly SD (σ)", f"{r3['sd_w']:.2f}")
        c3.metric("Lead Time (wks)", f"{r3['L_weeks']:.2f}")
        c4.metric("Order Qty (Q)", f"{r3['Q']:.0f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Safety Factor (k)", f"{r3['k']:.2f}")
        c6.metric("Safety Stock (units)", f"{r3['ss_units']:.1f}")
        c7.metric("Reorder Point (s)", f"{r3['s']}")
        c8.metric("Order-Up-To (S)", f"{r3['S']}")

        st.caption(f"M2 inputs: D = {r2['D']:.1f}/yr | A = EGP {r2['A']:.0f} | Unit price = EGP {r2['price']:.2f} | "
                   f"Plain EOQ = {r2['eoq_base']:.1f} | Final Q vs. plain EOQ: EGP {r2['vs_eoq_egp']:+,.0f} / yr | "
                   f"Note: {r2['note'] or 'none'}")

    pos = compute_inventory_position(tables)
    if sku_sel in pos.index:
        x = pos.loc[sku_sel]
        st.caption(f"Stock: on hand {x['on_hand_units']:.0f} + on order {x['on_order_units']:.0f} "
                   f"- backorders {x['backorders_units']:.0f} = inventory position {x['inventory_position']:.0f}")
    else:
        st.warning("This SKU has no Inventory_Status row, so its stock is unknown.")

    if is_seasonal:
        needs = seasonal_needs(tables, sku_sel, str(snap_date))
        if len(needs) == 0:
            st.warning("This seasonal item has no Seasonal_Forecast, so it has no order plan.")
        else:
            st.markdown("#### Forecast and Net Requirement by Month")
            st.caption("Net requirement = open forecast after the inventory position is used up. "
                       "It is the input of the lot-sizing methods.")
            show = needs.assign(month=needs["month"].dt.strftime("%Y-%m"))
            st.dataframe(show.round(1), width="stretch", hide_index=True)
            st.markdown("#### Lot-Sizing Methods")
            st.dataframe(m4_summary[m4_summary["sku"] == sku_sel].drop(columns=["sku", "supplier_id"])
                         .sort_values("total_cost").round(0), width="stretch", hide_index=True)
            st.markdown("#### Order Releases (lowest-cost method)")
            plan_sel = m4_schedule[m4_schedule["sku"] == sku_sel].drop(columns=["sku", "supplier_id"])
            if len(plan_sel):
                st.dataframe(plan_sel, width="stretch", hide_index=True)
            else:
                st.info("Stock and open orders already cover the whole forecast.")

    st.markdown("#### Weekly Demand History (last 52 weeks)")
    st.line_chart(wide[sku_sel].tail(52), width="stretch")

# TAB 7: Back-Test & Sensitivity
with tabs[6]:
    st.subheader("52-Week Back-Test: Legacy MIN/MAX vs. New Policies")
    if st.button("Run 52-Week Back-Test"):
        with st.spinner("Simulating 52 weeks..."):
            overall, by_cls_bt, _ = run_backtest(wide, tables, abc_df, m3_df, n_weeks=52, seed=42)
            holdout = run_holdout_backtest(wide, tables, params, abc_df, m3_df, plan_fn, build_safety_stock_plan)
            sens = run_sensitivity_holding_rate(
                wide, tables, params, u, abc_df, plan_fn, build_safety_stock_plan
            )
        st.markdown("#### Overall Results")
        st.dataframe(overall.round(4), width="stretch", hide_index=True)
        st.markdown("#### By ABC Class")
        st.dataframe(by_cls_bt.round(4), width="stretch", hide_index=True)
        st.markdown("#### Fair Test: Policy Set on Earlier Weeks Only")
        if holdout is None:
            st.info("This test needs at least 26 weeks of history before the 52 test weeks.")
        else:
            st.caption("The results above set the policy on the same 52 weeks they are tested on, which can look too good. "
                       "The last row sets it on earlier weeks only, as in real use.")
            st.dataframe(holdout.round(4), width="stretch", hide_index=True)
        st.markdown("#### Sensitivity: Holding Rate `r`")
        st.dataframe(sens, width="stretch", hide_index=True)
        st.line_chart(sens.set_index("holding_rate")[["avg_inv_egp_new"]], width="stretch")
    else:
        st.info("Click **Run 52-Week Back-Test** to simulate legacy MIN/MAX vs. your current parameter settings.")