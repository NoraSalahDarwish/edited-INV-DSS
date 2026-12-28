"""Hand-checkable tests for M3. Run:  python tests\\test_m3.py"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.safety_stock import normal_loss, solve_k_for_p2, poisson_reorder_point

# 1) Normal loss G(0) = 1 / sqrt(2*pi) ≈ 0.3989
assert abs(normal_loss(0.0) - 1.0 / math.sqrt(2 * math.pi)) < 1e-6

# 2) Solve k for P2: Q=100, sigma_PI=20, P2=0.98 -> G(k) = 100*0.02/20 = 0.10 -> k ≈ 0.90
k = solve_k_for_p2(0.98, Q=100, sigma_pi=20)
assert abs(normal_loss(k) - 0.10) < 1e-6 and 0.85 < k < 0.95, k

# 3) Higher P2 target must yield higher k
assert solve_k_for_p2(0.995, 100, 20) > solve_k_for_p2(0.98, 100, 20)

# 4) Slow mover Poisson: lam=0.5, Q=1, P2=0.95 -> s >= 2
s, p2 = poisson_reorder_point(lam=0.5, Q=1, target_p2=0.95)
assert s >= 2 and p2 >= 0.95, (s, p2)

# 5) Lead-time variability of a slow mover: checked by simulation (gamma lead time, Poisson demand)
import numpy as np
import pandas as pd
from engine.safety_stock import build_safety_stock_plan
mu_w, L, sd_L, R, Q = 0.6, 8.0, 3.0, 1.0, 4
lam = mu_w * (L + R)
s_plain, _ = poisson_reorder_point(lam, Q, 0.95)
s_var, p2_var = poisson_reorder_point(lam, Q, 0.95, lam + mu_w ** 2 * sd_L ** 2)
assert s_var > s_plain
rng = np.random.default_rng(0)
x = rng.poisson(rng.gamma((lam / (mu_w * sd_L)) ** 2, (mu_w * sd_L) ** 2 / lam, 400_000))
assert abs(1 - np.maximum(x - s_var, 0).mean() / Q - p2_var) < 0.005

# 6) Expected fill rate comes from the reorder point really used
def one_item(demand, Q, order_cost=100, R=1):
    w = pd.DataFrame({"X": demand})
    T = {"Item_Master": pd.DataFrame({"sku": ["X"], "critical": "N", "min_order_qty": 1}),
         "Suppliers": pd.DataFrame({"supplier_id": ["S"], "order_cost_egp": order_cost,
                                    "lead_time_mean_days": 7.0, "lead_time_sd_days": 0.0})}
    plan = pd.DataFrame({"supplier_id": ["S"], "price": 10.0, "Q": float(Q)}, index=pd.Index(["X"], name="sku"))
    P = {"target_p2_A": 0.98, "target_p2_B": 0.96, "target_p2_C": 0.93, "target_p2_critical": 0.995,
         "review_period_weeks": R}
    return build_safety_stock_plan(w, T, P, pd.DataFrame({"abc": ["A"]}, index=["X"]), plan).loc["X"]

m = one_item([10.0, 30.0] * 26, Q=1000)             # huge Q: target met with no safety stock
sd = m["sd_PI"]
assert m["k"] == 0 and m["ss_units"] == 0 and m["s"] == 40
assert abs(m["exp_p2"] - (1 - sd * normal_loss(0) / 1000)) < 1e-9 and m["exp_p2"] > 0.98
m = one_item([10.0, 30.0] * 26, Q=50)               # ordinary item: target reached, not understated
assert m["k"] > 0 and m["exp_p2"] >= 0.93 - 1e-9
assert one_item([10.0, 30.0] * 26, Q=50, R=3)["R_weeks"] == 3

# 7) Trade-off curve, two items checked by hand; the second needs no safety stock but keeps its real price
from engine.safety_stock import safety_stock_tradeoff
two = pd.DataFrame([one_item([10.0, 30.0] * 26, Q=50), one_item([10.0, 30.0] * 26, Q=1000)])
curve, info = safety_stock_tradeoff(two)
fill = [1 - r.sd_PI * normal_loss((r.s - r.mu_PI) / r.sd_PI) / r.Q for r in two.itertuples()]
assert abs(info["plan_fill_rate"] - sum(fill) / 2) < 1e-9           # same demand value: plain average
assert abs(info["plan_ss_egp"] - (two["s"] - two["mu_PI"]).sum() * 10) < 1e-9
last = curve[(curve["rule"] == "Equal time supply") & (curve["setting"] == "1 weeks")].iloc[0]
assert abs(last["total_ss_egp"] - 2 * 20 * 10) < 1e-6              # one week = 20 units x EGP 10, for BOTH items
for _, g in curve.groupby("rule"):
    assert g["total_ss_egp"].is_monotonic_increasing and g["agg_fill_rate"].is_monotonic_increasing
assert info["weeks_ss_egp"] >= info["plan_ss_egp"]                 # equal weeks waste stock on the item with a huge Q

print("All M3 tests passed.")