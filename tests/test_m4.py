"""Hand-checkable tests for M4. Run:  python tests\\test_m4.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.seasonal import wagner_whitin, silver_meal, least_unit_cost, part_period_balancing, lot_for_lot

# Classic 4-period test: A=100, h=1, demand=[20, 30, 10, 40]
d = [20, 30, 10, 40]
_, _, _, ww_cost = wagner_whitin(d, A=100, h_m=1)
_, _, _, l4l_cost = lot_for_lot(d, A=100, h_m=1)
_, _, _, sm_cost = silver_meal(d, A=100, h_m=1)
_, _, _, luc_cost = least_unit_cost(d, A=100, h_m=1)
_, _, _, ppb_cost = part_period_balancing(d, A=100, h_m=1)

# Wagner-Whitin must always be <= every heuristic
assert ww_cost <= l4l_cost
assert ww_cost <= sm_cost
assert ww_cost <= luc_cost
assert ww_cost <= ppb_cost

# Check total quantity ordered equals total demand
rec, _, _, _ = wagner_whitin(d, A=100, h_m=1)
assert sum(rec) == sum(d)

# Months without demand: no order is forced there (order in month 2, cost = A only)
rec, _, _, c = wagner_whitin([0, 50], A=100, h_m=1)
assert rec == [0, 50] and c == 100

# Wagner-Whitin equals the best of ALL possible plans (brute force, random cases with zero months)
import itertools, random
from engine.seasonal import _calc_plan_cost, net_requirements
random.seed(1)
for _ in range(200):
    d = [random.choice([0, 0, 10, 30, 80]) for _ in range(6)]
    best = float("inf")
    for starts in itertools.product([0, 1], repeat=6):
        q, last, ok = [0.0] * 6, None, True
        for t in range(6):
            if starts[t]: last = t
            if d[t]:
                if last is None: ok = False; break
                q[last] += d[t]
        if ok: best = min(best, _calc_plan_cost(d, q, 100, 1)[2])
    assert abs(wagner_whitin(d, 100, 1)[3] - best) < 1e-9, d

# Net requirements: stock covers the first months; past months are dropped; backorders are added
import pandas as pd
ms = list(pd.date_range("2026-12-01", periods=3, freq="MS"))
assert net_requirements(ms, [40, 100, 60], 50, pd.Timestamp("2026-11-22")) == [0, 90, 60]
assert net_requirements(ms, [40, 100, 60], -5, pd.Timestamp("2026-11-22")) == [45, 100, 60]
assert net_requirements(ms, [40, 100, 60], 0, pd.Timestamp("2027-01-01")) == [0, 100, 60]

# All-units discounts: the plan equals the best of ALL possible whole-unit plans (brute force)
from engine.seasonal import METHODS, discount_plan_cost, plan_with_prices, raise_to_break

def all_plans(d):
    """Every receipt plan in whole units that is never short and ends with zero stock."""
    def go(t, stock, left):
        if t == len(d):
            yield []
            return
        for q in range(left + 1):
            if stock + q >= d[t]:
                for rest in go(t + 1, stock + q - d[t], left - q):
                    yield [q] + rest
    return (p for p in go(0, 0, sum(d)) if sum(p) == sum(d))

broke_a_month = 0
for _ in range(250):
    d = [random.choice([0, 1, 2, 3, 5]) for _ in range(4)]
    tiers = [(1, 10.0), (random.choice([3, 4]), random.choice([9.0, 8.0])), (random.choice([6, 7]), random.choice([7.8, 6.5]))]
    A, r_m = random.choice([1, 4, 12]), random.choice([0.02, 0.1, 0.4])
    best = min((discount_plan_cost(d, p, A, r_m, tiers)[3] for p in all_plans(d)), default=0.0)
    receipts, *_, cost = plan_with_prices("Wagner-Whitin", d, A, r_m, tiers)
    assert abs(cost - best) < 1e-6, (d, tiers, A, r_m, cost, best)
    for m in METHODS:                                       # every method: feasible, and never better than the optimum
        q, *_, c = plan_with_prices(m, d, A, r_m, tiers)
        assert abs(sum(q) - sum(d)) < 1e-6 and all(sum(q[:t]) >= sum(d[:t]) - 1e-6 for t in range(1, 5)) and c >= best - 1e-6
    cums = {sum(d[:t]) for t in range(5)}
    broke_a_month += any(sum(receipts[:t]) not in cums for t in range(1, 5))
assert broke_a_month > 0                                    # cases where covering whole months is not optimal did occur

# Many breaks and large demand: still quick, and at least as good as every heuristic
import time
d = [random.randint(100, 900) for _ in range(12)]
tiers = [(1, 10.0)] + [(m, 10.0 - 0.3 * i) for i, m in enumerate((37, 101, 211, 503, 907, 1511), 1)]
start = time.time()
costs = {m: plan_with_prices(m, d, 300, 0.02, tiers)[-1] for m in METHODS}
assert time.time() - start < 10 and min(costs, key=costs.get) == "Wagner-Whitin", costs

# Hand check: 60 + 60 units, break at 100. One order of 120 at 9: saving 120, holding 60 x 9 x 0.01 = 5.4, order 50
assert plan_with_prices("Wagner-Whitin", [60, 60], 50, 0.01, [(1, 10.0), (100, 9.0)])[1:] == (50, 5.4, 120.0, 50 + 5.4 - 120)
# Without discounts nothing changes
assert plan_with_prices("Wagner-Whitin", [10, 60, 15, 150], 100, 0.1, [(1, 10.0)])[-1] == wagner_whitin([10, 60, 15, 150], 100, 1)[3]
assert raise_to_break([60, 60, 20], 100) == [100, 20 + 0, 20] and raise_to_break([60, 20], 100) == [60, 20]

print(f"All M4 tests passed. (WW={ww_cost}, SM={sm_cost}, LUC={luc_cost}, PPB={ppb_cost}, L4L={l4l_cost})")