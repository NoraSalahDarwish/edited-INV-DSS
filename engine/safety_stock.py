"""M3: Probabilistic demand — control system, safety stock, and reorder points."""
import math
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from scipy.optimize import brentq


def normal_loss(k: float) -> float:
    """Standard normal unit loss function G(k) = phi(k) - k*(1 - Phi(k))."""
    return math.exp(-k * k / 2) / math.sqrt(2 * math.pi) - k * 0.5 * math.erfc(k / math.sqrt(2))


def solve_k_for_p2(target_p2: float, Q: float, sigma_pi: float) -> float:
    """Solve G(k) = Q*(1 - P2) / sigma_pi for k."""
    if sigma_pi <= 0 or target_p2 <= 0:
        return 0.0
    if target_p2 >= 1.0:
        return 4.0
    target_g = (Q * (1.0 - target_p2)) / sigma_pi
    # G(k) is strictly decreasing; G(0) ≈ 0.3989
    if target_g >= normal_loss(-3.5):
        return -3.5
    if target_g <= normal_loss(5.0):
        return 5.0
    return float(brentq(lambda k: normal_loss(k) - target_g, -3.5, 5.0))


def _slow_mover_pmf(lam: float, var: float) -> tuple[np.ndarray, np.ndarray]:
    """(values, probabilities) of interval demand: Poisson, or negative binomial when var > lam."""
    var = max(var, lam)
    xs = np.arange(0, int(lam + 20 * math.sqrt(var) + 50) + 1)
    if var > lam * (1 + 1e-9):
        return xs, nbinom.pmf(xs, lam * lam / (var - lam), lam / var)
    return xs, poisson.pmf(xs, lam)


def poisson_reorder_point(lam: float, Q: float, target_p2: float, var: float | None = None) -> tuple[int, float]:
    """Smallest integer s with fill rate 1 - E[(X-s)+]/Q >= target_p2, for a slow mover.
    lam = mean demand over L + R. var = its variance including lead-time variability,
    lam + mu_w^2 * sd_L^2. Poisson demand over a (gamma) random lead time is negative binomial;
    without lead-time variability (var = lam) this is the plain Poisson distribution."""
    if lam <= 0:
        return 0, 1.0
    Q_eff = max(Q, 1.0)
    xs, probs = _slow_mover_pmf(lam, lam if var is None else var)
    upper = int(xs[-1])
    for s in range(0, upper + 1):
        p2 = 1.0 - float(np.sum((xs[s:] - s) * probs[s:])) / Q_eff
        if p2 >= target_p2:
            return s, p2
    return upper, 1.0


def choose_control_system(abc_class: str, order_cost: float, critical: str) -> str:
    """A items: (R, s, S) with weekly review. B and C items: (R, S), each with its own review period."""
    if abc_class == "A":
        return "(R, s, S)"
    return "(R, S)"


def get_target_p2(abc_class: str, critical: str, params: dict) -> float:
    """Return class P2 target with critical-item override."""
    if str(critical).strip().upper() == "Y":
        return float(params.get("target_p2_critical", 0.995))
    key = f"target_p2_{abc_class}"
    return float(params.get(key, {"A": 0.98, "B": 0.96, "C": 0.93}.get(abc_class, 0.95)))


def build_safety_stock_plan(
    wide: pd.DataFrame,
    tables: dict,
    params: dict,
    abc_df: pd.DataFrame,
    eoq_plan: pd.DataFrame,
    est_weeks: int = 52,
    slow_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute M3 safety stock and reorder points for all non-seasonal SKUs."""
    R = float(params.get("review_period_weeks", 1.0))
    hist = wide.tail(est_weeks)
    items = tables["Item_Master"].set_index("sku")
    suppliers = tables["Suppliers"].set_index("supplier_id")
    abc_map = abc_df["abc"].to_dict() if "abc" in abc_df.columns else {}

    rows = []
    for sku, erow in eoq_plan.iterrows():
        if sku not in hist.columns or sku not in items.index:
            continue
        item = items.loc[sku]
        sup = suppliers.loc[erow["supplier_id"]]
        abc_cls = abc_map.get(sku, "C")
        crit = str(item.get("critical", "N")).strip().upper()
        unit_cost = float(erow["price"])
        Q = float(erow["Q"])
        moq = float(item.get("min_order_qty", 1) or 1)
        A = float(sup["order_cost_egp"])

        # Weekly demand stats
        series = hist[sku].astype(float)
        mu_w = float(series.mean())
        sd_w = float(series.std(ddof=1)) if len(series) > 1 else 0.0

        # Lead time in weeks
        L = float(sup["lead_time_mean_days"]) / 7.0
        sd_L = float(sup["lead_time_sd_days"]) / 7.0
        # (R, S): review about every EOQ time supply, so it does not order every week
        policy = choose_control_system(abc_cls, A, crit)
        R_i = R
        if policy == "(R, S)" and mu_w > 0:
            R_i = min(52.0, max(R, float(round(Q / mu_w))))
            Q = max(1.0, mu_w * R_i)            # typical order = demand during one review period
        pi = L + R_i

        mu_pi = mu_w * pi
        var_pi = pi * (sd_w ** 2) + (mu_w ** 2) * (sd_L ** 2)
        sd_pi = math.sqrt(max(var_pi, 0.0))

        target_p2 = get_target_p2(abc_cls, crit, params)
        note = ""

        if mu_w == 0:
            dist = "zero-demand"
            k = 0.0
            if crit == "Y":
                s = max(1, int(math.ceil(moq)))
                note = "zero-demand critical floor"
            else:
                s = 0
                note = "zero demand"
            ss_units = float(s)
            exp_p2 = 1.0
        elif mu_w < slow_threshold:
            dist = "Poisson"
            var_pi = mu_pi + (mu_w ** 2) * (sd_L ** 2)      # Poisson demand + lead-time variability
            sd_pi = math.sqrt(var_pi)
            s, exp_p2 = poisson_reorder_point(mu_pi, Q, target_p2, var_pi)
            k = (s - mu_pi) / sd_pi if sd_pi > 0 else 0.0
            ss_units = max(0.0, s - mu_pi)
        else:
            dist = "Normal"
            k = solve_k_for_p2(target_p2, Q, sd_pi)
            if k < 0:                                       # Q is so large that the target is met without safety stock
                k = 0.0
                note = "target met without safety stock"
            s = int(math.ceil(mu_pi + k * sd_pi))
            ss_units = max(0.0, s - mu_pi)
            # expected fill rate of the reorder point really used (after rounding and the k >= 0 rule)
            esc = sd_pi * normal_loss((s - mu_pi) / sd_pi) if sd_pi > 0 else 0.0
            exp_p2 = max(0.0, 1.0 - esc / max(Q, 1.0))

        if policy == "(R, S)":
            S = s                                   # the order-up-to level covers L + R
            orders_per_yr = 52.0 / R_i if mu_w > 0 else 0.0
        else:
            S = s + int(round(Q))
            orders_per_yr = (mu_w * 52.0 / Q) if Q > 0 and mu_w > 0 else 0.0

        rows.append({
            "sku": sku,
            "abc": abc_cls,
            "critical": crit,
            "supplier_id": erow["supplier_id"],
            "policy": policy,
            "dist": dist,
            "mu_w": mu_w,
            "sd_w": sd_w,
            "L_weeks": L,
            "sd_L_weeks": sd_L,
            "R_weeks": R_i,
            "mu_PI": mu_pi,
            "sd_PI": sd_pi,
            "Q": Q,
            "target_p2": target_p2,
            "k": k,
            "ss_units": ss_units,
            "ss_egp": ss_units * unit_cost,
            "unit_price": unit_cost,
            "s": s,
            "S": S,
            "exp_p2": exp_p2,
            "orders_per_yr": orders_per_yr,
            "note": note,
        })

    cols = ["sku", "abc", "critical", "supplier_id", "policy", "dist", "mu_w", "sd_w", "L_weeks", "sd_L_weeks", "R_weeks",
            "mu_PI", "sd_PI", "Q", "target_p2", "k", "ss_units", "ss_egp", "unit_price", "s", "S", "exp_p2", "orders_per_yr", "note"]
    return pd.DataFrame(rows, columns=cols).set_index("sku")


def expected_short(s: float, mu: float, sd: float, dist: str) -> float:
    """Expected units short per order cycle, E[(X - s)+], for demand X over L + R."""
    if dist == "zero-demand":
        return 0.0
    if dist == "Poisson":
        xs, probs = _slow_mover_pmf(mu, sd ** 2)
        return float(np.sum(np.maximum(xs - s, 0) * probs))
    return sd * normal_loss((s - mu) / sd) if sd > 0 else max(0.0, mu - s)


def _portfolio(m3_df: pd.DataFrame, reorder_points) -> tuple[float, float]:
    """(total safety stock EGP, aggregate fill rate) for the given reorder points.
    The fill rate is the share of demand VALUE served from the shelf: 1 - sum(c mu ESC/Q) / sum(c mu)."""
    ss = short = value = 0.0
    for s, mu, sd, dist, q, mu_w, c in zip(reorder_points, m3_df["mu_PI"], m3_df["sd_PI"], m3_df["dist"], m3_df["Q"],
                                           m3_df["mu_w"], m3_df["unit_price"]):
        ss += max(0.0, s - mu) * c
        value += mu_w * c
        short += mu_w * c * min(1.0, expected_short(s, mu, sd, dist) / max(q, 1.0))
    return ss, 1.0 - short / value if value > 0 else 1.0


def _s_equal_target(r, p2: float) -> float:
    """Reorder point of one item for a common P2 target (same formulas as the M3 plan)."""
    if r["dist"] == "zero-demand":
        return r["s"]
    if r["dist"] == "Poisson":
        return poisson_reorder_point(r["mu_PI"], r["Q"], p2, r["sd_PI"] ** 2)[0]
    return math.ceil(r["mu_PI"] + max(0.0, solve_k_for_p2(p2, r["Q"], r["sd_PI"])) * r["sd_PI"])


def _s_time_supply(m3_df: pd.DataFrame, weeks: float) -> list[float]:
    """Simple rule: every item carries the same number of weeks of average demand as safety stock."""
    return [s if d == "zero-demand" else math.ceil(mu + weeks * mw - 1e-9)
            for s, d, mu, mw in zip(m3_df["s"], m3_df["dist"], m3_df["mu_PI"], m3_df["mu_w"])]


TRADEOFF_COLUMNS = ["rule", "setting", "total_ss_egp", "agg_fill_rate"]


def safety_stock_tradeoff(m3_df: pd.DataFrame, targets=None) -> tuple[pd.DataFrame, dict]:
    """Total safety-stock value against aggregate fill rate for two rules:
      - the same P2 target for every item (statistical safety stock);
      - the same time supply for every item (simple rule, ignores variability, lead time and Q).
    Also returns a summary: the current plan and the time supply that reaches the same aggregate fill rate."""
    if len(m3_df) == 0:
        return pd.DataFrame(columns=TRADEOFF_COLUMNS), {}
    targets = targets or [0.85, 0.90, 0.93, 0.95, 0.96, 0.98, 0.99, 0.995, 0.999]
    out = []
    for p2 in targets:
        ss, fr = _portfolio(m3_df, [_s_equal_target(r, p2) for _, r in m3_df.iterrows()])
        out.append(("Equal fill-rate target", f"P2 = {p2:.1%}", ss, fr))
    top = out[-1][3]
    for weeks in (0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 26):
        ss, fr = _portfolio(m3_df, _s_time_supply(m3_df, weeks))
        out.append(("Equal time supply", f"{weeks:g} weeks", ss, fr))
        if fr >= top:
            break

    plan_ss, plan_fr = _portfolio(m3_df, list(m3_df["s"]))
    summary = {"plan_ss_egp": plan_ss, "plan_fill_rate": plan_fr, "weeks_needed": None, "weeks_ss_egp": None}
    lo, hi = 0.0, 1.0
    while _portfolio(m3_df, _s_time_supply(m3_df, hi))[1] < plan_fr and hi < 104:
        lo, hi = hi, hi * 2
    if _portfolio(m3_df, _s_time_supply(m3_df, hi))[1] >= plan_fr:
        while hi - lo > 0.01:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if _portfolio(m3_df, _s_time_supply(m3_df, mid))[1] >= plan_fr else (mid, hi)
        summary["weeks_needed"] = hi
        summary["weeks_ss_egp"] = _portfolio(m3_df, _s_time_supply(m3_df, hi))[0]
    return pd.DataFrame(out, columns=TRADEOFF_COLUMNS), summary
