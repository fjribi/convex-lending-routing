"""
Routing optimizer for DeFi lending venue allocation.

Implements the five allocation strategies from Section 9 of the paper:
  1. Cheapest rate (all to lowest pre-trade rate)
  2. Equal allocation (Q/N per venue)
  3. Congestion routing (minimize aggregate incremental potential)
  4. Private-cost routing (minimize sum of q_i * r_i(u_post))
  5. Refinancing (rebalance existing debt, net zero flow)

Three synthetic venues:
  A: kinked piecewise-linear (Aave/Compound style)
  B: calibrated log-barrier (n=1)
  C: calibrated second-order barrier (n=2)

All calibrated to r = 4% at u = 80%.

Usage:
    python routing_optimizer.py              # run all experiments, save outputs
    python routing_optimizer.py --figures     # also generate figures
"""

import argparse
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from scipy.optimize import brentq


# Maximum utilization for barrier curves (avoids singular boundary)
U_MAX = 1.0 - 1e-6


class InfeasibleBorrowError(ValueError):
    """Raised when the requested borrow Q exceeds available liquidity."""
    pass



# =====================================================================
# Rate curve definitions
# =====================================================================

@dataclass
class Venue:
    """A lending venue with rate curve, potential, and initial state."""
    name: str
    rate: Callable[[float], float]       # r(u)
    rate_deriv: Callable[[float], float]  # r'(u)
    potential: Callable[[float], float]   # Phi(u)
    S: float    # total supply
    B0: float   # initial debt

    def __post_init__(self):
        if not (np.isfinite(self.S) and np.isfinite(self.B0)):
            raise ValueError(f"Venue {self.name}: S and B0 must be finite, got S={self.S}, B0={self.B0}")
        if self.S <= 0:
            raise ValueError(f"Venue {self.name}: S must be positive, got {self.S}")
        if self.B0 < 0:
            raise ValueError(f"Venue {self.name}: B0 must be non-negative, got {self.B0}")
        if self.B0 >= self.S * U_MAX:
            raise ValueError(
                f"Venue {self.name}: initial u={self.B0/self.S:.4f} "
                f"exceeds U_MAX={U_MAX}")

    @property
    def u0(self) -> float:
        return self.B0 / self.S

    @property
    def A0(self) -> float:
        return self.S - self.B0

    @property
    def A0_safe(self) -> float:
        """Available liquidity with barrier safety margin."""
        return self.S * U_MAX - self.B0

    def C(self, B: float) -> float:
        """Aggregate potential C(B, S) = S * Phi(B/S)."""
        return self.S * self.potential(B / self.S)

    def r_at(self, B: float) -> float:
        """Rate at debt level B."""
        return self.rate(B / self.S)

    def g_at(self, B: float) -> float:
        """Capacity-relief value at debt level B."""
        u = B / self.S
        return u * self.rate(u) - self.potential(u)


def make_kinked(name: str, S: float, u0: float,
                r0: float = 0.0, u_star: float = 0.80,
                s1: float = 0.04, s2: float = 0.75) -> Venue:
    """Kinked piecewise-linear rate curve."""

    slope_lo = s1 / u_star
    slope_hi = s2 / (1 - u_star)

    def rate(u):
        if u <= u_star:
            return r0 + slope_lo * u
        else:
            return r0 + s1 + slope_hi * (u - u_star)

    def rate_deriv(u):
        return slope_lo if u <= u_star else slope_hi

    def potential(u):
        if u <= u_star:
            return r0 * u + 0.5 * slope_lo * u**2
        else:
            phi_star = r0 * u_star + 0.5 * slope_lo * u_star**2
            return (phi_star + (r0 + s1) * (u - u_star)
                    + 0.5 * slope_hi * (u - u_star)**2)

    return Venue(name=name, rate=rate, rate_deriv=rate_deriv,
                 potential=potential, S=S, B0=u0 * S)


def make_log_barrier(name: str, S: float, u0: float,
                     k1: float = 0.01, r0: float = 0.0) -> Venue:
    """Calibrated log-barrier (n=1) rate curve."""

    def rate(u):
        return r0 + k1 * ((1 - u)**(-1) - 1)

    def rate_deriv(u):
        return k1 * (1 - u)**(-2)

    def potential(u):
        return r0 * u + k1 * (-np.log(1 - u) - u)

    return Venue(name=name, rate=rate, rate_deriv=rate_deriv,
                 potential=potential, S=S, B0=u0 * S)


def make_barrier2(name: str, S: float, u0: float,
                  k2: float = 1/600, r0: float = 0.0) -> Venue:
    """Calibrated second-order barrier (n=2) rate curve."""

    def rate(u):
        return r0 + k2 * ((1 - u)**(-2) - 1)

    def rate_deriv(u):
        return 2 * k2 * (1 - u)**(-3)

    def potential(u):
        return r0 * u + k2 * (u**2 / (1 - u))

    return Venue(name=name, rate=rate, rate_deriv=rate_deriv,
                 potential=potential, S=S, B0=u0 * S)


# =====================================================================
# Input validation
# =====================================================================

def _validate_borrow(venues: list[Venue], Q: float) -> None:
    """Validate that the borrow Q is feasible given venue capacities."""
    if not venues:
        raise ValueError("No venues provided")
    if not np.isfinite(Q):
        raise ValueError(f"Q must be finite, got {Q}")
    if Q < 0:
        raise InfeasibleBorrowError(f"Q must be non-negative, got {Q}")
    total_available = sum(v.A0_safe for v in venues)
    if Q > total_available + 1e-10:
        raise InfeasibleBorrowError(
            f"Q={Q:.4f} exceeds total available liquidity "
            f"{total_available:.4f} across {len(venues)} venues")



# =====================================================================
# Dual bisection solvers
# =====================================================================

def _venue_q_for_rate(venue: Venue, lam: float) -> float:
    """Given target post-trade rate lam, return allocation q for this venue.

    Uses scalar root-finding on r(u) = lam. Returns q clipped to [0, A0_safe].
    """
    r_at_u0 = venue.rate(venue.u0)
    if lam <= r_at_u0:
        return 0.0
    r_at_max = venue.rate(U_MAX)
    if lam >= r_at_max:
        return venue.A0_safe
    u_target = brentq(lambda u: venue.rate(u) - lam, venue.u0, U_MAX,
                       xtol=1e-14, rtol=1e-14)
    return np.clip(venue.S * u_target - venue.B0, 0.0, venue.A0_safe)


def _distribute_in_box(lowers: np.ndarray, uppers: np.ndarray,
                       Q: float) -> np.ndarray:
    """A feasible split with sum(q) = Q and q_i in [lower_i, upper_i].

    Used for the Proposition 5 flat-degeneracy case, where the dual multiplier
    is non-unique and any feasible split within the flat is optimal. Assumes
    sum(lowers) <= Q <= sum(uppers); fills proportionally to per-venue room.
    """
    lowers = np.asarray(lowers, dtype=float)
    uppers = np.asarray(uppers, dtype=float)
    q = lowers.copy()
    remaining = Q - float(q.sum())
    if remaining > 0.0:
        room = uppers - q
        total_room = float(room.sum())
        if total_room > 0.0:
            q = q + room * (remaining / total_room)
    return np.clip(q, lowers, uppers)


def _bisect_or_distribute(Q, lam_lo, lam_hi, q_of_lam, lowers, uppers):
    """Solve sum_i q_of_lam(i, lam) = Q by bisection on the dual variable lam.

    Honors the Proposition 5 contract. When the total response is strictly
    increasing across the bracket (a genuine sign change), brentq is used
    exactly as before, so strictly-increasing curve families are unchanged.
    When the bracket is degenerate -- a flat (constant) marginal cost over the
    active range, or a single venue, giving no strict sign change -- the budget
    is distributed within the box [lowers, uppers] (the "split chosen within the
    flat"). InfeasibleBorrowError is raised only when Q lies outside
    [sum(lowers), sum(uppers)].
    """
    lo_sum = float(np.sum(lowers))
    hi_sum = float(np.sum(uppers))
    if Q < lo_sum - 1e-9 or Q > hi_sum + 1e-9:
        raise InfeasibleBorrowError(
            f"Q={Q:.6f} outside feasible budget [{lo_sum:.6f}, {hi_sum:.6f}]")
    n = len(lowers)

    def total(lam):
        return sum(q_of_lam(i, lam) for i in range(n))

    if lam_hi > lam_lo:
        f_lo = total(lam_lo) - Q
        f_hi = total(lam_hi) - Q
        if f_lo < 0.0 and f_hi > 0.0:
            lam_star = brentq(lambda l: total(l) - Q, lam_lo, lam_hi,
                              xtol=1e-14, rtol=1e-14)
            return np.array([q_of_lam(i, lam_star) for i in range(n)])
    # Degenerate bracket: distribute within the flat (Proposition 5).
    return _distribute_in_box(lowers, uppers, Q)


def _solve_congestion_dual(venues: list[Venue], Q: float) -> np.ndarray:
    """Solve congestion routing by bisecting on the equilibrium rate.

    The KKT condition for the congestion (Beckmann) problem requires
    equal post-trade rates across all active venues. The total allocation
    is monotone nondecreasing in the target rate, so bisection finds the
    multiplier; a flat rate makes it non-unique (split within the flat).
    """
    lam_lo = min(v.rate(v.u0) for v in venues)
    lam_hi = max(v.rate(U_MAX) for v in venues)
    lowers = [0.0 for _ in venues]
    uppers = [v.A0_safe for v in venues]
    return _bisect_or_distribute(
        Q, lam_lo, lam_hi,
        lambda i, lam: _venue_q_for_rate(venues[i], lam),
        lowers, uppers)


def _venue_mpc(venue: Venue, u: float) -> float:
    """Marginal private cost at utilization u: r(u) + (u - u0) * r'(u)."""
    return venue.rate(u) + (u - venue.u0) * venue.rate_deriv(u)


def _monotone_inverse(f, lo, hi, target, tol=1e-13, maxiter=200):
    """Find inf{x in [lo, hi] : f(x) >= target} for nondecreasing f.

    Unlike brentq, this handles jump discontinuities correctly: if f
    leaps over the target at a discontinuity point x_d, the method
    converges to x_d rather than raising a sign-change error.
    """
    for _ in range(maxiter):
        if hi - lo < tol:
            break
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _venue_q_for_mpc(venue: Venue, mu: float) -> float:
    """Given target marginal private cost mu, return allocation q.

    MPC(u) = r(u) + (u - u0)*r'(u) is nondecreasing for convex r.
    For piecewise-linear r (kinked curves), MPC has a jump discontinuity
    at the kink where r'(u) jumps.  A monotone generalized-inverse
    bisection handles both continuous and discontinuous cases.
    """
    mpc_at_u0 = _venue_mpc(venue, venue.u0)
    if mu <= mpc_at_u0:
        return 0.0
    mpc_at_max = _venue_mpc(venue, U_MAX)
    if mu >= mpc_at_max:
        return venue.A0_safe
    u_target = _monotone_inverse(_venue_mpc.__wrapped__
                                  if hasattr(_venue_mpc, '__wrapped__')
                                  else lambda u: _venue_mpc(venue, u),
                                  venue.u0, U_MAX, mu)
    return np.clip(venue.S * u_target - venue.B0, 0.0, venue.A0_safe)


def _solve_private_dual(venues: list[Venue], Q: float) -> np.ndarray:
    """Solve private-cost routing by bisecting on the equilibrium MPC.

    The KKT condition requires equal marginal private costs
    r_i + q_i*r'_i/S_i across active venues. The total allocation
    is monotone nondecreasing in the target MPC.
    """
    mu_lo = min(_venue_mpc(v, v.u0) for v in venues)
    mu_hi = max(_venue_mpc(v, U_MAX) for v in venues)
    lowers = [0.0 for _ in venues]
    uppers = [v.A0_safe for v in venues]
    return _bisect_or_distribute(
        Q, mu_lo, mu_hi,
        lambda i, mu: _venue_q_for_mpc(venues[i], mu),
        lowers, uppers)


def _solve_refinance_dual(venues: list[Venue],
                           old_debt: np.ndarray) -> np.ndarray:
    """Solve refinancing by bisecting on the equilibrium rate.

    Same as congestion but with Q=0 and venue-specific lower bounds
    (can repay up to old_debt[i]).
    """
    u_lo = np.array([(v.B0 - old_debt[i]) / v.S
                      for i, v in enumerate(venues)])

    def venue_q_refi(venue, idx, lam):
        r_at_lo = venue.rate(u_lo[idx])
        if lam <= r_at_lo:
            return -old_debt[idx]
        r_at_hi = venue.rate(U_MAX)
        if lam >= r_at_hi:
            return venue.A0_safe
        u_target = brentq(lambda u: venue.rate(u) - lam,
                           u_lo[idx], U_MAX, xtol=1e-14, rtol=1e-14)
        lo_bound = -old_debt[idx]
        hi_bound = venue.A0_safe
        return np.clip(venue.S * u_target - venue.B0, lo_bound, hi_bound)

    lam_lo = min(v.rate(u_lo[i]) for i, v in enumerate(venues))
    lam_hi = max(v.rate(U_MAX) for v in venues)

    def total_q(lam):
        return sum(venue_q_refi(v, i, lam) for i, v in enumerate(venues))

    lam_star = brentq(lambda l: total_q(l) - 0.0, lam_lo, lam_hi,
                       xtol=1e-14, rtol=1e-14)
    return np.array([venue_q_refi(v, i, lam_star)
                     for i, v in enumerate(venues)])


# =====================================================================
# Allocation strategies
# =====================================================================

@dataclass
class AllocationResult:
    """Result of an allocation strategy."""
    strategy: str
    q: np.ndarray            # allocation per venue
    u_post: np.ndarray       # post-trade utilization
    r_post: np.ndarray       # post-trade rates
    congestion_cost: float   # sum of C(B0+q) - C(B0)
    private_cost: float      # sum of q_i * r_i(u_post)
    g_post: np.ndarray       # post-trade capacity-relief values


def allocate_cheapest(venues: list[Venue], Q: float) -> AllocationResult:
    """Allocate everything to the venue with the lowest pre-trade rate."""
    _validate_borrow(venues, Q)
    N = len(venues)
    rates = np.array([v.rate(v.u0) for v in venues])
    q = np.zeros(N)
    order = np.argsort(rates)
    remaining = Q
    for j in order:
        alloc = min(remaining, venues[j].A0_safe)
        q[j] = alloc
        remaining -= alloc
        if remaining < 1e-12:
            break
    return _make_result("Cheapest rate", venues, q, Q)


def allocate_equal(venues: list[Venue], Q: float) -> AllocationResult:
    """Split Q equally across venues, respecting capacity."""
    _validate_borrow(venues, Q)
    N = len(venues)
    q = np.zeros(N)
    per_venue = Q / N
    overflow = 0.0
    for i, v in enumerate(venues):
        alloc = min(per_venue, v.A0_safe)
        q[i] = alloc
        overflow += per_venue - alloc
    # Distribute overflow to venues with remaining capacity
    if overflow > 1e-12:
        for i, v in enumerate(venues):
            space = v.A0_safe - q[i]
            alloc = min(overflow, space)
            q[i] += alloc
            overflow -= alloc
            if overflow < 1e-12:
                break
    return _make_result("Equal split", venues, q, Q)


def allocate_congestion(venues: list[Venue], Q: float) -> AllocationResult:
    """Minimize aggregate incremental potential (Beckmann-Wardrop).

    Uses dual bisection on the equilibrium rate.
    """
    _validate_borrow(venues, Q)
    q = _solve_congestion_dual(venues, Q)
    return _make_result("Congestion", venues, q, Q)


def allocate_private(venues: list[Venue], Q: float) -> AllocationResult:
    """Minimize total private cost: sum of q_i * r_i(u_post).

    Uses dual bisection on the equilibrium marginal private cost
    with monotone generalized-inverse handling at kink discontinuities.
    """
    _validate_borrow(venues, Q)
    q = _solve_private_dual(venues, Q)
    return _make_result("Private cost", venues, q, Q)


def allocate_refinance(venues: list[Venue], old_debt: np.ndarray) -> AllocationResult:
    """Refinance existing debt to minimize aggregate potential (net zero flow).

    Uses dual bisection on the equilibrium rate.
    """
    N = len(venues)
    if len(old_debt) != N:
        raise ValueError(f"old_debt length {len(old_debt)} != {N} venues")
    for i, v in enumerate(venues):
        if old_debt[i] < 0 or old_debt[i] > v.B0 + 1e-10:
            raise ValueError(
                f"old_debt[{i}]={old_debt[i]:.4f} not in [0, B0={v.B0:.4f}]")
    q = _solve_refinance_dual(venues, old_debt)
    return _make_result("Refinance", venues, q, 0.0)



def _verify_allocation(q: np.ndarray, venues: list[Venue],
                       strategy: str, expected_total: float) -> None:
    """Lightweight post-solution sanity checks."""
    if not np.all(np.isfinite(q)):
        raise RuntimeError(f"{strategy}: non-finite allocation {q}")
    actual_total = float(np.sum(q))
    tol = 1e-8 * max(1.0, abs(expected_total))
    if abs(actual_total - expected_total) > tol:
        raise RuntimeError(
            f"{strategy}: conservation violated, "
            f"sum(q)={actual_total:.10e} != expected {expected_total:.10e}, "
            f"error={abs(actual_total - expected_total):.2e}")
    for i, v in enumerate(venues):
        if q[i] < -v.B0 - 1e-8:
            raise RuntimeError(
                f"{strategy}: q[{i}]={q[i]:.6f} below floor -{v.B0:.6f}")
        if q[i] > v.A0_safe + 1e-8:
            raise RuntimeError(
                f"{strategy}: q[{i}]={q[i]:.6f} above capacity {v.A0_safe:.6f}")
        u_post = (v.B0 + q[i]) / v.S
        if u_post > U_MAX + 1e-8 or u_post < -1e-8:
            raise RuntimeError(
                f"{strategy}: venue {i} post-trade u={u_post:.6f} out of range")


def _make_result(strategy: str, venues: list[Venue],
                 q: np.ndarray, expected_total: float) -> AllocationResult:
    """Compute derived quantities from allocation vector."""
    _verify_allocation(q, venues, strategy, expected_total)
    N = len(venues)
    u_post = np.array([(v.B0 + q[i]) / v.S for i, v in enumerate(venues)])
    r_post = np.array([v.rate(u_post[i]) for i, v in enumerate(venues)])
    cong = sum(v.C(v.B0 + q[i]) - v.C(v.B0) for i, v in enumerate(venues))
    priv = sum(q[i] * r_post[i] for i in range(N))
    g_post = np.array([v.g_at(v.B0 + q[i]) for i, v in enumerate(venues)])
    return AllocationResult(strategy=strategy, q=q, u_post=u_post,
                            r_post=r_post, congestion_cost=cong,
                            private_cost=priv, g_post=g_post)


# =====================================================================
# Experiments
# =====================================================================

def run_scenario(venues: list[Venue], Q: float,
                 old_debt: np.ndarray | None = None,
                 label: str = "") -> list[AllocationResult]:
    """Run all 5 strategies for a given scenario."""
    results = [
        allocate_cheapest(venues, Q),
        allocate_equal(venues, Q),
        allocate_congestion(venues, Q),
        allocate_private(venues, Q),
    ]
    if old_debt is not None:
        results.append(allocate_refinance(venues, old_debt))
    return results


def format_table(venues: list[Venue], results: list[AllocationResult],
                 Q: float, scenario_label: str) -> str:
    """Format results as a markdown table."""
    N = len(venues)
    vnames = [v.name for v in venues]
    lines = [f"\n### {scenario_label} (Q = {Q:.0f})\n"]

    # Pre-trade state
    lines.append("**Pre-trade state:**\n")
    lines.append("| Venue | u_0 | r(u_0) | g(u_0) |")
    lines.append("|:------|:---:|:------:|:------:|")
    for v in venues:
        lines.append(f"| {v.name} | {v.u0:.0%} | {v.rate(v.u0):.2%} "
                      f"| {v.g_at(v.B0):.4f} |")

    # Allocation results
    lines.append("\n**Allocations and post-trade state:**\n")
    header = "| Strategy |"
    for vn in vnames:
        header += f" q_{vn} | u_{vn} | r_{vn} |"
    header += " Cong. cost | Private cost |"
    lines.append(header)

    sep = "|:---------|"
    for _ in vnames:
        sep += ":---:|:---:|:---:|"
    sep += ":---:|:---:|"
    lines.append(sep)

    for res in results:
        row = f"| {res.strategy:14s} |"
        for i in range(N):
            row += (f" {res.q[i]:6.2f} | {res.u_post[i]:.1%} "
                    f"| {res.r_post[i]:.2%} |")
        row += f" {res.congestion_cost:.6f} | {res.private_cost:.6f} |"
        lines.append(row)

    return "\n".join(lines)


def run_q_sweep(venues: list[Venue], Q_values: np.ndarray,
                scenario_label: str) -> dict:
    """Sweep over Q values, return structured data for plotting."""
    data = {"Q": Q_values, "strategies": {}}
    strategy_names = ["Cheapest rate", "Equal split", "Congestion",
                      "Private cost"]

    for sname in strategy_names:
        data["strategies"][sname] = {
            "congestion_cost": [], "private_cost": [],
            "q": [], "u_post": [], "r_post": []
        }

    for Q in Q_values:
        results = run_scenario(venues, Q)
        for res in results:
            d = data["strategies"][res.strategy]
            d["congestion_cost"].append(res.congestion_cost)
            d["private_cost"].append(res.private_cost)
            d["q"].append(res.q.copy())
            d["u_post"].append(res.u_post.copy())
            d["r_post"].append(res.r_post.copy())

    # Convert lists to arrays
    for sname in strategy_names:
        for key in ["congestion_cost", "private_cost"]:
            data["strategies"][sname][key] = np.array(
                data["strategies"][sname][key])

    return data


# =====================================================================
# Figure generation
# =====================================================================

# Resolve project root from script location
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent
_FIGURES_DIR = _PROJECT_DIR / "figures"


def generate_figures(sweep_data: dict, venues: list[Venue],
                     output_dir: Path | str | None = None,
                     suffix: str = ""):
    """Generate figures for Section 9."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir) if output_dir else _FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)

    Q_vals = sweep_data["Q"]
    strats = sweep_data["strategies"]

    tag = suffix  # e.g. "b" for stress variant

    # --- Figure 1: Cost comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for sname, style in [("Cheapest rate", "s--"),
                          ("Equal split", "^--"),
                          ("Congestion", "o-"),
                          ("Private cost", "D-")]:
        ax.plot(Q_vals, strats[sname]["congestion_cost"],
                style, label=sname, markersize=5)
    ax.set_xlabel("Total borrow Q")
    ax.set_ylabel("Congestion cost  $\\sum [C_i(B_i^0+q_i) - C_i(B_i^0)]$")
    ax.set_title("Aggregate incremental potential")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for sname, style in [("Cheapest rate", "s--"),
                          ("Equal split", "^--"),
                          ("Congestion", "o-"),
                          ("Private cost", "D-")]:
        ax.plot(Q_vals, strats[sname]["private_cost"],
                style, label=sname, markersize=5)
    ax.set_xlabel("Total borrow Q")
    ax.set_ylabel("Private cost  $\\sum q_i \\, r_i(u_i^{\\mathrm{post}})$")
    ax.set_title("Borrower rate cost")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f"fig7{tag}_routing_cost_stress.png" if tag else "fig7_routing_cost.png"
    fig.savefig(out / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out / fname}")

    # --- Figure 2: Congestion-private gap ---
    fig, ax = plt.subplots(figsize=(7, 4.5))

    gap = (strats["Private cost"]["congestion_cost"]
           - strats["Congestion"]["congestion_cost"])
    gap_pct = np.where(
        strats["Congestion"]["congestion_cost"] > 1e-15,
        gap / strats["Congestion"]["congestion_cost"] * 100,
        0.0
    )
    ax.plot(Q_vals, gap_pct, "ko-", markersize=5)
    ax.set_xlabel("Total borrow Q")
    ax.set_ylabel("Congestion cost excess of private routing (%)")
    ax.set_title("Congestion-cost gap: private vs congestion routing")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f"fig8{tag}_routing_gap_stress.png" if tag else "fig8_routing_gap.png"
    fig.savefig(out / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out / fname}")

    # --- Figure 3: Post-trade utilizations for Q=20 ---
    idx = np.argmin(np.abs(Q_vals - 20))
    Q_ref = Q_vals[idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    vnames = [v.name for v in venues]
    x = np.arange(len(vnames))
    width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    strategy_names = ["Cheapest rate", "Equal split", "Congestion",
                      "Private cost"]
    colors = ["#d62728", "#9467bd", "#2ca02c", "#1f77b4"]

    for j, (sname, color) in enumerate(zip(strategy_names, colors)):
        u_posts = strats[sname]["u_post"][idx]
        ax.bar(x + offsets[j], u_posts * 100, width,
               label=sname, color=color, alpha=0.85)

    # Pre-trade utilizations
    u_pre = np.array([v.u0 for v in venues])
    for i in range(len(venues)):
        ax.axhline(y=u_pre[i] * 100, xmin=(i - 0.4) / len(venues),
                    xmax=(i + 0.4) / len(venues),
                    color="gray", linestyle="--", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(vnames)
    ax.set_ylabel("Post-trade utilization (%)")
    ax.set_title(f"Post-routing utilization profiles (Q = {Q_ref:.0f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fname = f"fig9{tag}_utilization_profiles_stress.png" if tag else "fig9_utilization_profiles.png"
    fig.savefig(out / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out / fname}")


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Routing optimizer experiments")
    parser.add_argument("--figures", action="store_true",
                        help="Generate figures")
    args = parser.parse_args()

    S = 100.0  # common supply per venue

    print("=" * 70)
    print("DeFi Lending Routing Optimizer - Numerical Experiments")
    print("=" * 70)

    # -----------------------------------------------------------------
    # Scenario 1: Moderate utilization spread
    # -----------------------------------------------------------------
    print("\n--- Scenario 1: Moderate spread (u = 70%, 50%, 30%) ---")
    venues_1 = [
        make_kinked("A (kink)", S, u0=0.70),
        make_log_barrier("B (log)", S, u0=0.50),
        make_barrier2("C (n=2)", S, u0=0.30),
    ]

    for Q in [5, 10, 20, 30]:
        results = run_scenario(venues_1, Q)
        table = format_table(venues_1, results, Q,
                             "Scenario 1: moderate spread")
        print(table)

    # -----------------------------------------------------------------
    # Scenario 2: High utilization (stress)
    # -----------------------------------------------------------------
    print("\n--- Scenario 2: High stress (u = 85%, 85%, 85%) ---")
    venues_2 = [
        make_kinked("A (kink)", S, u0=0.85),
        make_log_barrier("B (log)", S, u0=0.85),
        make_barrier2("C (n=2)", S, u0=0.85),
    ]

    for Q in [2, 5, 10]:
        results = run_scenario(venues_2, Q)
        table = format_table(venues_2, results, Q,
                             "Scenario 2: high stress")
        print(table)

    # -----------------------------------------------------------------
    # Scenario 3: Near-kink (u = 78%, 78%, 78%)
    # -----------------------------------------------------------------
    print("\n--- Scenario 3: Near kink (u = 78%, 78%, 78%) ---")
    venues_3 = [
        make_kinked("A (kink)", S, u0=0.78),
        make_log_barrier("B (log)", S, u0=0.78),
        make_barrier2("C (n=2)", S, u0=0.78),
    ]

    for Q in [2, 5, 10]:
        results = run_scenario(venues_3, Q)
        table = format_table(venues_3, results, Q,
                             "Scenario 3: near kink")
        print(table)

    # -----------------------------------------------------------------
    # Refinancing scenario
    # -----------------------------------------------------------------
    print("\n--- Scenario 4: Refinancing from stress ---")
    venues_4 = [
        make_kinked("A (kink)", S, u0=0.90),
        make_log_barrier("B (log)", S, u0=0.50),
        make_barrier2("C (n=2)", S, u0=0.50),
    ]
    # Borrower has old_debt at each venue
    old_debt = np.array([10.0, 5.0, 5.0])
    results = run_scenario(venues_4, Q=0, old_debt=old_debt,
                           label="Refinancing")
    # Only print refinancing result
    refi = results[-1]
    print(f"\nRefinancing result (net zero flow):")
    for i, v in enumerate(venues_4):
        print(f"  {v.name}: q = {refi.q[i]:+.4f}, "
              f"u: {v.u0:.0%} -> {refi.u_post[i]:.1%}, "
              f"r: {v.rate(v.u0):.2%} -> {refi.r_post[i]:.2%}")
    print(f"  Congestion cost change: {refi.congestion_cost:.6f}")

    # -----------------------------------------------------------------
    # Q sweep for figures
    # -----------------------------------------------------------------
    if args.figures:
        print("\n--- Generating figures ---")
        Q_sweep = np.array([1, 2, 3, 5, 7, 10, 12, 15, 20, 25, 30])
        # Moderate spread
        sweep_data = run_q_sweep(venues_1, Q_sweep, "Moderate spread")
        generate_figures(sweep_data, venues_1)

        # Stress
        Q_sweep_stress = np.array([1, 2, 3, 5, 7, 10])
        sweep_stress = run_q_sweep(venues_2, Q_sweep_stress, "High stress")
        generate_figures(sweep_stress, venues_2, suffix="b")

    print("\nDone.")


if __name__ == "__main__":
    main()