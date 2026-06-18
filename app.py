"""
Lending Rate Curve & Routing Explorer
=======================================
Interactive companion to *Designing DeFi Lending Rate Curves from
Scarcity Potentials*.

View 1 — Curve comparison, state-space geometry, dual space, scenario panel.
View 2 — Multi-venue routing optimizer (dual bisection solver).
View 3 — Stress diagnostic: the dual coordinate g = Phi*(r).

A sidebar radio switches views; sidebar controls swap dynamically.

Author: F. Jribi | June 2026
"""

import math
import sys
from pathlib import Path

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Import the solver and diagnostic modules. They live next to this app, so the
# demo runs standalone. If a sibling ../scripts directory happens to be present
# (e.g. when the demo is run from within a larger source tree), prefer those
# copies so development never runs against a stale local copy.
_HERE = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent / "scripts"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))      # modules next to this app (standalone)
if _SCRIPTS.is_dir():
    sys.path.insert(0, str(_SCRIPTS))   # prefer a sibling scripts/ dir if present

import routing_optimizer as ro
import g_diagnostic as gd  # single source for the diagnostic vector (compute_diagnostics)

st.set_page_config(
    page_title="Lending Rate Curve & Routing Explorer",
    page_icon="\U0001f4d0",
    layout="wide",
)

# ---------------------------------------------------------------------------
# View selector (sidebar top)
# ---------------------------------------------------------------------------
view = st.sidebar.radio(
    "View",
    ["\U0001f4c8 Curve Explorer", "\U0001f6e3\ufe0f Routing Optimizer",
     "\U0001f52c Stress Diagnostic"],
    index=0,
    key="view_selector",
)

with st.sidebar.expander("About this demo"):
    st.markdown(
        "This demo implements the preprint *Designing DeFi Lending Rate Curves "
        "from Scarcity Potentials* (F. Jribi, 2026).\n\n"
        "- **Paper:** [ResearchGate]"
        "(https://www.researchgate.net/publication/"
        "407151066_Designing_DeFi_Lending_Rate_Curves_from_Scarcity_Potentials)\n"
        "- **DOI:** _Zenodo / SSRN — to be added_\n"
        "- **Source:** [convex-lending-routing]"
        "(https://github.com/fjribi/convex-lending-routing)\n\n"
        "Diagnostics reproduce the paper's Table 4; g is a diagnostic for "
        "comparing curves, not a cash, yield, or welfare quantity."
    )

st.sidebar.markdown("---")


# ===================================================================
# SHARED: plotting helpers
# ===================================================================
COLORS = {"aave": "#2962FF", "log": "#D50000", "definer": "#00C853"}
STYLES = {"aave": "-", "log": "--", "definer": "-."}

VENUE_COLORS = ["#2962FF", "#D50000", "#00C853"]
VENUE_STYLES = ["-", "--", "-."]


def style_ax(ax, ylabel, title, ylim_top=None, u_star_line=None):
    ax.set_xlabel("Utilization (%)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, pad=4)
    ax.legend(fontsize=7.5, handlelength=1.5)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.set_xlim(0, 100)
    if ylim_top is not None:
        ax.set_ylim(bottom=0, top=ylim_top)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    if u_star_line is not None:
        ax.axvline(
            u_star_line * 100, color=COLORS["aave"], linestyle=":", alpha=0.3
        )


def _clamp_session_key(key: str, lo: float, hi: float) -> None:
    """Clamp a stale session-state widget value into [lo, hi].

    Prevents StreamlitValueAboveMaxError when a dependent bound shrinks
    after the user changed an upstream input.
    """
    if key in st.session_state:
        val = st.session_state[key]
        st.session_state[key] = max(lo, min(val, hi))


def post_trade_utilization_pct(results, n_venues):
    """Post-trade utilization (%) per (strategy, venue) for the bar chart.

    Single source of truth shared with the allocation table: it reads each
    ``AllocationResult.u_post`` verbatim (the same array the table formats) and
    never re-derives utilization from a venue's rate curve. Re-inverting a rate
    through a kinked curve can land on the wrong branch, so the chart must reuse
    these stored values directly. Returns {strategy: [u%_venue0, ...]}.
    """
    return {
        res.strategy: [float(res.u_post[i]) * 100.0 for i in range(n_venues)]
        for res in results
    }


# ===================================================================
# SHARED: model definitions (vectorized, for curve explorer)
# ===================================================================
def aave_rate(u, r0, u_star, s1, s2):
    return np.where(
        u <= u_star,
        r0 + (u / u_star) * s1,
        r0 + s1 + ((u - u_star) / (1 - u_star)) * s2,
    )


def aave_potential(u, r0, u_star, s1, s2):
    below = r0 * u + s1 * u**2 / (2 * u_star)
    cost_star = r0 * u_star + s1 * u_star / 2
    du = np.where(u > u_star, u - u_star, 0.0)
    above = cost_star + (r0 + s1) * du + s2 * du**2 / (2 * (1 - u_star))
    return np.where(u <= u_star, below, above)


def log_barrier_rate(u, r0, a, b):
    return r0 + a * u + b * u / (1 - u)


def log_barrier_potential(u, r0, a, b):
    return r0 * u + a * u**2 / 2 + b * (-np.log(1 - u) - u)


def barrier2_rate(u, r0, k):
    return r0 + k * ((1 - u) ** (-2) - 1)


def barrier2_potential(u, r0, k):
    return r0 * u + k * (u**2 / (1 - u))


# --- Stress Diagnostic helpers (curve construction only; diagnostics come
#     from g_diagnostic.compute_diagnostics, the single source of truth) ------
def make_barrier_n(name, S, u0, n, r0, r_ref, u_ref):
    """Calibrated barrier of singularity order n (read as risk-aversion gamma):
    the curve passes through (u_ref, r_ref). Reduces to make_log_barrier at n=1
    and make_barrier2 at n=2; returns a routing_optimizer Venue so that
    g_diagnostic.compute_diagnostics can read its r, r', Phi."""
    k_n = (r_ref - r0) / ((1 - u_ref) ** (-n) - 1)

    def _rate(u):
        return r0 + k_n * ((1 - u) ** (-n) - 1)

    def _rate_deriv(u):
        return k_n * n * (1 - u) ** (-n - 1)

    def _potential(u):
        if abs(n - 1.0) < 1e-9:
            phi_pure = -np.log(1 - u)
        else:
            phi_pure = ((1 - u) ** (1 - n) - 1) / (n - 1)
        return r0 * u + k_n * (phi_pure - u)

    venue = ro.Venue(name=name, rate=_rate, rate_deriv=_rate_deriv,
                     potential=_potential, S=S, B0=u0 * S)
    return venue, k_n


# Illustrative kinked protocol presets (static config, no chain calls; values
# are documented-style and approximate, for shape comparison only).
DIAG_KINKED_PRESETS = {
    "Paper venue A (u*=80, s1=4, s2=75)": {"u_star": 80.0, "s1": 4.0, "s2": 75.0},
    "Aave V3 stablecoin (illustrative)": {"u_star": 90.0, "s1": 4.0, "s2": 60.0},
    "Aave V3 volatile (illustrative)": {"u_star": 45.0, "s1": 7.0, "s2": 300.0},
    "Compound USDC (illustrative)": {"u_star": 80.0, "s1": 4.0, "s2": 109.0},
    "Morpho adaptive-style (illustrative)": {"u_star": 90.0, "s1": 3.0, "s2": 100.0},
    "Custom": None,
}


def _diag_lr(left, right, pct=False):
    """Format an r'/S*g' (left, right) pair: one value off a kink, both at it."""
    if abs(right - left) > 1e-3 * max(1.0, abs(left), abs(right)):
        return (f"{left*100:.2f}% / {right*100:.2f}%" if pct
                else f"{left:.2f} / {right:.2f}")
    return f"{left*100:.2f}%" if pct else f"{left:.2f}"


# ===================================================================
# VIEW 1 — CURVE EXPLORER
# ===================================================================
if "Curve Explorer" in view:
    st.title("Lending Rate Curve Design Explorer")
    st.markdown(
        "Compare lending rate curve families through a **convex-potential "
        "lens**. Each rate curve is the derivative of an integrated potential "
        "$\\Phi(u) = \\int_0^u r(v)\\, dv$. "
        "Adjust parameters in the sidebar to see how rate sensitivity, "
        "supplier yield, and stress behavior change across designs."
    )

    with st.expander("The math"):
        st.markdown(
            r"**State.** Outstanding debt $B$, total capital $S$, "
            r"utilization $u = B/S$."
        )
        st.markdown(
            r"**Potential.** Integrating the borrow rate gives a scalar "
            r"potential"
        )
        st.latex(r"\Phi(u) = \int_0^u r(v)\,dv, \qquad C(B,S) = S\,\Phi(B/S).")
        st.markdown(
            r"$C$ is the *integrated rate potential* — an energy / accounting "
            r"object, **not** cash, reserves, or welfare."
        )
        st.markdown(
            r"**Marginal rate.** The rate is the marginal price of debt,"
        )
        st.latex(r"r(u) = \Phi'(u) = \frac{\partial C}{\partial B}.")
        st.markdown(r"**Supply-side derivative.**")
        st.latex(r"\frac{\partial C}{\partial S} = \Phi(u) - u\,r(u) = -g,")
        st.markdown(r"so degree-1 homogeneity (Euler) reads")
        st.latex(
            r"C = B\,\frac{\partial C}{\partial B} "
            r"+ S\,\frac{\partial C}{\partial S} = B\,r - S\,g."
        )
        st.markdown(
            r"**Forward stiffness.** $\Phi''(u) = r'(u)$ sets how fast the "
            r"rate reprices. Its *stock* effect — the only **cash** quantity "
            r"here — is"
        )
        st.latex(r"S\,g'(u) = B\,r'(u).")
        st.markdown(r"**Dual coordinate.** The capacity-relief value")
        st.latex(r"g = u\,r(u) - \Phi(u) = \Phi^*(r)")
        st.markdown(
            r"is the convex conjugate (complementary energy) of $\Phi$. It is "
            r"a **comparative diagnostic** — never cash, yield, or welfare; "
            r"the cash content is its derivative $S\,g' = B\,r'$. Split it as"
        )
        st.latex(
            r"g_{\mathrm{lin}} = \tfrac12\,u\,(r - r_0), \qquad "
            r"g_{\mathrm{curv}} = g - g_{\mathrm{lin}},"
        )
        st.markdown(
            r"isolating the convexity residual $g_{\mathrm{curv}}$ that "
            r"separates curves pricing identically at a point."
        )
        st.markdown(
            r"**Designing by potential.** Because $r = \Phi'$, choosing a "
            r"convex potential $\Phi$ *is* choosing a rate curve — a "
            r"consequence of the representation, not a separate construction. "
            r"For the barrier family $r(u) = k_n\,[(1-u)^{-n} - 1]$, the "
            r"singularity order $n$ coincides with a CRRA-style curvature "
            r"parameter $\gamma$ ($n = \gamma$), with $n = 1$ the log barrier. "
            r"This $n = \gamma$ link is an **interpretive device and a "
            r"functional-form correspondence, not a microfoundation**."
        )

    # --- Sidebar: curve parameters ---
    st.sidebar.header("Kinked utilization curve")

    KINKED_PRESETS = {
        "80% kink (stablecoin-style)": {
            "r0": 0.0, "u_star": 80.0, "s1": 4.0, "s2": 75.0,
        },
        "90% kink (volatile-style)": {
            "r0": 0.0, "u_star": 90.0, "s1": 4.0, "s2": 80.0,
        },
        "Conservative": {"r0": 0.0, "u_star": 80.0, "s1": 3.0, "s2": 40.0},
        "Aggressive": {"r0": 0.0, "u_star": 75.0, "s1": 5.0, "s2": 120.0},
        "Custom": None,
    }
    _KINKED_SHORT = {
        "80% kink (stablecoin-style)": "80% kink",
        "90% kink (volatile-style)": "90% kink",
        "Conservative": "conservative",
        "Aggressive": "aggressive",
        "Custom": "custom",
    }

    kinked_preset = st.sidebar.selectbox(
        "Preset", list(KINKED_PRESETS.keys()), key="ck_preset"
    )

    if KINKED_PRESETS[kinked_preset] is not None:
        _kp = KINKED_PRESETS[kinked_preset]
        r0_aave = _kp["r0"] / 100
        u_star = _kp["u_star"] / 100
        s1 = _kp["s1"] / 100
        s2 = _kp["s2"] / 100
        st.sidebar.caption(
            f"r\u2080 = {_kp['r0']:.1f}%    u* = {_kp['u_star']:.0f}%    "
            f"s\u2081 = {_kp['s1']:.1f}%    s\u2082 = {_kp['s2']:.0f}%"
        )
    else:
        r0_aave = st.sidebar.slider(
            "Base rate r\u2080 (%)", 0.0, 5.0, 0.0, step=0.5, key="r0a"
        ) / 100
        u_star = st.sidebar.slider(
            "Optimal utilization u* (%)", 50.0, 95.0, 80.0, step=1.0,
            key="ck_ustar",
        ) / 100
        s1 = st.sidebar.slider(
            "Slope\u2081 below kink (%)", 1.0, 20.0, 4.0, step=0.5,
            key="ck_s1",
        ) / 100
        s2 = st.sidebar.slider(
            "Slope\u2082 above kink (%)", 20.0, 300.0, 75.0, step=5.0,
            key="ck_s2",
        ) / 100

    st.sidebar.caption(
        "Presets are illustrative and intended to compare curve shapes, "
        "not to reproduce live governance parameters."
    )

    _kinked_label = f"Kinked ({_KINKED_SHORT[kinked_preset]})"
    LABELS = {
        "aave": _kinked_label,
        "log": "Log-barrier",
        "definer": "Second-order barrier",
    }

    st.sidebar.markdown("---")
    st.sidebar.header("Log-utility barrier")
    r0_log = st.sidebar.slider(
        "Base rate r\u2080 (%)", 0.0, 5.0, 0.0, step=0.5, key="r0l"
    ) / 100
    a_param = st.sidebar.slider(
        "Linear slope a (%)", 0.0, 10.0, 2.0, step=0.5, key="ck_a"
    ) / 100
    b_param = st.sidebar.slider(
        "Barrier strength b (%)", 0.5, 20.0, 1.0, step=0.5, key="ck_b"
    ) / 100

    st.sidebar.markdown("---")
    st.sidebar.header("Second-order barrier")
    st.sidebar.caption(
        "Higher-order barrier with $(1-u)^{-2}$ singularity. "
        "Tail order n reads as a CRRA-style liquidity risk-aversion γ "
        "(n = γ) — an interpretive correspondence, not a microfoundation."
    )
    r0_def = st.sidebar.slider(
        "Additive rate offset m (%)", 0.0, 5.0, 0.0, step=0.5, key="r0d"
    ) / 100
    k_param = st.sidebar.slider(
        "Barrier constant k (%)", 0.1, 10.0, 0.17, step=0.01, key="ck_k"
    ) / 100

    st.sidebar.markdown("---")
    st.sidebar.header("Common")
    reserve_factor = st.sidebar.slider(
        "Reserve factor \u03c6 (%)", 0.0, 30.0, 10.0, step=1.0,
        key="ck_phi",
    ) / 100

    # --- Utilization grid ---
    u = np.linspace(0.001, 0.999, 2000)

    # --- Compute curves ---
    rb_aave = aave_rate(u, r0_aave, u_star, s1, s2)
    rb_log = log_barrier_rate(u, r0_log, a_param, b_param)
    rb_def = barrier2_rate(u, r0_def, k_param)

    phi_aave = aave_potential(u, r0_aave, u_star, s1, s2)
    phi_log = log_barrier_potential(u, r0_log, a_param, b_param)
    phi_def = barrier2_potential(u, r0_def, k_param)

    rs_aave = u * rb_aave * (1 - reserve_factor)
    rs_log = u * rb_log * (1 - reserve_factor)
    rs_def = u * rb_def * (1 - reserve_factor)

    du_grid = u[1] - u[0]
    sens_aave = np.gradient(rb_aave, du_grid)
    sens_log = np.gradient(rb_log, du_grid)
    sens_def = np.gradient(rb_def, du_grid)

    def plot_three(ax, y_aave, y_log, y_def, scale=100):
        for key, y in [("aave", y_aave), ("log", y_log), ("definer", y_def)]:
            ax.plot(
                u * 100, y * scale, STYLES[key],
                color=COLORS[key], linewidth=1.5, label=LABELS[key],
            )

    # --- Charts: 2x2 grid ---
    st.subheader("Rate Curves and Diagnostics")
    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(5.2, 3.2))
        plot_three(ax1, rb_aave, rb_log, rb_def)
        rate_max = min(
            max(rb_aave.max(), np.percentile(rb_log, 99),
                np.percentile(rb_def, 99)) * 100 * 1.2, 200,
        )
        style_ax(
            ax1, "Borrow rate (%)", "Borrow Rate  r(u)",
            ylim_top=rate_max, u_star_line=u_star,
        )
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(5.2, 3.2))
        plot_three(ax2, phi_aave, phi_log, phi_def)
        phi_max = min(
            max(phi_aave.max(), np.percentile(phi_log, 98),
                np.percentile(phi_def, 98)) * 100 * 1.2, 200,
        )
        style_ax(
            ax2, "Integrated potential \u03a6(u) (%)",
            "Rate Potential  \u03a6(u) = \u222br(v)dv",
            ylim_top=max(phi_max, 1), u_star_line=u_star,
        )
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    col3, col4 = st.columns(2)

    with col3:
        fig3, ax3 = plt.subplots(figsize=(5.2, 3.2))
        plot_three(ax3, rs_aave, rs_log, rs_def)
        rs_max = min(
            max(rs_aave.max(), np.percentile(rs_log, 99),
                np.percentile(rs_def, 99)) * 100 * 1.2, 100,
        )
        style_ax(
            ax3, "Supply APY (%)",
            "Supplier Yield  r_s = u \u00b7 r \u00b7 (1 \u2212 \u03c6)",
            ylim_top=rs_max, u_star_line=u_star,
        )
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with col4:
        fig4, ax4 = plt.subplots(figsize=(5.2, 3.2))
        plot_three(ax4, sens_aave, sens_log, sens_def, scale=1)
        g_max = max(
            np.percentile(sens_aave, 99),
            np.percentile(sens_log, 95),
            np.percentile(sens_def, 95),
        ) * 1.5
        style_ax(
            ax4, "r'(u)", "Forward stiffness  r'(u)",
            ylim_top=max(g_max, 0.01), u_star_line=u_star,
        )
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.caption(
        "Forward stiffness r'(u) (= rate sensitivity dr/du) is the driver of "
        "repricing: the stock effect of a marginal utilization move is "
        "S·g' = B·r'. Supplier yield r_s = u·r·(1−φ) "
        "is a separate **cash** quantity, distinct from the non-cash dual "
        "coordinate g."
    )

    # --- State-space geometry: the integrated potential C(B,S) ---
    st.markdown("---")
    if st.checkbox("Show state-space geometry", value=True, key="show_ssg"):
        st.subheader("State-Space Geometry")
        _ssg_family = st.selectbox(
            "Potential to map",
            [LABELS["aave"], LABELS["log"], LABELS["definer"]],
            key="ssg_family",
        )
        # Grid over (B, S); reuse the SAME Phi used for the curves above so
        # C(B,S) = S * Phi(B/S) is exactly the integral of the displayed rate.
        _S_grid = np.linspace(20.0, 100.0, 160)
        _B_grid = np.linspace(0.0, 100.0, 160)
        _SS, _BB = np.meshgrid(_S_grid, _B_grid)
        _UU = np.clip(_BB / np.maximum(_SS, 1e-9), 1e-6, 0.999)
        if _ssg_family == LABELS["aave"]:
            _PHI = aave_potential(_UU, r0_aave, u_star, s1, s2)
        elif _ssg_family == LABELS["log"]:
            _PHI = log_barrier_potential(_UU, r0_log, a_param, b_param)
        else:
            _PHI = barrier2_potential(_UU, r0_def, k_param)
        _CC = _SS * _PHI                       # C(B,S) = S * Phi(B/S)
        _CC[_BB >= _SS * 0.999] = np.nan       # mask infeasible region B >= S

        fig_ssg, ax_ssg = plt.subplots(figsize=(7, 4.8))
        _finite = _CC[np.isfinite(_CC)]
        if _finite.size:
            _top = max(float(np.nanpercentile(_finite, 98)), 1e-6)
            _levels = np.linspace(0.0, _top, 18)
            cf = ax_ssg.contourf(_SS, _BB, _CC, levels=_levels,
                                 cmap="YlOrRd", alpha=0.8, extend="max")
            ax_ssg.contour(_SS, _BB, _CC, levels=_levels,
                           colors="white", linewidths=0.4, alpha=0.5)
            fig_ssg.colorbar(cf, ax=ax_ssg, label="C(B,S)  (energy units)")
        # Infeasible boundary B = S (u = 100%)
        ax_ssg.plot([0, 100], [0, 100], color="black", lw=1.0, ls="--",
                    label="B = S  (u = 100%)")
        # Constant-utilization rays u = B/S
        for _ufrac, _lab in [(0.50, "50%"), (0.80, "80%"), (0.95, "95%")]:
            ax_ssg.plot([0, 100], [0, 100 * _ufrac], color="#37474F",
                        lw=0.8, ls=":")
            ax_ssg.annotate(f"u={_lab}", (100, 100 * _ufrac), fontsize=7,
                            color="#37474F", va="center")
        # Borrow / Supply / Scale moves from a representative state (u = 80%)
        _S0, _B0 = 70.0, 56.0
        for _xy, _color, _name in [
            ((_S0, _B0 + 12.0), "#2962FF", "Borrow"),    # +B, S fixed
            ((_S0 + 18.0, _B0), "#00897B", "Supply"),    # +S, B fixed
            ((_S0 + 14.0, _B0 + 11.2), "#6A1B9A", "Scale"),  # +B,+S at u=80%
        ]:
            ax_ssg.annotate("", xy=_xy, xytext=(_S0, _B0),
                            arrowprops=dict(arrowstyle="->", color=_color,
                                            lw=1.5))
            ax_ssg.annotate(_name, _xy, fontsize=7.5, color=_color,
                            xytext=(3, 3), textcoords="offset points")
        ax_ssg.set_xlabel("Total capital  S ($M)", fontsize=9)
        ax_ssg.set_ylabel("Outstanding debt  B ($M)", fontsize=9)
        ax_ssg.set_title("Integrated rate potential  C(B,S) = S·Φ(B/S)",
                         fontsize=10, pad=4)
        ax_ssg.set_xlim(20, 100)
        ax_ssg.set_ylim(0, 100)
        ax_ssg.legend(fontsize=7, loc="upper left")
        ax_ssg.tick_params(labelsize=7.5)
        fig_ssg.tight_layout()
        st.pyplot(fig_ssg)
        plt.close(fig_ssg)
        st.caption(
            "C(B,S) = S·Φ(B/S) is the **integrated rate potential** "
            "— an energy / accounting object, **not** cash, reserves, or "
            "welfare. The borrow rate is its slope in B (r = ∂C/∂B) "
            "and the dual coordinate is g = −∂C/∂S; the "
            "infeasible region B ≥ S is masked. Dotted lines are "
            "constant-utilization rays; arrows show how Borrow (more B), Supply "
            "(more S), and Scale (both, u fixed) moves traverse the state space."
        )

    # --- Dual space ---
    st.markdown("---")
    st.subheader("Dual Space: (r, g) Coordinates")
    st.markdown(
        "The pair $(r, g)$ are **dual liquidity coordinates**: "
        "$r$ prices marginal debt, and the capacity-relief value "
        "$g = u\\cdot r(u) - \\Phi(u) = \\Phi^*(r)$ (the complementary energy) "
        "is the shadow value of capacity relief. Different curve families trace "
        "distinct paths through this space."
    )

    u_dual = st.slider(
        "Utilization point  u", 0.01, 0.99, 0.80, step=0.01, key="u_dual",
    )

    _u_arr = np.array([u_dual])
    _r_vals = {
        "aave": float(aave_rate(_u_arr, r0_aave, u_star, s1, s2)[0]),
        "log": float(log_barrier_rate(_u_arr, r0_log, a_param, b_param)[0]),
        "definer": float(barrier2_rate(_u_arr, r0_def, k_param)[0]),
    }
    _phi_vals = {
        "aave": float(aave_potential(_u_arr, r0_aave, u_star, s1, s2)[0]),
        "log": float(
            log_barrier_potential(_u_arr, r0_log, a_param, b_param)[0]
        ),
        "definer": float(barrier2_potential(_u_arr, r0_def, k_param)[0]),
    }
    _rbar_vals = {k: _phi_vals[k] / max(u_dual, 1e-12) for k in _r_vals}
    _g_vals = {k: u_dual * _r_vals[k] - _phi_vals[k] for k in _r_vals}

    _dual_header = "| Quantity |"
    _dual_sep = "|---|"
    for k in ["aave", "log", "definer"]:
        _dual_header += f" {LABELS[k]} |"
        _dual_sep += "---|"

    _dual_rows = []
    for label, vals, fmt in [
        ("Marginal rate  r(u)", _r_vals, ".2%"),
        ("Path-average  \u0304r = \u03a6/u", _rbar_vals, ".2%"),
        ("Capacity relief  g", _g_vals, ".4f"),
    ]:
        row = f"| {label} |"
        for k in ["aave", "log", "definer"]:
            row += f" {vals[k]:{fmt}} |"
        _dual_rows.append(row)

    st.markdown(
        _dual_header + "\n" + _dual_sep + "\n" + "\n".join(_dual_rows)
    )
    st.caption(
        "g is dimensionless (rate units); the plot below shows g×100 in %."
    )

    # Dual-space diagram
    _r_curve_aave = aave_rate(u, r0_aave, u_star, s1, s2)
    _r_curve_log = log_barrier_rate(u, r0_log, a_param, b_param)
    _r_curve_def = barrier2_rate(u, r0_def, k_param)

    _phi_curve_aave = aave_potential(u, r0_aave, u_star, s1, s2)
    _phi_curve_log = log_barrier_potential(u, r0_log, a_param, b_param)
    _phi_curve_def = barrier2_potential(u, r0_def, k_param)

    _g_curve_aave = u * _r_curve_aave - _phi_curve_aave
    _g_curve_log = u * _r_curve_log - _phi_curve_log
    _g_curve_def = u * _r_curve_def - _phi_curve_def

    _g_cap = float(np.nanpercentile(
        np.concatenate([_g_curve_aave, _g_curve_log, _g_curve_def]), 95
    )) * 1.5
    _g_cap = max(_g_cap, 0.01)

    _r_cap = float(np.nanpercentile(
        np.concatenate([_r_curve_aave, _r_curve_log, _r_curve_def]), 95
    )) * 1.3
    _r_cap = max(_r_cap, 0.01)

    fig6, ax6 = plt.subplots(figsize=(7, 4.5))
    for key, r_curve, g_curve in [
        ("aave", _r_curve_aave, _g_curve_aave),
        ("log", _r_curve_log, _g_curve_log),
        ("definer", _r_curve_def, _g_curve_def),
    ]:
        mask = (r_curve <= _r_cap) & (g_curve <= _g_cap) & (g_curve >= 0)
        ax6.plot(
            r_curve[mask] * 100, g_curve[mask] * 100,
            STYLES[key], color=COLORS[key], linewidth=1.5, label=LABELS[key],
        )
        ax6.scatter(
            [_r_vals[key] * 100], [_g_vals[key] * 100],
            color=COLORS[key], zorder=5, s=50, edgecolors="black",
            linewidths=0.8,
        )

    ax6.set_xlabel("Marginal borrow rate  r (%)", fontsize=9)
    ax6.set_ylabel("Capacity-relief value  g (%)", fontsize=9)
    ax6.set_title(
        f"Dual Space  (r, g)  at u = {u_dual:.0%}", fontsize=10, pad=4,
    )
    ax6.legend(fontsize=7.5, handlelength=1.5)
    ax6.tick_params(axis="both", labelsize=7.5)
    ax6.set_xlim(left=0, right=_r_cap * 100)
    ax6.set_ylim(bottom=0, top=_g_cap * 100)
    ax6.grid(True, alpha=0.3)
    fig6.tight_layout()
    st.pyplot(fig6)
    plt.close(fig6)

    # --- Scenario panel ---
    st.markdown("---")
    st.subheader("Scenario Panel: Transaction Impact")
    st.markdown(
        "Enter current pool state and a transaction to see how utilization "
        "and rates shift across all three curve families."
    )

    sc1, sc2 = st.columns(2)
    with sc1:
        total_supply = st.number_input(
            "Total pool capital S ($M)", min_value=1.0, value=100.0,
            step=10.0, key="sc_supply",
        )
        # Fix 1: clamp stale debt before rendering the widget
        _max_debt = total_supply * 0.999
        _clamp_session_key("sc_borrow", 0.0, _max_debt)
        _default_debt = min(70.0, _max_debt)
        total_borrow = st.number_input(
            "Outstanding debt B ($M)", min_value=0.0,
            max_value=_max_debt, value=_default_debt, step=5.0,
            key="sc_borrow",
        )
        avail_liq = total_supply - total_borrow
        st.markdown(
            f"**Available liquidity A = S \u2212 B = ${avail_liq:.1f}M** "
            f"   (u = {total_borrow / total_supply:.2%})"
        )
    with sc2:
        action = st.selectbox(
            "Action", ["Borrow", "Repay", "Supply", "Withdraw"],
            key="sc_action",
        )
        delta = st.number_input(
            "Amount ($M)", min_value=0.1, value=5.0, step=1.0,
            key="sc_delta",
        )

    u_pre = total_borrow / total_supply
    infeasible = False
    infeasible_msg = ""
    delta_eff = delta

    if action == "Borrow":
        if delta > avail_liq:
            infeasible = True
            delta_eff = max(avail_liq - 0.01, 0.0)
            infeasible_msg = (
                f"Cannot borrow ${delta:.1f}M; only ${avail_liq:.1f}M "
                f"available."
            )
        B_post = total_borrow + delta_eff
        S_post = total_supply
    elif action == "Repay":
        if delta > total_borrow:
            infeasible = True
            delta_eff = total_borrow
            infeasible_msg = (
                f"Cannot repay ${delta:.1f}M; only "
                f"${total_borrow:.1f}M outstanding. Capped."
            )
        B_post = total_borrow - delta_eff
        S_post = total_supply
    elif action == "Supply":
        B_post = total_borrow
        S_post = total_supply + delta_eff
    else:  # Withdraw
        if delta > avail_liq:
            infeasible = True
            delta_eff = max(avail_liq - 0.01, 0.0)
            infeasible_msg = (
                f"Cannot withdraw ${delta:.1f}M; only "
                f"${avail_liq:.1f}M available."
            )
        B_post = total_borrow
        S_post = total_supply - delta_eff

    if infeasible:
        st.warning(infeasible_msg)

    u_post_sc = min(B_post / max(S_post, 0.01), 0.999)

    def eval_rates(u_val):
        u_arr = np.array([u_val])
        r_a = aave_rate(u_arr, r0_aave, u_star, s1, s2)[0]
        r_l = log_barrier_rate(u_arr, r0_log, a_param, b_param)[0]
        r_d = barrier2_rate(u_arr, r0_def, k_param)[0]
        return r_a, r_l, r_d

    r_pre = eval_rates(u_pre)
    r_post_sc = eval_rates(u_post_sc)

    action_label = action
    if infeasible:
        action_label += " (capped)" if delta_eff > 0 else " (infeasible)"
    st.markdown(
        f"**{action_label} ${delta_eff:.1f}M** \u2192 "
        f"Utilization: **{u_pre:.2%}** \u2192 **{u_post_sc:.2%}** "
        f"(\u0394u = {(u_post_sc - u_pre):+.2%})"
    )

    res_col1, res_col2, res_col3 = st.columns(3)
    for col, name, idx in [
        (res_col1, LABELS["aave"], 0),
        (res_col2, LABELS["log"], 1),
        (res_col3, LABELS["definer"], 2),
    ]:
        with col:
            st.metric(
                label=f"{name} borrow rate",
                value=f"{r_post_sc[idx]*100:.2f}%",
                delta=f"{(r_post_sc[idx] - r_pre[idx])*100:+.2f}%",
            )


# ===================================================================
# VIEW 2 — ROUTING OPTIMIZER
# ===================================================================
elif "Routing Optimizer" in view:
    st.title("Multi-Venue Routing Optimizer")
    st.markdown(
        "Split a borrow across multiple venues to minimize cost. "
        "Compares four strategies: cheapest pre-trade rate, equal split, "
        "congestion routing (Beckmann-Wardrop), and private-cost routing."
    )
    # Fix 4: explicit parameterization note
    st.markdown(
        "The optimizer uses **dual bisection** on Lagrange multipliers, "
        "exploiting the separable convex structure of the aggregate "
        "potential (Sections 8\u20139 of the paper). "
        "Barrier venues use the calibrated special case "
        "$r(u) = k_n \\cdot [(1-u)^{-n} - 1]$ with the linear slope "
        "$a = 0$. The Curve Explorer exposes the full "
        "$r_0 + a u + b \\cdot u/(1-u)$ parameterization."
    )

    # --- Sidebar: venue parameters ---
    st.sidebar.header("Venue A: Kinked")
    sa = st.sidebar.number_input(
        "Supply ($M)", min_value=1.0, value=100.0, step=10.0, key="sa",
    )
    ua0 = st.sidebar.slider(
        "Initial utilization (%)", 1.0, 99.0, 85.0, step=0.5, key="ua0",
    ) / 100

    st.sidebar.markdown("---")
    st.sidebar.header("Venue B: Log-barrier")
    sb = st.sidebar.number_input(
        "Supply ($M)", min_value=1.0, value=100.0, step=10.0, key="sb",
    )
    ub0 = st.sidebar.slider(
        "Initial utilization (%)", 1.0, 99.0, 85.0, step=0.5, key="ub0",
    ) / 100

    st.sidebar.markdown("---")
    st.sidebar.header("Venue C: 2nd-order barrier")
    sc_val = st.sidebar.number_input(
        "Supply ($M)", min_value=1.0, value=100.0, step=10.0, key="sc",
    )
    uc0 = st.sidebar.slider(
        "Initial utilization (%)", 1.0, 99.0, 85.0, step=0.5, key="uc0",
    ) / 100

    st.sidebar.markdown("---")
    st.sidebar.header("Calibration")
    r_ref = st.sidebar.slider(
        "Anchor rate (%)", 1.0, 20.0, 4.0, step=0.5, key="r_ref",
    ) / 100
    u_ref = st.sidebar.slider(
        "Anchor utilization (%)", 50.0, 95.0, 80.0, step=1.0, key="u_ref",
    ) / 100
    st.sidebar.caption(
        f"All curves calibrated to r = {r_ref:.1%} at u = {u_ref:.0%}."
    )

    # Calibration constants
    k1_cal = r_ref / ((1 - u_ref) ** (-1) - 1)
    k2_cal = r_ref / ((1 - u_ref) ** (-2) - 1)

    # Kinked curve uses the paper's default parameters
    s1_rt = r_ref  # slope below kink = r_ref / u_ref * u_ref = r_ref
    u_star_rt = u_ref
    s2_rt = 0.75  # default post-kink slope

    # Build venues
    try:
        venues = [
            ro.make_kinked("A (kinked)", S=sa, u0=ua0,
                           r0=0.0, u_star=u_star_rt, s1=s1_rt, s2=s2_rt),
            ro.make_log_barrier("B (log-barrier)", S=sb, u0=ub0,
                                k1=k1_cal),
            ro.make_barrier2("C (2nd-order)", S=sc_val, u0=uc0,
                             k2=k2_cal),
        ]
        venues_ok = True
    except ValueError as e:
        st.error(f"Venue configuration error: {e}")
        venues_ok = False

    if venues_ok:
        # Pre-trade state
        st.subheader("Pre-Trade State")
        _pre_diags = [gd.compute_diagnostics(v, u=v.u0, r0=0.0) for v in venues]
        pre_data = {
            "Venue": [v.name for v in venues],
            "u\u2080": [f"{v.u0:.1%}" for v in venues],
            "r(u\u2080)": [f"{v.rate(v.u0):.2%}" for v in venues],
            "r'(u\u2080)": [_diag_lr(dd["rl"], dd["rr"], pct=True)
                            for dd in _pre_diags],
            "g(u\u2080)": [f"{v.g_at(v.B0):.4f}" for v in venues],
            "g_curv(u\u2080)": [f"{dd['g_curv']:.4f}" for dd in _pre_diags],
            "Available ($M)": [f"{v.A0:.1f}" for v in venues],
        }
        st.dataframe(pre_data, width="stretch", hide_index=True)

        # --- Borrow amount (Fix 2) ---
        st.markdown("---")
        st.subheader("Allocation")

        total_avail = sum(v.A0_safe for v in venues)

        if total_avail < 0.001:
            st.warning(
                "All venues are at or above safe capacity. "
                "No additional borrowing is possible."
            )
            Q = 0.0
            solver_ok = False
        else:
            _q_max = float(total_avail * 0.999)
            _q_default = min(10.0, _q_max * 0.25)
            # Clamp stale session-state values before rendering
            _clamp_session_key("Q_slider", 0.1, _q_max)
            _clamp_session_key("Q_input", 0.001, _q_max)

            if _q_max >= 1.0:
                Q = st.slider(
                    "Borrow amount Q ($M)",
                    min_value=0.1, max_value=_q_max,
                    value=_q_default, step=0.5,
                    key="Q_slider",
                )
            else:
                Q = st.number_input(
                    "Borrow amount Q ($M)",
                    min_value=0.001, max_value=_q_max,
                    value=min(_q_default, _q_max), step=0.001,
                    format="%.3f", key="Q_input",
                )
            st.caption(
                f"Total available liquidity: ${total_avail:.2f}M "
                f"(Q/available = {Q / total_avail:.1%})"
            )

            # --- Run optimizer (Fix 7: catch ValueError) ---
            try:
                results = [
                    ro.allocate_cheapest(venues, Q),
                    ro.allocate_equal(venues, Q),
                    ro.allocate_congestion(venues, Q),
                    ro.allocate_private(venues, Q),
                ]
                solver_ok = True
            except ro.InfeasibleBorrowError as e:
                st.error(f"Infeasible: {e}")
                solver_ok = False
            except (RuntimeError, ValueError) as e:
                st.error(f"Solver error: {e}")
                solver_ok = False

        if solver_ok:
            # --- Fix 6: Allocation table ---
            st.markdown("**Allocations and post-trade state:**")
            alloc_rows = []
            for res in results:
                row = {"Strategy": res.strategy}
                for i, v in enumerate(venues):
                    row[f"q_{v.name}"] = f"{res.q[i]:.2f}"
                    row[f"u_{v.name}"] = f"{res.u_post[i]:.1%}"
                    row[f"r_{v.name}"] = f"{res.r_post[i]:.2%}"
                alloc_rows.append(row)
            st.dataframe(alloc_rows, width="stretch",
                         hide_index=True)

            # --- Fix 6: Cost table with labeled objectives ---
            st.markdown(
                "**Objective values** "
                "(*congestion*: aggregate incremental potential $C$, the "
                "user-equilibrium objective; *private*: annualized "
                "borrower-cost proxy, the system-optimum objective):"
            )
            cost_rows = []
            for res in results:
                cost_rows.append({
                    "Strategy": res.strategy,
                    "Congestion cost (user equilibrium)":
                        f"{res.congestion_cost:.4f}",
                    "Private cost (system optimum)": f"{res.private_cost:.4f}",
                })
            st.dataframe(cost_rows, width="stretch",
                         hide_index=True)

            # --- Cost comparison bar chart ---
            st.markdown("---")
            st.subheader("Cost Comparison")

            fig_cost, (ax_cong, ax_priv) = plt.subplots(
                1, 2, figsize=(10, 4)
            )
            strategies = [r.strategy for r in results]
            cong_costs = [r.congestion_cost for r in results]
            priv_costs = [r.private_cost for r in results]
            bar_colors = ["#78909C", "#78909C", "#2962FF", "#D50000"]

            ax_cong.barh(strategies, cong_costs, color=bar_colors)
            ax_cong.set_xlabel(
                "Potential increment", fontsize=9,
            )
            ax_cong.set_title(
                "Congestion cost (user equilibrium)", fontsize=10,
            )
            ax_cong.tick_params(labelsize=7.5)

            ax_priv.barh(strategies, priv_costs, color=bar_colors)
            ax_priv.set_xlabel(
                "Rate-bill proxy", fontsize=9,
            )
            ax_priv.set_title(
                "Private cost (system optimum)", fontsize=10,
            )
            ax_priv.tick_params(labelsize=7.5)

            fig_cost.tight_layout()
            st.pyplot(fig_cost)
            plt.close(fig_cost)

            # --- Post-trade utilization profiles ---
            st.markdown("---")
            st.subheader("Post-Trade Utilization")

            fig_util, ax_util = plt.subplots(figsize=(8, 4))
            x_pos = np.arange(len(venues))
            width = 0.18
            strat_colors = {
                "Cheapest rate": "#78909C",
                "Equal split": "#B0BEC5",
                "Congestion": "#2962FF",
                "Private cost": "#D50000",
            }

            pre_utils = [v.u0 * 100 for v in venues]
            ax_util.bar(
                x_pos - 2 * width, pre_utils, width,
                color="#E0E0E0", label="Pre-trade", edgecolor="grey",
            )

            # Reuse the allocation table's u_post verbatim (shared source) so
            # the chart can never diverge from the table per (strategy, venue).
            _chart_u = post_trade_utilization_pct(results, len(venues))
            for j, res in enumerate(results):
                offset = (j - 1) * width
                post_utils = _chart_u[res.strategy]
                ax_util.bar(
                    x_pos + offset, post_utils, width,
                    color=strat_colors.get(res.strategy, "#666"),
                    label=res.strategy, edgecolor="grey", linewidth=0.5,
                )

            ax_util.set_xticks(x_pos)
            ax_util.set_xticklabels(
                [v.name for v in venues], fontsize=9,
            )
            ax_util.set_ylabel("Utilization (%)", fontsize=9)
            ax_util.set_title(
                f"Post-Trade Utilization (Q = ${Q:.1f}M)", fontsize=10,
            )
            ax_util.legend(fontsize=7.5, loc="upper left")
            ax_util.grid(axis="y", alpha=0.3)
            ax_util.tick_params(labelsize=7.5)
            fig_util.tight_layout()
            st.pyplot(fig_util)
            plt.close(fig_util)

            # --- Rate curves with allocation markers (Fix 5) ---
            st.markdown("---")
            st.subheader("Rate Curves with Post-Trade Markers")

            _use_log = st.checkbox(
                "Logarithmic y-axis (for extreme barrier rates)",
                value=False, key="rc_log",
            )

            fig_rc, ax_rc = plt.subplots(figsize=(8, 4.5))
            u_plot = np.linspace(0.001, 0.995, 1000)

            for i, v in enumerate(venues):
                rates_plot = np.array([v.rate(uu) * 100 for uu in u_plot])
                ax_rc.plot(
                    u_plot * 100, rates_plot, VENUE_STYLES[i],
                    color=VENUE_COLORS[i], linewidth=1.5, label=v.name,
                )
                ax_rc.scatter(
                    [v.u0 * 100], [v.rate(v.u0) * 100],
                    color=VENUE_COLORS[i], s=40, zorder=5,
                    marker="o", edgecolors="black", linewidths=0.5,
                )

            priv_res = results[3]
            for i, v in enumerate(venues):
                if priv_res.q[i] > 0.01:
                    ax_rc.scatter(
                        [priv_res.u_post[i] * 100],
                        [priv_res.r_post[i] * 100],
                        color=VENUE_COLORS[i], s=80, zorder=6,
                        marker="*", edgecolors="black", linewidths=0.5,
                    )
                    ax_rc.annotate(
                        f"${priv_res.q[i]:.1f}M",
                        (priv_res.u_post[i] * 100,
                         priv_res.r_post[i] * 100),
                        textcoords="offset points", xytext=(8, 5),
                        fontsize=7.5, color=VENUE_COLORS[i],
                    )

            ax_rc.set_xlim(0, 100)
            if _use_log:
                ax_rc.set_yscale("log")
                ax_rc.set_ylim(bottom=0.1)
                ax_rc.set_ylabel("Borrow rate (%, log scale)", fontsize=9)
            else:
                # Adaptive linear limit: show all markers
                _max_post = max(r.r_post.max() for r in results) * 100
                _rate_ceil = _max_post * 1.3 + 2
                ax_rc.set_ylim(bottom=0, top=_rate_ceil)
                ax_rc.set_ylabel("Borrow rate (%)", fontsize=9)

            ax_rc.set_xlabel("Utilization (%)", fontsize=9)
            ax_rc.set_title(
                "Rate Curves "
                "(dots = pre-trade, stars = private-cost post-trade)",
                fontsize=10,
            )
            ax_rc.legend(fontsize=7.5)
            ax_rc.grid(True, alpha=0.3)
            ax_rc.tick_params(labelsize=7.5)
            fig_rc.tight_layout()
            st.pyplot(fig_rc)
            plt.close(fig_rc)

            # --- Dual coordinates post-trade ---
            st.markdown("---")
            st.subheader("Post-Trade Dual Coordinates (r, g)")

            fig_dual, ax_dual = plt.subplots(figsize=(7, 4.5))

            # Adaptive dual-space limits based on actual venue states
            _all_r_pts = [v.rate(v.u0) for v in venues] + list(
                priv_res.r_post
            )
            _all_g_pts = [v.g_at(v.B0) for v in venues] + list(
                priv_res.g_post
            )
            _dual_r_max = max(_all_r_pts) * 100 * 1.5 + 1
            _dual_g_max = max(max(_all_g_pts) * 100 * 1.5 + 0.5, 0.5)

            for i, v in enumerate(venues):
                r_curve = np.array([v.rate(uu) for uu in u_plot])
                g_curve = np.array(
                    [uu * v.rate(uu) - v.potential(uu) for uu in u_plot]
                )
                r_pct = r_curve * 100
                g_pct = g_curve * 100
                mask = (
                    (r_pct <= _dual_r_max)
                    & (g_pct <= _dual_g_max)
                    & (g_pct >= 0)
                )
                ax_dual.plot(
                    r_pct[mask], g_pct[mask], VENUE_STYLES[i],
                    color=VENUE_COLORS[i], linewidth=1.2, alpha=0.4,
                    label=v.name,
                )

            for i, v in enumerate(venues):
                r_pre_v = v.rate(v.u0) * 100
                g_pre_v = v.g_at(v.B0) * 100
                ax_dual.scatter(
                    [r_pre_v], [g_pre_v], color=VENUE_COLORS[i],
                    s=40, zorder=5, marker="o", edgecolors="black",
                    linewidths=0.5,
                )
                r_post_v = priv_res.r_post[i] * 100
                g_post_v = priv_res.g_post[i] * 100
                if priv_res.q[i] > 0.01:
                    ax_dual.scatter(
                        [r_post_v], [g_post_v], color=VENUE_COLORS[i],
                        s=80, zorder=6, marker="*", edgecolors="black",
                        linewidths=0.5,
                    )
                    ax_dual.annotate(
                        "", xy=(r_post_v, g_post_v),
                        xytext=(r_pre_v, g_pre_v),
                        arrowprops=dict(
                            arrowstyle="->", color=VENUE_COLORS[i],
                            lw=1.2, alpha=0.6,
                        ),
                    )

            ax_dual.set_xlabel("Marginal rate  r (%)", fontsize=9)
            ax_dual.set_ylabel("Capacity-relief  g (%)", fontsize=9)
            ax_dual.set_title(
                "Dual Space Movement (private-cost allocation)",
                fontsize=10,
            )
            ax_dual.legend(fontsize=7.5)
            ax_dual.grid(True, alpha=0.3)
            ax_dual.tick_params(labelsize=7.5)
            ax_dual.set_xlim(left=0, right=_dual_r_max)
            ax_dual.set_ylim(bottom=0, top=_dual_g_max)
            fig_dual.tight_layout()
            st.pyplot(fig_dual)
            plt.close(fig_dual)


# ===================================================================
# VIEW 3 — STRESS DIAGNOSTIC  (backed by g_diagnostic.compute_diagnostics)
# ===================================================================
elif "Stress Diagnostic" in view:
    st.title("Stress Diagnostic: the dual coordinate g")
    st.markdown(
        "The borrow rate alone hides two distinct facets of liquidity stress. "
        "This view reads them off the **same convex potential**, using the "
        "paper's diagnostic code (`g_diagnostic.compute_diagnostics`): "
        "**accumulated convexity** — the residual $g_{\\mathrm{curv}}$ "
        "inside the capacity-relief value $g = u\\,r(u) - \\Phi(u) = \\Phi^*(r)$ "
        "— and **forward stiffness** $r'$, whose stock effect is the "
        "repricing pressure $S\\,g' = B\\,r'$."
    )

    diag_section = st.sidebar.radio(
        "Diagnostic",
        ["Single curve", "Same rate, different stress"],
        index=1,
        key="diag_section",
    )
    st.sidebar.markdown("---")

    # ------------------------------------------------------------------
    # Section A — single-curve diagnostic (anchored, not View 1's free params)
    # ------------------------------------------------------------------
    if diag_section == "Single curve":
        st.subheader("Single-curve diagnostic")

        family = st.sidebar.selectbox(
            "Curve family",
            ["Kinked", "Log barrier (n=1)", "Higher-order barrier (n=γ)"],
            key="dg_family",
        )
        st.sidebar.markdown("**Calibration anchor**")
        r_ref_d = st.sidebar.slider(
            "Anchor rate r_ref (%)", 1.0, 20.0, 4.0, 0.5, key="dg_rref") / 100
        u_ref_d = st.sidebar.slider(
            "Anchor utilization u_ref (%)", 50.0, 95.0, 80.0, 1.0, key="dg_uref") / 100
        r0_d = st.sidebar.slider(
            "Base rate r₀ (%)", 0.0, 5.0, 0.0, 0.5, key="dg_r0") / 100
        st.sidebar.markdown("**State**")
        S_d = st.sidebar.number_input(
            "Pool capital S ($M)", min_value=1.0, value=100.0, step=10.0, key="dg_S")
        u_state = st.sidebar.slider(
            "Utilization u (%)", 1.0, 99.0, 80.0, 0.5, key="dg_u") / 100

        if family == "Kinked":
            preset = st.sidebar.selectbox(
                "Kinked preset", list(DIAG_KINKED_PRESETS.keys()), key="dg_kpreset")
            kp = DIAG_KINKED_PRESETS[preset]
            if kp is None:
                u_star_d = st.sidebar.slider(
                    "Optimal utilization u* (%)", 50.0, 95.0, 80.0, 1.0,
                    key="dg_ustar") / 100
                s1_d = st.sidebar.slider(
                    "Slope₁ below kink (%)", 1.0, 20.0, 4.0, 0.5,
                    key="dg_s1") / 100
                s2_d = st.sidebar.slider(
                    "Slope₂ above kink (%)", 20.0, 400.0, 75.0, 5.0,
                    key="dg_s2") / 100
            else:
                u_star_d, s1_d, s2_d = kp["u_star"] / 100, kp["s1"] / 100, kp["s2"] / 100
                st.sidebar.caption(
                    f"u* = {kp['u_star']:.0f}%, s₁ = {kp['s1']:.1f}%, "
                    f"s₂ = {kp['s2']:.0f}%  (illustrative)")
            venue_a = ro.make_kinked(
                "Kinked", S=S_d, u0=u_state, r0=r0_d,
                u_star=u_star_d, s1=s1_d, s2=s2_d)
        elif "Log" in family:
            venue_a, k_used = make_barrier_n(
                "Log (n=1)", S_d, u_state, 1.0, r0_d, r_ref_d, u_ref_d)
            st.sidebar.caption(f"k₁ = {k_used:.5g} (calibrated to anchor)")
        else:
            gamma = st.sidebar.slider(
                "singularity order n  (=γ)", 1.0, 4.0, 2.0, 0.25, key="dg_gamma")
            st.sidebar.caption(
                "singularity order n, read as liquidity risk-aversion γ "
                "(n=γ); γ=1 = log barrier")
            venue_a, k_used = make_barrier_n(
                f"Barrier (n={gamma:g})", S_d, u_state, gamma, r0_d, r_ref_d, u_ref_d)
            st.sidebar.caption(f"kₙ = {k_used:.5g} (calibrated to anchor)")

        try:
            d = gd.compute_diagnostics(venue_a, u=u_state, r0=r0_d)
            diag_ok = True
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            st.error(f"Diagnostic error: {e}")
            diag_ok = False

        if diag_ok:
            _kink_help = "(left/right at kink)" if family == "Kinked" else None
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rate  r", f"{d['r']*100:.2f}%")
            m2.metric("Forward stiffness  r'", _diag_lr(d["rl"], d["rr"], pct=True),
                      help=_kink_help)
            m3.metric("Capacity-relief  g = Φ*(r)", f"{d['g']:.6f}")
            m4.metric("Convexity share  g_curv/g",
                      f"{d['share']*100:.2f}%" if d["g"] else "n/a")
            m5, m6, m7, m8 = st.columns(4)
            m5.metric("g_lin  (affine part)", f"{d['g_lin']:.6f}")
            m6.metric("g_curv  (convexity residual)", f"{d['g_curv']:.6f}")
            m7.metric("S·g' = B·r'  (repricing pressure)",
                      _diag_lr(d["Sg_l"], d["Sg_r"]), help=_kink_help)
            m8.metric("S·g  (level)", f"{d['Sg']:.4f}")

            ug = np.linspace(0.01, 0.985, 400)
            r_g = np.array([venue_a.rate(x) for x in ug])
            rd_g = np.array([venue_a.rate_deriv(x) for x in ug])
            phi_g = np.array([venue_a.potential(x) for x in ug])
            g_g = ug * r_g - phi_g
            glin_g = 0.5 * ug * (r_g - r0_d)
            gcurv_g = np.clip(g_g - glin_g, 0.0, None)
            _rcap = min(np.nanpercentile(r_g, 97) * 1.3, 3.0)

            ca, cb = st.columns(2)
            with ca:
                f1, a1 = plt.subplots(figsize=(5.2, 3.2))
                a1.plot(ug * 100, r_g * 100, color="#2962FF", lw=1.5)
                a1.scatter([u_state * 100], [d["r"] * 100], color="#D50000",
                           zorder=5, s=40, edgecolors="black", linewidths=0.6)
                a1.set_xlabel("Utilization (%)", fontsize=9)
                a1.set_ylabel("Borrow rate r (%)", fontsize=9)
                a1.set_title("Rate  r(u)", fontsize=10)
                a1.set_xlim(0, 100); a1.set_ylim(0, _rcap * 100)
                a1.grid(True, alpha=0.3); f1.tight_layout()
                st.pyplot(f1); plt.close(f1)
            with cb:
                f2, a2 = plt.subplots(figsize=(5.2, 3.2))
                a2.plot(ug * 100, rd_g, color="#00897B", lw=1.5)
                a2.set_xlabel("Utilization (%)", fontsize=9)
                a2.set_ylabel("r'(u)", fontsize=9)
                a2.set_title("Forward stiffness  r'(u)", fontsize=10)
                a2.set_xlim(0, 100)
                a2.set_ylim(0, min(np.nanpercentile(rd_g, 95) * 1.5 + 0.01, 50))
                a2.grid(True, alpha=0.3); f2.tight_layout()
                st.pyplot(f2); plt.close(f2)

            cc, cd = st.columns(2)
            with cc:
                f3, a3 = plt.subplots(figsize=(5.2, 3.2))
                a3.stackplot(ug * 100, glin_g, gcurv_g,
                             labels=["g_lin (affine)", "g_curv (convexity)"],
                             colors=["#90CAF9", "#F48FB1"])
                a3.axvline(u_state * 100, color="grey", ls=":", alpha=0.7)
                a3.set_xlabel("Utilization (%)", fontsize=9)
                a3.set_ylabel("g", fontsize=9)
                a3.set_title("Capacity-relief  g = g_lin + g_curv", fontsize=10)
                a3.set_xlim(0, 100)
                a3.set_ylim(0, min(np.nanpercentile(g_g, 97) * 1.4 + 1e-3, 1.0))
                a3.legend(fontsize=7, loc="upper left"); a3.grid(True, alpha=0.3)
                f3.tight_layout(); st.pyplot(f3); plt.close(f3)
            with cd:
                st.markdown("**Forward shock**")
                du_a = st.slider("Utilization shock Δu (%)", 0.0, 10.0, 5.0,
                                 0.5, key="dg_shock") / 100
                _shock_a = gd.compute_diagnostics(
                    venue_a, u=u_state, r0=r0_d, shocks=(du_a,))
                dBr = _shock_a["dBr"][du_a]
                if math.isnan(dBr):
                    st.metric(f"B·Δr  (stock repricing, +{du_a*100:.1f}%)", "—")
                    st.caption("shock exceeds u=1 (out of domain)")
                else:
                    u_sh = u_state + du_a
                    st.metric(f"B·Δr  (stock repricing, +{du_a*100:.1f}%)",
                              f"{dBr:.4f}")
                    st.caption(
                        f"u: {u_state:.1%} → {u_sh:.1%};  "
                        f"r: {d['r']*100:.2f}% → {venue_a.rate(u_sh)*100:.2f}%. "
                        "The level g is non-cash; this dollar repricing is the "
                        "cash content, driven by r'.")

    # ------------------------------------------------------------------
    # Section B — "Same rate, different stress" (the Table 4 headline)
    # ------------------------------------------------------------------
    else:
        st.subheader("Same rate, different stress  (paper Table 4)")
        st.markdown(
            "Three curves calibrated to the **same anchor** "
            "($u = 80\\%$, $r = 4\\%$, $S = 100$, $B = 80$, $r_0 = 0$): a kinked "
            "venue (A), a log barrier (B, $n=1$), and a second-order barrier "
            "(C, $n=2$). They **price identically** yet separate in accumulated "
            "convexity and in forward repricing."
        )
        Sb, Ub, Rb = 100.0, 0.80, 0.0
        rref_b, uref_b = 0.04, 0.80
        k1b = rref_b / ((1 - uref_b) ** (-1) - 1)
        k2b = rref_b / ((1 - uref_b) ** (-2) - 1)
        venues_b = [
            ro.make_kinked("A (kinked)", S=Sb, u0=Ub, r0=Rb,
                           u_star=0.80, s1=0.04, s2=0.75),
            ro.make_log_barrier("B (log, n=1)", S=Sb, u0=Ub, k1=k1b, r0=Rb),
            ro.make_barrier2("C (barrier, n=2)", S=Sb, u0=Ub, k2=k2b, r0=Rb),
        ]
        diags_b = [gd.compute_diagnostics(v, u=Ub, r0=Rb) for v in venues_b]
        rows_b = []
        for v, dd in zip(venues_b, diags_b):
            rows_b.append({
                "Venue": v.name,
                "r": f"{dd['r']*100:.2f}%",
                "r'": _diag_lr(dd["rl"], dd["rr"], pct=True),
                "g": f"{dd['g']:.6f}",
                "g_lin": f"{dd['g_lin']:.6f}",
                "g_curv": f"{dd['g_curv']:.6f}",
                "g_curv/g": f"{dd['share']*100:.2f}%",
                "S·g'=B·r'": _diag_lr(dd["Sg_l"], dd["Sg_r"]),
                "B·Δr(+2%)": f"{dd['dBr'][0.02]:.4f}",
                "B·Δr(+5%)": f"{dd['dBr'][0.05]:.4f}",
            })
        st.dataframe(rows_b, width="stretch", hide_index=True)
        st.caption(
            "All three price identically (r = 4%) yet separate in accumulated "
            "convexity (g_curv: A < B < C) and in forward repricing "
            "(B·Δr largest at A, the kink). Same rate, different "
            "stress. A's r' and S·g' are the left/right values at the kink."
        )

        du_b = st.slider("Utilization shock Δu (%)", 0.0, 10.0, 5.0, 0.5,
                         key="dg_shockB") / 100
        u_shb = Ub + du_b
        scols = st.columns(3)
        for col, v, dd in zip(scols, venues_b, diags_b):
            dBr_b = gd.compute_diagnostics(
                v, u=Ub, r0=Rb, shocks=(du_b,))["dBr"][du_b]
            if math.isnan(dBr_b):
                col.metric(f"{v.name} B·Δr", "—")
                col.caption("shock exceeds u=1 (out of domain)")
                continue
            col.metric(
                f"{v.name} B·Δr",
                f"{dBr_b:.4f}",
                delta=f"r {dd['r']*100:.2f}% → {v.rate(u_shb)*100:.2f}%",
            )

    # ------------------------------------------------------------------
    # Section C — honesty labels (both sections of this view)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.info(
        "g is a diagnostic for comparing curves, not a predictor. Utilization "
        "risk only — not solvency, collateral, or oracle risk. Thresholds "
        "shown are illustrative; calibration is future work. The level g is "
        "non-cash; the cash content is the derivative S·g' = B·r'. "
        "A diagnostic layer, not a built product."
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "**Educational, illustrative demo.** This demo may contain errors; it is "
    "not financial or investment advice and does not reproduce live protocol "
    "parameters. Diagnostics are comparative, not predictive. "
    "g = Φ*(r) is a non-cash comparative diagnostic (utilization risk only — "
    "not solvency, collateral, or oracle risk); the only cash content is its "
    "derivative S·g' = B·r'. Thresholds shown are illustrative; calibration is "
    "future work."
)
st.caption(
    "Companion to *Designing DeFi Lending Rate Curves from Scarcity "
    "Potentials* (F. Jribi, 2026). Curve presets are illustrative; they do "
    "not reproduce live protocol parameters."
)
with st.expander("References"):
    st.markdown(
        "**Protocols.** "
        "[Aave V3 — Borrow Interest Rate]"
        "(https://docs.aave.com/developers/guides/rates-guide) · "
        "[Compound III — Interest Rates]"
        "(https://docs.compound.finance/interest-rates/) · "
        "[DeFiner — Interest Rate Model]"
        "(https://docs.definer.org/copy-of-definer.org/interest-model)\n\n"
        "**Literature.** "
        "Othman & Sandholm (2013), *Liquidity-Sensitive Automated Market "
        "Makers via Homogeneous Risk Measures* (WINE) · "
        "Angeris, Evans & Chitra (2021), [*Replicating Market Makers*]"
        "(https://arxiv.org/abs/2103.14769) · "
        "Diamandis, Resnick, Chitra & Angeris (2022), [*An Efficient Algorithm "
        "for Optimal Routing Through CFMMs*]"
        "(https://arxiv.org/abs/2204.05238) · "
        "Bertucci, Bertucci, Gontier Delaunay, Guéant & Lesbre (2025), "
        "[*Agents' Behavior and Interest Rate Model Optimization in DeFi "
        "Lending*]"
        "(https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4802776) · "
        "Baude, Challet & Muni Toke (2025), [*Optimal Risk-Aware Interest "
        "Rates for Decentralized Lending Protocols*]"
        "(https://arxiv.org/abs/2502.19862) · "
        "Baude, Danos & El Khalloufi (2026), [*Leveraged Positions on "
        "Decentralized Lending Platforms*]"
        "(https://arxiv.org/abs/2601.14005)\n\n"
        "Full bibliography in the paper. "
        "_References for context; listing does not imply endorsement._"
    )
