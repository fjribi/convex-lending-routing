#!/usr/bin/env python3
"""
g-diagnostic
============
Complementary-energy decomposition and forward repricing at the shared anchor
u = 80%, for the three calibrated venues of the paper. REUSES the existing
calibrated-curve builders in ``routing_optimizer`` -- nothing is recalibrated.

Venues (all anchored r = 4% at u = 80%, r0 = 0, S = 100):
  A : kinked        (u* = 80%, s1 = 4%, s2 = 75%)
  B : log barrier   (n = 1, k1 = 0.01)
  C : barrier       (n = 2, k2 = 1/600)

For each venue at u = 80% (B = u*S = 80) it reports
  r, r', Phi, g = u*r - Phi, g_lin = (u/2)(r - r0), g_curv = g - g_lin,
  g_curv/g, S*g'(u) = B*r'(u),
and the exact forward repricing of the outstanding stock B*Delta r for a
utilization shock Delta u in {+2%, +5%} (the kinked curve crosses into its
steep segment; r(u+Delta u) is evaluated exactly, never linearised).

HONESTY: g_curv is ACCUMULATED convexity up to u; r' and B*Delta r are FORWARD
sensitivity. They are different quantities and are reported side by side. No
single ranking of the curves is computed or claimed.

Deterministic and re-runnable. Neutral terminology only.

Usage:  python g_diagnostic.py [--no-figure]
"""

import inspect
import math
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import routing_optimizer as ro  # reuse the paper's calibrated curve builders

# --- fixed, deterministic configuration -----------------------------------
S = 100.0          # common supply per venue
U = 0.80           # shared calibration anchor
R0 = 0.0           # base rate
# k1, k2 are the calibrated barrier constants OWNED by the curve builders
# (single source of truth). Read them from the builder signatures; never hardcode
# them here. The asserts are a drift guard against the paper's calibrated values.
K1 = inspect.signature(ro.make_log_barrier).parameters["k1"].default
K2 = inspect.signature(ro.make_barrier2).parameters["k2"].default
assert math.isclose(K1, 0.01), f"log-barrier k1 drifted from builder: {K1!r}"
assert math.isclose(K2, 1.0 / 600.0), f"n=2 barrier k2 drifted from builder: {K2!r}"
SHOCKS = (0.02, 0.05)
PROTECTED = {"A": 0.2275, "B": 0.0566667, "C": 0.0724074}  # pre-trade r at u0=85%

OUT_TABLE_MD = _PROJECT_DIR / "tables" / "g_diagnostic.md"
OUT_TABLE_TEX = _PROJECT_DIR / "tables" / "g_diagnostic.tex"
OUT_FIGURE = _PROJECT_DIR / "figures" / "g_diagnostic.pdf"


def build_venues(u0):
    """Reuse the existing calibrated builders; do not recalibrate."""
    return [
        ro.make_kinked("A (kinked)", S, u0=u0, r0=R0, u_star=0.80, s1=0.04, s2=0.75),
        ro.make_log_barrier("B (log, n=1)", S, u0=u0, r0=R0),   # builder's calibrated k1
        ro.make_barrier2("C (barrier, n=2)", S, u0=u0, r0=R0),  # builder's calibrated k2
    ]


def subgradient(venue, u, eps=1e-7):
    """Exact one-sided slopes of r' at u. rate_deriv is a closed-form expression,
    so the kink returns its analytic left/right slopes (s1/u* and s2/(1-u*));
    away from a kink both sides agree and we return the exact rate_deriv(u)."""
    left = venue.rate_deriv(u - eps)
    right = venue.rate_deriv(u + eps)
    if abs(right - left) > 1e-3 * max(1.0, abs(left), abs(right)):
        return left, right                                 # genuine subgradient (kink)
    return venue.rate_deriv(u), venue.rate_deriv(u)        # smooth: exact derivative


def compute_diagnostics(venue, u=None, r0=0.0, shocks=SHOCKS):
    """Pure diagnostic vector for a routing_optimizer ``Venue`` at utilization u
    (default: the venue's own u0). This is the single source of truth for both
    the paper's Table 4 and the Streamlit demo. Returns: the rate ``r``; the
    one-sided subgradient ``r'`` as ``(rl, rr)`` (equal off a kink); the
    complementary-energy level ``g = u*r - Phi = Phi*(r)`` with its linear /
    convexity split ``g_lin``/``g_curv`` and ``share = g_curv/g``; the level
    ``S*g``; the annualized repricing pressure ``S*g' = B*r'`` as ``(Sg_l, Sg_r)``;
    and the dollar repricing ``B*dr = B*[r(u+du) - r(u)]`` for each shock ``du``."""
    if u is None:
        u = venue.u0
    S_ = venue.S
    B = u * S_
    r = venue.rate(u)
    phi = venue.potential(u)
    g = u * r - phi                      # complementary energy
    g_lin = 0.5 * u * (r - r0)           # linear-curve triangle
    g_curv = g - g_lin                   # convexity residual (accumulated)
    share = g_curv / g if g != 0.0 else float("nan")
    rl, rr = subgradient(venue, u)       # repricing pressure r' (left/right)
    Sg = S_ * g
    Sg_l, Sg_r = B * rl, B * rr          # S*g'(u) = B*r'(u)
    # Forward dollar repricing. Out-of-domain shocks (u + du >= 1) return NaN
    # rather than a fabricated or clamped value: compute_diagnostics is the
    # single source future tooling calls, so it must signal "out of domain", not
    # invent a number. In-domain shocks are unchanged, so Table 4 (u=0.80,
    # +2%/+5% -> 0.82/0.85) is byte-identical.
    dBr = {d: (float("nan") if u + d >= 1.0
               else B * (venue.rate(u + d) - r)) for d in shocks}
    return dict(u=u, S=S_, B=B, r=r, phi=phi, g=g, g_lin=g_lin, g_curv=g_curv,
                share=share, rl=rl, rr=rr, Sg=Sg, Sg_l=Sg_l, Sg_r=Sg_r, dBr=dBr)


def diagnostic_row(venue):
    # Table 4 row: evaluate at the shared anchor U with base rate R0.
    return dict(name=venue.name, **compute_diagnostics(venue, u=U, r0=R0))


# --- rendering --------------------------------------------------------------
HEAD = ["venue", "r", "r'", "g", "g_lin", "g_curv", "g_curv/g",
        "S*g'", "B*dr(+2%)", "B*dr(+5%)"]
HEAD_TEX = [r"Venue", r"$r$", r"$r'$", r"$g$", r"$g_{\mathrm{lin}}$",
            r"$g_{\mathrm{curv}}$", r"$g_{\mathrm{curv}}/g$", r"$S\,g'$",
            r"$B\,\Delta r\,(+2\%)$", r"$B\,\Delta r\,(+5\%)$"]


def _lr(left, right, fmt, sep):
    # A genuine subgradient (the kink: 0.05 vs 3.75) shows both sides; the smooth
    # barriers differ only by finite-difference noise, so collapse to one value.
    if abs(right - left) > 1e-3 * max(1.0, abs(left), abs(right)):
        return f"{fmt(left)} {sep} {fmt(right)}"
    return fmt(left)


def display_cells(row, pct):
    """Ten display strings; pct is '%' (text) or r'\\%' (LaTeX)."""
    def P(x, dp=2):
        return f"{x * 100:.{dp}f}{pct}"

    def F(x, dp=6):
        return f"{x:.{dp}f}"

    def N(x, dp=2):
        return f"{x:.{dp}f}"

    rprime = _lr(row["rl"], row["rr"], P, "/")
    sg = _lr(row["Sg_l"], row["Sg_r"], lambda x: N(x), "/")
    return [
        row["name"], P(row["r"]), rprime, F(row["g"]), F(row["g_lin"]),
        F(row["g_curv"]), P(row["share"]), sg,
        N(row["dBr"][0.02], 4), N(row["dBr"][0.05], 4),
    ]


def render_plain(rows):
    table = [HEAD] + [display_cells(r, "%") for r in rows]
    widths = [max(len(table[i][j]) for i in range(len(table))) for j in range(len(HEAD))]
    out = []
    for i, line in enumerate(table):
        out.append("  ".join(c.ljust(widths[j]) for j, c in enumerate(line)))
        if i == 0:
            out.append("  ".join("-" * widths[j] for j in range(len(HEAD))))
    return "\n".join(out)


def render_md(rows):
    body = [HEAD, ["---"] * len(HEAD)] + [display_cells(r, "%") for r in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in body) + "\n"


def render_tex(rows):
    lines = [
        r"% g-diagnostic table -- generated by scripts/g_diagnostic.py (deterministic).",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * (len(HEAD) - 1) + "}",
        r"\hline",
        " & ".join(HEAD_TEX) + r" \\",
        r"\hline",
    ]
    for r in rows:
        lines.append(" & ".join(display_cells(r, r"\%")) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        (r"\caption{Complementary-energy decomposition and forward repricing at "
         r"the shared anchor $u=80\%$ ($S=100$, $r_0=0$). $g_{\mathrm{curv}}$ is "
         r"\emph{accumulated} convexity up to $u$; $r'$, $S\,g'$ and "
         r"$B\,\Delta r$ are \emph{forward} sensitivities. The two are distinct "
         r"and no single ranking is implied.}"),
        r"\label{tbl-g-diagnostic}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def make_figure(venue_C, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u = U
    r_anchor = venue_C.rate(u)
    v = np.linspace(0.0, u, 400)
    rv = np.array([venue_C.rate(x) for x in v])
    chord = (r_anchor / u) * v  # linear curve from (0, r0=0) to (u, r_anchor)
    rp = venue_C.rate_deriv(u)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.fill_between(v, 0.0, rv, color="#cfe3f3", label=r"$\Phi$ (energy under the curve)")
    ax.fill_between(v, rv, chord, color="#f6c9a8",
                    label=r"convexity residual $g_{\mathrm{curv}}$")
    ax.fill_between(v, chord, r_anchor, color="#d7eed0",
                    label=r"linear part $g_{\mathrm{lin}}$")
    ax.plot(v, rv, color="#1f4e79", lw=2.0, label=r"$r(u)$ (venue C, $n=2$)")
    ax.plot(v, chord, color="#777777", lw=1.0, ls="--", label="chord")
    ax.plot([0, u, u, 0, 0], [0, 0, r_anchor, r_anchor, 0], color="k", lw=0.8)
    tt = np.linspace(u - 0.12, u, 50)
    ax.plot(tt, r_anchor + rp * (tt - u), color="#b22222", lw=1.3, ls=":",
            label=r"repricing pressure $r'$ (forward tangent)")
    ax.scatter([u], [r_anchor], color="k", zorder=5)
    ax.annotate("anchor (u = 80%, r = 4%)", (u, r_anchor),
                textcoords="offset points", xytext=(-12, 8), ha="right", fontsize=8)
    ax.set_xlabel("utilization u")
    ax.set_ylabel("rate r(u)")
    ax.set_title("Venue C: complementary-energy decomposition at u = 80%")
    ax.set_xlim(0.0, u * 1.02)
    ax.set_ylim(0.0, r_anchor * 1.25)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip the /CreationDate timestamp so the PDF is byte-reproducible
    # (only /CreationDate varies between runs; /Producer is stable).
    fig.savefig(out_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out_path


def verify_protected():
    """Sanity check: reuse the curve code to reproduce the paper's protected
    pre-trade rates at u0 = 85%."""
    venues = build_venues(0.85)
    print("VERIFY -- protected pre-trade rates at u0 = 85% (reusing curve code):")
    ok = True
    for v, key in zip(venues, ("A", "B", "C")):
        r = v.rate(0.85)
        exp = PROTECTED[key]
        match = abs(r - exp) < 5e-4
        ok = ok and match
        print(f"  {v.name:18s} r(0.85) = {r * 100:7.2f}%   "
              f"(paper {exp * 100:5.2f}%)  {'OK' if match else 'MISMATCH'}")
    print(f"  -> {'all protected rates reproduced' if ok else 'MISMATCH DETECTED'}\n")
    return ok


def main():
    make_fig = "--no-figure" not in sys.argv

    print("=" * 78)
    print("g-diagnostic: complementary energy g and forward repricing at u = 80%")
    print("=" * 78)
    print(f"S = {S:.0f}, anchor u = {U:.0%}, r0 = {R0:.0%}, "
          f"k1 = {K1}, k2 = {K2:.8g}  (from builder defaults; not recomputed here)\n")

    verify_protected()

    venues = build_venues(U)
    rows = [diagnostic_row(v) for v in venues]

    print("Diagnostic table (g_curv = accumulated convexity; r', S*g', B*dr = forward):\n")
    print(render_plain(rows))
    print()

    OUT_TABLE_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE_MD.write_text(render_md(rows), encoding="utf-8")
    OUT_TABLE_TEX.write_text(render_tex(rows), encoding="utf-8")
    print(f"Saved Markdown table -> {OUT_TABLE_MD}")
    print(f"Saved LaTeX table    -> {OUT_TABLE_TEX}")
    if make_fig:
        make_figure(venues[2], OUT_FIGURE)
        print(f"Saved figure         -> {OUT_FIGURE}")

    print()
    print("-" * 78)
    print("READING (accumulated vs forward -- reported side by side, no ranking):")
    print("  * g_curv is the convexity ACCUMULATED from 0 up to u = 80%.")
    print("    The kinked venue is exactly linear below its kink, so g_curv = 0,")
    print("    yet it sits at a stiffness break and carries the LARGEST forward")
    print("    repricing B*dr once u moves past 80%.")
    print("  * The barriers carry g_curv > 0 (accumulated curvature) but SMALLER")
    print("    forward B*dr at this anchor.")
    print("  These are different quantities; the table reports both columns and")
    print("  deliberately does not rank the curves on either alone.")
    print("-" * 78)


if __name__ == "__main__":
    main()
