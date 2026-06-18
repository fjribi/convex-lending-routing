# Convex Lending Routing

Interactive companion to the paper **_Designing DeFi Lending Rate Curves from
Scarcity Potentials_** (F. Jribi, 2026).

The app has three views, switched from the sidebar:

- **Curve Explorer.** Compare lending rate-curve designs (kinked
  Aave/Compound-style vs. calibrated log- and second-order barrier curves),
  their convex potentials, the state-space geometry of the integrated potential
  `C(B, S)`, and the dual `(rate, capacity-relief)` space, with a
  transaction-impact scenario panel.
- **Routing Optimizer.** Allocate a borrow across venues under four strategies
  (cheapest rate, equal split, congestion / Beckmann routing, and private-cost
  routing). The optimal strategies are solved with **dual bisection** on the
  Lagrange multipliers, handling kink discontinuities via a monotone
  generalized inverse. (Refinancing across venues is analyzed in the paper, not
  exposed as a strategy in this view.)
- **Stress Diagnostic.** Read the dual coordinate `g = Φ*(r)` off the same
  convex potential: its affine/convexity split (`g_lin`, `g_curv`) and the
  forward-repricing stock effect `S·g' = B·r'`, including the "same rate,
  different stress" comparison from the paper's Table 4.

<!-- TODO: add live demo URL once deployed to Streamlit Cloud -->
**Live demo:** _coming soon_

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the paper's routing experiments

The solver is a standalone module. To rerun the Section 9 numerical
experiments and regenerate the routing figures:

```bash
python routing_optimizer.py            # print all scenarios
python routing_optimizer.py --figures  # also write the figures
```

## Paper & write-up

<!-- TODO: fill in DOI (ResearchGate / SSRN / Zenodo) and Medium article links on publication -->
- Paper (preprint + DOI): _coming soon_
- Plain-language summary (Medium): _coming soon_

## Notes

- Public demo accompanying the preprint *Designing DeFi Lending Rate Curves
  from Scarcity Potentials* (F. Jribi, 2026).
- `routing_optimizer.py` and `g_diagnostic.py` are self-contained modules; the
  app imports them directly (no dependencies beyond `requirements.txt`).
- The demo runs with no authentication.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The
accompanying paper and figures are © 2026 F. Jribi, all rights reserved unless
stated otherwise in the paper.
