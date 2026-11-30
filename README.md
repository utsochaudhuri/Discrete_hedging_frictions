# Discrete Option Hedging under Transaction Costs

A computational study comparing three hedging strategies for European call options when rebalancing is discrete and trading is costly: the Black--Scholes delta hedge, the quadratic (mean-variance) hedge, and a deep hedging neural network. Each strategy is evaluated under both GBM and Heston stochastic volatility dynamics, with an out-of-sample validation on real AAPL equity data.

Supervised research conducted with Dr. Paul Johnson, University of Manchester.

The full research paper is available in **Discrete_Hedge_Project.pdf**. The LaTeX source and figures are in `latex_writeup/`.

## Overview

Black--Scholes theory guarantees perfect replication through continuous, costless trading. Real markets violate both assumptions: hedgers rebalance at discrete intervals, and every trade incurs a cost. The terminal P&L of the hedged portfolio is therefore a random variable rather than identically zero. This project quantifies how three hedging strategies control that residual risk, measured by expected squared hedge error E[Pi_T^2], and whether data-driven methods can outperform the classical delta once idealised assumptions are removed.

The theoretical framework, derivations, and full methodology are covered in the research paper. This README focuses on the codebase, results, and practical takeaways.

<p align="center">
  <img src="figures/Vol_surface_comparison.png" alt="AAPL vs Heston implied volatility surfaces" width="800"/>
</p>

## Strategies

**Black--Scholes delta** -- the continuous-time replicating ratio, optimal only in the frictionless continuous limit. Under Heston, the hedger reads implied volatility from a precomputed surface (Lewis 2001 Fourier inversion) rather than observing the latent variance directly.

**Quadratic (mean-variance) hedge** -- chooses hedge ratios by binned conditional regression on simulated paths (Schweizer 1995), minimising E[Pi_T^2] interval by interval.

**Deep hedge** -- a feedforward neural network trained end-to-end to minimise E[Pi_T^2] across the full hedging sequence (Buehler et al. 2019). Under Heston, the network additionally receives implied volatility as an input.

Two rebalancing rules are studied throughout: **calendar rebalancing** (fixed schedule) and **delta-band rebalancing** (trade only when the hedge ratio drifts beyond a threshold).

## Key Results

| Setting | Delta | Quadratic | Neural | Neural improvement |
|---------|-------|-----------|--------|--------------------|
| GBM (n=126, c=0.001) | 0.31 | 0.49 | **0.29** | ~6% |
| Heston (n=126, c=0.001) | 4.78 | -- | **2.46** | **49%** |
| AAPL calibrated (n=10) | 8.57 | -- | **1.96** | **77%** |

- Under GBM, all three strategies perform comparably, confirming the delta is near-optimal when the model is correctly specified.
- Under Heston, the neural hedge outperforms the delta by **20-49%**, with the gap widening at higher rebalancing frequencies as model misspecification becomes the dominant error source.
- The quadratic hedge does not improve on the delta under GBM. Binning discretisation error offsets the theoretical gain.
- Scaling laws for optimal hedging parameters (n* vs c, epsilon* vs c) are broadly consistent with Whalley-Wilmott asymptotic predictions, with steeper exponents reflecting finite costs and the squared-error objective.
- **Real data validation**: a neural network trained entirely on calibrated synthetic Heston paths (moment-matched to AAPL 2020-2024) outperforms the delta by 36-77% on held-out 2025 AAPL data it never saw during training. An uncalibrated model fails, demonstrating that calibration is essential.

## Repository Structure

```
.
├── Discrete_Hedge_Project.pdf              Full research paper
├── latex_writeup/                          LaTeX source and figures for the paper
├── main.py                                 GBM paths and delta hedge (calendar + delta-band)
├── stochastic_vol.py                       Heston paths and delta hedge (calendar + delta-band)
├── vol_surface.py                          Heston implied-volatility surface (Lewis 2001)
├── strategy_comparison.py                  Calendar vs delta-band comparison
├── heston_GBM_scaling.py                   Scaling laws: n* and epsilon* vs cost
├── quadractic_hedge_lookup.py              Quadratic hedge: lookup-table construction
├── quadratic_hedge_explanation.py          Quadratic hedge: pedagogical walkthrough
├── quadratic_vs_delta_hedge.py             Quadratic hedge: evaluation against delta
├── GBM_neural_network_hedge_train.py       Deep hedge training (GBM)
├── GBM_neural_vs_delta_hedge_trade.py      Deep hedge evaluation (GBM)
├── heston_neural_network_hedge_train.py    Deep hedge training (Heston)
├── heston_neural_vs_delta_hedge_trade.py   Deep hedge evaluation (Heston)
├── real_data_parameter_estimate.py         Heston moment-matching calibration to AAPL
├── real_data_comp.py                       Real data: uncalibrated vs calibrated evaluation
├── lseg_data_pull.py                       AAPL data retrieval
├── latex_code.py                           Figure generation for the paper
├── models/                                 Trained network weights (gbm/ and heston/)
├── pickles/                                Serialised vol surfaces and quadratic lookup tables
├── csv/                                    Intermediate data outputs
├── figures/                                Output figures
├── sensitivity_analysis/                   Scaling-law figures
└── references.bib                          BibTeX references
```

## Usage

```bash
pip install numpy scipy matplotlib torch
```

```bash
# Construct the volatility surface (prerequisite for all Heston modules)
python vol_surface.py

# Baselines and scaling laws
python main.py
python stochastic_vol.py
python strategy_comparison.py
python heston_GBM_scaling.py

# Quadratic hedge
python quadractic_hedge_lookup.py
python quadratic_vs_delta_hedge.py

# Deep hedge
python GBM_neural_network_hedge_train.py
python GBM_neural_vs_delta_hedge_trade.py
python heston_neural_network_hedge_train.py
python heston_neural_vs_delta_hedge_trade.py

# Real data validation
python real_data_parameter_estimate.py
python real_data_comp.py
```

Default parameters: S_0 = K = 100, r = 0.05, sigma = 0.1 (GBM), one-year horizon of 252 trading days, 100,000 paths. Heston defaults: v_0 = 0.04, kappa = 2, theta = 0.04, xi = 0.3, rho = -0.7.

## Limitations

- The benchmark under Heston is the Black--Scholes delta with implied volatility, not the theoretically optimal Heston delta (which requires knowledge of the latent variance). The neural hedge's improvement is measured against this suboptimal comparator.
- Training at n=252 (daily hedging) was not feasible due to memory constraints from backpropagating through 252 sequential layers.
- Transaction costs are modelled as proportional to trade size. Real markets also feature fixed per-trade costs, variable bid-ask spreads, and market impact.
- The quadratic hedge uses a binned lookup table that scales poorly to higher dimensions and degrades at high rebalancing frequencies.
- Real data validation covers a single liquid equity (AAPL) over a relatively benign 2025 test period. Performance on less liquid assets or during market stress is untested.
- Calibration uses moment matching on five parameters. Fitting the full implied volatility surface would likely improve out-of-sample transfer.

## Future Research Directions

- **Multi-asset portfolios**: extending the neural hedge to multiple underlyings, where the lookup-table approach becomes impractical and the neural architecture should show its largest relative advantage.
- **Richer stochastic models**: jump-diffusion (Merton 1976) and rough volatility models would introduce features that make analytic hedging harder, potentially widening the neural hedge's edge.
- **Tail-risk objectives**: replacing E[Pi_T^2] with CVaR or asymmetric loss functions that penalise large losses more heavily, aligning the objective with practical risk limits.
- **Recurrent/attention architectures**: LSTMs or Transformers that condition on path history, potentially capturing momentum or serial dependence the feedforward network misses.
- **Online learning**: updating hedge ratios in real time as new data arrives, adapting to regime changes without explicit recalibration.
- **Vega hedging**: adding a second instrument (variance swap or another option) to learn joint delta-vega hedge ratios.