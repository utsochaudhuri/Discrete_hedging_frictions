# Discrete Option Hedging Under Market Frictions

A computational study of option hedging when rebalancing is discrete and trading is costly. The project develops a sequence of hedging strategies from the classical Black-Scholes delta hedge to a neural-network deep hedge and evaluates each under both constant-volatility (Geometric Brownian Motion) and stochastic-volatility (Heston) dynamics.

Supervised research conducted with Dr. Paul Johnson, University of Manchester.

## Overview

Black-Scholes theory guarantees that a short option position can be replicated perfectly through continuous, costless trading in the underlying asset. Real markets violate both assumptions: a hedger can only rebalance at discrete points in time, and every trade incurs a cost. As a result the terminal profit and loss of the hedged portfolio is a random variable rather than identically zero.

This project quantifies how different hedging strategies control that residual risk, measured throughout by the expected squared hedge error,

```
E[Π_T²] = Var(Π_T) + E[Π_T]²,
```

where Π_T denotes the terminal profit and loss of the hedged portfolio. The central question is how the choice of hedge ratio and rebalancing rule affects this quantity, and whether data-driven methods can outperform the classical delta hedge once the idealised assumptions are removed.

The work proceeds through three hedge ratios: the Black-Scholes delta, the quadratic (mean-variance) hedge, and the deep neural hedge where each is studied under GBM and then under Heston dynamics.

## Theoretical Framework

### Price dynamics

Under Geometric Brownian Motion the asset follows

```
dS = μS dt + σS dW,
```

simulated in logarithmic form for numerical stability. Under the Heston model the variance is itself stochastic:

```
dS = μS dt + √v S dW₁,
dv = κ(θ − v) dt + ξ√v dW₂,     Corr(dW₁, dW₂) = ρ.
```

Here v is the instantaneous variance, κ the speed of mean reversion, θ the long-run variance, ξ the volatility of volatility, and ρ the leverage correlation, taken negative so that volatility rises as the asset falls. The variance process is discretised with a full-truncation Euler scheme to preserve non-negativity.

### The hedged portfolio

The hedger sells a European call and holds Δ units of the underlying, financed by borrowing at the risk-free rate. At maturity the portfolio value is

```
Π_T = Δ_last · S_T
      − (Δ₀ S₀ − C₀) · e^{rT}
      − Σᵢ ΔΔᵢ · S_{tᵢ} · e^{r(T − tᵢ)}
      − max(S_T − K, 0)
      − transaction costs,
```

comprising the terminal value of the share holding, repayment of the initial financing loan, the compounded cost of each rebalancing adjustment, the option payoff, and proportional transaction costs levied at entry, at each rebalance, and at exit.

### Hedge ratios

The **Black-Scholes delta**, Δ = N(d₁), is the continuous-time replicating ratio and is optimal only in the frictionless continuous limit.

The **quadratic (mean-variance) hedge** is the ratio that minimises E[Π_T²] for a fixed discrete schedule. It admits a regression representation,

```
ξᵢ = Cov(C_T, S_{tᵢ₊₁} − S_{tᵢ} e^{rΔt}) / Var(S_{tᵢ₊₁} − S_{tᵢ} e^{rΔt}),
```

estimated by conditional Monte Carlo: paths are grouped by the prevailing asset price and a regression is fitted within each group. The resulting ratio is the best linear predictor of the terminal payoff from the asset's move over the current interval.

The **deep hedge** parameterises the hedge ratio as a feedforward neural network trained by gradient descent to minimise E[Π_T²] directly. Under GBM the network observes the time remaining and the current price; under Heston it additionally observes the implied volatility, so that it conditions on the same information available to a market participant without requiring direct observation of the latent variance.

### Rebalancing rules

Two rebalancing rules are studied. **Calendar rebalancing** adjusts the hedge at n equally spaced times. **Delta-band rebalancing** adjusts only when the hedge ratio drifts beyond a threshold ε from the position currently held, concentrating trades where the hedge is most sensitive.

### Implied volatility surface

The Heston hedger prices and hedges from a precomputed implied-volatility surface defined over moneyness and time to expiry. This surface is the bridge between the true data-generating process and the information a hedger actually acts upon: the asset evolves under Heston, but the hedger, like a real desk, does not observe the latent variance directly and instead reads an implied volatility from a quoted surface. Constructing that surface correctly is therefore central to the fidelity of the whole Heston experiment.

**Pricing under Heston via Fourier inversion.** The Heston model admits no closed-form call price, but its characteristic function is known in closed form, which allows pricing by Fourier inversion. The implementation uses the Lewis (2001) representation. Writing x = log(S/K) for the log-moneyness, the call price is

```
C = S − (√(S K e^{−rT}) / π) ∫₀^∞ Re[ e^{−iux} φ(u − i/2) / (u² + ¼) ] du,
```

where φ is the Heston characteristic function of the log-asset. The integrand is evaluated along the contour shifted to u − i/2, which places the inversion exactly between the two poles of the problem and removes the branch-cut discontinuities of the complex logarithm that destabilise the naive Heston formula. The damping factor 1/(u² + ¼) is a direct consequence of this contour choice and guarantees that the integrand decays rapidly, so the semi-infinite integral can be truncated at a finite upper limit without material error.

The characteristic function is assembled from the standard Heston coefficients. With

```
d = √( (κ − ρξ i u)² + ξ²(u² + i u) ),
g = (κ − ρξ i u − d) / (κ − ρξ i u + d),
```

the time- and variance-dependent terms are

```
C(u,T) = r i u T + (κθ / ξ²) [ (κ − ρξ i u − d) T − 2 log( (1 − g e^{−dT}) / (1 − g) ) ],
D(u,T) = ((κ − ρξ i u − d) / ξ²) · (1 − e^{−dT}) / (1 − g e^{−dT}),
φ(u)   = exp( C(u,T) + D(u,T) · v₀ ).
```

Here d arises from solving the Heston pricing equation in Fourier space and encodes the interaction between mean reversion and the frequency variable; g governs the term structure, controlling how the influence of the current variance decays toward its long-run level; C collects the contributions of the risk-free rate and the mean reversion of variance; and D measures how the current variance v₀ propagates into the price. The computed price is floored at its no-arbitrage intrinsic value max(S − K e^{−rT}, 0).

**Inversion to implied volatility.** Each Heston price is converted to a Black-Scholes implied volatility by solving

```
C_BS(σ) − C_Heston = 0
```

for σ, using Brent's method on the monotone map σ ↦ C_BS(σ). Repeating this across a grid of moneyness and maturity values yields the surface, which is wrapped in a regular-grid interpolator so that any (moneyness, time-to-expiry) query during hedging returns an implied volatility in constant time. Because the surface is generated from Heston prices, it reproduces the characteristic volatility smile and term structure of stochastic-volatility models, in particular the asymmetric skew induced by the negative correlation ρ, which is precisely the structure the delta hedger is forced to rely on and the deep hedger learns to see past.

![Heston implied volatility surface](figures/vol_surface_K100_r5pct_kappa2.0_theta0.04_xi0.3_rho0.7.png)

*Implied volatility surface over moneyness and time to expiry, generated by inverting Heston prices through Black-Scholes. The skew across moneyness and its flattening with maturity are the imprint of the negative leverage correlation and mean reversion.*

## Repository Structure

```
.
├── main.py                               GBM paths and delta hedge (calendar and delta-band)
├── stochastic_vol.py                     Heston paths and delta hedge (calendar and delta-band)
├── vol_surface.py                        Heston implied-volatility surface construction
├── strategy_comparison.py                Calendar versus delta-band comparison
├── delta_band_rebalancing.py             Early delta-band sweep (superseded)
├── heston_GBM_scaling.py                 Scaling laws for n* and ε* against cost
├── quadractic_hedge_lookup.py            Quadratic hedge: lookup-table construction
├── quadratic_vs_delta_hedge.py           Quadratic hedge: evaluation against delta
├── GBM_neural_network_hedge_train.py     Deep hedge training (GBM)
├── GBM_neural_vs_delta_hedge_trade.py    Deep hedge evaluation (GBM)
├── heston_neural_network_hedge_train.py  Deep hedge training (Heston)
├── heston_neural_vs_delta_hedge_trade.py Deep hedge evaluation (Heston)
├── models/                               Trained network weights (gbm/ and heston/)
├── pickles/                              Volatility surface and quadratic lookup tables
├── figures/                              Output figures
└── sensitivity_analysis/                Scaling-law figures
```

## Module Guide

**main.py** implements the GBM core. It provides the Black-Scholes pricer, and the functions `hedge_portfolio_calendar` and `hedge_portfolio_delta`, which return the distribution of Π_T across simulated paths under calendar and delta-band rebalancing.

**stochastic_vol.py** provides the Heston counterpart, simulating correlated price and variance paths and computing hedge ratios from the implied-volatility surface, with matching calendar and delta-band routines.

**vol_surface.py** constructs and serialises the implied-volatility surface interpolator on which all Heston code depends. It must be run before any Heston module if the serialised surface is absent.

**heston_GBM_scaling.py** estimates the power-law dependence of the optimal rebalancing frequency and the optimal band width on the transaction cost, for both models, and renders the relationships on logarithmic axes.

**quadractic_hedge_lookup.py** constructs, for each rebalancing frequency, a lookup of the mean-variance hedge ratio against price by binned regression on simulated training paths, and serialises the result. **quadratic_vs_delta_hedge.py** loads these tables, applies them to independent evaluation paths, and compares performance against the delta hedge.

The four deep-hedge modules define the network, train one model per rebalancing frequency by minimising E[Π_T²] subject to a soft constraint on the hedge ratio, and evaluate the trained models against the delta hedge on independent paths. Trained weights are written to `models/`.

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
```

Unless otherwise specified the experiments use S₀ = K = 100, r = 0.05, and a one-year horizon of 252 trading days, with 100,000 to 500,000 Monte Carlo paths. The GBM experiments use σ = 0.1; the Heston experiments use v₀ = θ = 0.04, κ = 2, ξ = 0.3, and ρ = −0.7.

## Results

**Scaling laws.** The optimal calendar rebalancing frequency scales with transaction cost as n* ∝ c^(−1.5). The optimal delta-band width scales as ε* ∝ c^β, with β ≈ 0.78 under GBM and ≈ 0.64 under Heston. Both exponents exceed the 1/3 value predicted by the Whalley-Wilmott asymptotic analysis; the discrepancy is consistent with the finite magnitude of the costs considered, the squared-error objective, and the discrete daily observation of the hedge.

**Quadratic hedge.** Under GBM the mean-variance hedge does not improve on the delta hedge. The theoretical gain is small relative to the approximation error introduced by binning and interpolating the regression, so the two are statistically indistinguishable. This negative result motivates the use of a more expressive function approximator.

**Deep hedge under GBM.** The network matches the delta hedge across all rebalancing frequencies and marginally improves on it at high frequency. It recovers the Black-Scholes delta purely by minimising hedge error, without access to the closed-form hedge ratio, confirming the validity of the training procedure.

![Deep hedge versus delta hedge under GBM](figures/gbm_neural_vs_delta.png)

*Expected squared hedge error against rebalancing frequency under GBM. The deep hedge tracks the delta hedge across all frequencies, confirming that it recovers the Black-Scholes ratio from hedge-error minimisation alone.*

**Deep hedge under Heston.** The network outperforms the delta hedge by approximately 20 to 35 percent at every rebalancing frequency, and the advantage does not diminish as rebalancing becomes more frequent. Because the delta hedge relies on implied volatility as a proxy for the latent instantaneous variance, it retains a model-misspecification error that no increase in rebalancing frequency can eliminate. The deep hedge learns hedge ratios adapted to the true dynamics and reduces this residual error.

![Deep hedge versus delta hedge under Heston](figures/heston_neural_vs_delta.png)

*Expected squared hedge error against rebalancing frequency under Heston. The deep hedge improves on the delta hedge at every frequency, and the gap persists as rebalancing increases, reflecting the irreducible model-misspecification error carried by the delta hedge.*

Generated figures are collected in `figures/`, with scaling-law output in `sensitivity_analysis/`.

## Planned Extensions

The immediate next step is validation on historical market data obtained through LSEG Workspace, replacing simulated paths with realised price histories to assess out-of-model robustness. A further extension introduces the Bates model, adding jump-diffusion to the Heston dynamics in order to test each strategy against discontinuous price movements. A final direction replaces the symmetric squared-error objective with an asymmetric or utility-based criterion that penalises shortfalls more heavily than surpluses, bringing the objective closer to a hedger's true risk preference.

## Limitations

All results are conditional on the assumed price dynamics. Large discontinuous movements are not represented by the continuous diffusion models used here and require the jump-diffusion extension described above. Monte Carlo estimates are subject to sampling error, and reported differences within a fraction of a percent should be interpreted with corresponding caution.
