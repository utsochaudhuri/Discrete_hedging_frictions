import numpy as np
from scipy.stats import norm
import pickle

# Initialising parameters
time_horizon = 252
delta_t = 1
mu = 0.05 / 252          # 5% annualised return
init_price = 100
random_walks = 100000
r = 0.05                  # risk-free rate for Black-Scholes
K = 100                   # strike price of call option
c = 0.001                 # transaction cost
kappa = 2                 # mean reversion speed of variance
theta = 0.04              # long-run variance (equiv. to 20% vol)
xi = 0.3                  # volatility of volatility
v0 = 0.04                 # initial variance (equiv. to 20% vol)
rho = -0.7                # correlation between asset and variance shocks

# Black-Scholes call price and delta
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta


def heston_model(vol_surface, random_walks=100000, mu=0.05/252,
                 r=0.05, K=100, init_price=100, time_horizon=252,
                 delta_t=1, rho=-0.7, kappa=2, theta=0.04, xi=0.3, v0=0.04):
    """
    Simulates Heston stochastic volatility paths via Euler-Maruyama.
    Uses the precomputed implied vol surface to compute BS delta at each step,
    so the hedger behaves like a real trader observing market-consistent implied vols
    rather than having oracle access to the true instantaneous variance.
    """

    # Generate correlated Brownian shocks via Cholesky decomposition
    # Z1, Z2 are independent standard normals
    # dw2 = rho*Z1 + sqrt(1-rho^2)*Z2 gives Corr(dw1, dw2) = rho
    Z1 = np.random.normal(size=(random_walks, time_horizon))
    Z2 = np.random.normal(size=(random_walks, time_horizon))
    dw1 = Z1
    dw2 = rho * Z1 + np.sqrt(1 - rho**2) * Z2

    # Initialise arrays for price paths, variance paths, call prices, deltas
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    volatility_walks = np.zeros((random_walks, time_horizon))
    volatility_walks[:, 0] = v0
    call_prices = np.zeros((random_walks, time_horizon))
    deltas = np.zeros((random_walks, time_horizon))

    # Day 0: ATM, full year to expiry — look up implied vol at moneyness=1, T=1
    sigma_0 = float(vol_surface([[1.0, 1.0]]))
    call_prices[:, 0], deltas[:, 0] = black_scholes_call(
        init_price, K, time_horizon / 252, r, sigma_0)

    dt = 1 / 252  # variance parameters are annualised so steps must be in years
    for i in range(1, time_horizon):
        # Euler-Maruyama step for stock price (log form for numerical stability)
        # S(i+1) = S(i) * exp((mu - v/2)*dt + sqrt(v)*sqrt(dt)*dw1)
        price_walks[:, i] = (price_walks[:, i-1] *
            np.exp((mu - 0.5 * volatility_walks[:, i-1]) * dt +
                   np.sqrt(volatility_walks[:, i-1]) * np.sqrt(dt) * dw1[:, i-1]))

        # Euler-Maruyama step for variance process
        # v(i+1) = v(i) + kappa*(theta - v(i))*dt + xi*sqrt(v)*sqrt(dt)*dw2
        # Full truncation: clip to zero if variance goes negative (numerical artefact)
        volatility_walks[:, i] = np.maximum(
            volatility_walks[:, i-1] +
            kappa * (theta - volatility_walks[:, i-1]) * dt +
            xi * np.sqrt(volatility_walks[:, i-1]) * np.sqrt(dt) * dw2[:, i-1], 0)

        # Look up implied vol from the precomputed surface
        # moneyness = S/K tells us where we are relative to the strike
        # T_remaining = time left to expiry in years
        moneyness = price_walks[:, i] / K
        T_remaining = (time_horizon - i) / 252
        points = np.column_stack([moneyness, np.full(random_walks, T_remaining)])
        sigma_implied = vol_surface(points)  # shape (random_walks,)
        # Compute BS call price and delta using market-consistent implied vol
        # this is what a real trader would do: observe the market price,
        # back out implied vol, use that vol to compute their hedge ratio
        call_prices[:, i], deltas[:, i] = black_scholes_call(
            price_walks[:, i], K, T_remaining, r, sigma_implied)

    return price_walks, volatility_walks, call_prices, deltas


def heston_hedge_portfolio_calendar(n, vol_surface, random_walks=100000,
                                    mu=0.05/252, r=0.05, K=100, init_price=100,
                                    time_horizon=252, delta_t=1, c=0.001,
                                    rho=-0.7, kappa=2, theta=0.04, xi=0.3, v0=0.04):
    """
    Runs the Heston simulation and computes terminal portfolio P&L
    under fixed-interval calendar rebalancing with N equally spaced rebalances.
    Transaction costs applied at initial purchase, each rebalance, and final sale.
    """

    # Generate Heston paths — pass vol_surface through so heston_model can use it
    price_walks, volatility_walks, call_prices, deltas = heston_model(
        vol_surface, random_walks=random_walks, mu=mu, r=r, K=K,
        init_price=init_price, time_horizon=time_horizon, delta_t=delta_t,
        rho=rho, kappa=kappa, theta=theta, xi=xi, v0=v0)

    delta_0 = deltas[0, 0]          # initial delta, same for all paths
    sigma_0 = float(vol_surface([[1.0, 1.0]]))
    call_price_0, _ = black_scholes_call(init_price, K, time_horizon / 252, r, sigma_0)
    pi_t_n = np.zeros(random_walks)

    if n == 1:
        # Static hedge: buy delta_0 shares at day 0, never rebalance
        pi_t_n = (delta_0 * price_walks[:, -1]
                  - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                  - np.maximum(price_walks[:, -1] - K, 0))

        # Transaction costs: initial purchase + final sale
        transaction_cost = (c * delta_0 * init_price
                            + c * delta_0 * price_walks[:, -1])
        pi_t_n -= transaction_cost

    else:
        # N>1: rebalance at equally spaced interior points
        poi = np.linspace(0, time_horizon - 1, n + 1, dtype=int)[1:-1]
        poi_with_start = np.concatenate([[0], poi])

        # delta_diffs: change in delta at each rebalance — drives loan adjustments
        delta_diffs = np.diff(deltas[:, poi_with_start], axis=1)
        nth_prices = price_walks[:, poi]

        # time_value: each loan adjustment compounds forward to maturity
        time_value = np.exp(r * (time_horizon - poi) / 252)

        # Terminal P&L: final share value - initial loan at maturity
        #               - rebalancing loan adjustments - option payoff
        pi_t_n = (deltas[:, poi[-1]] * price_walks[:, -1]
                  - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                  - np.sum(delta_diffs * nth_prices * time_value, axis=1)
                  - np.maximum(price_walks[:, -1] - K, 0))

        # Transaction costs: initial purchase + all rebalancing trades + final sale
        transaction_cost = (c * delta_0 * init_price
                            + c * np.sum(np.abs(delta_diffs) * nth_prices, axis=1)
                            + c * deltas[:, poi[-1]] * price_walks[:, -1])

        pi_t_n -= transaction_cost

    return pi_t_n


def heston_hedge_portfolio_delta(epsilon, vol_surface, random_walks=100000,
                                    mu=0.05/252, r=0.05, K=100, init_price=100,
                                    time_horizon=252, delta_t=1, c=0.001,
                                    rho=-0.7, kappa=2, theta=0.04, xi=0.3, v0=0.04):
    """
    Runs the Heston simulation and computes terminal portfolio P&L
    under delta-band rebalancing — only rebalances when delta drifts
    beyond epsilon from the currently held delta.
    Transaction costs applied at initial purchase, each rebalance, and final sale.
    """

    # Generate Heston paths — all deltas already use market-consistent implied vol
    price_walks, volatility_walks, call_prices, deltas = heston_model(
        vol_surface, random_walks=random_walks, mu=mu, r=r, K=K,
        init_price=init_price, time_horizon=time_horizon, delta_t=delta_t,
        rho=rho, kappa=kappa, theta=theta, xi=xi, v0=v0)

    delta_0 = deltas[0, 0]            # initial delta, same for all paths
    call_price_0 = call_prices[0, 0]  # initial call price, same for all paths

    # delta_held tracks the current share position for each path
    # only updates when the rebalance threshold is breached
    delta_held = deltas[:, 0].copy()
    sum_value_changes = np.zeros((random_walks, time_horizon - 1))
    cum_transaction_cost = np.zeros(random_walks)

    for i in range(1, time_horizon):
        delta_current = deltas[:, i]

        # rebalance only paths where delta has drifted beyond epsilon
        rebalance_mask = np.abs(delta_current - delta_held) > epsilon

        # loan adjustment for rebalancing paths — compounded forward to maturity
        sum_value_changes[:, i-1][rebalance_mask] = (
            (delta_current - delta_held)[rebalance_mask] *
            price_walks[:, i][rebalance_mask] *
            np.exp(r * (time_horizon - i) / 252))

        # transaction cost for rebalancing paths — proportional to trade size
        cum_transaction_cost[rebalance_mask] += (
            c * np.abs(delta_current - delta_held)[rebalance_mask] *
            price_walks[:, i][rebalance_mask])

        # update held delta only for paths that rebalanced
        delta_held[rebalance_mask] = delta_current[rebalance_mask]

    # terminal P&L: final share value - initial loan at maturity
    #               - all rebalancing loan adjustments - option payoff
    pi_t_n = (delta_held * price_walks[:, -1]
              - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
              - np.sum(sum_value_changes, axis=1)
              - np.maximum(price_walks[:, -1] - K, 0))

    # transaction costs: initial purchase + all rebalancing trades + final sale
    transaction_cost = (cum_transaction_cost
                        + c * delta_0 * init_price
                        + c * delta_held * price_walks[:, -1])

    pi_t_n -= transaction_cost

    return pi_t_n
    

if __name__ == "__main__":
    # Load precomputed vol surface — built once in vol_surface.py
    with open('pickles/vol_surface_K100_r5pct_v00.04_kappa2.0_theta0.04_xi0.3_rho0.7.pkl', 'rb') as f:
        surface_data = pickle.load(f)
    vol_surface = surface_data['interpolator']

    import matplotlib.pyplot as plt
    import numpy as np

    n_values = [1, 2, 4, 5, 10, 21, 63, 126, 252] # Number of times the portfolio is hedged
    epsilons = [0.0025, 0.005, 0.0075, 0.01, 0.02]
    c = 0.001

    # --- Calendar rebalancing under Heston ---
    print("\n=== Heston Calendar Rebalancing ===")
    calendar_results = []
    for n in n_values:
        pi_t = heston_hedge_portfolio_calendar(n, vol_surface)
        std = np.std(pi_t)
        mean = np.mean(pi_t)
        eshe = std**2 + mean**2
        calendar_results.append({'n': n, 'std': std, 'mean': mean, 'eshe': eshe})
        print(f"n={n}: std={std:.4f}, mean={mean:.4f}, E[Pi^2]={eshe:.4f}")

    best_calendar = min(calendar_results, key=lambda x: x['eshe'])
    print(f"\nBest calendar: n*={best_calendar['n']}, E[Pi^2]={best_calendar['eshe']:.4f}")

    # --- Delta-band rebalancing under Heston ---
    print("\n=== Heston Delta-Band Rebalancing ===")
    delta_results = []
    for epsilon in epsilons:
        pi_t = heston_hedge_portfolio_delta(epsilon, vol_surface)
        std = np.std(pi_t)
        mean = np.mean(pi_t)
        eshe = std**2 + mean**2
        delta_results.append({'epsilon': epsilon, 'std': std, 'mean': mean, 'eshe': eshe})
        print(f"epsilon={epsilon:.3f}: std={std:.4f}, mean={mean:.4f}, E[Pi^2]={eshe:.4f}")

    best_delta = min(delta_results, key=lambda x: x['eshe'])
    print(f"\nBest delta-band: epsilon*={best_delta['epsilon']:.3f}, E[Pi^2]={best_delta['eshe']:.4f}")

    # --- Convergence slope for Heston calendar ---
    stds_calendar = np.array([r['std'] for r in calendar_results])
    slope, _ = np.polyfit(np.log(n_values), np.log(stds_calendar), 1)
    print(f"\nHeston calendar convergence slope: {slope:.4f}")
    print(f"GBM baseline slope for comparison: -0.4727")

    # --- Summary comparison table ---
    print("\n=== Head-to-Head Summary ===")
    print(f"{'Strategy':<30} {'Best E[Pi^2]':<15} {'Optimal param'}")
    print(f"{'Heston calendar':<30} {best_calendar['eshe']:<15.4f} n*={best_calendar['n']}")
    print(f"{'Heston delta-band':<30} {best_delta['eshe']:<15.4f} epsilon*={best_delta['epsilon']:.3f}")
    winner = "delta-band" if best_delta['eshe'] < best_calendar['eshe'] else "calendar"
    margin = abs(best_delta['eshe'] - best_calendar['eshe'])
    print(f"\nWinner: {winner} by margin of {margin:.4f}")

    # --- Plot 1: log-log std vs N for Heston vs GBM ---
    gbm_stds = [5.93, 4.39, 3.19, 2.90, 2.09, 1.47, 0.87, 0.62, 0.44]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Heston vs GBM Discrete Hedging Comparison', fontsize=13)

    axes[0].loglog(n_values, stds_calendar, marker='o', color='red', label='Heston (implied vol delta)')
    axes[0].loglog(n_values, gbm_stds, marker='o', color='blue', label='GBM (fixed sigma delta)')
    axes[0].set_xlabel('N (rebalances)')
    axes[0].set_ylabel('Std of Pi_T')
    axes[0].set_title('Convergence: Heston vs GBM')
    axes[0].legend()
    axes[0].grid(True, which='both', alpha=0.3)

    # --- Plot 2: E[Pi^2] vs epsilon for delta-band under Heston ---
    delta_eshes = [r['eshe'] for r in delta_results]
    axes[1].plot(epsilons, delta_eshes, marker='o', color='red', label='Heston delta-band')
    axes[1].axhline(y=best_calendar['eshe'], color='blue', linestyle='--',
                    label=f"Best Heston calendar (n*={best_calendar['n']}): {best_calendar['eshe']:.4f}")
    axes[1].set_xlabel('Epsilon')
    axes[1].set_ylabel('E[Pi_T^2]')
    axes[1].set_title('Delta-band vs Calendar under Heston')
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.savefig('figures/heston_vs_gbm_convergence_and_strategy.png', dpi=150, bbox_inches='tight')
    plt.show()