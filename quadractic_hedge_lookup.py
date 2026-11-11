import numpy as np
from scipy.stats import linregress
import pickle
from scipy.interpolate import interp1d

# Call option payoff function
def call_option_payoff(S, K):
    return np.maximum(S - K, 0)

def quadratic_hedge_lookup(n, random_walks=500000, sigma=0.2, mu=0.05/252,
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    xi_n_dict = {} # Nested dictionary to store xi values for each n and each interval (where key is n and value is another dictionary with key as interval index and value as xi value)
    # n=x: Hedging x number of times (with equal calendar rebalancing)
    if n == 1:
        # Excess return of stock over [t_{i}, t{i+1}] interval
        excess_return = price_walks[:, -1] - init_price * np.exp(r * time_horizon / 252)

        # Option payoff at maturity
        C_T = np.maximum(price_walks[:, -1] - K, 0)

        # Calculating xi value by regressing excess return on the option payoff
        xi_n1_0 = linregress(excess_return, C_T).slope
        xi_n_dict.update({1: {0: xi_n1_0}})

    else:
        # Excess return of stock over each [t_{i}, t{i+1}] interval
        intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
        dt = (intervals[1] - intervals[0]) / 252
        excess_return = price_walks[:, intervals[1:]] - price_walks[:, intervals[:-1]] * np.exp(r * dt)
        # Option payoff at maturity
        C_T = np.maximum(price_walks[:, -1] - K, 0)

        bin_edges = np.arange(50, 200, 5)
        inner = {}
        for i in range(n):
            if i == 0:
                # all paths start at same price so no binning needed
                xi_val = linregress(excess_return[:, 0], C_T).slope
                inner[0] = interp1d([50, 200], [xi_val, xi_val], fill_value='extrapolate')  # function is constant regardless of price
                continue

            prices_at_ti = price_walks[:, intervals[i]]
            bin_indices = np.digitize(prices_at_ti, bin_edges)

            print(f"  step {i}: price range [{prices_at_ti.min():.1f}, {prices_at_ti.max():.1f}]")
            print(f"  unique bin indices: {np.unique(bin_indices)[:10]}...")  # first 10

            bin_midpoints, xi_vals = [], []
            for b in np.unique(bin_indices):
                mask = bin_indices == b
                count = mask.sum()
                print(f"    bin {b}: {count} paths", end="")

                # guards to prevent bad bins from entering the regression set
                if b == 0 or b >= len(bin_edges):
                    print(" -> skipped (edge)")
                    continue
                if count < 50:
                    print(" -> skipped (too few)")
                    continue
                if np.ptp(excess_return[mask, i]) == 0:
                    print(" -> skipped (no variation)")
                    continue

                midpoint = (bin_edges[min(b, len(bin_edges)-1) - 1] + bin_edges[min(b, len(bin_edges)-1)]) / 2
                try:
                    xi_val = linregress(excess_return[mask, i], C_T[mask]).slope
                except ValueError:
                    xi_val = 0.0
                bin_midpoints.append(midpoint)
                xi_vals.append(xi_val)
            print(f"  survived: {len(bin_midpoints)} bins")

            # no usable bins at this step so we fall back to a constant
            if len(bin_midpoints) == 0:
                inner[i] = interp1d([50, 200], [0.5, 0.5], fill_value='extrapolate')
                continue
            inner[i] = interp1d(bin_midpoints, xi_vals, kind='linear', fill_value='extrapolate')

        xi_n_dict[n] = inner

    return xi_n_dict

# Initial parameters
time_horizon = 252
delta_t = 1
mu = 0.05 / 252 # 5% annualised return
sigma = 0.1 # 10% annualised volatility
daily_sigma = sigma / np.sqrt(252) # daily volatility
init_price = 100
random_walks = 500000
r = 0.05 # risk-free rate for Black-Scholes
K = 100 # strike price of call option for Black-Scholes
c = 0.001 # transaction cost

# Avoid running with 252 if time_horizon since certain bins only take on 0 value (so eror from identical value regression case)
n_values = [1, 2, 4, 5, 10, 21, 63, 126] # Number of times the portfolio is hedged

xi_lookup = {}
np.random.seed(42)  # For reproducibility
for n in n_values:
    print(f"Running n={n}...", end=" ")
    result = quadratic_hedge_lookup(n=n, random_walks=random_walks, sigma=sigma, mu=mu, r=r, K=K, init_price=init_price, time_horizon=time_horizon, delta_t=delta_t)
    xi_lookup.update(result)
    print("done")
    
# Save the xi_lookup dictionary to a pickle file
with open('pickles/xi_lookup_K100_r5pct_sigma0.1_S0100_500k.pkl', 'wb') as f: pickle.dump(xi_lookup, f)