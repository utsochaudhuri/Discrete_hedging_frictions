import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pickle

# Loading the xi_lookup dictionary from the pickle file
with open('pickles/xi_lookup_K100_r5pct_sigma0.1_S0100_500k.pkl', 'rb') as f: 
    xi_lookup = pickle.load(f)

# # If you want to run the code below, with different parameters, you can uncomment the following lines and run the code to generate a new xi_lookup dictionary.
# from quadractic_hedge_lookup import quadratic_hedge_lookup
# # Initial parameters
# time_horizon = 252
# delta_t = 1
# mu = 0.05 / 252 # 5% annualised return
# sigma = 0.1 # 10% annualised volatility
# daily_sigma = sigma / np.sqrt(252) # daily volatility
# init_price = 100
# random_walks = 500000
# r = 0.05 # risk-free rate for Black-Scholes
# K = 100 # strike price of call option for Black-Scholes
# c = 0.001 # transaction cost
# n_values = [1, 2, 4, 5, 10, 21, 63, 126, 252] # Number of times the portfolio is hedged

# xi_lookup = {}
# for n in n_values:
#     print(f"Running n={n}...", end=" ")
#     result = quadratic_hedge_lookup(n=n, random_walks=random_walks, sigma=sigma, mu=mu, r=r, K=K, init_price=init_price, time_horizon=time_horizon, delta_t=delta_t)
#     xi_lookup.update(result)
#     print("done")
    
# # Save the xi_lookup dictionary to a pickle file
# with open('pickles/you_filename.pkl', 'wb') as f: pickle.dump(xi_lookup, f)

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

# Hedging portfolio function with calendar rebalancing
def quadratic_hedge_portfolio_calendar(n, random_walks=500000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    call_price_0 = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    # n=x: Hedging x number of times (with equal calendar rebalancing)
    pi_t_n = np.zeros(random_walks)

    if n == 1:
        # Constructing the xi value for n=1 for simualted paths with n=1
        xi_n1_0 = xi_lookup[1][0]

        # Calculating the portfolio value at time horizon with single hedge (n=1) at start of the time horizon
        pi_t_n = (xi_n1_0 * price_walks[:,-1] 
                - (xi_n1_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
                - np.maximum(price_walks[:,-1] - K, 0))
        transaction_cost = (c * xi_n1_0 * init_price) + (c * xi_n1_0 * price_walks[:, -1])
        pi_t_n -= transaction_cost
    else:
        # POI are the rebalance points
        poi = np.linspace(0, time_horizon-1, n+1, dtype=int)[1:-1]

        # Constructing the xi values for n>1 for simualted paths with n>1
        xi_0 = float(xi_lookup[n][0](init_price))  # t_0, all paths start at 100
        xi_at_poi = np.column_stack([xi_lookup[n][i+1](price_walks[:, poi[i]]) for i in range(n-1)])
        xi_at_poi = np.clip(xi_at_poi, 0, 1)
        xi_all = np.column_stack([np.full(random_walks, xi_0), xi_at_poi])
        xi_diffs = np.diff(xi_all, axis=1)

        nth_prices = price_walks[:, poi]
        time_value = np.exp(r * (time_horizon - poi) / 252)

        pi_t_n = (xi_all[:, -1] * price_walks[:,-1]
                - (xi_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                - np.sum(xi_diffs * nth_prices * time_value, axis=1)
                - np.maximum(price_walks[:,-1] - K, 0))
        
        transaction_cost = (c * xi_0 * init_price
                  + c * np.sum(np.abs(xi_diffs) * nth_prices, axis=1)
                  + c * xi_all[:, -1] * price_walks[:, -1])
        
        pi_t_n -= transaction_cost

    return pi_t_n

if __name__ == "__main__":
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
    n_values = [1, 2, 4, 5, 10, 21, 63, 126] # Number of times the portfolio is hedged


    from main import hedge_portfolio_calendar

    results_quad = []
    results_delta = []
    for n in n_values:
        np.random.seed(42)
        pi_quad = quadratic_hedge_portfolio_calendar(sigma=sigma, n=n) # PnL quad
        np.random.seed(42)
        pi_delta = hedge_portfolio_calendar(random_walks=500000, sigma=sigma, n=n) # PnL delta

        results_quad.append({
            'n': n,
            'std': np.std(pi_quad),
            'mean': np.mean(pi_quad),
        })
        results_delta.append({
            'n': n,
            'std': np.std(pi_delta),
            'mean': np.mean(pi_delta),
        })

    n_vals = np.array([r['n'] for r in results_quad])
    stds_quad = np.array([r['std'] for r in results_quad])
    means_quad = np.array([r['mean'] for r in results_quad])
    eshe_quad = stds_quad**2 + means_quad**2

    stds_delta = np.array([r['std'] for r in results_delta])
    means_delta = np.array([r['mean'] for r in results_delta])
    eshe_delta = stds_delta**2 + means_delta**2

    plt.figure(figsize=(12, 7))
    plt.plot(n_vals, eshe_quad, marker='o', linestyle='-', color='blue', label='Quadratic Hedge')
    plt.plot(n_vals, eshe_delta, marker='s', linestyle='--', color='red', label='Delta Hedge')
    plt.title('Expected Squared Hedge Error vs Number of Hedges (n), c=0.001')
    plt.xlabel('Number of Hedges (n)')
    plt.ylabel('Expected Squared Hedge Error')
    for i, txt in enumerate(eshe_quad):
        plt.annotate(f'{txt:.2f}', (n_vals[i], eshe_quad[i]), textcoords="offset points", xytext=(0,10), ha='center', color='blue')
    for i, txt in enumerate(eshe_delta):
        plt.annotate(f'{txt:.2f}', (n_vals[i], eshe_delta[i]), textcoords="offset points", xytext=(0,-15), ha='center', color='red')
    plt.legend()
    plt.grid()
    plt.savefig('figures/quadratic_vs_delta.png', dpi=150, bbox_inches='tight')
    plt.savefig('figures/quadratic_vs_delta.pdf', bbox_inches='tight')
    plt.show()