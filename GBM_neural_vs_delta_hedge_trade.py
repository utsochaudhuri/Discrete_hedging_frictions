from GBM_neural_network_hedge_train import HedgeNetwork
import torch
import numpy as np
from scipy.stats import norm
from main import hedge_portfolio_calendar
import matplotlib.pyplot as plt

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

# To ammend the trade parameters you will have to ammend the price simulation parameters as well
def simul_price_path(random_walks=100000, sigma=0.1, mu=0.05/252,
                    init_price=100, time_horizon=252, delta_t=1):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    return price_walks

def neural_hedge_portfolio_calendar(n, price_walks):
    network = HedgeNetwork()
    network.load_state_dict(torch.load(f'models/gbm/deep_hedge_n{n}_K100_sigma0.1.pt'))
    network.eval()

    with torch.no_grad():
        intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
        h_all = []
        call_price_0 = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

        for i in range(n):
            time_left = torch.full((random_walks, 1), (time_horizon - intervals[i]) / 252)
            price_norm = (price_walks[:, intervals[i]] / init_price).unsqueeze(1)
            x = torch.cat([time_left, price_norm], dim=1)  # shape: (100000, 2)
            h = network(x)
            h_all.append(h)
        h_all = torch.cat(h_all,dim=1)

        if n==1:
            pi_T = (h_all[:, 0] * price_walks[:, -1]
            - (h_all[:, 0] * init_price - call_price_0) * np.exp(r * time_horizon / 252)
            - torch.clamp(price_walks[:, -1] - K, min=0))
            transaction_cost = c * h_all[:, 0] * init_price + c * h_all[:, 0] * price_walks[:, -1]
            pi_T = pi_T - transaction_cost
        else:
            poi = intervals[1:-1]
            h_diffs = torch.diff(h_all, dim=1)
            nth_prices = price_walks[:, poi]
            time_value = torch.exp(torch.tensor(r * (time_horizon - poi) / 252, dtype=torch.float32))

            pi_T = (h_all[:, -1] * price_walks[:, -1]
            - (h_all[:, 0] * init_price - call_price_0) * np.exp(r * time_horizon / 252)
            - torch.sum(h_diffs * nth_prices * time_value, dim=1)
            - torch.clamp(price_walks[:, -1] - K, min=0))

            transaction_cost = (c * h_all[:, 0] * init_price
                        + c * torch.sum(torch.abs(h_diffs) * nth_prices, dim=1)
                        + c * h_all[:, -1] * price_walks[:, -1])

        pi_T = pi_T - transaction_cost

    return pi_T

if __name__ == "__main__":
    # Initial parameters
    time_horizon = 252
    delta_t = 1
    mu = 0.05 / 252 # 5% annualised return
    sigma = 0.1 # 10% annualised volatility
    daily_sigma = sigma / np.sqrt(252) # daily volatility
    init_price = 100
    random_walks = 100000
    r = 0.05 # risk-free rate for Black-Scholes
    K = 100 # strike price of call option for Black-Scholes
    c = 0.001 # transaction cost
    n_values = [1, 2, 4, 5, 10, 21, 63, 126] # Number of times the portfolio is hedged
    # Random price walks that will be tested on neural and delta case
    np.random.seed(42)
    price_walks = torch.tensor(simul_price_path(), dtype=torch.float32) 

    results_neural = []
    results_delta = []
    for n in n_values:
        pi_neural = neural_hedge_portfolio_calendar(n=n, price_walks=price_walks) # PnL neural
        np.random.seed(42)
        pi_delta = hedge_portfolio_calendar(random_walks=100000, sigma=sigma, n=n) # PnL delta

        results_neural.append({
            'n': n,
            'std': pi_neural.numpy().std(),
            'mean': pi_neural.numpy().mean(),
        })
        results_delta.append({
            'n': n,
            'std': np.std(pi_delta),
            'mean': np.mean(pi_delta),
        })

    n_vals = np.array([r['n'] for r in results_neural])
    stds_neural = np.array([r['std'] for r in results_neural])
    means_neural = np.array([r['mean'] for r in results_neural])
    eshe_neural = stds_neural**2 + means_neural**2

    stds_delta = np.array([r['std'] for r in results_delta])
    means_delta = np.array([r['mean'] for r in results_delta])
    eshe_delta = stds_delta**2 + means_delta**2

    plt.figure(figsize=(12, 7))
    plt.plot(n_vals, eshe_neural, marker='o', linestyle='-', color='blue', label='Neural Hedge')
    plt.plot(n_vals, eshe_delta, marker='s', linestyle='--', color='red', label='Delta Hedge')
    plt.title('Expected Squared Hedge Error vs Number of Hedges (n), c=0.001')
    plt.xlabel('Number of Hedges (n)')
    plt.ylabel('Expected Squared Hedge Error')
    for i, txt in enumerate(eshe_neural):
        plt.annotate(f'{txt:.2f}', (n_vals[i], eshe_neural[i]), textcoords="offset points", xytext=(0,10), ha='center', color='blue')
    for i, txt in enumerate(eshe_delta):
        plt.annotate(f'{txt:.2f}', (n_vals[i], eshe_delta[i]), textcoords="offset points", xytext=(0,-15), ha='center', color='red')
    plt.legend()
    plt.grid()
    plt.savefig('figures/gbm_neural_vs_delta.png', dpi=150, bbox_inches='tight')
    plt.show()