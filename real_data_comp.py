import yfinance as yf
import numpy as np
import torch
from scipy.stats import norm
from heston_neural_network_hedge_train import HedgeNetwork
import matplotlib.pyplot as plt

def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta

data = yf.download('AAPL', start='2014-11-18', end='2025-12-31')
prices = data['Close'].values.flatten()

r = 0.04
c = 0.001
time_horizon = 252
n_values = [2, 4, 5, 10, 21, 63, 126]


def rolling_vol(prices, idx):
    log_returns = np.log(prices[idx-29:idx+1] / prices[idx-30:idx])
    return np.std(log_returns) * np.sqrt(252)


def delta_hedge_window(prices, start, S0, K, n):
    intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
    sigma_0 = rolling_vol(prices, start)
    call_price_0, _ = black_scholes_call(S0, K, time_horizon/252, r, sigma_0)
    S_T = prices[start + time_horizon - 1]

    deltas = []
    for i in range(n):
        idx = start + intervals[i]
        sigma = rolling_vol(prices, idx)
        T_remaining = (time_horizon - intervals[i]) / 252
        _, delta = black_scholes_call(prices[idx], K, T_remaining, r, sigma)
        deltas.append(delta)
    deltas = np.array(deltas)
    delta_0 = deltas[0]

    if n == 1:
        pi_T = (delta_0 * S_T
                - (delta_0 * S0 - call_price_0) * np.exp(r * time_horizon / 252)
                - max(S_T - K, 0))
        transaction_cost = c * delta_0 * S0 + c * delta_0 * S_T
        pi_T -= transaction_cost
    else:
        poi = intervals[1:-1]
        delta_diffs = np.diff(deltas)
        nth_prices = prices[start + poi]
        time_value = np.exp(r * (time_horizon - poi) / 252)

        pi_T = (deltas[-1] * S_T
                - (delta_0 * S0 - call_price_0) * np.exp(r * time_horizon / 252)
                - np.sum(delta_diffs * nth_prices * time_value)
                - max(S_T - K, 0))

        transaction_cost = (c * delta_0 * S0
                          + c * np.sum(np.abs(delta_diffs) * nth_prices)
                          + c * deltas[-1] * S_T)
        pi_T -= transaction_cost

    return pi_T


def neural_hedge_window(prices, start, S0, K, n, network):
    intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
    sigma_0 = rolling_vol(prices, start)
    call_price_0, _ = black_scholes_call(S0, K, time_horizon/252, r, sigma_0)
    S_T = prices[start + time_horizon - 1]

    h_all = []
    for i in range(n):
        idx = start + intervals[i]
        sigma = rolling_vol(prices, idx)
        T_remaining = (time_horizon - intervals[i]) / 252
        x = torch.tensor([[T_remaining, prices[idx]/S0, sigma]], dtype=torch.float32)
        with torch.no_grad():
            h = network(x).item()
        h_all.append(h)
    h_all = np.array(h_all)
    h_0 = h_all[0]

    if n == 1:
        pi_T = (h_0 * S_T
                - (h_0 * S0 - call_price_0) * np.exp(r * time_horizon / 252)
                - max(S_T - K, 0))
        transaction_cost = c * h_0 * S0 + c * h_0 * S_T
        pi_T -= transaction_cost
    else:
        poi = intervals[1:-1]
        h_diffs = np.diff(h_all)
        nth_prices = prices[start + poi]
        time_value = np.exp(r * (time_horizon - poi) / 252)

        pi_T = (h_all[-1] * S_T
                - (h_0 * S0 - call_price_0) * np.exp(r * time_horizon / 252)
                - np.sum(h_diffs * nth_prices * time_value)
                - max(S_T - K, 0))

        transaction_cost = (c * h_0 * S0
                          + c * np.sum(np.abs(h_diffs) * nth_prices)
                          + c * h_all[-1] * S_T)
        pi_T -= transaction_cost

    return pi_T


if __name__ == "__main__":
    results = {n: {'delta': [], 'neural': []} for n in n_values}

    for n in n_values:
        network = HedgeNetwork()
        network.load_state_dict(torch.load(f'models/AAPL/deep_hedge_heston_n{n}.pt'))
        network.eval()

        for start in range(30, len(prices) - time_horizon, time_horizon):
            S0 = prices[start]
            K = S0
            pi_delta = delta_hedge_window(prices, start, S0, K, n)
            pi_neural = neural_hedge_window(prices, start, S0, K, n, network)
            results[n]['delta'].append(pi_delta)
            results[n]['neural'].append(pi_neural)

        print(f"n={n}: delta mean|pi|={np.mean(np.abs(results[n]['delta'])):.4f}, "
              f"neural mean|pi|={np.mean(np.abs(results[n]['neural'])):.4f}")