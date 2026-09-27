from neural_network_hedge_train import HedgeNetwork
import torch
import numpy as np

def neural_hedge_portfolio_calendar(network, n, random_walks=500000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001):
    network.load_state_dict(torch.load('deep_hedge_n10_K100_sigma0.1.pt'))
    network.eval()

def simul_price_path(random_walks=100000, sigma=0.1, mu=0.05/252,
                    init_price=100, time_horizon=252, delta_t=1):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    return price_walks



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
    results = []

    network = HedgeNetwork()
    