import numpy as np
from scipy.stats import norm

# Initalising parameters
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
kappa = 2 # mean reversion speed
theta = 0.04 # long-term variance
xi = 0.3 # volatility of volatility
v0 = 0.04 # initial variance
rho = -0.7 # correlation between the two Brownian motions
n_values = [1, 2, 4, 5, 10, 21, 63, 126, 252] # Number of times the portfolio is hedged
results = []

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta

# Euler Maruyama method for simulating the Heston model to price paths and calculating the call option prices using Black-Scholes formula
def heston_model(random_walks=100000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001,
                    rho=-0.7, kappa=2, theta=0.04, xi=0.3, v0=0.04):
    # Constructing heston model parameters
    Z1 = np.random.normal(size=(random_walks, time_horizon))
    Z2 = np.random.normal(size=(random_walks, time_horizon))
    dw1 = Z1
    dw2 = rho * Z1 + np.sqrt(1 - rho ** 2) * Z2 # Cholesky decompisition for correlated shocks
    
    # Generating random price paths using the Heston model through the Euler-Maruyama method and calculating the call option prices using Black-Scholes formula
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    volatility_walks = np.zeros((random_walks, time_horizon))
    volatility_walks[:, 0] = v0
    call_prices = np.zeros((random_walks, time_horizon))
    deltas = np.zeros((random_walks, time_horizon))
    call_prices[:, 0], deltas[:, 0] = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * volatility_walks[:, i-1]) * delta_t + np.sqrt(volatility_walks[:, i-1]) * np.sqrt(delta_t) * dw1[:, i-1])
        volatility_walks[:, i] = np.maximum(volatility_walks[:, i-1] + kappa * (theta - volatility_walks[:, i-1]) * delta_t + xi * np.sqrt(volatility_walks[:, i-1]) * np.sqrt(delta_t) * dw2[:, i-1], 0)
        call_prices[:, i], deltas[:, i] = black_scholes_call(price_walks[:, i], K, (time_horizon - i) / 252, r, np.sqrt(volatility_walks[:, i]))

    return price_walks, volatility_walks, call_prices, deltas

# Hedging portfolio function with calendar rebalancing
def heston_hedge_portfolio_calendar(n, random_walks=100000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001):
    price_walks, call_prices, deltas = heston_model()

    # n=x: Hedging x number of times (with equal calendar rebalancing)
    pi_t_n = np.zeros(random_walks)
    delta_0 = deltas[0, 0] # Initial delta
    call_price_0 = call_prices[0, 0] # Initial call option price
    if n == 1:
        # Calculating the portfolio value at time horizon with single hedge (n=1) at start of the time horizon
        pi_t_n = (delta_0 * price_walks.T[-1,:] 
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
                - np.maximum(price_walks.T[-1,:] - K, 0))
        transaction_cost = (c * delta_0 * init_price) + (c * deltas[:, -1] * price_walks[:, -1])
        pi_t_n -= transaction_cost
    else:
        poi = np.linspace(0, time_horizon-1, n+1, dtype=int)[1:-1]
        poi_with_start = np.concatenate([[0], poi])
        delta_diffs = np.diff(deltas[:, poi_with_start], axis=1)
        nth_prices = price_walks[:, poi]
        time_value = np.exp(r * (time_horizon - poi) / 252)

        pi_t_n = (deltas[:, poi[-1]] * price_walks.T[-1,:]
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                - np.sum(delta_diffs * nth_prices * time_value, axis=1)
                - np.maximum(price_walks.T[-1,:] - K, 0))
        
        transaction_cost = (c * delta_0 * init_price
                  + c * np.sum(np.abs(delta_diffs) * nth_prices, axis=1)
                  + c * deltas[:, poi[-1]] * price_walks[:, -1])
        
        pi_t_n -= transaction_cost

    return pi_t_n

