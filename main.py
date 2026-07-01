import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta


# Call option payoff function
def call_option_payoff(S, K):
    return np.maximum(S - K, 0)

# Initial parameters
time_horizon = 252
delta_t = 1
mu = 0.05 / 252 # 5% annualised return
sigma = 0.2 # 20% annualised volatility
daily_sigma = sigma / np.sqrt(252) # daily volatility
init_price = 100
random_walks = 100
r = 0.05 # risk-free rate for Black-Scholes
K = 100 # strike price for Black-Scholes

# Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
price_walks = np.zeros((random_walks, time_horizon))
price_walks[:, 0] = init_price
call_prices = np.zeros((random_walks, time_horizon))
deltas = np.zeros((random_walks, time_horizon))
call_prices[:, 0],deltas[:, 0] = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

for i in range(1, time_horizon):
    price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))
    call_prices[:, i], deltas[:, i] = black_scholes_call(price_walks[:, i], K, (time_horizon - i) / 252, r, sigma)

#Plotting delta value and call option price over time for the first random walk with twin axes
fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.plot(deltas[0], label='Delta of Call Option', color='blue')
ax1.set_xlabel('Time (days)')
ax1.set_ylabel('Delta', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.plot(call_prices[0], label='Call Option Price', color='red')
ax2.set_ylabel('Call Option Price', color='red')
ax2.tick_params(axis='y', labelcolor='red')

plt.title('Delta and Call Option Price Over Time')
plt.grid()
plt.show()
plt.ylabel('Value')
plt.legend()
plt.grid()
plt.show()
