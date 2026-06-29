import numpy as np
import matplotlib.pyplot as plt

# Initial parameters
time_horizon = 252
delta_t = 1
mu = 0.05 / 252 # 5% annualised return
sigma = 0.2 / np.sqrt(252) # 20% annualised volatility
init_price = 100
random_walks = 100

# Generating random price paths using Geometric Brownian Motion
x = np.arange(0, time_horizon, delta_t)
y = np.zeros((random_walks, time_horizon))
y[:, 0] = init_price

for i in range(1, time_horizon):
    y[:, i] = y[:, i-1] * np.exp((mu - 0.5 * sigma**2) * delta_t + sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

# Visualizing the random price tables
print(y[:5,:5]) 