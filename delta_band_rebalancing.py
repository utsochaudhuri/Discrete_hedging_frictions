import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from main import hedge_portfolio_calendar, hedge_portfolio_delta

# Initial parameters
time_horizon = 252
delta_t = 1
mu = 0.05 / 252 # 5% annualised return
sigma = 0.2 # 20% annualised volatility
daily_sigma = sigma / np.sqrt(252) # daily volatility
init_price = 100
random_walks = 100000
r = 0.05 # risk-free rate for Black-Scholes
K = 100 # strike price of call option for Black-Scholes
c = 0.001 # transaction cost

epsilons = np.linspace(0.02, 0.03, 8) # epsilon values for delta rebalancing

# Looping through different volatilities and number of hedges to analyze the convergence rate of the expected squared hedge error and optimal number of hedges (n*)
results = []
for epsilon in epsilons:
    pi_t_n = hedge_portfolio_delta(epsilon=epsilon)
    results.append({
        'epsilon': epsilon,
        'std': np.std(pi_t_n),
        'mean': np.mean(pi_t_n),
        'p5': np.percentile(pi_t_n, 5)
    })

print(results)

stds = np.array([result['std'] for result in results]) # Standard deviation of portfolio values for each n
means = np.array([result['mean'] for result in results]) # Mean of portfolio values for each n
exp_squared_hedge_error = stds**2 + means**2 # Expected squared hedge error for each n

plt.figure(figsize=(10, 6))
plt.plot(epsilons, exp_squared_hedge_error, marker='o', linestyle='-', color='blue')
plt.title('Expected Squared Hedge Error vs Epsilon, c=0.001')
plt.xlabel('Epsilon')
plt.ylabel('Expected Squared Hedge Error')
# adding point labels
for i, txt in enumerate(exp_squared_hedge_error):
    plt.annotate(f'{txt:.2f}', (epsilons[i], exp_squared_hedge_error[i]), textcoords="offset points", xytext=(0,10), ha='center')
plt.grid()
plt.show()