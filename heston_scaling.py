from stochastic_vol import heston_hedge_portfolio_calendar, heston_hedge_portfolio_delta
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load precomputed vol surface — built once in vol_surface.py
with open('vol_surface_K100_r5pct_v00.04_kappa2.0_theta0.04_xi0.3_rho0.7.pkl', 'rb') as f:
    surface_data = pickle.load(f)
vol_surface = surface_data['interpolator']

c_values = [0.005, 0.01, 0.02, 0.05] # transaction costs
n_values = range(1,10) # number of hedges
epsilon_values = np.linspace(0.18, 0.27, 10) # epsilon values for delta rebalancing

results = []

## epsilon vs c under Heston calendar model
for epsilon in epsilon_values:
    pi_t_n = heston_hedge_portfolio_delta(c=c_values[3], vol_surface=vol_surface, epsilon=epsilon)
    results.append({
        'c': c_values[3],
        'epsilon': epsilon,
        'std': np.std(pi_t_n),
        'mean': np.mean(pi_t_n),
        'p5': np.percentile(pi_t_n, 5)
    })

stds = np.array([result['std'] for result in results]) # Standard deviation of portfolio values for each n
means = np.array([result['mean'] for result in results]) # Mean of portfolio values for each n
exp_squared_hedge_error = stds**2 + means**2 # Expected squared hedge error for each n

plt.figure(figsize=(10, 6))
plt.plot(epsilon_values, exp_squared_hedge_error, marker='o', linestyle='-', color='blue')
plt.title(f'Expected Squared Hedge Error vs Epsilon, c={c_values[3]}')
plt.xlabel('Epsilon')
plt.ylabel('Expected Squared Hedge Error')
# adding point labels
for i, txt in enumerate(exp_squared_hedge_error):
    plt.annotate(f'{txt:.2f}', (epsilon_values[i], exp_squared_hedge_error[i]), textcoords="offset points", xytext=(0,10), ha='center')
plt.grid()
plt.show()

# ## n* vs c under Heston calendar model
# for n in n_values:
#     pi_t_n = heston_hedge_portfolio_calendar(c=c_values[3], n=n, vol_surface=vol_surface)
#     results.append({
#         'c': c_values[3],
#         'n': n,
#         'std': np.std(pi_t_n),
#         'mean': np.mean(pi_t_n),
#         'p5': np.percentile(pi_t_n, 5)
#     })

# stds = np.array([result['std'] for result in results]) # Standard deviation of portfolio values for each n
# means = np.array([result['mean'] for result in results]) # Mean of portfolio values for each n
# exp_squared_hedge_error = stds**2 + means**2 # Expected squared hedge error for each n

# plt.figure(figsize=(10, 6))
# plt.plot(n_values, exp_squared_hedge_error, marker='o', linestyle='-', color='blue')
# plt.title(f'Expected Squared Hedge Error vs Number of Hedges, c={c_values[3]}')
# plt.xlabel('Number of Hedges')
# plt.ylabel('Expected Squared Hedge Error')
# # adding point labels
# for i, txt in enumerate(exp_squared_hedge_error):
#     plt.annotate(f'{txt:.2f}', (n_values[i], exp_squared_hedge_error[i]), textcoords="offset points", xytext=(0,10), ha='center')
# plt.grid()
# plt.show()

# ## n* vs c analysis under Heston calendar model
# # Optimal values: {0.005, 44}, {0.01, 20}, {0.02, 8}, {0.05, 1}
# n_star_values = [44, 20, 8, 1] # Obtained through grpahical analysis of the Expected Squared Hedge Error vs Number of Hedges (n)
# slope, intercept = np.polyfit(np.log(c_values), np.log(n_star_values), 1) # linear regression to find relationship between c and n*
# print("Slope:", slope)
# plt.figure(figsize=(10, 6))
# plt.loglog(c_values, n_star_values, marker='o', linestyle='-', color='blue')
# plt.title('Log-Log Plot of Optimal Number of Hedges (n*) vs Transaction Cost (c)')
# plt.xlabel('Transaction Cost (c)')
# plt.ylabel('Optimal Number of Hedges (n*)')
# plt.grid()
# plt.show()

# Optimal values: {0.005, 0.08}, {0.01, 0.19}, {0.02, 0.20}, {0.05, 0.24}