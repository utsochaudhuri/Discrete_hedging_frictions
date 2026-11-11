import numpy as np
from scipy.stats import linregress
import pickle
from scipy.interpolate import interp1d
from matplotlib import pyplot as plt

# Call option payoff function
def call_option_payoff(S, K):
    return np.maximum(S - K, 0)


def GBM_paths(n=4, random_walks=50, sigma=0.2, mu=0.05/252,
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    return price_walks




# Simulate GBM paths and plotting them with rebalance points and points of interest
np.random.seed(42)
price_walks = GBM_paths(n=4, random_walks=50)
from matplotlib.patches import Ellipse
fig, ax = plt.subplots(figsize=(8, 5))
n = 4
intervals = np.linspace(0, 251, n+1, dtype=int)

for i in range(50):
    ax.plot(np.linspace(0, 1, 252), price_walks[i], alpha=0.3, linewidth=0.5)

for j, t in enumerate(intervals):
    ax.axvline(x=t/252, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
    
    if j > 0:
        prices_at_t = price_walks[:50, t]
        top = np.max(prices_at_t)
        bottom = np.min(prices_at_t)
        centre = (top + bottom) / 2
        height = (top - bottom) * 1.1

        ellipse = Ellipse((t/252, centre), width=0.06, height=height,
                           fill=False, edgecolor='blue', linewidth=1.5)
        ax.add_patch(ellipse)

        if j == 1:
            ax.scatter([t/252]*50, prices_at_t, color='green', s=10, alpha=0.4, zorder=5)
        
        if j == 2:
            ax.scatter([t/252]*50, prices_at_t, color='green', s=10, alpha=0.4, zorder=5)
            
            # Bins of size 5
            bin_start = int(np.floor(bottom / 5) * 5)
            bin_end = int(np.ceil(top / 5) * 5)
            bin_edges = np.arange(bin_start, bin_end + 5, 5)
            
            for b in range(len(bin_edges) - 1):
                lo = bin_edges[b]
                hi = bin_edges[b + 1]
                bin_mask = (prices_at_t >= lo) & (prices_at_t < hi)
                if b == len(bin_edges) - 2:
                    bin_mask = (prices_at_t >= lo) & (prices_at_t <= hi)
                if np.sum(bin_mask) > 0:
                    bin_centre = (lo + hi) / 2
                    small_ellipse = Ellipse((t/252, bin_centre), width=0.05,
                                            height=5, fill=False,
                                            edgecolor='turquoise', linewidth=1.4,
                                            linestyle='-')
                    ax.add_patch(small_ellipse)

ax.set_xticks([t/252 for t in intervals])
ax.set_xticklabels([f'$S_{{t_{j}}}$' for j in range(len(intervals))], fontsize=10, color='blue')

ax.set_xlabel('Time (in years)')
ax.set_ylabel('Stock Price')
ax.set_title(f'Simulated GBM Paths with Rebalance Points (n={n})')
ax.axhline(y=100, color='black', linestyle='-', alpha=0.3)
plt.savefig('figures/gbm_paths_with_rebalances.pdf', bbox_inches='tight')
plt.savefig('figures/gbm_paths_with_rebalances.png', dpi=300, bbox_inches='tight')
plt.show()



# Quadratic Hedge: Regression of C_T on Excess Return binned [100, 105) at S_t_1
np.random.seed(42)
price_walks = GBM_paths(n=4, random_walks=500000)
n = 4
K = 100
r = 0.05
intervals = np.linspace(0, 251, n+1, dtype=int)

t1 = intervals[1]
t2 = intervals[2]
dt = (t2 - t1) / 252
S_t1 = price_walks[:, t1]
S_t2 = price_walks[:, t2]
excess_return = S_t2 - S_t1 * np.exp(r * dt)

S_T = price_walks[:, -1]
C_T = np.maximum(S_T - K, 0)

# Filter to bin [100, 105) at t_1
bin_mask = (S_t1 >= 100) & (S_t1 < 105)
excess_bin = excess_return[bin_mask]
C_T_bin = C_T[bin_mask]

coeffs = np.polyfit(excess_bin, C_T_bin, 1)
x_fit = np.linspace(excess_bin.min(), excess_bin.max(), 100)
y_fit = np.polyval(coeffs, x_fit)

fig, ax = plt.subplots(figsize=(8, 5))

subset = np.random.choice(len(excess_bin), min(2000, len(excess_bin)), replace=False)
ax.scatter(excess_bin[subset], C_T_bin[subset], color='black', s=5, alpha=0.3)

ax.plot(x_fit, y_fit, color='orange', linestyle='--', linewidth=2,
        label=f'Best fit (slope $h_1|_{{S_{{t_1}} \\in [100, 105)}}$ = {coeffs[0]:.4f})')

ax.set_xlabel('Excess return over $[t_1, t_2]$', color='green', fontsize=12)
ax.set_ylabel('$C_T$', color='purple', fontsize=12)
ax.set_title('Conditional Regression: $S_{t_1} \\in [100, 105)$')
ax.axvline(x=0, color='grey', linestyle='-', alpha=0.3)
ax.legend()
plt.savefig('figures/quadratic_hedge_regression.pdf', bbox_inches='tight')
plt.savefig('figures/quadratic_hedge_regression.png', dpi=300, bbox_inches='tight')
plt.show()




# Smooth Lookup Function for h_n values
with open('pickles/xi_lookup_K100_r5pct_sigma0.1_S0100_500k.pkl', 'rb') as f:
    xi_lookup = pickle.load(f)

n = 4
S_range = np.linspace(70, 140, 200)

fig, ax = plt.subplots(figsize=(8, 5))

colours = ['blue', 'green', 'orange', 'red']
for i in range(n):
    h_values = np.clip(xi_lookup[n][i](S_range), 0, 1)
    ax.plot(S_range, h_values, color=colours[i], linewidth=1.5,
            label=f'$h_{i}(S_{{t_{i}}})$')

ax.set_xlabel('Stock Price $(S_{t_i})$', fontsize=12)
ax.set_ylabel('Hedge Ratio $(h_i)$', fontsize=12)
ax.set_title('Interpolated Quadratic Hedge Ratios ($n=4$)')
ax.axhline(y=0, color='grey', linestyle='-', alpha=0.3)
ax.axhline(y=1, color='grey', linestyle='-', alpha=0.3)
ax.axvline(x=100, color='black', linestyle='--', alpha=0.3, label='$K=100$')
ax.legend()
plt.savefig('figures/quadratic_hedge_lookup.pdf', bbox_inches='tight')
plt.savefig('figures/quadratic_hedge_lookup.png', dpi=300, bbox_inches='tight')
plt.show()