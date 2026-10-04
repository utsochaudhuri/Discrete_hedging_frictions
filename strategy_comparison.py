import numpy as np
import matplotlib.pyplot as plt
from main import hedge_portfolio_calendar, hedge_portfolio_delta

# Parameters
random_walks = 100000
sigma = 0.2
mu = 0.05 / 252
r = 0.05
K = 100
init_price = 100
time_horizon = 252
delta_t = 1

n_values = [1, 2, 4, 5, 10, 21, 63, 126, 252]

# Separate epsilon ranges per cost level — adjust these to narrow down epsilon*
cost_configs = [
    {'c': 0.001, 'epsilons': np.arange(0.01, 0.04, 0.002)},
    {'c': 0.005, 'epsilons': np.arange(0.09, 0.11, 0.002)},
    {'c': 0.01,  'epsilons': np.arange(0.13, 0.15, 0.002)},
]

for config in cost_configs:
    c = config['c']
    epsilons = config['epsilons']
    print(f"\n--- c = {c} ---")

    # Task 1: delta-band sweep
    delta_results = []
    for epsilon in epsilons:
        pi_t = hedge_portfolio_delta(epsilon=epsilon, c=c, random_walks=random_walks,
                                     sigma=sigma, mu=mu, r=r, K=K, init_price=init_price,
                                     time_horizon=time_horizon, delta_t=delta_t)
        std = np.std(pi_t)
        mean = np.mean(pi_t)
        eshe = std**2 + mean**2
        delta_results.append({'epsilon': epsilon, 'std': std, 'mean': mean, 'eshe': eshe})
        print(f"  epsilon={epsilon:.3f}: E[Pi_T^2]={eshe:.4f}")

    best_delta = min(delta_results, key=lambda x: x['eshe'])
    print(f"  Best delta-band: epsilon*={best_delta['epsilon']:.3f}, E[Pi_T^2]={best_delta['eshe']:.4f}")

    # Task 2: fixed-interval sweep
    calendar_results = []
    for n in n_values:
        pi_t = hedge_portfolio_calendar(n=n, c=c, random_walks=random_walks,
                                        sigma=sigma, mu=mu, r=r, K=K, init_price=init_price,
                                        time_horizon=time_horizon, delta_t=delta_t)
        std = np.std(pi_t)
        mean = np.mean(pi_t)
        eshe = std**2 + mean**2
        calendar_results.append({'n': n, 'std': std, 'mean': mean, 'eshe': eshe})
        print(f"  n={n}: E[Pi_T^2]={eshe:.4f}")

    best_calendar = min(calendar_results, key=lambda x: x['eshe'])
    print(f"  Best fixed-interval: n*={best_calendar['n']}, E[Pi_T^2]={best_calendar['eshe']:.4f}")

    # Task 3: head-to-head comparison plot
    delta_eshes = [r['eshe'] for r in delta_results]
    calendar_eshes = [r['eshe'] for r in calendar_results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Fixed-Interval vs Delta-Band Rebalancing, c={c}', fontsize=14)

    axes[0].plot(epsilons, delta_eshes, marker='o', color='blue', label='Delta-band')
    axes[0].axhline(y=best_calendar['eshe'], color='red', linestyle='--',
                    label=f'Best fixed-interval (n*={best_calendar["n"]}): {best_calendar["eshe"]:.4f}')
    axes[0].set_xlabel('Epsilon')
    axes[0].set_ylabel('E[Pi_T^2]')
    axes[0].set_title('Delta-band: E[Pi_T^2] vs Epsilon')
    axes[0].legend()
    axes[0].grid()
    for i, txt in enumerate(delta_eshes):
        axes[0].annotate(f'{txt:.3f}', (epsilons[i], delta_eshes[i]),
                         textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)

    axes[1].plot(n_values, calendar_eshes, marker='o', color='red', label='Fixed-interval')
    axes[1].axhline(y=best_delta['eshe'], color='blue', linestyle='--',
                    label=f'Best delta-band (eps*={best_delta["epsilon"]:.3f}): {best_delta["eshe"]:.4f}')
    axes[1].set_xlabel('N (number of rebalances)')
    axes[1].set_ylabel('E[Pi_T^2]')
    axes[1].set_title('Fixed-interval: E[Pi_T^2] vs N')
    axes[1].legend()
    axes[1].grid()
    for i, txt in enumerate(calendar_eshes):
        axes[1].annotate(f'{txt:.3f}', (n_values[i], calendar_eshes[i]),
                         textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(f'figures/strategy_comparison_c{float(c*100)}pct.png', dpi=150, bbox_inches='tight')
    plt.show()

    winner = "delta-band" if best_delta['eshe'] < best_calendar['eshe'] else "fixed-interval"
    margin = abs(best_delta['eshe'] - best_calendar['eshe'])
    print(f"  Winner at c={c}: {winner} by margin of {margin:.4f}")