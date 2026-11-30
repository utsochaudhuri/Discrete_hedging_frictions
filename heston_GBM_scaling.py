import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

c_values = [0.005, 0.01, 0.02, 0.05]

# n* obtained through graphical analysis of E[Pi_T^2] vs n at each c
# ran sweeps over n_values at each c, picked the n that minimised E[Pi_T^2]
n_star_gbm    = [33, 15, 6, 1]
n_star_heston = [44, 20, 8, 1]

# fitting log(n*) = slope * log(c) + intercept
# GBM baseline slope should be around -1.5
gbm_cal_slope, gbm_cal_intercept = np.polyfit(np.log(c_values), np.log(n_star_gbm), 1)
heston_cal_slope, heston_cal_intercept = np.polyfit(np.log(c_values), np.log(n_star_heston), 1)

# epsilon* obtained through graphical analysis of E[Pi_T^2] vs epsilon at each c
# same idea — swept epsilon at each c, narrowed with step 0.002 to pin down the minimum
ep_star_gbm    = [0.10, 0.15, 0.26, 0.59]
ep_star_heston = [0.08, 0.19, 0.20, 0.40]

# Whalley-Wilmott predicts slope ~ 1/3 but we get steeper (~0.65-0.78)
# likely because their asymptotics assume infinitesimal costs and continuous observation
gbm_db_slope, gbm_db_intercept = np.polyfit(np.log(c_values), np.log(ep_star_gbm), 1)
heston_db_slope, heston_db_intercept = np.polyfit(np.log(c_values), np.log(ep_star_heston), 1)

print(f"Calendar n* vs c -- GBM slope: {gbm_cal_slope:.4f}, Heston slope: {heston_cal_slope:.4f}")
print(f"Delta-band eps* vs c -- GBM slope: {gbm_db_slope:.4f}, Heston slope: {heston_db_slope:.4f}")

# Two-panel figure: n* vs c (left), eps* vs c (right)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Scaling Laws (Log-Log): GBM vs Heston', fontsize=14)

# left panel — calendar rebalancing
ax = axes[0]
ax.loglog(c_values, n_star_gbm, 'o-', color='blue', label=f'GBM (slope = {gbm_cal_slope:.2f})')
ax.loglog(c_values, n_star_heston, 's-', color='red', label=f'Heston (slope = {heston_cal_slope:.2f})')
ax.set_xlabel('Transaction Cost (c)')
ax.set_ylabel('Optimal Number of Hedges (n*)')
ax.set_title('Calendar: n* vs c')
ax.set_xticks(c_values)
ax.set_xticklabels([str(v) for v in c_values])
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
all_n = sorted(set(n_star_gbm + n_star_heston))
ax.set_yticks(all_n)
ax.set_yticklabels([str(v) for v in all_n])
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
# Data labels — offset dynamically to avoid overlap
for i, (x, yg, yh) in enumerate(zip(c_values, n_star_gbm, n_star_heston)):
    gap = abs(np.log(yh) - np.log(yg))  # log-space distance
    if gap < 0.35:  # points are close on log scale
        ax.annotate(str(yg), (x, yg), textcoords="offset points", xytext=(0, -16), ha='center', fontsize=8, color='blue')
        ax.annotate(str(yh), (x, yh), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8, color='red')
    else:
        ax.annotate(str(yg), (x, yg), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, color='blue')
        ax.annotate(str(yh), (x, yh), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, color='red')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

# right panel — delta-band rebalancing
ax = axes[1]
ax.loglog(c_values, ep_star_gbm, 'o-', color='blue', label=f'GBM (slope = {gbm_db_slope:.2f})')
ax.loglog(c_values, ep_star_heston, 's-', color='red', label=f'Heston (slope = {heston_db_slope:.2f})')
ax.set_xlabel('Transaction Cost (c)')
ax.set_ylabel('Optimal Band Width (eps*)')
ax.set_title('Delta-band: eps* vs c')
ax.set_xticks(c_values)
ax.set_xticklabels([str(v) for v in c_values])
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
all_ep = sorted(set(ep_star_gbm + ep_star_heston))
ax.set_yticks(all_ep)
ax.set_yticklabels([f'{v:.2f}' for v in all_ep])
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
for x, y in zip(c_values, ep_star_gbm):
    ax.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, color='blue')
for x, y in zip(c_values, ep_star_heston):
    ax.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=8, color='red')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/sensitivity_analysis/scaling_laws_gbm_vs_heston.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/sensitivity_analysis/scaling_laws_gbm_vs_heston.pdf', bbox_inches='tight')
plt.show()