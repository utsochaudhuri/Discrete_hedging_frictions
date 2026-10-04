"""
The following file gives the implied volatility of the call option using the
moneyness (S/K) and time-to-expiry (T) producing a 2D surface with each 
point representing the implied vol for that combo of S/K and T.

Parameters used:
- K = 100 (strike price)
- r = 0.05 (risk-free rate)
- v0 = 0.04 (initial variance, equivalent to 20% vol)
- kappa = 2.0 (mean reversion speed)
- theta = 0.04 (long-run variance, equivalent to 20% vol)
- xi = 0.3 (vol of vol)
- rho = -0.7 (correlation, negative leverage effect)
- n_moneyness = 50, n_time = 50 (grid resolution)
"""
import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
from main import black_scholes_call

def heston_call_price(S, K, T, r, v0, kappa, theta, xi, rho):
    # At expiry, option is worth its intrinsic value only
    if T <= 0:
        return float(max(S - K, 0))
    
    # log(S/K) measures how far the stock is from the strike in log space
    # positive = in the money, negative = out of the money
    log_S_K = np.log(S / K)
    
    def integrand(u):
        # Lewis (2001) formulation — shift integration path to u + 0.5i
        # This avoids the branch cut discontinuities in the complex logarithm
        # that caused numerical spikes in the original formulation
        uu = u + 0.5j
        
        # d is the key term from solving the Heston PDE in Fourier space
        # it captures how volatility mean-reversion and correlation interact
        # with the frequency variable uu
        d = np.sqrt((kappa - rho * xi * 1j * uu)**2 + 
                    xi**2 * (uu**2 + 1j * uu))
        
        # g is a ratio that controls the term structure of variance
        # it determines how quickly the effect of current variance v0
        # decays toward the long-run level theta over time T
        g = (kappa - rho * xi * 1j * uu - d) / \
            (kappa - rho * xi * 1j * uu + d)
        
        # C(u,T) captures the contribution of the risk-free rate and
        # the mean-reversion of variance to the characteristic function
        # the log term encodes the full term structure of variance over [0,T]
        C = (r * 1j * uu * T + 
             kappa * theta / xi**2 * 
             ((kappa - rho * xi * 1j * uu - d) * T - 
              2 * np.log((1 - g * np.exp(-d * T)) / (1 - g))))
        
        # D(u,T) captures how the current variance v0 affects the distribution
        # it decays from v0 toward theta as T increases, controlled by kappa
        D = ((kappa - rho * xi * 1j * uu - d) / xi**2 * 
             (1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)))
        
        # phi is the Heston characteristic function evaluated at uu
        # note v0 is not included here — it enters via D * v0 above
        # S drops out because log_S_K handles the stock price separately
        phi = np.exp(C + D * v0)
        
        # combine the characteristic function with the Fourier kernel
        # exp(-i*u*log(S/K)) rotates by the log-moneyness
        # dividing by (u^2 + 0.25) is the Lewis damping factor —
        # a direct consequence of the 0.5i contour shift, ensures
        # the integrand decays to zero as u -> infinity
        return np.real(np.exp(-1j * u * log_S_K) * phi / (u**2 + 0.25))
    
    # Numerically integrate the Fourier kernel from 0 to 200
    # 200 is sufficient since the integrand decays rapidly beyond ~50
    integral, _ = quad(integrand, 0, 200, limit=200, 
                       epsabs=1e-6, epsrel=1e-6)
    
    # Lewis call pricing formula:
    # Call = S - sqrt(S * K * e^(-rT)) / pi * integral
    # the sqrt(S * K * e^(-rT)) term is the geometric mean of the
    # forward prices of S and K — the natural "at the money" reference point
    call = S - np.sqrt(S * K * np.exp(-r * T)) / np.pi * integral
    
    # enforce no-arbitrage lower bound: call must be worth at least
    # its intrinsic value max(S - K*e^(-rT), 0)
    return float(max(call, max(S - K * np.exp(-r * T), 0)))

# Solves BS_price(σ) − Heston_price = 0 using brentq to solve for σ
def heston_implied_vol(S, K, T, r, v0, kappa, theta, xi, rho):
    if T <= 0:
        return np.sqrt(v0)

    heston_price = heston_call_price(S, K, T, r, v0, kappa, theta, xi, rho)
    intrinsic = max(S - K * np.exp(-r * T), 0)

    # if heston price is at intrinsic, vol is effectively zero
    if heston_price <= intrinsic + 1e-10:
        return 1e-6

    def objective(sigma):
        bs_price, _ = black_scholes_call(S, K, T, r, sigma)
        return bs_price - heston_price

    try:
        return brentq(objective, 1e-6, 5.0, xtol=1e-6)
    except ValueError:
        return np.sqrt(v0)  # fallback if root finding fails

# Constructs the 2D grid
def build_vol_surface(K, r, v0, kappa, theta, xi, rho,
                      n_moneyness=20, n_time=20):

    moneyness_grid = np.linspace(0.5, 1.5, n_moneyness)
    time_grid = np.linspace(1/252, 1.0, n_time)  # T in years
    iv_surface = np.zeros((n_moneyness, n_time))

    for i, m in enumerate(moneyness_grid):
        S = m * K
        for j, T in enumerate(time_grid):
            iv_surface[i, j] = heston_implied_vol(S, K, T, r, v0,
                                                   kappa, theta, xi, rho)
        print(f"Moneyness {m:.2f} done")

    interpolator = RegularGridInterpolator(
        (moneyness_grid, time_grid),
        iv_surface,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    return interpolator, moneyness_grid, time_grid, iv_surface

if __name__ == "__main__":
    # Initial Parameters
    K = 100
    r = 0.05
    v0 = 0.04
    kappa = 2.0
    theta = 0.04
    xi = 0.3
    rho = -0.7
    n_moneyness = 50
    n_time = 50

    print("Building vol surface...")
    print(f"Parameters: K={K}, r={r}, v0={v0}, kappa={kappa}, "
          f"theta={theta}, xi={xi}, rho={rho}, "
          f"grid={n_moneyness}x{n_time}")

    interpolator, moneyness_grid, time_grid, iv_surface = build_vol_surface(
        K, r, v0, kappa, theta, xi, rho, n_moneyness, n_time)

    # Save the interpolator and surface data
    surface_data = {
        'interpolator': interpolator,
        'moneyness_grid': moneyness_grid,
        'time_grid': time_grid,
        'iv_surface': iv_surface,
        'params': {
            'K': K, 'r': r, 'v0': v0, 'kappa': kappa,
            'theta': theta, 'xi': xi, 'rho': rho,
            'n_moneyness': n_moneyness, 'n_time': n_time
        }
    }

    filename = (f"pickles/vol_surface_K{K}_r{int(r*100)}pct_v0{v0}_"
                f"kappa{kappa}_theta{theta}_xi{xi}_rho{abs(rho)}.pkl")

    with open(filename, 'wb') as f:
        pickle.dump(surface_data, f)
    print(f"Vol surface saved to {filename}")

    # 3D plot of the vol surface
    M, T_grid = np.meshgrid(moneyness_grid, time_grid, indexing='ij')

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(M, T_grid, iv_surface * 100,
                           cmap='viridis', edgecolor='none', alpha=0.9)

    ax.set_xlabel('Moneyness (S/K)', labelpad=10)
    ax.set_ylabel('Time to Expiry (years)', labelpad=10)
    ax.set_zlabel('Implied Volatility (%)', labelpad=10)
    ax.set_title(
        f'Heston Implied Volatility Surface\n'
        f'kappa={kappa}, theta={theta}, xi={xi}, rho={rho}, v0={v0}',
        fontsize=12)
    fig.colorbar(surf, ax=ax, shrink=0.5, label='Implied Vol (%)')

    plot_filename = (f"figures/vol_surface_K{K}_r{int(r*100)}pct_"
                     f"kappa{kappa}_theta{theta}_xi{xi}_rho{abs(rho)}.png")
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Vol surface plot saved to {plot_filename}")
    plt.show()