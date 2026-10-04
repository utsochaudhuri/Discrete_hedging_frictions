import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import norm
from main import black_scholes_call
import pickle
with open('pickles/vol_surface_K100_r5pct_v00.04_kappa2.0_theta0.04_xi0.3_rho0.7.pkl', 'rb') as f:
    vol_surface = pickle.load(f)['interpolator']

def heston_model(vol_surface, random_walks=100000, mu=0.05/252,
                 r=0.05, K=100, init_price=100, time_horizon=252,
                 delta_t=1, rho=-0.7, kappa=2, theta=0.04, xi=0.3, v0=0.04):
    """
    Simulates Heston stochastic volatility paths via Euler-Maruyama.
    Uses the precomputed implied vol surface to compute BS delta at each step,
    so the hedger behaves like a real trader observing market-consistent implied vols
    rather than having oracle access to the true instantaneous variance.
    """

    # Generate correlated Brownian shocks via Cholesky decomposition
    # Z1, Z2 are independent standard normals
    # dw2 = rho*Z1 + sqrt(1-rho^2)*Z2 gives Corr(dw1, dw2) = rho
    Z1 = np.random.normal(size=(random_walks, time_horizon))
    Z2 = np.random.normal(size=(random_walks, time_horizon))
    dw1 = Z1
    dw2 = rho * Z1 + np.sqrt(1 - rho**2) * Z2

    # Initialise arrays for price paths, variance paths, call prices, deltas
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    volatility_walks = np.zeros((random_walks, time_horizon))
    volatility_walks[:, 0] = v0
    call_prices = np.zeros((random_walks, time_horizon))
    deltas = np.zeros((random_walks, time_horizon))

    # Day 0: ATM, full year to expiry — look up implied vol at moneyness=1, T=1
    sigma_0 = float(vol_surface([[1.0, 1.0]]))
    call_prices[:, 0], deltas[:, 0] = black_scholes_call(
        init_price, K, time_horizon / 252, r, sigma_0)

    # Initialize implied vol array to store the implied vol at each step for each path
    implied_vols = np.zeros((random_walks, time_horizon))
    implied_vols[:, 0] = sigma_0

    # variance parameters are annualised so steps must be in years
    dt = 1 / 252  

    for i in range(1, time_horizon):
        # Euler-Maruyama step for stock price (log form for numerical stability)
        # S(i+1) = S(i) * exp((mu - v/2)*dt + sqrt(v)*sqrt(dt)*dw1)
        price_walks[:, i] = (price_walks[:, i-1] *
            np.exp((mu - 0.5 * volatility_walks[:, i-1]) * dt +
                   np.sqrt(volatility_walks[:, i-1]) * np.sqrt(dt) * dw1[:, i-1]))

        # Euler-Maruyama step for variance process
        # v(i+1) = v(i) + kappa*(theta - v(i))*dt + xi*sqrt(v)*sqrt(dt)*dw2
        # Full truncation: clip to zero if variance goes negative (numerical artefact)
        volatility_walks[:, i] = np.maximum(
            volatility_walks[:, i-1] +
            kappa * (theta - volatility_walks[:, i-1]) * dt +
            xi * np.sqrt(volatility_walks[:, i-1]) * np.sqrt(dt) * dw2[:, i-1], 0)

        # Look up implied vol from the precomputed surface        
        moneyness = price_walks[:, i] / K # moneyness = S/K tells us where we are relative to the strike
        T_remaining = (time_horizon - i) / 252 # T_remaining = time left to expiry in years

        # Generate implied vol for each path at this time step using the vol surface
        points = np.column_stack([moneyness, np.full(random_walks, T_remaining)])
        sigma_implied = vol_surface(points)  # shape (random_walks,)
        implied_vols[:, i] = sigma_implied  # store the implied vol for later analysis

        # Compute BS call price and delta using market-consistent implied vol
        # this is what a real trader would do: observe the market price,
        # back out implied vol, use that vol to compute their hedge ratio
        call_prices[:, i], deltas[:, i] = black_scholes_call(
            price_walks[:, i], K, T_remaining, r, sigma_implied)

    return price_walks, call_prices, deltas, implied_vols

class HedgeNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)

def train_deep_hedge(n, price_walks, implied_vols, time_horizon=252, init_price=100, sigma=0.1, K=100,
                    r=0.05, c=0.001):
    network = HedgeNetwork()
    optimiser = optim.Adam(network.parameters(), lr=1e-3)
    dataset = torch.utils.data.TensorDataset(price_walks, implied_vols)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=True)
    intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
    sigma_0 = float(vol_surface([[1.0, 1.0]]))
    call_price_0, _ = black_scholes_call(init_price, K, time_horizon / 252, r, sigma_0)
    scheduler = optim.lr_scheduler.StepLR(optimiser, step_size=100, gamma=0.5)

    for epoch in range(200):
        epoch_loss = 0.0
        for (batch_path, batch_iv) in dataloader:
            h_all = []
            for i in range(n):
                time_left = torch.full((batch_path.shape[0], 1), ((time_horizon-intervals[i])/time_horizon))
                 # Convert [1024,] into [1024,1] and centered around 1 to match time_left
                prices_at_ti = (batch_path[:, intervals[i]] / init_price).unsqueeze(1)
                iv_at_ti = batch_iv[:, intervals[i]].unsqueeze(1) # Get implied vol at time step i

                x = torch.cat([time_left, prices_at_ti, iv_at_ti], dim=1) # network input
                h = network(x)
                h_all.append(h)
            h_all = torch.cat(h_all,dim=1)

            if n==1:
                pi_T = (h_all[:, 0] * batch_path[:, -1]
                - (h_all[:, 0] * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                - torch.clamp(batch_path[:, -1] - K, min=0))
                transaction_cost = c * h_all[:, 0] * init_price + c * h_all[:, 0] * batch_path[:, -1]
                pi_T = pi_T - transaction_cost
            else:
                poi = intervals[1:-1]
                h_diffs = torch.diff(h_all, dim=1)
                nth_prices = batch_path[:, poi]
                time_value = torch.exp(torch.tensor(r * (time_horizon - poi) / 252, dtype=torch.float32))

                pi_T = (h_all[:, -1] * batch_path[:, -1]
                - (h_all[:, 0] * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                - torch.sum(h_diffs * nth_prices * time_value, dim=1)
                - torch.clamp(batch_path[:, -1] - K, min=0))

                transaction_cost = (c * h_all[:, 0] * init_price
                            + c * torch.sum(torch.abs(h_diffs) * nth_prices, dim=1)
                            + c * h_all[:, -1] * batch_path[:, -1])

                pi_T = pi_T - transaction_cost

            # Penalising terms outisde of [0,1]
            penalty = 0.1 * torch.mean(torch.clamp(h_all - 1, min=0)**2 + torch.clamp(-h_all, min=0)**2)
            loss = torch.mean(pi_T**2) + penalty
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            epoch_loss += loss.item()

        scheduler.step()
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: loss = {epoch_loss:.4f}")

    return network 

if __name__ == "__main__":
    # Initial parameters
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
    n_values = [2, 4, 5, 10, 21, 63, 126] # Number of times the portfolio is hedged
    results = []
    price_walks, call_prices, deltas, implied_vols = heston_model(vol_surface=vol_surface)  # Unpack the tuple returned by heston_model

    implied_vols_tensor = torch.tensor(implied_vols, dtype=torch.float32)
    price_walks_tensor = torch.tensor(price_walks, dtype=torch.float32)
    for n in n_values:
        print(f"Running n={n}...", end=" ")
        network = train_deep_hedge(n=n, price_walks=price_walks_tensor, implied_vols=implied_vols_tensor)
        torch.save(network.state_dict(), f'models/heston/deep_hedge_heston_n{n}.pt')
        print('done')