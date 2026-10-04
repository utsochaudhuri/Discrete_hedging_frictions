import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import norm

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

class HedgeNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)

def simul_price_path(random_walks=100000, sigma=0.1, mu=0.05/252,
                    init_price=100, time_horizon=252, delta_t=1):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))

    return price_walks

def train_deep_hedge(n, price_walks, time_horizon=252, init_price=100, sigma=0.1, K=100,
                    r=0.05, c=0.001):
    network = HedgeNetwork()
    optimiser = optim.Adam(network.parameters(), lr=1e-3)
    dataset = torch.utils.data.TensorDataset(price_walks)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=True)
    intervals = np.linspace(0, time_horizon-1, n+1, dtype=int)
    call_price_0 = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)
    scheduler = optim.lr_scheduler.StepLR(optimiser, step_size=100, gamma=0.5)

    for epoch in range(200):
        epoch_loss = 0.0
        for (batch_path,) in dataloader:
            h_all = []
            for i in range(n):
                time_left = torch.full((batch_path.shape[0], 1), ((time_horizon-intervals[i])/time_horizon))
                 # Convert [1024,] into [1024,1] and centered around 1 to match time_left
                prices_at_ti = (batch_path[:, intervals[i]] / init_price).unsqueeze(1)

                x = torch.cat([time_left, prices_at_ti], dim=1) # network input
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
    n_values = [1, 2, 4, 5, 10, 21, 63, 126, 256] # Number of times the portfolio is hedged
    results = []

    price_walks_tensor = torch.tensor(simul_price_path(), dtype=torch.float32)
    for n in n_values:
        print(f"Running n={n}...", end=" ")
        network = train_deep_hedge(n=n, price_walks=price_walks_tensor)
        torch.save(network.state_dict(), f'models/gbm/deep_hedge_n{n}_K100_sigma0.1.pt')
        print('done')