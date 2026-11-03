import yfinance as yf
import numpy as np

data = yf.download('AAPL', start='2020-01-01', end='2024-12-31')
prices = data['Close'].values.flatten()

# Daily log returns for the full sample
all_returns = np.log(prices[1:] / prices[:-1])

## v0 Calculation (current variance of returns using last 30 trading days of Dec 2024)
v0 = np.var(all_returns[-30:]) * 252

## Theta Calculation (long run variance of returns across full 5 year sample)
theta = np.var(all_returns) * 252

## Kappa Calculation (mean reversion speed, how quickly does variance revert back to long term variance (theta))
# Computing 30 day rolling variance using non-overlapping windows
rolling_var = []
for i in range(0, len(all_returns) - 29, 30):
    rolling_var.append(np.var(all_returns[i:i+30]) * 252)
rolling_var = np.array(rolling_var)

# Estimating Kappa using AR(1) regression on rolling realised variance: v_t = a + b * v_{t-1}
# kappa = -log(b) annualised from monthly steps
b, a = np.polyfit(rolling_var[:-1], rolling_var[1:], 1)
kappa = -np.log(max(b, 0.01)) * (252 / 30)

## Xi Calculation (volatility of volatility)
# Standard deviation of changes in rolling realised vol, annualised from monthly steps
rolling_vol = np.sqrt(rolling_var)
vol_changes = np.diff(rolling_vol)
xi = np.std(vol_changes) * np.sqrt(252 / 30)

## Rho Calculation (correlation between stock returns and volatility changes)
# Using non-overlapping 30-day blocks: average return per block vs vol change per block
block_returns = []
for i in range(0, len(all_returns) - 29, 30):
    block_returns.append(np.mean(all_returns[i:i+30]))
block_returns = np.array(block_returns)

# correlate block returns with vol changes (one fewer entry due to diff)
rho = np.corrcoef(block_returns[1:len(vol_changes)+1], vol_changes)[0, 1]

print(f"v0    = {v0:.4f}  (sigma = {np.sqrt(v0):.2%})")
print(f"theta = {theta:.4f}  (sigma = {np.sqrt(theta):.2%})")
print(f"kappa = {kappa:.4f}")
print(f"xi    = {xi:.4f}")
print(f"rho   = {rho:.4f}")

## Value estimates obtained:
# v0    = 0.0222  (sigma = 14.91%)
# theta = 0.1002  (sigma = 31.65%)
# kappa = 15.5197
# xi    = 0.4342
# rho   = -0.5283