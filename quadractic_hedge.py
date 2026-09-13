# quadratic_hedge.py
# Quadratic (mean-variance) hedging under discrete calendar rebalancing

# Stage 1: simulate training paths (GBM), at each rebalance time bin by S_{t_i},
# regress C_T onto excess return to get xi_i(S) lookup table

# Stage 2: simulate fresh test paths, use lookup table to trade, compute Pi_T and E[Pi_T^2]

# Compare against delta hedge from main.py across n_values
# Repeat under varying c for n* vs c scaling law
# Extend to Heston — condition on (S, sigma_imp) instead of S alone