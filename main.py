import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Black Scholes option pricing function
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta

# Call option payoff function
def call_option_payoff(S, K):
    return np.maximum(S - K, 0)

# Hedging portfolio function with calendar rebalancing
def hedge_portfolio_calendar(n, random_walks=100000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    call_prices = np.zeros((random_walks, time_horizon))
    deltas = np.zeros((random_walks, time_horizon))
    call_prices[:, 0],deltas[:, 0] = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

    for i in range(1, time_horizon):
        price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))
        call_prices[:, i], deltas[:, i] = black_scholes_call(price_walks[:, i], K, (time_horizon - i) / 252, r, sigma)

    # n=x: Hedging x number of times (with equal calendar rebalancing)
    pi_t_n = np.zeros(random_walks)
    delta_0 = deltas[0, 0] # Initial delta
    call_price_0 = call_prices[0, 0] # Initial call option price
    if n == 1:
        # Calculating the portfolio value at time horizon with single hedge (n=1) at start of the time horizon
        pi_t_n = (delta_0 * price_walks.T[-1,:] 
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
                - np.maximum(price_walks.T[-1,:] - K, 0))
        transaction_cost = (c * delta_0 * init_price) + (c * deltas[:, -1] * price_walks[:, -1])
        pi_t_n -= transaction_cost
    else:
        poi = np.linspace(0, time_horizon-1, n+1, dtype=int)[1:-1]
        poi_with_start = np.concatenate([[0], poi])
        delta_diffs = np.diff(deltas[:, poi_with_start], axis=1)
        nth_prices = price_walks[:, poi]
        time_value = np.exp(r * (time_horizon - poi) / 252)

        pi_t_n = (deltas[:, poi[-1]] * price_walks.T[-1,:]
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252)
                - np.sum(delta_diffs * nth_prices * time_value, axis=1)
                - np.maximum(price_walks.T[-1,:] - K, 0))
        
        transaction_cost = (c * delta_0 * init_price
                  + c * np.sum(np.abs(delta_diffs) * nth_prices, axis=1)
                  + c * deltas[:, poi[-1]] * price_walks[:, -1])
        
        pi_t_n -= transaction_cost

    return pi_t_n

# Hedging portfolio function with delta rebalancing
def hedge_portfolio_delta(n=-1, random_walks=100000, sigma=0.2, mu=0.05/252, 
                    r=0.05, K=100, init_price=100, time_horizon=252, delta_t=1, c=0.001, epsilon=0.05):
    daily_sigma = sigma / np.sqrt(252)

    # Generating random price paths using Geometric Brownian Motion and calculating call option prices, deltas using BSM
    price_walks = np.zeros((random_walks, time_horizon))
    price_walks[:, 0] = init_price
    call_prices = np.zeros((random_walks, time_horizon))
    deltas = np.zeros((random_walks, time_horizon))
    call_prices[:, 0],deltas[:, 0] = black_scholes_call(init_price, K, time_horizon / 252, r, sigma)

    # n=x: Hedging x number of times (with equal calendar rebalancing)
    if n == 1:
        for i in range(1, time_horizon):
            price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))
            call_prices[:, i], deltas[:, i] = black_scholes_call(price_walks[:, i], K, (time_horizon - i) / 252, r, sigma)
        pi_t_n = np.zeros(random_walks)
        delta_0 = deltas[0, 0] # Initial delta
        call_price_0 = call_prices[0, 0] # Initial call option price

        # Calculating the portfolio value at time horizon with single hedge (n=1) at start of the time horizon
        pi_t_n = (delta_0 * price_walks.T[-1,:] 
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
                - np.maximum(price_walks.T[-1,:] - K, 0))
        transaction_cost = (c * delta_0 * init_price) + (c * deltas[:, -1] * price_walks[:, -1])
        pi_t_n -= transaction_cost
    else:
        delta_held = deltas[:, 0].copy()  # Initial delta held
        sum_value_changes = np.zeros((random_walks, time_horizon-1))
        cum_transaction_cost = np.zeros(random_walks)
        for i in range(1, time_horizon):
            price_walks[:, i] = price_walks[:, i-1] * np.exp((mu - 0.5 * daily_sigma**2) * delta_t + daily_sigma * np.sqrt(delta_t) * np.random.normal(size=random_walks))
            call_prices[:, i], deltas[:, i] = black_scholes_call(price_walks[:, i], K, (time_horizon - i) / 252, r, sigma)
            delta_current = deltas[:, i]
            rebalance_mask = np.abs(delta_current - delta_held) > epsilon  # Rebalance if delta changes by more than 0.05
            sum_value_changes[:, i-1][rebalance_mask] = (delta_current - delta_held)[rebalance_mask] * price_walks[:, i][rebalance_mask]  * np.exp(r * (time_horizon - i) / 252)  # Value changes due to delta adjustments
            cum_transaction_cost[rebalance_mask] += c * np.abs(delta_current - delta_held)[rebalance_mask] * price_walks[:, i][rebalance_mask]  # Transaction costs for rebalancing
            delta_held[rebalance_mask] = delta_current[rebalance_mask]  # Update held delta for rebalanced paths
        pi_t_n = np.zeros(random_walks)
        delta_0 = deltas[0, 0] # Initial delta
        call_price_0 = call_prices[0, 0] # Initial call option price

        # Calculating the portfolio value at time horizon with multiple hedges (n>1)
        pi_t_n = (delta_held * price_walks.T[-1,:] 
                - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
                - np.sum(sum_value_changes, axis=1)
                - np.maximum(price_walks.T[-1,:] - K, 0))
        transaction_cost = cum_transaction_cost + (c*delta_0*init_price) + (c*delta_held*price_walks[:, -1])
        pi_t_n -= transaction_cost

    return pi_t_n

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
    n_values = [1, 2, 4, 5, 10, 21, 63, 126, 252] # Number of times the portfolio is hedged
    results = []

    for n in n_values:
        pi_t_n = hedge_portfolio_calendar(sigma=sigma, n=n)
        results.append({
            'n': n,
            'std': np.std(pi_t_n),
            'mean': np.mean(pi_t_n),
            'p5': np.percentile(pi_t_n, 5)
        })

    print(results)

    n_values = np.array([result['n'] for result in results])
    stds = np.array([result['std'] for result in results]) # Standard deviation of portfolio values for each n
    means = np.array([result['mean'] for result in results]) # Mean of portfolio values for each n
    exp_squared_hedge_error = stds**2 + means**2 # Expected squared hedge error for each n

    # # Plotting log log of n* against c values
    # c_values = [0.005, 0.01, 0.02, 0.05] # Transaction costs
    # n_star_values = [33, 15, 6, 1] # Obtained through grpahical analysis of the Expected Squared Hedge Error vs Number of Hedges (n)
    # plt.figure(figsize=(10, 6))
    # plt.loglog(c_values, n_star_values, marker='o', linestyle='-', color='blue')
    # plt.title('Log-Log Plot of Optimal Number of Hedges (n*) vs Transaction Cost (c)')
    # plt.xlabel('Transaction Cost (c)')
    # plt.ylabel('Optimal Number of Hedges (n*)')
    # plt.grid()
    # plt.show()

    # # Finding the slope of the log-log plot to determine the convergence rate
    # slope, intercept = np.polyfit(np.log(c_values), np.log(n_star_values), 1)
    # print(f"Convergence rate slope: {slope:.4f}")

    # Plotting expected squared hedge error vs n
    plt.figure(figsize=(10, 6))
    plt.plot(n_values, exp_squared_hedge_error, marker='o', linestyle='-', color='blue')
    plt.title('Expected Squared Hedge Error vs Number of Hedges (n), c=0.001')
    plt.xlabel('Number of Hedges (n)')
    plt.ylabel('Expected Squared Hedge Error')
    # adding point labels
    for i, txt in enumerate(exp_squared_hedge_error):
        plt.annotate(f'{txt:.2f}', (n_values[i], exp_squared_hedge_error[i]), textcoords="offset points", xytext=(0,10), ha='center')
    plt.grid()
    plt.show()

    # # Plotting log-log plot of standard deviation vs n
    # plt.figure(figsize=(10, 6))
    # plt.loglog(n_values, stds, marker='o', linestyle='-', color='blue')
    # plt.title('Log-Log Plot of Standard Deviation vs Number of Hedges (n)')
    # plt.xlabel('Number of Hedges (n)')
    # plt.ylabel('Standard Deviation of Portfolio Values')
    # plt.grid()
    # plt.show()

    # slope, intercept = np.polyfit(np.log(n_values), np.log(stds), 1)
    # print(f"Convergence rate slope: {slope:.4f}")

    ## n=1: Single hedge at the start of the time horizon
    # # Initialising our portfolio with Δ shares hedged with a covered call option
    # pi_t_1 = np.zeros(random_walks)
    # delta_0 = deltas[0, 0] # Initial delta
    # call_price_0 = call_prices[0, 0] # Initial call option price

    # # Calculating the portfolio value at time horizon with single hedge (n=1) at start of the time horizon
    # pi_t_1 = (delta_0 * price_walks.T[-1,:] 
    #         - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
    #         - np.maximum(price_walks.T[-1,:] - K, 0))

    # # Mean, standard deviation and 5th percentile of portfolio values (for n=1)
    # mean_portfolio_value = np.mean(pi_t)
    # std_portfolio_value = np.std(pi_t)
    # percentile_5 = np.percentile(pi_t, 5)
    # print(f"Mean Portfolio Value: {mean_portfolio_value:.2f}")
    # print(f"Standard Deviation of Portfolio Value: {std_portfolio_value:.2f}")
    # print(f"5th Percentile of Portfolio Value: {percentile_5:.2f}")


    ## n=2: Rebalancing hedge at the start and mid of the time horizon
    # # Initialising our portfolio with Δ shares hedged with a covered call option
    # pi_t_2 = np.zeros(random_walks)

    # # Calculating the portfolio value at time horizon with rebalancing hedge (n=2) at start and mid of the time horizon
    # mid_point = time_horizon // 2
    # pi_t_2 = (deltas[:,mid_point] * price_walks.T[-1,:] 
    #      - (delta_0 * init_price - call_price_0) * np.exp(r * time_horizon / 252) 
    #      + (delta_0 - deltas[:,mid_point]) * price_walks.T[mid_point,:] * np.exp(r * (time_horizon - mid_point) / 252) 
    #      - np.maximum(price_walks.T[-1,:] - K, 0))

    # print(np.std(pi_t_1), np.std(pi_t_2))
    # print(np.percentile(pi_t_1, 5), np.percentile(pi_t_2, 5))

    # # Mean, standard deviation and 5th percentile of portfolio values (for n=2)
    # mean_portfolio_value = np.mean(pi_t_2)
    # std_portfolio_value = np.std(pi_t_2)
    # percentile_5 = np.percentile(pi_t_2, 5)
    # print(f"Mean Portfolio Value: {mean_portfolio_value:.2f}")
    # print(f"Standard Deviation of Portfolio Value: {std_portfolio_value:.2f}")
    # print(f"5th Percentile of Portfolio Value: {percentile_5:.2f}")


    # # Plotting delta value and call option price over time for the first random walk with twin axes
    # fig, ax1 = plt.subplots(figsize=(10, 6))

    # ax1.plot(deltas[0], label='Delta of Call Option', color='blue')
    # ax1.set_xlabel('Time (days)')
    # ax1.set_ylabel('Delta', color='blue')
    # ax1.tick_params(axis='y', labelcolor='blue')

    # ax2 = ax1.twinx()
    # ax2.plot(call_prices[0], label='Call Option Price', color='red')
    # ax2.set_ylabel('Call Option Price', color='red')
    # ax2.tick_params(axis='y', labelcolor='red')

    # plt.title('Delta and Call Option Price Over Time')
    # plt.grid()
    # plt.show()
    # plt.ylabel('Value')
    # plt.legend()
    # plt.grid()
    # plt.show()

    # # Plotting histogram of portfolio values at the end of the time horizon
    # plt.figure(figsize=(10, 6))
    # plt.hist(pi_t, bins=20, edgecolor='black')
    # plt.title('Histogram of Portfolio Values at Time Horizon')
    # plt.xlabel('Portfolio Value')
    # plt.ylabel('Frequency')
    # plt.grid()
    # plt.show()

    # # Plotting histogram of portfolio values at the end of the time horizon for n=1 and n=2
    # plt.figure(figsize=(10, 6))
    # plt.hist(pi_t_1, bins=20, alpha=0.5, label='Single Hedge (n=1)', edgecolor='black')
    # plt.hist(pi_t_2, bins=20, alpha=0.5, label='Rebalancing Hedge (n=2)', edgecolor='black')
    # plt.title('Histogram of Portfolio Values at Time Horizon')
    # plt.xlabel('Portfolio Value')
    # plt.ylabel('Frequency')
    # plt.legend()
    # plt.grid()
    # plt.show()