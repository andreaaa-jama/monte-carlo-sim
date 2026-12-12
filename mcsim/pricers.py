"""
European call pricing: Black-Scholes vs Monte Carlo.

Provides the Black-Scholes closed-form price and a Monte Carlo estimator under
the risk-neutral measure. Since a European payoff depends only on the final price,
S_T is simulated in a single exact step. The Monte Carlo price is returned with
its standard error and a 95% confidence interval, and is validated against the
closed-form value in the tests.
"""

import numpy as np
from scipy.stats import norm

from mcsim.paths import simulate_gbm


def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def mc_call(S0, K, r, sigma, T, n_paths, seed=None):
    paths = simulate_gbm(S0, r, sigma, T, 1, n_paths, seed=seed)
    ST = paths[:, -1]

    payoffs = np.maximum(ST - K, 0.0)
    discounted = np.exp(-r * T) * payoffs

    price = discounted.mean()
    std_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    ci = (price - 1.96 * std_error, price + 1.96 * std_error)
    return price, std_error, ci

def bs_delta(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1)


def bs_vega(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return S0 * norm.pdf(d1) * np.sqrt(T)

