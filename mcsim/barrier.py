"""
Down-and-out barrier option pricing.

The option is knocked out if the price falls below the barrier during its life.
Monitoring the barrier only at discrete time steps misses crossings between steps
and overprices the option, so the Broadie-Glasserman-Kou correction shifts the
barrier to approximate the discretely monitored price.

Functions
---------
down_and_out_call(S0, K, H, r, sigma, T)
    Exact price with a continuously monitored barrier. Only valid for H <= K
    (raises ValueError otherwise).
down_and_out_call_discrete(S0, K, H, r, sigma, T, n_steps)
    Approximate price with n_steps monitoring dates, via the BGK barrier shift
    H * exp(-0.5826 * sigma * sqrt(dt)).
mc_down_and_out_call(S0, K, H, r, sigma, T, n_steps, n_paths, seed, batch_size)
    Monte Carlo price, barrier checked at each step, valid for any barrier level.
    Paths are simulated in batches to limit memory use.
    Returns (price, std_error, (ci_low, ci_high)).
"""

import numpy as np

from mcsim.paths import simulate_gbm
from mcsim.pricers import bs_call

BGK_CONSTANT = 0.5826  # -zeta(1/2) / sqrt(2*pi), Broadie-Glasserman-Kou (1997)


def down_and_out_call(S0, K, H, r, sigma, T):
    if S0 <= H:
        return 0.0
    if H > K:
        raise ValueError("closed form only valid for H <= K")
    exponent = 2 * r / sigma**2 - 1
    return bs_call(S0, K, r, sigma, T) - (H / S0) ** exponent * bs_call(
        H**2 / S0, K, r, sigma, T
    )


def down_and_out_call_discrete(S0, K, H, r, sigma, T, n_steps):
    dt = T / n_steps
    H_shifted = H * np.exp(-BGK_CONSTANT * sigma * np.sqrt(dt))
    return down_and_out_call(S0, K, H_shifted, r, sigma, T)


def mc_down_and_out_call(
    S0, K, H, r, sigma, T, n_steps, n_paths, seed=None, batch_size=20_000
):
    seeds = np.random.SeedSequence(seed).spawn(int(np.ceil(n_paths / batch_size)))
    discount = np.exp(-r * T)
    payoffs = []

    remaining = n_paths
    for batch_seed in seeds:
        n = min(batch_size, remaining)
        paths = simulate_gbm(S0, r, sigma, T, n_steps, n, seed=batch_seed)
        alive = paths.min(axis=1) > H
        payoffs.append(discount * np.maximum(paths[:, -1] - K, 0.0) * alive)
        remaining -= n

    payoffs = np.concatenate(payoffs)
    price = payoffs.mean()
    std_error = payoffs.std(ddof=1) / np.sqrt(n_paths)
    ci = (price - 1.96 * std_error, price + 1.96 * std_error)
    return price, std_error, ci
