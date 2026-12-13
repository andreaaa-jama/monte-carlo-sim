"""
GBM path simulator.

Simulates stock price paths under Geometric Brownian Motion using the exact
solution of the SDE, so there is no discretisation error at the simulated dates:

    S_{t+dt} = S_t * exp((mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z),  Z ~ N(0, 1)

Log-increments are summed with a cumulative sum and exponentiated, so all paths
are generated in one vectorised NumPy operation (no Python loops).

Functions
---------
generate_z_matrix(n_paths, n_steps, seed)
    Matrix of independent standard normal draws, shape (n_paths, n_steps).
simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed)
    Simulated price paths, shape (n_paths, n_steps + 1); column 0 is S0.
"""

import numpy as np


def generate_z_matrix(n_paths, n_steps, seed=None):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_paths, n_steps))


def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=None):
    dT = T / n_steps
    Z = generate_z_matrix(n_paths, n_steps, seed=seed)

    log_increments = (mu - (0.5 * sigma**2)) * dT + sigma * np.sqrt(dT) * Z
    log_paths = np.cumsum(log_increments, axis=1)
    paths = S0 * np.exp(log_paths)

    start = np.full((n_paths, 1), S0)
    return np.hstack((start, paths))
