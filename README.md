# Monte Carlo Simulation Engine

A from-scratch Monte Carlo engine in Python (NumPy), built to simulate stock price
paths under Geometric Brownian Motion and, next, to price derivatives with
quantified error. Every result is checked against a known analytical answer.

**Full walkthrough with results:** [notebooks/results.ipynb](notebooks/results.ipynb)

## Key results

- **Validated:** Monte Carlo prices match Black-Scholes within their 95% confidence intervals.
- **Variance reduction:** a control variate gives the precision of ~7× more paths on a European call.
- **Asian option (no closed form):** using the geometric Asian as a control variate cuts the
  standard error from 0.0256 to 0.0007, a variance reduction of over 1,000×.
- **Barrier option:** the simulation and the Broadie-Glasserman-Kou corrected formula agree
  at every monitoring frequency, isolating discretisation bias from statistical error.
- **Greeks:** common random numbers reduce the variance of the delta estimate by over 1,000×.

## Model

Prices follow Geometric Brownian Motion:

$$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$$

Instead of an Euler approximation, the simulator uses the exact solution of the SDE,
so there is no discretisation error:

$$S_{t+\Delta t} = S_t \exp\!\Big(\big(\mu - \tfrac{1}{2}\sigma^2\big)\Delta t + \sigma\sqrt{\Delta t}\,Z\Big), \qquad Z \sim \mathcal{N}(0,1)$$

The `-σ²/2` term (Itô correction) keeps the expected price equal to `S0 · e^{μT}`.
All paths are generated in one vectorised NumPy operation (no Python loops).

## Results

![GBM paths and distribution of final prices](figures/gbm_paths.png)

With `S0 = 100`, `μ = 5%`, `σ = 20%`, `T = 1 year`, 252 steps and 100,000 paths,
the simulated mean final price is close to the theoretical `100 · e^{0.05} ≈ 105.13`
(see the legend of the right-hand plot). The distribution of final prices is
log-normal, as expected.

### European call pricing

Monte Carlo price vs the exact Black-Scholes price (`S0=K=100`, `r=5%`, `σ=20%`, `T=1`):

| Method | Price |
|---|---|
| Black-Scholes | 10.4506 |
| Monte Carlo (200,000 paths) | 10.3993 ± 0.0328 (95% CI: [10.335, 10.464]) |

The standard error shrinks as 1/√N: 100× more paths buys only 10× more precision.

![Monte Carlo convergence](figures/convergence.png)

### Variance reduction

Same number of paths (10,000), 2,000 independent runs per method:

| Method | Spread of the estimate | Variance reduction |
|---|---|---|
| Plain Monte Carlo | ±0.151 | ×1 |
| Antithetic variates | ±0.106 | ×2 |
| Control variate (discounted stock price, E = S0) | ±0.057 | ×7 |

The control variate gives the precision of plain Monte Carlo with ~7× more paths.
The optimal coefficient β = Cov(Y, X) / Var(X) is the slope of a regression of the
payoff on the stock price, close to the option's delta.

![Variance reduction](figures/variance_reduction.png)

### Arithmetic Asian call (no closed form)

Payoff on the average of 52 weekly prices: `max(mean(S_1..S_52) − K, 0)`.
There is no closed form for the arithmetic average, but the geometric average is
log-normal and has an exact price, so it is used as a control variate.

| | Price | Std. error (100,000 paths) |
|---|---|---|
| European call (Black-Scholes) | 10.4506 | exact |
| Geometric Asian call (closed form) | 5.6374 | exact |
| Arithmetic Asian, plain MC | 5.869 | 0.0256 |
| Arithmetic Asian, geometric control variate | 5.8543 | 0.0007 |

Variance reduction ≈ ×1,300: the same precision as plain Monte Carlo with over
1,000× more paths. Validation: the geometric formula is checked against simulation
and reduces to Black-Scholes with one fixing; both estimators agree; and
geometric < arithmetic < European, as theory requires.

### Down-and-out barrier call

A call (`K = 100`) that is cancelled if the price ever touches `H = 90`.
The closed form assumes the barrier is watched continuously; a simulation only checks it
at discrete dates, so it misses crossings between dates and **overprices** the option.
This discretisation bias does not shrink with more paths, only with more time steps.

The Broadie-Glasserman-Kou correction (shift the barrier to `H·exp(−0.5826 σ √Δt)`)
predicts the discretely monitored price, and matches the simulation at every step count.

| Monitoring dates | Monte Carlo (± 95% CI) | Continuous formula + BGK |
|---|---|---|
| 12 | 9.580 ± 0.065 | 9.580 |
| 52 | 9.154 ± 0.065 | 9.174 |
| 252 | 8.902 ± 0.064 | 8.914 |
| continuous | n/a | 8.665 (exact) |

![Barrier option](figures/barrier.png)

### Greeks with common random numbers

Delta and vega are estimated by central finite differences, `(C(θ+h) − C(θ−h)) / 2h`.
If the two prices use independent random draws, their noise does not cancel and is
divided by `2h`: the error explodes as `h` shrinks. Reusing the same draws for both
prices (common random numbers) makes the noise cancel path by path.

| Delta (200,000 paths, h = 0.5) | Estimate | Std. error |
|---|---|---|
| Black-Scholes | 0.6368 | exact |
| Independent draws | 0.653 | 0.046 |
| Common random numbers | 0.6360 | 0.0013 |
| Pathwise derivative (no bump) | 0.6359 | 0.0013 |

Common random numbers cut the variance by ~1,300×. Large bumps add a finite-difference
bias; the pathwise estimator has neither the bump nor the bias.

![Greeks](figures/greeks.png)

## Validation

27 `pytest` tests check every estimator against an exact answer or an independent method:

- GBM paths: shape, starting value, mean of S_T and log-return statistics vs closed form.
- European call: Monte Carlo (plain, antithetic, control variate) vs Black-Scholes, within 3 standard errors.
- Asian: geometric formula vs simulation, reduction to Black-Scholes with one fixing,
  agreement of plain and control-variate estimators, price ordering.
- Barrier: limiting cases, Monte Carlo vs the BGK-corrected formula, upward discretisation bias.
- Greeks: finite-difference and pathwise estimators vs Black-Scholes delta and vega.

## Project structure

```
mcsim/
  paths.py               GBM path simulator (exact solution)
  pricers.py             Black-Scholes price and Greeks, plain Monte Carlo
  variance_reduction.py  antithetic variates, control variate
  asian.py               arithmetic Asian call, geometric control variate
  barrier.py             down-and-out call, BGK correction
  greeks.py              finite-difference (CRN) and pathwise Greeks
tests/                   one test file per module
plot_*.py                scripts that regenerate figures/
notebooks/results.ipynb  full walkthrough with outputs
```

## Quickstart

```bash
git clone https://github.com/andreaaa-jama/monte-carlo-sim.git
cd monte-carlo-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -v                 # run all tests
python plot_paths.py                # GBM paths
python plot_convergence.py          # convergence study (1/√N)
python plot_variance_reduction.py   # variance reduction comparison
python plot_barrier.py              # barrier discretisation bias
python plot_greeks.py               # Greeks with common random numbers
jupyter notebook notebooks/results.ipynb   # full walkthrough       # regenerate the figure
```

```python
from mcsim.paths import simulate_gbm

paths = simulate_gbm(
    S0=100, mu=0.05, sigma=0.2, T=1, n_steps=252, n_paths=100_000, seed=1
)
# shape: (n_paths, n_steps + 1)
```
