# statpy

[![tests](https://github.com/spieseba/statpy/actions/workflows/ci.yml/badge.svg)](https://github.com/spieseba/statpy/actions/workflows/ci.yml)

statpy is a Python library for statistical analysis, error propagation and autocorrelation estimation of Markov chain Monte Carlo data (e.g. from lattice field theory simulations).

- Error estimation and propagation for autocorrelated data by jackknife and bootstrap with binning, and by the gamma method, which estimates the autocorrelations directly
- Built on [NumPy](https://numpy.org) and [JAX](https://github.com/jax-ml/jax):
  - Data storage and core statistical calculations with NumPy
  - Function transformations with JAX: automatic differentiation (autodiff) for gamma-method error propagation, vectorized evaluation of jackknife and bootstrap replicates (`vmap`), and just-in-time compilation (`jit`)
- Nonlinear least-squares fits with error propagation by all three methods
- Quantities that combine multiple independent ensembles and external inputs: autocorrelations and errors are estimated per ensemble, with an error budget of the contributions of each ensemble and external input
- Delayed binning (Spiegel, Lehner, [Phys. Rev. D 111](https://doi.org/10.1103/mj3d-yq87)): jackknife errors of derived quantities at any bin size, without repeating the analysis
- HDF5 storage (`Database`): save and load quantities with their full error-propagation data and provenance (ensemble layout and `statpy` commit)

statpy enables JAX's 64-bit mode on import.

## Installation

Requires Python >= 3.14 and [uv](https://docs.astral.sh/uv/getting-started/). From your project directory:

```bash
uv add git+https://github.com/spieseba/statpy --tag v2.1.0  # omit tag for the latest commit
uv run python -c "import statpy"
```

Minor releases (`2.x`) may break the API and the HDF5 `Database` format.

## Examples

### Example 1: a single Markov chain

We generate a chain with known integrated autocorrelation time and compare the error estimates of its mean from gamma method, jackknife, and bootstrap.

```python
import numpy as np
import statpy as sp

# Generate Markov chain with num_configs samples with integrated autocorrelation time tau via AR(1):
num_configs = 100_000
tau = 8.0
rng = np.random.default_rng(1337)
chain = sp.simulation.ar1.generate_chains(tau=tau, num_configurations=num_configs, rng=rng)
x = sp.Variable.from_data(
    observations=chain,
    layout=sp.Layout("Ensemble-E", monte_carlo_times=np.arange(num_configs)),
    bootstrap_indices=sp.statistics.bootstrap.generate_bootstrap_indices(500, num_configs, rng)
)

x.summarize()
```

```text
Ensemble-E: N = 100000, gamma S = 1.5
value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap   tau_int   W
    0.012(13)    0.013       0.0032       0.0034  8.31(40)  67
```

The AR(1) chain has unit variance, so for a sufficiently long chain the expected error of its mean is `sqrt(2 tau / num_configs)` = 0.0126. The gamma method estimates it correctly (within margin of errors), and also estimates `tau_int` close to the exact value of 8. Jackknife and bootstrap ignore autocorrelations, so their errors are too small by roughly a factor of four.

The left plot shows the first 500 samples of the Monte Carlo history. The right plot shows the integrated autocorrelation time against the summation window `W`:

```python
import matplotlib.pyplot as plt

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
x.plot_observations(ax0).set_xlim(0, 500)
x.gamma_method().plot_integrated_autocorrelation_time(ax1)
fig.savefig("markov_chain.png", dpi=150)
```

![Monte Carlo history and integrated autocorrelation time of the chain](docs/markov_chain.png)

Binning removes the autocorrelations in the chain, so jackknife and bootstrap can estimate the error if the bin size is chosen appropriately (bin size >> `tau`). The bootstrap indices have to be adapted accordingly:

```python
for bin_size in (4, 16, 64, 128):
    bootstrap_indices = sp.statistics.bootstrap.generate_bootstrap_indices(500, num_configs // bin_size, rng)
    binned = x.bin(bin_size, bootstrap_indices=bootstrap_indices)
    print(f"bin size {bin_size}:")
    binned.summarize()
    print()
```

```text
bin size 4:
Ensemble-E: N = 25000, gamma S = 1.5
value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap   tau_int   W
    0.012(13)    0.013       0.0059       0.0060  2.44(13)  19

bin size 16:
Ensemble-E: N = 6250, gamma S = 1.5
value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap    tau_int  W
    0.012(13)    0.013       0.0096       0.0094  0.927(60)  7

bin size 64:
Ensemble-E: N = 1562, gamma S = 1.5
value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap    tau_int  W
    0.012(14)    0.014        0.012        0.012  0.680(67)  4

bin size 128:
Ensemble-E: N = 781, gamma S = 1.5
value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap    tau_int  W
    0.012(14)    0.014        0.012        0.012  0.641(89)  4
```

Jackknife and bootstrap errors grow with the bin size and approach the expected 0.0126 at bin sizes well above `tau`. The gamma-method error stays about the same. `tau_int` is then understood in units of bins and approaches 1/2 because the bins become independent.

### Example 2: a lattice QCD correlator

We simulate a correlator `2 exp(-0.3 t)` with true mass 0.3 and extract that mass. All time slices share a large AR(1) chain, which makes them strongly correlated, and each has a small chain of its own. As in real correlators, the relative noise grows with `t`.

```python
import numpy as np
import statpy as sp

# Simulate 6400 measurements of 16 time slices
num_configs = 6400
t = np.arange(16)
rng = np.random.default_rng(0)
shared_chain = sp.simulation.ar1.generate_chains(tau=2.0, num_configurations=num_configs, rng=rng)
separate_chains = sp.simulation.ar1.generate_chains(tau=np.full(16, 4.0), num_configurations=num_configs, rng=rng)
relative_noise = 0.02 * np.exp(0.15 * t)
observations = 2 * np.exp(-0.3 * t) * (1 + relative_noise * (shared_chain[:, None] + 0.1 * separate_chains))

correlator = sp.Variable.from_data(
    observations=observations,
    layout=sp.Layout("Ensemble-E", monte_carlo_times=np.arange(num_configs)),
    bootstrap_indices=sp.statistics.bootstrap.generate_bootstrap_indices(500, num_configs, rng)
)
```

The effective mass `log(C(t) / C(t+1))` is a nonlinear function of correlator time slices. `Variable.derive` propagates its errors through this function. For automatic gamma-method error propagation, write the function using `jax.numpy` (`jnp`) so JAX can compute its derivatives. The input data remain NumPy arrays.

Functions that JAX cannot differentiate can still be used for jackknife and bootstrap propagation; gamma-method propagation requires supplying their Jacobians explicitly.

```python
import jax.numpy as jnp
import matplotlib.pyplot as plt

effective_mass = sp.Variable.derive(lambda c: jnp.log(c[:-1] / c[1:]), correlator)

fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.errorbar(t[:-1], effective_mass.central_value, effective_mass.gamma_method().error, fmt="o", capsize=3, label="effective mass")
ax.axhline(0.3, color="C1", label="exact value")
ax.set(xlabel="$t$", ylabel=r"$m_\mathrm{eff}(t)$")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("effective_mass.png", dpi=150)
```

![Effective mass and the exact value](docs/effective_mass.png)

We perform an uncorrelated fit of the correlator to `A exp(-m t)` with time slices 2 to 15 using the `least_squares_fit` method. The derivatives are computed automatically via autodiff:

```python
fit_range = np.arange(2, 16)
weight_matrix = np.diag(1.0 / correlator.gamma_method().error[fit_range] ** 2)
fit = correlator.least_squares_fit(
    model=sp.qcd.correlator.models.exp(),
    fit_range=fit_range,
    initial_parameters=np.array([2.0, 0.3]),
    weight_matrix=weight_matrix,
)
fit.summarize(components={"A": 0, "m": 1})
```

```text
fit range      2..15 (14 points); 2 parameters
chi2/chi2_exp  0.263/0.532(35) = 0.494, p = 0.71 (gamma)
chi2/dof       0.263/12 = 0.0219, p = 1.00

Ensemble-E: N = 6400, shape (2,), gamma S = 1.5
component  value (gamma)  σ_gamma  σ_jackknife  σ_bootstrap   tau_int   W
A            1.99988(27)  0.00027      0.00011      0.00011  3.01(31)  20
m            0.30001(22)  0.00022      0.00011      0.00010  2.04(18)  14
```

The mass agrees with the true value 0.3 within its error. Because this is an uncorrelated fit to strongly correlated time slices, the standard `chi2/dof` is far below 1 (`p = 1.00`). The expected chi-squared `chi2_exp` and corresponding generalized p-value (Bruno, Sommer, [arXiv:2209.14188](https://arxiv.org/abs/2209.14188)) account for the correlations and autocorrelations of the data (`chi2/chi2_exp = 0.494`, `p = 0.71`).

As in Example 1, binning brings the jackknife error of `m` close to the gamma-method error. Delayed binning allows us to do this without repeating the fit:

```python
for bin_size in (1, 8, 16, 32, 64):
    print(bin_size, f"{fit.parameters.jackknife_variance(bin_size)[1]**.5:.1e}")
```

```text
1 1.1e-04
8 1.9e-04
16 2.1e-04
32 2.3e-04
64 2.5e-04
```

### Example 3: combining ensembles and external inputs

Variables from independent ensembles are combined with `derive`. With the gamma method and jackknife, the error is computed for each ensemble on its own and the variances are added. An external input is a number with a covariance that does not come from the Monte Carlo data, such as a renormalization constant from a publication; its variance is propagated to first order. `summarize` shows the contribution of each ensemble and external input. We form the ratio of the means of two chains with means 1 and 2, standard deviation 0.1, and different autocorrelation times, and multiply it by an external input Z = 1.5000(3).

```python
import numpy as np
import statpy as sp

rng = np.random.default_rng(0)
chain_a = 1 + 0.1 * sp.simulation.ar1.generate_chains(tau=1.0, num_configurations=40000, rng=rng)
chain_b = 2 + 0.1 * sp.simulation.ar1.generate_chains(tau=2.0, num_configurations=40000, rng=rng)
a = sp.Variable.from_data(observations=chain_a, layout=sp.Layout("Ensemble-A", monte_carlo_times=np.arange(40000)))
b = sp.Variable.from_data(observations=chain_b, layout=sp.Layout("Ensemble-B", monte_carlo_times=np.arange(40000)))
Z = sp.Variable.from_external("Z", mean=1.5, covariance=[[0.0003**2]])

result = sp.Variable.derive(lambda a, b, Z: Z * a / b, a, b, Z)
result.summarize(jackknife_bin_size=32)
```

```text
Ensemble-A: N = 40000; Ensemble-B: N = 40000, gamma S = 1.5, jackknife bin size = 32
value (gamma)  σ_gamma  σ_jackknife
  0.75048(67)  0.00067      0.00066

error budget  var % (gamma)  σ_gamma  σ_jackknife    tau_int   W
Ensemble-A            62.7%  0.00053      0.00053  0.988(29)   9
Ensemble-B            32.2%  0.00038      0.00036  2.047(80)  17
[ext] Z                5.1%  0.00015      0.00015
```

The jackknife errors are computed at bin size 32, where a bin-size study as in Example 1 shows that they no longer grow.

By error propagation, each source contributes its error times the derivative of `Z a / b` with respect to it. The means of the chains have the errors `0.1 sqrt(2 tau / N)` of Example 1, which gives 0.00053 from ensemble A and 0.00038 from ensemble B; Z contributes 0.0003 × 0.5 = 0.00015. The expected total is 0.00067.

`summarize` shows the total error. `gamma_method` and `jackknife_variance` return the statistical error alone; `total_variance` adds the external inputs, and `error_budget` returns the error from each source.

A systematic error that is given as a variance can be entered in the same way, as an external input with mean 0 that is added to the result:

```python
systematic = sp.Variable.from_external("systematic", mean=0.0, covariance=[[0.0002**2]])
result = sp.Variable.derive(lambda result, systematic: result + systematic, result, systematic)
result.summarize(jackknife_bin_size=32)
```

```text
Ensemble-A: N = 40000; Ensemble-B: N = 40000, gamma S = 1.5, jackknife bin size = 32
value (gamma)  σ_gamma  σ_jackknife
  0.75048(70)  0.00070      0.00069

error budget      var % (gamma)  σ_gamma  σ_jackknife    tau_int   W
Ensemble-A                57.6%  0.00053      0.00053  0.988(29)   9
Ensemble-B                29.5%  0.00038      0.00036  2.047(80)  17
[ext] Z                    4.7%  0.00015      0.00015
[ext] systematic           8.3%  0.00020      0.00020
```

### Example 4: real lattice data

A more involved example can be found in [caa-control-variates](https://github.com/spieseba/caa-control-variates), which applies covariant approximation averaging, a control-variates technique, to real lattice QCD correlator data and reduces the statistical error by up to an order of magnitude.

## Planned features

- Exponential tail correction (Schaefer, Sommer, Virotta, [arXiv:1009.5228](https://arxiv.org/abs/1009.5228))
