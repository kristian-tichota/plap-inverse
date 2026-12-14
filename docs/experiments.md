# Numerical experiments

## The solver

We discretize the interval by a uniform grid and integrate the resulting
system of ordinary differential equations with CVODE. The Jacobian is
tridiagonal. The implementation is in [solver/src](../solver/src), with the
Python bindings in [solver/python](../solver/python).

As long as the exponent is constant in the region reached by the front,
we use the self-similar solution. For instance, for $p=3$ and $h=1$ the
front is at $(18t)^{1/3}$ until it reaches the opposite boundary. The
[example](../examples/infer.py) uses two exponents which agree on this region.

To check the forward solver independently of the network, run

```sh
cargo test --release --locked --manifest-path solver/Cargo.toml
uv run --locked --extra cpu python -m pytest -q solver/tests/python
```

The Python tests for the entire project also exercise the training monitor,
preparation of the data and the inverse problem.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked --extra cpu python -m pytest -q
```

## Training

The [data generator](../src/plap_inverse/data.py) samples the exponent and
boundary value, solves the equation and simulates the readings. The number
and positions of the sensors may vary. Each individual measurement becomes
one token. A sensor observed at three different times thus produces three
tokens. The [network](../src/plap_inverse/model.py) estimates the exponent at
64 query points. In the playground, use **Facts** to specify quantities that
are known independently of the measurements.

The released network has width 512, 16 encoder layers, eight attention heads
and three decoder layers. We changed both the network and the distribution
of the training data over the course of training.

We found two errors in the original solver. The initialization could extend
the self-similar solution across a jump of the exponent. The extrapolation of
the front could also give too early an arrival time. We corrected both steps
and continued from the weights and optimizer moments at step 990,000, first
for 3,000 steps and then for 1,000 further steps. In the last run we drew
three of the 256 examples in each batch from series particularly affected
by the correction.

The model file contains the final averaged weights and calibration. The
counter of 1,000 refers to the last run. Earlier simulations still influenced
these weights. The current training code uses the corrected solver throughout.
It supports new experiments. Repeating a single configuration from scratch
will not reproduce the historical sequence of changes. The inference export
omits the optimizer state.

## Fixed test sets

Both files listed in [SHA256SUMS](../SHA256SUMS) are distributed separately
from the source. Keep their original names in the repository root or pass
their paths with `--model` and `--tests`. The test file contains synthetic
observations and their targets. Keeping the same inputs makes it possible to
compare implementations independently of how the random numbers are generated.

```sh
uv run --locked --extra cpu python scripts/evaluate.py --case all > results.csv
```

For comparison we include the [results on the CPU](cpu-results.csv) for
all 22,521 snapshots, obtained with PyTorch 2.14.1 and ten threads.

Each set contains 2,048 snapshots, except for `p_out` and `h_out`, which
contain 2,044 and 2,045 respectively. For a shorter calculation replace
`all` by one of the names below, optionally adding `--limit 256`.

| Set | Change relative to the standard experiment |
| --- | --- |
| `standard` | Fresh draws without the additional pool of unknown noise types |
| `clean` | A constant exponent, 128 noiseless readings on an even grid and a moving front |
| `fine` | Forward problem solved on a finer grid |
| `many` | More jumps |
| `wiggly` | More oscillations |
| `cauchy` | Cauchy noise |
| `loud` | Stronger Gaussian noise |
| `interior` | Observations restricted to an interior interval |
| `p_out` | Exponents outside the training range |
| `h_out` | Boundary values outside the training range |
| `brief` | Very short observation windows |

The field error is the median of the absolute errors of the posterior
median, pooled over all query points strictly behind the true front.
`field_first256` restricts this calculation to the first 256 snapshots,
or to all available snapshots if fewer were requested. The three columns
`field_cover`, `h_cover` and `t_cover` give the fractions of true values
inside the respective 90% intervals. For `curve_cover` we require the
calibrated band to contain the entire exponent at all 64 query points.

On the first 256 standard snapshots we obtained a field error of 0.859 on
the CPU in float32 and 0.862 on the GPU in mixed precision. On all 2,048
standard snapshots the corresponding errors were 0.833 and 0.850. Small
changes in the logits can affect the quantiles, particularly when the
measurements have very little noise.

The separate `rocm` dependency group targets the AMD Radeon RX 9070
(gfx1201). On a compatible system use `--extra rocm` in place of
`--extra cpu` and pass `--device cuda` to the evaluation script.
PyTorch also uses this device name for ROCm.

## Fitting a simulated profile

A rudimentary way of estimating the exponent is to compare the latest
measurements with a table of simulated profiles. We take the profile with
the smallest sum of squared differences at the sensor positions. The
following command builds a small table and fits four standard snapshots.

```sh
uv run --locked --extra cpu python scripts/table.py --fields 32 --count 4
```

Omit both options to draw 131,072 fields with seed 20261213, store 32
profiles per field before exclusions and fit the first 256 snapshots.
The full calculation requires several GB of memory. The program caches
the simulation bank under `runs/.bank/`. With the full table we obtained
a median field error of 1.726 on the first 256 standard snapshots.

## Comparing with a reference posterior

For a constant exponent, known $h$ and $t$ and a known Gaussian noise level,
we can compute the likelihood on a grid over $p$. After installing the
pretrained network, try one such comparison.

```sh
uv run --locked --extra cpu python -m plap_inverse.exact pretrained --worlds ht --count 1
```

The result is stored in `runs/pretrained/exact.json`. The **Reference** tab
shows the cases that met the numerical convergence criteria. Omitting
`--worlds ht` also includes cases with fewer known quantities and exponents
with one jump. These take considerably longer. The reference calculation is
itself a numerical approximation.

## Exporting another run

The local monitor can resume a run from its own checkpoint. For inference
alone, the following command extracts the weights selected by the run and
the calibration, leaving out the optimizer and the other copy of the weights.

```sh
uv run --locked --extra cpu python scripts/export.py --state runs/example/state.pt example.pt
```

Use a run directory directly with `examples/infer.py --run example` when
testing locally. The installer and the fixed evaluation script check the
published files against the versioned checksums.
