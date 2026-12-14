# Estimating the exponent in slow diffusion

Suppose we have a horizontal tube filled with several porous materials. We know
the positions of a few sensors and have measured the hydraulic head at these
positions. To what extent can we recover the properties of the material, the
boundary value and the time elapsed since the start of the experiment?

We consider the one-dimensional problem

$$
u_t = \bigl(|u_x|^{p(x)-2}u_x\bigr)_x, \qquad 0<x<1, \quad t>0,
$$

with $u(t,0)=h>0$, $u(t,1)=0$ and $u(0,x)=0$ in the interior. We allow
$p(x)>2$ to have jumps. In the example of the tube, a jump may correspond
to a change of material.

Given $p(x)$ and $h$, we can solve the forward problem numerically. Repeating
this computation for each candidate exponent is expensive. We therefore
simulate the measurements in advance and train a transformer to approximate
the posterior distribution of the unknowns. Once trained, the network can
estimate them from a new set of readings in a single evaluation.

![The true exponent, the network estimate with its 90% intervals and the simulated measurements in the playground](docs/playground.png)

## Trying the network

The commands below are for Linux. We used Python 3.13, uv, stable Rust with
Cargo, a C and C++ toolchain, CMake and libclang. The first run compiles the
Rust solver and its Python bindings. The solver uses CVODE from SUNDIALS.

From the root of the repository, run

```sh
uv sync --locked --extra cpu --python 3.13
```

For the trained network, download `plap-model-v1.pt` from the GitHub release
and place it in the root of the repository. The test data are optional.

```sh
uv run --locked --extra cpu python scripts/install.py
uv run --locked --extra cpu plap-monitor
```

Open [the local monitor](http://127.0.0.1:8086/), select **pretrained** and
open **Playground**. The dark curve is the exponent used in the simulation.
The blue curve is the estimated median, and the shaded region gives the
pointwise 90% intervals. The orange bars indicate possible jumps.

Try moving the time slider towards the start of the experiment. Once the
front is to the left of the first jump, change the exponent to the right of
the jump. The readings give no direct information on that part of the tube.
The network may still extrapolate from the part already reached by the front,
since the prior relates the values of the exponent at different positions.

The monitor controls local training processes and can delete local runs.
Keep it on the default loopback address.

## A single snapshot

```sh
uv run --locked --extra cpu python examples/infer.py
```

We take $h=1$ and $t=0.01$. In the first simulation $p=3$ throughout the
tube. In the second it jumps from 3 to 6 at $x=0.7$. The front has reached
only $x\approx0.565$. The example checks that both numerical solutions agree,
adds Gaussian noise to 20 readings and estimates the unknowns without
telling the network either $h$ or $t$.

To supply your own measurements, pass `--csv readings.csv`. The first line
is `x,u`. Each subsequent line contains the sensor position in $[0,1]$ and
the measured value at the same observation time. The program prints the
median and the endpoints of the pointwise 90% interval for each quantity.

The estimates depend on the distribution used for training. In particular,
the main training distribution uses $2.3\leq p(x)\leq12$ and
$0.03\leq h\leq30$. A narrow interval alone gives little indication of
whether these assumptions are appropriate for a particular experiment.

## Training from scratch

The following example works without either download. It solves a small bank
of problems, trains for two steps and evaluates the resulting network.

```sh
uv run --locked --extra cpu python examples/train.py
uv run --locked --extra cpu plap-monitor
```

Select **example** in the monitor. Two steps suffice to check the installation.
For a longer run, choose **New run** in the run selector. The **smoke** preset
uses a small network. The **standard** preset generates a much larger bank.
The command `uv run --locked --extra cpu plap-train --help` lists the training
parameters. All runs are stored locally in `runs/`.

## Reproducing the numerical evaluation

Download `plap-tests-v1.pt` alongside `plap-model-v1.pt`. The command below
checks both files and evaluates the trained network on the first 256
snapshots of the standard test set.

```sh
uv run --locked --extra cpu python scripts/evaluate.py --limit 256
```

See [Numerical experiments](docs/experiments.md) for all eleven test sets,
the definition of the errors, the training history and the comparison with
a reference posterior.

## Use of large language models

The solver and the training and evaluation code were written with the
assistance of large language models to the first author's design.
The first author also used large language models to draft and revise
the text and to write the code for the figures.

## Licence

Copyright 2026 Kristian Tichota.
The code is available under the [GNU Affero General Public License, version 3](LICENSE).
