# Swarm PSO

**A NumPy implementation of Particle Swarm Optimization, from benchmark functions to gradient-free neural network training.**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Python tests](https://github.com/DivaQueen-dev/Swarm-itl/actions/workflows/tests.yml/badge.svg)](https://github.com/DivaQueen-dev/Swarm-itl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Built as a Soft Computing project to explore how a population of simple agents can solve continuous optimization problems without gradients.

| Benchmarks | Independent runs per benchmark | Neural network test accuracy |
| :---: | :---: | :---: |
| **5** | **20** | **98.3%** |

*The accuracy is from a single seeded experiment on a synthetic two-moons dataset (120 held-out examples), not a general-purpose performance guarantee.*

![Particle swarm optimization on the Rastrigin function](assets/swarm.gif)

## Features

- Vectorized PSO implementation using NumPy
- Configurable inertia, cognitive/social coefficients, velocity limits and search bounds
- Reproducible runs with random seeds and optional particle-position tracking
- Five classic benchmark functions: Sphere, Rastrigin, Ackley, Rosenbrock and Griewank
- Statistical comparison across seeds and an inertia-weight parameter study
- A 2–8–1 neural network trained without backpropagation
- Five unit tests for convergence, fitness history, bounds, reproducibility and benchmark minima

## How it works

Particles explore the search space while balancing their own best position and the swarm's best position.

```mermaid
flowchart TD
    A[Initialize particles and velocities] --> B[Evaluate fitness]
    B --> C[Record personal and global best]
    C --> D[Update inertia and velocity]
    D --> E[Move particles and enforce bounds]
    E --> F[Evaluate new positions]
    F --> I[Update personal and global best]
    I --> G{Iterations complete?}
    G -- No --> D
    G -- Yes --> H[Return best position, fitness and history]
```

The velocity and position updates are:

```text
v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
x = x + v
```

| Symbol | Meaning |
| --- | --- |
| `w` | Inertia weight (exploration versus exploitation) |
| `c1` | Cognitive coefficient (personal best) |
| `c2` | Social coefficient (global best) |
| `r1, r2` | Random coefficients in [0, 1] |

## Quick start

Clone the repository into a local folder called `swarm-pso`:

```bash
git clone https://github.com/DivaQueen-dev/Swarm-itl.git swarm-pso
cd swarm-pso
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and run the tests:

```bash
python -m pip install -r requirements.txt
python tests/test_pso.py
```

Run the experiments (plots and animation are saved to `assets/`):

```bash
python examples/benchmark_demo.py
python examples/neural_network_pso.py
```

The existing tests and benchmark statistics were reproduced with Python 3.12 and NumPy 2.3.5.

### Use the optimizer in your own code

```python
from pso import PSO
from pso.benchmarks import rastrigin

result = PSO(
    rastrigin,
    bounds=(-5.12, 5.12),
    dim=10,
    n_particles=40,
    seed=0,
).run(iters=300)

print("Best fitness:", result.best_value)
print("Best position:", result.best_position)
```

## Experimental results

### 1. Continuous optimization

**Setup:** 10 dimensions, 40 particles, 300 iterations, 20 independent seeded runs per function. Lower objective values are better; the global minimum for each benchmark is zero.

| Function | Mean best fitness | Standard deviation | Best run |
| --- | ---: | ---: | ---: |
| Sphere | 9.15e-23 | 2.00e-22 | 1.67e-25 |
| Ackley | 1.83e-10 | 4.32e-10 | 8.87e-12 |
| Griewank | 9.56e-02 | 3.96e-02 | 3.51e-02 |
| Rosenbrock | 1.04e+01 | 1.79e+01 | 0.248 |
| Rastrigin | 6.67 | 2.46 | 1.99 |

![Mean fitness convergence across the five benchmark functions](assets/convergence.png)

PSO reaches near-zero objective values on Sphere and Ackley in these experiments. The larger residuals on Rastrigin and Rosenbrock illustrate limitations on multimodal landscapes and narrow valleys.

### 2. Inertia-weight study

Compare a fixed inertia of 0.4, fixed inertia of 0.9, and a linearly decreasing schedule from 0.9 to 0.4 on Rastrigin.

![Comparison of inertia schedules on Rastrigin](assets/inertia_study.png)

The decreasing schedule is designed to encourage exploration early and refinement later.

### 3. Gradient-free neural network training

Each particle represents the 33 trainable weights and biases of a **2–8–1** network. PSO minimizes binary cross-entropy on 280 training examples, and 120 examples are held out for testing.

| Metric | Result |
| --- | ---: |
| Final training loss | 0.0047 |
| Training accuracy | 100% |
| Test accuracy | 98.3% |

![Training loss and decision boundary on the held-out two-moons dataset](assets/nn_pso.png)

These results demonstrate that PSO can train this small network without gradient descent. The synthetic dataset, single split and small architecture limit the conclusions; the project does not establish that PSO outperforms backpropagation.

## Project structure

```text
swarm-pso/
├── pso/
│   ├── __init__.py
│   ├── optimizer.py
│   └── benchmarks.py
├── examples/
│   ├── benchmark_demo.py
│   └── neural_network_pso.py
├── tests/
│   └── test_pso.py
├── assets/
├── requirements.txt
└── LICENSE
```

## Future work

- Compare PSO with genetic algorithms, differential evolution and gradient-based baselines.
- Add local-best and adaptive topologies to address premature convergence.
- Explore hyperparameter optimization and feature selection.

## License

Distributed under the [MIT License](LICENSE).
