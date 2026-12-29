# Stochastic optimization on Parametric Families of Probability Distributions

This repository contains Python implementations of stochastic optimization algorithms on parametric families of probability distributions.

The main objective is to perform optimization and distributional robustness studies by perturbing probability distributions within a parametric family. The approach relies on Riemannian geometry and Fisher information to construct and explore perturbations of probability distributions.

In particular, the implementation considers optimization problems involving expectations and quantiles of the output of black-box functions. It based on Chapter 4 of my thesis _Information-geometric techniques for robustness of model output to distributional uncertainty_ and the paper _Information-Geometric optimziation algorithms: a unifying picture via invariance principles_ by Ollivier et al. (2017).

## Repository contents

- **`stoOptProb.py`**: Main implementation of the `RiemannianStochasticOptimization` class, which provides the framework for information-geometric optimization using parametric families of probability distributions.

- **`normal.py`**: Extended Normal distribution class providing additional geometrical tools, including Fisher information and exponential maps.

- **`main.py`**: Main numerical implementation and examples.

- **`sto_optim.ipynb`** and **`sto_optim_1.ipynb`**: Jupyter notebooks illustrating the stochastic optimization algorithms and numerical experiments.

## Requirements

The main Python dependencies include:

- NumPy
- SciPy
- Pandas
- OpenTURNS
- Matplotlib

## Usage

The numerical examples can be explored through the Jupyter notebooks.

The main optimization framework is implemented in `stoOptProb.py` and can be imported through the `RiemannianStochasticOptimization` class.

Some distribution classes and geometrical operations are provided by the `Multivariate_case` repository. These modules are required for the full functionality of the optimization framework.

## Scientific context

This code was developed as part of my PhD research on stochastic optimization and distributional robustness using information geometry.
