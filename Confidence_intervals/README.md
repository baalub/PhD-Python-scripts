# Non-asymptotic Confidence Intervals for Quantiles

This repository contains Python implementations and numerical illustrations of non-asymptotic confidence intervals 
for quantiles based on importance sampling.

The methods rely on concentration inequalities, in particular Hoeffding's and Bennett's inequalities, to derive 
confidence bounds without requiring asymptotic approximations. The code considers applications involving complex 
computer simulation models, where the output distributions are obtained as pushforward measures of input probability
distributions.

## Repository contents

- **`likelihood.py`**: Implementation of likelihood ratio calculations and non-asymptotic confidence intervals based on importance sampling. The methods include Hoeffding-type and Bennett-type probability bounds.

- **`inputCode.py`**: Tools for handling the probabilistic inputs of computer simulation codes, including the construction of perturbed input distributions and the computation of quantile confidence intervals.

- **`Normal against Laplace.ipynb`**: Numerical illustrations involving Normal and Laplace distributions.

- **`wliks_vs_our_bound.ipynb`**: Numerical comparison between the proposed concentration bound and the classical Wilks bound.

## Requirements

The main Python dependencies include:

- NumPy
- SciPy
- OpenTURNS
- Statsmodels
- Matplotlib

## Usage

The Python modules can be imported and used independently. The Jupyter notebooks provide numerical examples and illustrations of the methods.

Some functionalities rely on distribution classes developed in the `Multivariate_case` repository.

## Scientific context

The code was developed as part of my PhD research on non-asymptotic confidence intervals for quantiles, particularly in the context of importance sampling and computer simulation models.
