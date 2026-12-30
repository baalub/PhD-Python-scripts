# Information Geometry of Probability Distributions

This repository contains Python implementations of probability distributions and numerical tools developed to study their information-geometrical properties.

The main objective is to extend standard probability distribution classes from OpenTURNS with geometrical operations based on the Fisher information metric, including the computation of Fisher information matrices, geodesics, exponential maps and Fisher-Rao spheres.

Particular attention is given to truncated probability distributions and their geometrical properties.

This code is based on Chapter 3 of my thesis _Information-Geometric techniques for robustness of model output to distributional uncertainty_ ([https://theses.hal.science/tel-05736134](https://theses.hal.science/tel-05736134)).

## Repository contents

The repository contains several custom Python classes extending probability distributions available in OpenTURNS.

### Probability distribution classes

- **`normal.py`**: Normal distribution with additional information-geometrical methods.
- **`lognormal.py`**: Lognormal distribution and associated geometrical operations.
- **`gumbel.py`**: Gumbel distribution and Fisher information calculations.
- **`gamma.py`**: Gamma distribution.
- **`beta.py`**: Beta distribution.
- **`triangular.py`**: Triangular distribution.
- **`extendedtrnormal.py`** and **`extendedtrlognormal.py`**: Extended truncated Normal and Lognormal distribution families.

### General distribution tools

- **`truncatedDistribution.py`**: Custom truncated distribution class with additional methods for handling truncation.
- **`jointdistribution.py`**: Tools for working with joint probability distributions and their geometrical properties.

### Numerical examples and illustrations

- **`chap_truncated.ipynb`**: Numerical illustrations of the geometrical properties of truncated and non-truncated probability distributions for Chapter 3 of my thesis.

The repository also contains figures and numerical results illustrating the geometrical constructions investigated in the research.

## Requirements

The main Python dependencies include:

- NumPy
- SciPy
- OpenTURNS
- Matplotlib

## Usage

The custom distribution classes can be imported and used to compute geometrical quantities associated with probability distributions.

For example, the following operations are available for several distribution classes:

- Computation of the Fisher information matrix.
- Computation of geodesics and exponential maps.
- Construction of Fisher-Rao spheres.
- Numerical exploration of truncated probability distributions.

The exact availability of these operations depends on the distribution class.

## Scientific context

This repository was developed as part of my PhD research on information geometry and its applications to probability distributions, with particular emphasis on truncated distributions and the associated Fisher-Rao geometry.

## Author

Baalu Belay Ketema
