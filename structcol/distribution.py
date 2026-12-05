# Copyright 2026, Vinothan N. Manoharan
#
# This file is part of the structural-color python package.
#
# This package is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This package is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with
# this package. If not, see <http://www.gnu.org/licenses/>.
"""
Functions for size distributions of particles or of assemblies of particles.

.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
   (with assistance from Claude Opus 5.5)
"""

import numpy as np
import scipy.linalg
import scipy.stats


def schulz_pdf(x, polydispersity):
    """Calculates the probability density of the Schulz distribution.

    Parameters
    ----------
    x : float or array-like
        diameter divided by the number-averaged diameter <d>
    polydispersity : float
        polydispersity index p, the standard deviation of the diameter
        divided by the mean diameter. Must be positive.

    Returns
    -------
    np.array
        probability density of x. To obtain the probability density of the
        diameter d, divide by <d>.

    Notes
    -----
    The Schulz distribution of x = d/<d> is

        f(x) = (t+1)^(t+1) x^t exp(-(t+1) x) / Gamma(t+1),

    where t = (1 - p^2)/p^2. It is a gamma distribution with shape parameter
    t + 1 = 1/p^2 and scale parameter p^2, so that its mean is 1 and its
    standard deviation is p. As p decreases, the distribution tends to a
    Gaussian. At p = 1 it is exponential, and for p > 1 it diverges at x = 0
    but remains normalizable.

    We calculate f(x) using `scipy.stats.gamma`, which evaluates the
    logarithm of the density, so that the result does not overflow when t is
    large (small polydispersity).

    """
    if not polydispersity > 0:
        raise ValueError("polydispersity must be positive")

    return scipy.stats.gamma.pdf(x, a=1/polydispersity**2,
                                 scale=polydispersity**2)


def schulz_quadrature(mean_diameter, polydispersity, num_components):
    """Discretizes a Schulz distribution of diameters into a mixture of
    discrete components, using Gauss-Laguerre quadrature.

    The diameters and number fractions returned by this function can be used
    as the species of a `structcol.structure.PercusYevickMixture`, so that a
    polydisperse species is represented as a mixture of monodisperse ones.

    Parameters
    ----------
    mean_diameter : structcol.Quantity [length]
        number-averaged diameter of the distribution
    polydispersity : float
        polydispersity index p, the standard deviation of the diameter
        divided by the mean diameter. Must be positive.
    num_components : int
        number of discrete components

    Returns
    -------
    diameters : structcol.Quantity [length], shape (num_components,)
        diameters of the components, in increasing order
    number_fractions : np.array, shape (num_components,)
        number fractions of the components, which sum to 1

    Notes
    -----
    The Schulz distribution of diameters d with mean <d> is

        f(d) = ((t+1)/<d>)^(t+1) d^t exp(-(t+1) d/<d>) / Gamma(t+1),

    where t = (1 - p^2)/p^2 (see `schulz_pdf()`). Substituting x = (t+1) d/<d>
    turns an average over f into an integral with weight function x^t exp(-x)
    on [0, infinity), which is the weight function of the generalized Laguerre
    polynomials L_n^(t)(x). An N-point Gauss quadrature for this weight
    function therefore represents the distribution as N discrete components,
    with diameters d_k = <d> x_k/(t+1), where x_k are the quadrature nodes, and
    number fractions equal to the normalized quadrature weights. The quadrature
    is exact for polynomials of degree up to 2N - 1, so the moments <d^n> of
    the discrete mixture equal those of the Schulz distribution for
    n <= 2N - 1. In particular, the mean diameter is exact.

    The weight function is integrable, and the quadrature valid, for t > -1,
    which holds for any p > 0. At p = 1, t = 0 and the distribution is
    exponential. For p > 1, t < 0 and f(d) diverges at d = 0 but remains
    normalizable.

    We calculate the nodes and weights from the eigenvalues and eigenvectors
    of the Jacobi matrix (DLMF eqs. 3.5.30-3.5.32 [1]_), rather than from
    closed-form expressions for the weights. Those expressions contain
    gamma functions and Laguerre polynomials of order N + 1 with parameter
    t, which overflow when t is large (small polydispersity). The Jacobi
    matrix is the symmetric tridiagonal matrix with diagonal elements
    alpha_n = 2n + t + 1 and off-diagonal elements sqrt(beta_n), where
    beta_n = n(n + t). These are the coefficients of the three-term
    recurrence x p_n = p_{n+1} + alpha_n p_n + beta_n p_{n-1} for the monic
    polynomials p_n = (-1)^n n! L_n^(t), which follows from the recurrence
    for L_n^(t) (DLMF eq. 18.9.1 and Table 18.9.1 [1]_). The nodes are the
    eigenvalues, and each normalized weight is the square of the first
    component of the corresponding normalized eigenvector.

    References
    ----------
    [1] F. W. J. Olver et al., eds., NIST Digital Library of Mathematical
    Functions, https://dlmf.nist.gov/3.5 and https://dlmf.nist.gov/18.9

    """
    if not polydispersity > 0:
        raise ValueError("polydispersity must be positive")

    t = (1 - polydispersity**2)/polydispersity**2

    # Jacobi matrix for the monic generalized Laguerre polynomials
    n = np.arange(num_components)
    alpha = 2*n + t + 1
    sqrt_beta = np.sqrt(n[1:]*(n[1:] + t))

    nodes, eigenvectors = scipy.linalg.eigh_tridiagonal(alpha, sqrt_beta)
    number_fractions = eigenvectors[0]**2
    # the eigenvectors are normalized, so the weights already sum to 1 to
    # within roundoff
    number_fractions = number_fractions/np.sum(number_fractions)

    diameters = mean_diameter * nodes/(t + 1)

    return diameters, number_fractions
