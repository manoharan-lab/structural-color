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
Tests for size distributions (in structcol/distribution.py)

.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
   (with assistance from Claude Opus 5.5)
"""
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import roots_genlaguerre
from scipy.integrate import quad
import pytest
import structcol as sc


class TestSchulzPDF():
    """Tests for the probability density of the Schulz distribution"""

    @pytest.mark.parametrize("polydispersity", [1.5, 1, 0.5, 0.1, 0.01])
    def test_moments(self, polydispersity):
        """The distribution should be normalized and have mean 1 and standard
        deviation p. We check these through the moments <x^n> for n <= 4,
        which for the Schulz distribution with t = (1 - p^2)/p^2 are

            <x^n> = prod_{j=1}^{n} (t + j)/(t + 1)

        (see TestSchulzQuadrature.test_moments()).

        """
        t = (1 - polydispersity**2)/polydispersity**2

        def integrand(x, n):
            return x**n * sc.distribution.schulz_pdf(x, polydispersity)

        for n in range(5):
            # splitting the integral at x = 1 ensures that quad() samples the
            # peak when the distribution is narrow
            moment = (quad(integrand, 0, 1, args=(n,), epsabs=0)[0]
                      + quad(integrand, 1, np.inf, args=(n,), epsabs=0)[0])
            expected = np.prod((t + np.arange(1, n+1))/(t + 1))
            # differences are less than 3e-12 for p = 0.01 and 1e-13 for
            # larger p; they come from the numerical integration
            assert_allclose(moment, expected, rtol=1e-10)

    def test_exponential(self):
        """At p = 1, the distribution should be exponential"""
        x = np.linspace(0, 10, 101)
        assert_allclose(sc.distribution.schulz_pdf(x, 1), np.exp(-x),
                        rtol=1e-14)

    @pytest.mark.parametrize("polydispersity", [1e-2, 1e-3, 1e-4])
    def test_gaussian_limit(self, polydispersity):
        """As p goes to 0, the distribution should tend to a Gaussian with mean
        1 and standard deviation p, and its calculation should not overflow.

        """
        z = np.linspace(-3, 3, 61)
        x = 1 + polydispersity*z
        gaussian = np.exp(-z**2/2)/(np.sqrt(2*np.pi)*polydispersity)

        # The leading correction to the Gaussian is set by the skewness 2p of
        # the distribution. Its relative magnitude is (p/3)(z^3 - 3z) (the
        # first term of the Edgeworth series), which is at most 6p for
        # |z| <= 3.
        assert_allclose(sc.distribution.schulz_pdf(x, polydispersity),
                        gaussian, rtol=7*polydispersity)

    @pytest.mark.parametrize("polydispersity", [0, -0.1])
    def test_invalid_polydispersity(self, polydispersity):
        with pytest.raises(ValueError):
            sc.distribution.schulz_pdf(1, polydispersity)


class TestSchulzQuadrature():
    """Tests for the discretization of the Schulz distribution"""

    @pytest.mark.parametrize("polydispersity", [1.5, 1, 0.5, 0.1, 0.01, 1e-4])
    def test_moments(self, polydispersity):
        """An N-point Gauss quadrature is exact for polynomials of degree up
        to 2N - 1, so the moments <d^n> of the discrete mixture should equal
        those of the Schulz distribution for n <= 2N - 1.

        For a Schulz distribution with mean <d> and t = (1 - p^2)/p^2, the
        diameter divided by <d>/(t+1) is gamma-distributed with shape
        parameter t + 1, so

            <d^n> = <d>^n prod_{j=1}^{n} (t + j)/(t + 1)

        """
        num_components = 16
        mean = sc.Quantity("0.2 um")
        t = (1 - polydispersity**2)/polydispersity**2

        diameters, x = sc.distribution.schulz_quadrature(mean, polydispersity,
                                                         num_components)
        d = (diameters/mean).to("").magnitude

        n = np.arange(2*num_components)
        moments = np.array([np.sum(x * d**k) for k in n])
        expected = np.array([np.prod((t + np.arange(1, k+1))/(t + 1))
                             for k in n])

        # the moments should agree to within 1e-14 for polydispersities from
        # 1e-4 to 1.5; the tolerance allows for roundoff on other platforms
        assert_allclose(moments, expected, rtol=1e-12)

    def test_against_scipy(self):
        """Nodes and weights should agree with
        scipy.special.roots_genlaguerre, which calculates them differently.
        Its weights overflow for t larger than about 300 (polydispersity
        below about 6%), so we compare at a larger polydispersity.

        """
        polydispersity = 0.3
        num_components = 16
        mean = sc.Quantity("0.2 um")
        t = (1 - polydispersity**2)/polydispersity**2

        diameters, x = sc.distribution.schulz_quadrature(mean, polydispersity,
                                                         num_components)
        nodes, weights = roots_genlaguerre(num_components, t)

        # differences are 4e-15 (relative) for the nodes and 5e-16
        # (absolute) for the weights
        assert_allclose((diameters*(t + 1)/mean).to("").magnitude, nodes,
                        rtol=1e-12)
        assert_allclose(x, weights/np.sum(weights), atol=1e-14)

    def test_output(self):
        """The output should be a valid discrete mixture that can be passed to
        PercusYevickMixture: one diameter (with units of length) and one number
        fraction per component, diameters in increasing order, number fractions
        that are positive and sum to 1, and the requested mean diameter.

        """
        num_components = 8
        diameters, x = sc.distribution.schulz_quadrature(sc.Quantity("200 nm"),
                                                         0.1, num_components)

        # diameters should have units of length (otherwise the conversion
        # fails), with one diameter per component
        assert diameters.to("um").magnitude.shape == (num_components,)
        # diameters should be distinct and in increasing order
        assert np.all(np.diff(diameters.magnitude) > 0)
        # number fractions should be positive and sum to 1.  As in
        # test_moments(), we use rtol=1e-12 to allow for roundoff on different
        # platforms
        assert np.all(x > 0)
        assert_allclose(np.sum(x), 1.0, rtol=1e-12)
        # the mean diameter of the mixture should equal the requested mean
        assert_allclose(np.sum(x * diameters).to("nm").magnitude, 200.0,
                        rtol=1e-12)

    @pytest.mark.parametrize("polydispersity", [0, -0.1])
    def test_invalid_polydispersity(self, polydispersity):
        with pytest.raises(ValueError):
            sc.distribution.schulz_quadrature(sc.Quantity("200 nm"),
                                              polydispersity, 8)
