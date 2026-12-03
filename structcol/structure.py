# Copyright 2016, Sofia Makgiriadou, Vinothan N. Manoharan, Victoria Hwang,
# Annie Stephenson, Maartje Goverts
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
Routines for simulating and calculating structures, structural parameters, and
structure factors

.. moduleauthor :: Sofia Magkiriadou <sofia@physics.harvard.edu>
.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor :: Victoria Hwang <vhwang@g.harvard.edu>
.. moduleauthor :: Annie Stephenson <stephenson@g.harvard.edu>
.. moduleauthor :: Maartje Goverts <m.m.goverts@student.tue.nl>
"""

import numpy as np
from scipy.interpolate import interp1d, InterpolatedUnivariateSpline
from scipy.special import jv
import xarray as xr
import os
import structcol as sc

class StructureFactor:
    """Base class for different types of structure factors.

    In general, a structure factor is a function S(q), where q is the
    wavevector. The value of S(q) depends also on the details of the structure
    of the material, but not on its scattering properties. This class
    encapsulates the structural details and uses them in the calculation of
    S(q). We use a class instead of a series of functions because some
    parameters may need to be precomputed and stored, so that they aren't
    computed each time a structure factor is calculated.

    """

    def __init__(self):
        pass

    def __call__(self, ql):
        # ensure ql is one-dimensional DataArray so that we can
        # generate results for all combinations of ql and structural
        # parameters.
        if isinstance(ql, sc.Quantity):
            ql = ql.magnitude
        if not isinstance(ql, xr.DataArray):
            ql = np.atleast_1d(ql)
            ql = xr.DataArray(ql, coords={"ql": ql})

        return self.calculate(ql)

    def calculate(self, ql):
        """
        Virtual method to calculate the structure factor at nondimensional
        wavevector ql

        Parameters
        ----------
        ql : `xr.DataArray`
            dimensionless product of wavevector (in vacuum) and some length
            scale (usually diameter of particles. Must be specified as a
            labeled DataArray if you call the `structure_factor.calculate(ql)`
            method directly, where `structure_factor` is an instance of the
            StructureFactor class. If you use the convenience method
            `structure_factor(ql)`, you can specify `ql` as a numpy array or
            xarray DataArray.

        Returns:
        -------
        xr.DataArray
            The structure factor as a function of the coordinates of ql (which
            could include wavelength and angle) and of the other structural
            parameters specified in the derived class (for example, volume
            fraction).

        """
        raise NotImplementedError("The StructureFactor class is a base "
                                  "class. Use a derived class such as "
                                  "PercusYevick.")

class Constant(StructureFactor):
    """Structure factor that is always equal to a constant.

    Useful for simulating a very dilute system or testing the effect of the
    form factor alone in calculations.

    Attributes
    ----------
    constant : float
        value of the structure factor

    """

    def __init__(self, constant):
        self.constant = constant

    def calculate(self, ql):
        """Yields constant value irrespective of ql.

        """
        # quick way to ensure we have the right shape
        s = self.constant + 0*ql

        return s


class PercusYevick(StructureFactor):
    """Analytical structure factor for monodisperse hard-sphere liquids.

    The calculation is based on the Ornstein-Zernike equation and Percus-Yevick
    approximation. The analytical formula is derived in [1]_, though this is
    far from the first reference on the subject.

    Attributes
    ----------
    volume_fraction : array-like
        volume fraction of particles or voids in matrix
    ql_cutoff : float (optional, default 0.06)
        ql below which an approximate solution is used

    Notes
    -----
    Might not be accurate for volume fractions above 0.5 (see discussion in
    [2]_). Also, for small q, the analytical solution is numerically unstable,
    so we use a Taylor expansion of the direct correlation function to
    calculate the structure factor at ql values below `ql_cutoff`. The
    derivation of the approximate solution is in the docstring for the
    `approximate_dcf()` method.

    The analytical solution loses precision as ql decreases, while the Taylor
    expansion loses precision as ql increases. Compared to a calculation with
    60 significant digits, their errors are about equal near ql = 0.06 for
    volume fractions between 0.01 and 0.6, where both are at most about 1e-8.
    We therefore use 0.06 as the default cutoff.

    This code is fully vectorized, so you can feed it arrays for
    both ql and phi and it will produce a 2D output (see Examples).

    Examples
    --------
    >>>  ql = np.arange(0.1, 20, 0.01)
    >>>  volume_fraction = np.array([0.15, 0.3, 0.45])
    >>>  structure_factor = PercusYevick(volume_fraction)
    >>>  s_of_q = structure_factor(ql)

    References
    ----------
    [1] Xiao, Ming, Anna B. Stephenson, Andreas Neophytou, Victoria Hwang,
    Dwaipayan Chakrabarti, and Vinothan N. Manoharan. “Investigating the
    Trade-off between Color Saturation and Angle-Independence in Photonic
    Glasses.” Optics Express 29, no. 14 (July 5, 2021): 21212–24.
    https://doi.org/10.1364/OE.425399.

    [2] Scheffold, F., and T. G. Mason. “Scattering from Highly Packed
    Disordered Colloids.” Journal of Physics: Condensed Matter 21, no. 33 (July
    2009): 332102. https://doi.org/10.1088/0953-8984/21/33/332102.

    """

    def __init__(self, volume_fraction, ql_cutoff=0.06):
        # convert volume fraction to DataArray so that calculations will
        # vectorize easily
        phi = np.atleast_1d(volume_fraction)
        self.volume_fraction = xr.DataArray(phi,
                                            coords={sc.Coord.VOLFRAC: phi})
        self.ql_cutoff = ql_cutoff

    def calculate(self, ql):
        """Calculates structure factor using the Percus-Yevick analytical
        approximation for hard-sphere liquids.

        """
        phi = self.volume_fraction

        # constants in the direct correlation function (eqs. 3-5 of [1]_)
        alpha = (1 + 2*phi)**2 / (1 - phi)**4
        beta = -6*phi*(1 + phi/2)**2 / (1 - phi)**4
        gamma = 0.5*phi*(1 + 2*phi)**2 / (1 - phi)**4

        # Fourier transform of the direct correlation function multiplied by
        # the number density (eq. 6 of [1]_)
        rho_c = ((-24*phi/ql**6)
                 * (ql*np.sin(ql) * (ql**2 * (alpha + 2*beta + 4*gamma)
                                     - 24*gamma)
                    - 2*(ql**2)*beta
                    - np.cos(ql) * (ql**4 * (alpha + beta + gamma)
                                    - 2*ql**2 * (beta + 6*gamma) + 24*gamma)
                    + 24*gamma))

        # the above expression is not numerically stable near low ql.  We
        # replace the values with a small-ql approximation
        rho_c_low = self.approximate_dcf(ql, phi, alpha, beta, gamma)
        rho_c = xr.where(ql < self.ql_cutoff, rho_c_low, rho_c)

        # Structure factor at ql (eq. 1 of [1]_)
        s = 1.0/(1-rho_c)

        return s

    def approximate_dcf(self, ql, phi, alpha, beta, gamma):
        r"""Calculates an approximation to the direct correlation function
        valid for small ql (ql << 1), where the analytical solution may be
        numerically unstable.

        Notes
        -----

        Derivation is below.  See also SasView's hardsphere.c, which makes a
        similar approximation [1]_.

        Let :math:`x = ql`.

        Then the dimensionless direct correlation function is

        .. math::

            \rho c(x) = -\frac{24\phi}{x^6} \Big\{&x\sin(x)\left[x^2(\alpha +
            2\beta + 4\gamma) - 24\gamma\right] - 2x^2\beta \\
            &- \cos(x)\left[x^4(\alpha + \beta + \gamma)
             - 2x^2(\beta + 6\gamma) + 24\gamma\right] + 24\gamma\Big\}

        We expand the sine and cosine to a sufficient number of terms such that
        we capture terms of up to :math:`x^2`:

        .. math::

            \rho c(x) = -\frac{24\phi}{x^6} \Bigg\{&x\left(x-\frac{x^3}{6}
             +\frac{x^5}{120}-\frac{x^7}{5040}\right)\left[x^2(\alpha + 2\beta
             + 4\gamma) - 24\gamma\right] - 2x^2\beta \\
            &- \left(1-\frac{x^2}{2}+\frac{x^4}{24}-\frac{x^6}{720}+
             \frac{x^8}{40320}\right)\left[x^4(\alpha + \beta + \gamma)
             - 2x^2(\beta + 6\gamma) + 24\gamma\right] + 24\gamma\Bigg\}

        Distributing:

        .. math::

            \rho c(x) = \phi \Bigg\{&\left(-24x^{-4}+4x^{-2}-\frac{1}{5}
             +\frac{x^2}{210}\right)\left[x^2(\alpha + 2\beta + 4\gamma)
             - 24\gamma\right] - 2x^{-4}\beta \\
            &+ \left(24x^{-6}-12x^{-4}+x^{-2}-\frac{1}{30}
             +\frac{1}{1680}x^2\right)\left[x^4(\alpha + \beta + \gamma)
             - 2x^2(\beta + 6\gamma) + 24\gamma\right] + 24x^{-6}\gamma\Bigg\}

        We need only keep the terms of order :math:`x^0` and higher. Terms with
        negative powers of :math:`x` should all cancel one another (if they
        didn't, the direct correlation function would go to :math:`-\infty` and
        :math:`S(q)` would go to 0 at small :math:`q` instead of a finite
        value, which is required by thermodynamics). After dropping terms with
        negative powers of $x$, we have

        .. math::

            \rho c(x) = \phi \Bigg\{&\left[(4\alpha + 8\beta + 16\gamma)
            + \frac{24\gamma}{5}\right] \\
            &+ x^2\left[\left(-\frac{\alpha}{5} - \frac{2\beta}{5}
            - \frac{4\gamma}{5}\right) - \frac{4\gamma}{35}\right] \\
            &+ \left[-\left(12\alpha + 12\beta + 12\gamma)
             - (2\beta + 12\gamma) - \frac{4\gamma}{5}\right)\right]  \\
            &+ x^2\left[(\alpha + \beta + \gamma) + \left(\frac{\beta}{15}
             + \frac{2\gamma}{5}\right) + \frac{\gamma}{70}\right]\Bigg\}

        Simplifying, we arrive at

        .. math::

            \rho c(x) = \phi \left[\left(-8\alpha - 6\beta - 4\gamma\right)
            + x^2\left(\frac{4\alpha}{5} + \frac{2\beta}{3}
                       + \frac{\gamma}{2}\right)\right]

        References
        ----------

        [1] https://www.sasview.org/docs/user/models/hardsphere.html

        """
        return phi * ((-8*alpha -6*beta -4*gamma)
                      + ql**2 *(4*alpha/5 + 2*beta/3 + gamma/2))


class Paracrystal(StructureFactor):
    """Calculate structure factor of a structure characterized by disorder of
    the second kind.

    Disorder of the second time is defined in Guinier [1]. This type of
    structure is referred to as paracrystalline by Hoseman [2]. See also [3]
    for concise description.

    Attributes
    ----------
    volume_fraction : array-like
        volume fraction of particles or voids in matrix
    sigma: float
        The standard deviation of a Gaussian representing the distribution of
        particle/void spacings in the structure. Sigma has implied units of
        particle diamter squared. A larger sigma will give more broad peaks,
        and a smaller sigma more sharp peaks.

    Returns:
    -------
    1D numpy array:
        The structure factor as a function of ql.

    Notes
    -----
    Not fully tested.

    References
    ----------
    [1] Guinier, A (1963). X-Ray Diffraction. San Francisco and London: WH
    Freeman.

    [2] Lindenmeyer, PH; Hosemann, R (1963). "Application of the Theory of
    Paracrystals to the Crystal Structure Analysis of Polyacrylonitrile".
    J. Applied Physics. 34: 42

    [3] https://en.wikipedia.org/wiki/Structure_factor#Disorder_of_the_second_kind

    """

    def __init__(self, volume_fraction, sigma=0.15):
        # convert arguments to DataArray so that calculations will vectorize
        # easily
        phi = np.atleast_1d(volume_fraction)
        self.volume_fraction = xr.DataArray(phi,
                                            coords={sc.Coord.VOLFRAC: phi})
        sigma = np.atleast_1d(sigma)
        self.sigma = xr.DataArray(sigma, coords={"sigma": sigma})

    def calculate(self, ql):
        """Calculates paracrystalline structure factor.

        """
        phi = self.volume_fraction

        r = np.exp(-(ql*phi**(-1/3) * self.sigma)**2/2)
        s = (1 - r**2) / (1 + r**2 - 2*r*np.cos(ql*phi**(-1/3)))

        return s


class Polydisperse(StructureFactor):
    """Object to calculate polydisperse structure factor for a monospecies (one
    mean particle size) or a bispecies (two different mean particle sizes)
    system, each with its own polydispersity. Uses formulae from [1]_. The size
    distribution is assumed to be the Schulz distribution, which tends to
    Gaussian when the polydispersity goes to zero, and skews to larger sizes
    when the polydispersity becomes large.

    Attributes
    ----------
    volume_fraction : array-like
        volume fraction of all the particles or voids in matrix
    sphere_dist : `sc.SphereDistribution` object
        distribution of spheres to model

    References
    ----------
    [1] M. Ginoza and M. Yasutomi, "Measurable Structure Factor of a
    Multi-Species Polydisperse Percus-Yevick Fluid with Schulz Distributed
    Diameters", J. Phys. Soc. Japan, 68, 7, 2292-2297 (1999).

    """

    def __init__(self, volume_fraction, sphere_dist,
                 polydispersity_bound=1e-5):
        """
        Parameters
        ----------
        volume_fraction : array-like
            volume fraction of all the particles or voids in matrix
        sphere_dist : `sc.SphereDistribution` object
            distribution of spheres to model
        polydispersity_bound : float (default 1e-5)
            Polydispersities smaller than this value are replaced by it,
            because the formulae of [1]_ are not defined for a polydispersity
            of zero (results should not change significantly).

        """
        # this structure factor vectorizes over volume_fraction and wavelength,
        # but calculation does not use DataArrays. So we keep volume_fraction
        # as a numpy array
        phi = np.atleast_1d(volume_fraction)
        self.volume_fraction = phi

        self.sphere_dist = sphere_dist
        self.concentrations = sphere_dist.concentrations

        # need diameters with units
        self.diameters = sphere_dist.diameters_q

        self.pdi = np.maximum(sphere_dist.pdi, polydispersity_bound)

    def fm(self, x, t, tm, m):
        """Evaluates the function in eq. 25 of [1]_, which is used to integrate
        the Schulz distribution. Here x is "a" in the reference, which is the
        width parameter of the distribution. t is t^(tau), where tau is an
        index over species, and t is a nonnegative integer. tm is the
        normalized moment of the distribution, defined by eq. 24.

        """
        # second axis is for wavelengths, third for volume fraction, fourth for
        # angles
        t = np.reshape(t, (len(np.atleast_1d(t)), 1, 1, 1))
        tm = np.reshape(tm, (len(tm), 1, 1, 1))
        # x has shape (num_species, num_wavelengths, num_volfrac,
        # num_angles).  Return product has same shape.
        return (tm * (1 + x/(t+1))**(-(t+1+m)))

    def tm(self, m, t):
        """Evaluates the moments in eq. 24 of [1]_.  m is an integer.
        """
        # new dim is for m
        t = np.reshape(t, (len(np.atleast_1d(t)), 1))
        # next 2 lines calculate (t+m)!/t! = prod_0^m (t+m). The addition
        # broadcasts to (num_species, number of m)
        num_array = np.arange(m, 0, -1) + t
        # new axis here is just to so that we broadcast with t
        prod = np.prod(num_array, axis=-1)[..., np.newaxis]
        # return product has shape (num_species, 1)
        return (prod / (t + 1)**m)

    def calculate(self, qd):
        """Calculate the measurable polydisperse structure using the approach
        in [1]_
        """
        c = self.concentrations
        diameters = self.diameters.magnitude
        phi = self.volume_fraction

        # by convention we nondimensionalize q using the first diameter.
        # However, this function requires a dimensional q, so we
        # re-dimensionalize here. q should have shape (num_wavelengths,
        # num_volfrac, num_angles)
        if sc.Coord.VOLFRAC not in qd.coords:
            qd = qd.expand_dims({sc.Coord.VOLFRAC: np.atleast_1d(phi)},
                                axis=-2)
        q = qd.to_numpy()/diameters[0]

        # D_sigma is the size polydispersity parameter (sec. 5).  Shape
        # (num_species)
        Dsigma = self.pdi**2
        # eq 14b.  Shape (num_volfrac, 1) for broadcasting over angles
        Delta = (1 - phi)[..., np.newaxis]
        # t^(tau) is one of the two parameters of the Schulz distribution.  It
        # should in principle be a non-negative integer (does pdi have to be
        # chosen so that t is in fact an integer?).  Shape (num_species)
        t = 1/Dsigma - 1

        # shape (num_species, 1)
        t0 = self.tm(0, t)
        t1 = self.tm(1, t)
        # from eq. 24 of reference and simplifying.  Shape (num_species, 1)
        t2 = (Dsigma + 1)[..., np.newaxis]
        # from eq. 24 and also on page 2295.  Don't need to add axis since t3
        # is only used for number density calculation
        t3 = (Dsigma + 1) * (2*Dsigma + 1)

        # Number density calculation
        #
        # If monospecies, no need to calculate individual species parameters.
        # concentration c should always be a 2-element array because
        # polydisperse calculations assume the format of a bispecies particle
        # mixture, so if either element in c is 0, we assume the form factor is
        # monospecies.
        if (np.any(c == 0)
            or (len(np.atleast_1d(c)) == 1)):
            if len(np.atleast_1d(c)) == 1:
                t3_1d = t3
                diam_1d = diameters
            else:
                ind0 = np.where(c != 0)[0]
                t3_1d = t3[ind0]
                diam_1d = diameters[ind0]
            rho = 6*phi/(t3_1d*np.pi*diam_1d**3)
        else:
            phi_ratio = 1 / (c[0]/c[1] * (diameters[0] / diameters[1]) ** 3 *
                             t3[0] / t3[1] + 1)
            phi_tau1 = phi_ratio * phi
            phi_tau0 = phi - phi_tau1

            rho_tau0 = 6*phi_tau0/(t3[0]*np.pi*diameters[0]**3)
            rho_tau1 = 6*phi_tau1/(t3[1]*np.pi*diameters[1]**3)
            rho = rho_tau0 + rho_tau1
        # number density should have shape (num_volfrac, 1) for broadcasting
        rho = rho[..., np.newaxis]

        # this is the "effective" mean interparticle spacing.  Should have
        # shape (num_volfrac, 1) for broadcasting
        sigma0 = (6*phi[:, np.newaxis] / (np.pi*rho))**(1/3)

        # add three axes: one for wavelength, one for volume fraction, and one
        # for angles.  Shape should be
        # [num_species, 1, 1, 1]
        c = np.expand_dims(c, axis=(1, 2, 3))
        diameters = np.reshape(diameters, shape=c.shape)
        t2 = np.reshape(t2, shape=c.shape)

        # s shape is same as q: (num_wavelengths, num_volfrac, num_angles)
        s = 1j*q
        # x shape should be (num_species, num_wavelengths, num_volfrac, 1)
        x = s*diameters

        # F0 is the k=0 scattering from scattering amplitude per unit volume.
        # There is almost certainly a typo in the equation for F0 in the paper
        # (equation after 21a). Instead of f^(tau)(k) in the limit, which
        # represents the Schulz distribution -- which is not a function of k --
        # I think it should actually be phi^(tau)(k), where phi is from
        # equation 3 and is the scattering amplitude per volume of the partice.
        # Below we take the k=0 value of phi to be 1, which means the
        # measurable structure factor is normalized to the single-particle
        # forward scattering. In later work (Yasutomi and Ginoza, J. Phys. Soc.
        # Jpn 2000), they assume F0 is a constant independent of species. That
        # is only reasonable when the number densities of each species are
        # equal -- which they also assume. We appear to have made that
        # approximation here, but probably the line below should be changed to
        #
        # F0 = np.array([rho_tau0, rho_tau1])
        #
        # so that we can handle the more general case when the concentrations
        # differ. In the current code below, F0 has shape (num_volfrac, 1)
        F0 = rho
        # zeta2 is from equation 14a and is the number-density weighted square
        # diameter.  Should therefore probably be written as
        #
        # rho = np.array([rho_tau0, rho_tau1])
        # zeta2 = np.sum(rho * diameters)
        #
        # In the code below, zeta is slightly different: it is the total number
        # density times the mean interparticle spacing.  In either case
        # (summing over particle diameters or not), zeta2 has shape
        # (num_volfrac, 1)
        zeta2 = rho * sigma0**2

        # f0, f1, f2 are the first three values of the f function defined in
        # equation 25, evaluated for x=s*diameter. These are used in the
        # expressions for I_alpha^(1) and I_alpha^(2) in equations 26a and 26b.
        # f0, f1, and f2 have shape (num_species, num_wavelengths, num_volfrac,
        # num_angles)
        f0 = self.fm(x,t,t0,0)
        f1 = self.fm(x,t,t1,1)
        f2 = self.fm(x,t,t2,2)
        # f0_inv, f1_inv, f2_inv are as above, but evaluated for x=-s*diameter.
        # These are used in the evaluation of I_0, given in equation 27.  Shape
        # is (num_species, num_wavelengths, num_volfrac, num_angles)
        f0_inv = self.fm(-x,t,t0,0)
        f1_inv = self.fm(-x,t,t1,1)
        f2_inv = self.fm(-x,t,t2,2)

        # from eqs 29a-29d. Shapes are (num_species, num_wavelengths,
        # num_volfrac, num_angles).
        fa = 1/x**3 * (1 - x/2 - f0 - x/2 * f1)
        fb = 1/x**3 * (1 - x/2 * t2 - f1 - x/2 * f2)
        fc = 1/x**2 * (1 - x - f0)
        fd = 1/x**2 * (1 - x*t2 - f1)

        # eqs 26a, 26b.  We sum over the component axis (axis=0), corresponding
        # to the tau summation in the equations.  Resulting shapes are
        # (num_wavelengths, num_volfrac, num_angles)
        Ialpha1 = 24/s**3 * np.sum(c * F0 * (-1/2*(1-f0) + x/4 * (1 + f1)),
                                   axis=0)
        Ialpha2 = 24/s**3 * np.sum(c * F0 * (-diameters/2 * (1-f1) +
                                   s*diameters**2/4 * (t2 + f2)), axis=0)

        # eqs 27a, 27b.  Shapes are (num_wavelengths, num_volfrac, num_angles)
        Iw1 = 2*np.pi*rho/(Delta*s**3) * (Ialpha1 + s/2*Ialpha2)
        Iw2 = (np.pi*rho/(Delta*s**2) * (1 + np.pi*zeta2/(Delta*s))*Ialpha1 +
               np.pi**2*zeta2*rho/(2*Delta**2*s**2) * Ialpha2)

        # eqs 28a-d.  Sum is over the component (tau) axis=0.  Resulting shapes
        # are (num_wavelengths, num_volfrac, num_angles)
        F11 = np.sum(c*2*np.pi*rho*diameters**3/Delta * fa, axis=0)
        F21 = np.sum(c * diameters * 2*np.pi*rho*diameters**3/Delta * fb,
                     axis=0)
        F12 = np.sum(c/diameters * ((np.pi/Delta)**2 * rho * zeta2
                                    * diameters**4*fa
                                    + np.pi*rho*diameters**3/Delta * fc),
                     axis=0)
        F22 = np.sum(c * ((np.pi/Delta)**2 *rho*zeta2*diameters**4*fb +
                     np.pi*rho*diameters**3/Delta * fd), axis=0)

        # This is I-F, where I is the identity matrix
        FF11 = 1 - F11
        FF12 = -F12
        FF21 = -F21
        FF22 = 1 - F22

        # per eq 15, G = (I-F)^-1 (matrix inverse). Elements of G follow from
        # general formula for 2x2 matrix inverse.  Shape of each element is
        # (num_wavelengths, num_volfrac, num_angles)
        denom = (FF11 * FF22 - FF12 * FF21)
        G11 = FF22 / denom
        G12 = -FF12 / denom
        G21 = -FF21 / denom
        G22 = FF11 / denom

        # equation 27c.  Sum is over the component axis=0.  Resulting shape is
        # (num_wavelengths, num_volfrac, num_angles)
        I0 = -9/2*(2/s)**6 * np.sum(c * F0**2 * (1-1/2*(f0_inv + f0) +
                                    x/2 *(f1_inv - f1) -
                                    (s**2*diameters**2)/8
                                                 * (f2_inv + f2 + 2*t2)),
                                    axis=0)

        # These are the four combinations of n and m that go into equation 18
        # for S_M(k).  Shapes are (num_wavelengths, num_volfrac, num_angles)
        term1 = Iw1 * G11 * Ialpha1 / I0
        term2 = Iw1 * G12 * Ialpha2 / I0
        term3 = Iw2 * G21 * Ialpha1 / I0
        term4 = Iw2 * G22 * Ialpha2 / I0

        # rest of equation 18 for S_M(k).  We also make sure we have no
        # negative values.
        h2 = (term1 + term2 + term3 + term4).real
        SM = 1 - 2*h2
        SM[SM<0] = 0

        # return a DataArray using the coordinates of q as our coordinates.
        # Shape will in general be (num_wavelengths, num_volfrac, num_angles)
        SM = xr.DataArray(SM.reshape(qd.shape), coords=qd.coords)

        return SM


class PercusYevickMixture(StructureFactor):
    """Partial structure factors of a mixture of hard spheres.

    The mixture consists of hard spheres with diameters d_i and number
    fractions x_i, where i is an index over sizes. The partial structure
    factors S_ij(q) describe the correlations between the centers of spheres
    with size indices i and j. They are calculated from the analytical solution
    of the multicomponent Ornstein-Zernike equation in the Percus-Yevick
    closure [1]_, following the formulation in Appendix A of [2]_.

    A polydisperse species can be represented by discretizing its size
    distribution. The same diameter can appear at more than one size index --
    for example if spheres of the same diameter belong to species with
    different refractive indices.

    Unlike other structure factors, this one's `calculate()` method returns a
    matrix of partial structure factors rather than a single structure factor.
    The wavevector is nondimensionalized by the number-averaged diameter
    <d> = sum_i x_i d_i, so that ql = q <d>.

    Attributes
    ----------
    volume_fraction : np.array
        total volume fraction of all the spheres
    diameter_array : np.array
        diameter at each size index, divided by the number-averaged diameter
    conc_array : np.array
        number fraction at each size index
    lengthscale : structcol.Quantity [length]
        number-averaged diameter, used to nondimensionalize q

    Notes
    -----
    The partial structure factors are normalized such that S_ij -> delta_ij as
    q -> infinity, where delta_ij is the Kronecker delta [2]_.

    The expressions for the direct correlation functions contain terms up to
    1/q^6 that cancel at small q, so the precision decreases as q decreases.
    The error is set by q d_max, where d_max is the largest diameter: compared
    to a 60-digit calculation, the absolute error in S_ij is about 1e-9 at
    q d_max = 0.05, 1e-6 at q d_max = 0.01, and 1e-2 at q d_max = 0.001.

    References
    ----------
    [1] A. Vrij, "Mixtures of hard spheres in the Percus-Yevick approximation.
    Light scattering at finite angles," J. Chem. Phys. 71, 3267-3270 (1979).
    https://doi.org/10.1063/1.438756

    [2] J. Diaz Maier, K. Gaus, and J. Wagner, "Measurable structure factors
    of dense dispersions containing polydisperse optically inhomogeneous
    particles," J. Appl. Cryst. 57, 1503-1513 (2024).
    https://doi.org/10.1107/S1600576724007957

    """
    def __init__(self, volume_fraction, diameters, number_fractions):
        """
        Parameters
        ----------
        volume_fraction : array-like
            total volume fraction of all the spheres
        diameters : array-like (structcol.Quantity [length])
            diameter at each size index
        number_fractions : array-like
            number fraction at each size index. Must sum to 1.

        """
        phi = np.atleast_1d(volume_fraction)
        conc_array = np.atleast_1d(number_fractions)

        if np.size(diameters) != len(conc_array):
            raise ValueError("diameters and number_fractions must be the "
                             "same length.")
        if not np.isclose(np.sum(conc_array), 1.0):
            raise ValueError("Number fractions must sum to 1.")
        if np.any(phi >= 1.0):
            raise ValueError("total volume fraction must be smaller than 1.")

        # nondimensionalize diameters by the number-averaged diameter
        diameters = np.atleast_1d(diameters)
        self.lengthscale = np.sum(conc_array * diameters)

        self.volume_fraction = phi
        self.diameter_array = (diameters/self.lengthscale).to("").magnitude
        self.conc_array = conc_array

    def calculate(self, ql):
        """Calculates the partial structure factors.

        Parameters
        ----------
        ql : `xr.DataArray`
            product of the magnitude of the scattering wavevector and the
            number-averaged diameter (see `StructureFactor.calculate()`)

        Returns
        -------
        `xr.DataArray` (dims=..., volume_fraction, size_index, size_index_2)
            partial structure factors S_ij(q), where the "size_index" dimension
            is i and the "size_index_2" dimension is j

        """
        # all lengths below are in units of the number-averaged diameter, and
        # all wavevectors in units of its inverse
        diameter_array = self.diameter_array
        conc_array = self.conc_array
        n = len(conc_array)

        # add a volume fraction dimension to q, so that the calculation
        # broadcasts over volume fractions. Shape of q_array is (..., n_phi),
        # where ... are the dimensions of ql (such as wavelength and angle)
        phi = xr.DataArray(self.volume_fraction,
                           coords={sc.Coord.VOLFRAC: self.volume_fraction})
        q_da = ql.broadcast_like(phi).transpose(..., sc.Coord.VOLFRAC)
        q_array = q_da.to_numpy()

        # total number density, from phi = rho * (average particle volume)
        average_volume = 4.0 / 3.0 * np.pi * np.sum(conc_array
                                                    * (diameter_array/2)**3)
        rho = self.volume_fraction/average_volume  # shape (n_phi,)

        # calculate some constants that we will need more often
        # first calculate the first, second and third moment. These have shape
        # (n_phi,), and we add two trailing axes so that they broadcast with
        # matrices of shape (n, n)
        xi_1 = _xi_x(diameter_array, conc_array, rho, 1)[:, None, None]
        xi_2 = _xi_x(diameter_array, conc_array, rho, 2)[:, None, None]
        xi_3 = _xi_x(diameter_array, conc_array, rho, 3)[:, None, None]
        rho = rho[:, None, None]

        # calculate (1 - xi_3) as a constant and the square and cube
        # since we will need these multiple times
        constant_1minx3 = 1.0 - xi_3
        constant_1minx3_2 = constant_1minx3**2
        constant_1minx3_3 = constant_1minx3**3

        # constants that don't depend on the size indices i and j or value
        # of q. Shape (n_phi, 1, 1)
        # equation 21 in [2]
        beta_0 = ((9.0 * xi_2**2 + 3.0 * xi_1 * constant_1minx3)
                  / constant_1minx3_3)

        # equations 19 and 20 in [2]. a_array has shape (n_phi, 1, n) and a_2
        # has shape (n_phi, 1, 1). Note that conc_array is normalized, so to
        # get the actual number densities we must multiply by rho.
        a_array = ((1.0 - xi_3 + 3.0 * diameter_array * xi_2)
                   / constant_1minx3_2)
        a_2 = np.sum(a_array**2 * conc_array * rho, axis=-1, keepdims=True)

        # calculate terms that depend on the size indices i and j
        # broadcast d_i in shape (n, 1) and d_j in shape
        # (1, n) so that multiplication/addition gives
        # matrix with shape (n, n)
        d_i = diameter_array[:, None]  # shape (n, 1)
        d_j = diameter_array[None, :]  # shape (1, n)

        # equation 17 in [2]
        d_ij = 0.5 * (d_i + d_j)       # shape (n, n)
        # product used in equations
        d_i_j = d_i * d_j              # shape (n, n)

        # equation 22 in [2]. Shape (n_phi, n, n), as are B_ij and D_ij
        A_ij = ((d_ij * constant_1minx3 + 1.5 * d_i_j * xi_2)
                / constant_1minx3_2)

        # equation 23 in [2]
        B_ij = 1.0 / constant_1minx3 - beta_0 * d_i_j

        # equation 24 in [2]
        D_ij = ((6.0 * xi_2 + 12.0 * d_ij * (xi_1 + 3.0 * xi_2**2
                                             / constant_1minx3))
                / constant_1minx3_2)

        conc_a = conc_array[:, None]
        conc_b = conc_array[None, :]
        sqrt_conc = np.sqrt(conc_a * conc_b)  # (n, n)

        # here q dependence starts
        # add an axis to q_array so that multiplication with diameter_array
        # with shape (n,) gives an array with shape (..., n_phi, n)
        q = q_array[..., None]  # shape (..., n_phi, 1)

        # matrix containing qd/2 or q*radius, argument of S and C, defined
        # above equation 25 in [2]
        qr = 0.5 * q * diameter_array  # shape (..., n_phi, n)

        # auxiliary functions S and C, defined above equation 25 in [2]
        S = np.sin(qr)                 # shape (..., n_phi, n)
        C = np.cos(qr)                 # shape (..., n_phi, n)

        # broadcast S_i/C_i in shape (..., n_phi, n, 1) and S_j/C_j in shape
        # (..., n_phi, 1, n) so that multiplication/addition gives
        # matrix with shape (..., n_phi, n, n)
        S_i = S[..., :, None]  # shape (..., n_phi, n, 1)
        S_j = S[..., None, :]  # shape (..., n_phi, 1, n)
        C_i = C[..., :, None]  # shape (..., n_phi, n, 1)
        C_j = C[..., None, :]  # shape (..., n_phi, 1, n)

        # precalculate q_reciprocal and its powers, with two trailing axes so
        # that they broadcast with the matrices
        q_reciprocal = 1.0 / q_array[..., None, None]  # (..., n_phi, 1, 1)
        q_reciprocal2 = q_reciprocal ** 2              # (..., n_phi, 1, 1)
        q_reciprocal3 = q_reciprocal ** 3              # (..., n_phi, 1, 1)
        q_reciprocal4 = q_reciprocal ** 4              # (..., n_phi, 1, 1)

        # equation 25 in [2]. Shape (..., n_phi, n, n), as are the other mu
        # terms
        mu_A = A_ij * ((S_i * S_j - C_i * C_j) * q_reciprocal2)

        # equation 26 in [2]
        mu_B = B_ij * ((C_i * S_j + C_j * S_i) * q_reciprocal3)

        # equation 27 in [2]
        mu_D = D_ij * ((S_i * S_j) * q_reciprocal4)

        # equation 28 in [2]
        mu_tilde = ((4.0 * np.pi * a_2) * q_reciprocal4
                    * (C_i * C_j * d_i_j * 0.25
                       + S_i * S_j * q_reciprocal2
                       - (C_i * S_j * d_i + C_j * S_i * d_j) * 0.5
                          * q_reciprocal))

        # equation 29 in [2]
        c_ij = -4.0 * np.pi * (mu_A + mu_B + mu_D + mu_tilde)

        # in text above equation 30 in [2]
        C_ij_weighted = c_ij * sqrt_conc

        # construct (I - rho * C_ij) for each q and volume fraction
        identity = np.eye(n)

        # now this matrix is the inverse matrix in equation 30 in [2]
        # (..., n_phi, n, n)
        matrix_inverse_batch = identity - rho * C_ij_weighted

        # now solve equation 30 in [2]
        # solve all (I - rho*C_ij) * S = I to find S_ij = inverse of
        # (I - rho*C_ij). We do this calculation for all q and volume
        # fractions at once, therefore name 'matrix_inverse_batch'
        I_mat = np.broadcast_to(identity, matrix_inverse_batch.shape)
        S_q_matrix = np.linalg.solve(matrix_inverse_batch, I_mat)

        size_index = np.arange(n)
        return xr.DataArray(S_q_matrix,
                            dims=q_da.dims + (sc.Coord.SIZEIDX,
                                              sc.Coord.SIZEIDX2),
                            coords={**q_da.coords,
                                    sc.Coord.SIZEIDX: size_index,
                                    sc.Coord.SIZEIDX2: size_index})


def _xi_x(diameter_array, conc_array, rho, x):
    """Calculates the x'th moment of xi, following eq. 18 in [1]_

    Parameters
    ----------
    diameter_array : np.array
        contains all values of d to evaluate
    conc_array : np.array
        contains number fraction for each d
    rho : float or np.array
        total number density
    x : integer
        power x to calculate x'th moment

    Returns
    -------
    xi_x : float or np.array (same shape as rho)
        x'th moment of xi

    References
    ----------
    [1] J. Diaz Maier, K. Gaus, and J. Wagner, "Measurable structure factors
    of dense dispersions containing polydisperse optically inhomogeneous
    particles," J. Appl. Cryst. 57, 1503-1513 (2024).
    https://doi.org/10.1107/S1600576724007957

    """
    xi_x = np.pi/6.0 * rho * np.sum(conc_array * diameter_array**x)
    return xi_x


class Interpolated(StructureFactor):
    """Object to calculate an interpolated structure factor using data

    Attributes
    ----------
    interpolation_func : Function
        interpolation function generated by `scipy.interp1d`
    data : xr.DataArray
        data used to generate interpolation function
    """

    def __init__(self, s_data, ql_data, method="linear",
                 interp_kwargs=None):
        """Construct interpolation for a structure factor from data.

        Parameters
        ----------
        s_data : 1D numpy array
            structure factor values from data
        ql_data : 1D numpy array
            ql values from data
        method : string (optional, default "linear")
            method to use for interpolation. See `xr.DataArray.interp()` for
            list of allowable methods. By default, linear interpolation is used
            (since this was the default choice in previous versions), but
            "cubic" tends to work better with structure factors, because they
            tend to oscillate.
        interp_kwargs : dict (optional, default=None)
            kwargs to pass to `xr.DataArray.interp()`.
        """
        self.data = xr.DataArray(s_data, coords={"ql": ql_data})
        self.ql_data = ql_data
        self.method = method
        self.interp_kwargs = interp_kwargs

    def calculate(self, ql):
        """Calculates interpolated structure factor.

        """
        return self.data.interp(ql=ql, method=self.method,
                                kwargs=self.interp_kwargs)


def field_phase_data(qd, filename='spf.dat'):
    s_file = os.path.join(os.getcwd(),filename)
    s_phase_data=np.loadtxt(s_file)
    qd_data = s_phase_data[:,0]
    s_phase = s_phase_data[:,1]
    s_phase_func = interp1d(qd_data, s_phase, kind = 'linear',
                            bounds_error=False,
                            fill_value=s_phase_data[0,1])
    return s_phase_func(qd)

def phase_factor(qd, phi, n=1000):
    # define r/d
    r_d = np.linspace(0,10, n)

    # calculate g
    g = radial_dist_py(phi, x = r_d)
    integral = np.zeros(qd.shape)
    rho = 3.0 * phi / (4.0 * np.pi) # dimensionless rho*sigma**3

    # calculate the integral for each qd
    for i in range(qd.shape[0]):
        for j in range(qd.shape[1]):
            bessel = rho*4*np.pi*r_d**2*np.pi*jv(0, qd[i,j]*r_d)
            integral[i,j] = np.trapz(bessel*g, x=r_d)

    return integral


def field_phase_py(qd, phi, n=10000, r_d=np.arange(1,5,0.005), rng=None):
    '''
    Calculate the phase shift contribution based on the radial distribution
    function calculated using the Percus-Yevick approximation

    Parameters:
    ----------
    qd: 1D numpy array
        dimensionless quantity q times diameter
    phi: structcol.Quantity [dimensionless]
        volume fraction of particles or voids in matrix
    n: float
        number of samples of g(r)
    r_d: 1D numpy array
        range of radial positions normalized by particle diameter.
    rng: numpy.random.Generator object (default None) random number generator.
        If not specified, use the default generator initialized on loading the
        package

    Returns:
    --------
    field_s: 1D numpy array
        phase shift contributions based on the structure
    '''
    if rng is None:
        rng = sc.rng

    # calculate radial distribution function up to r/R= 5
    #g_file = os.path.join(os.getcwd(),'g_4.csv')
    #df=pd.read_csv(g_file, sep=',',header=None)
    #r_d = np.array(df[0])
    #g = np.array(df[1])
    g = radial_dist_py(phi, x = r_d)

    # sample the g of r probability distribution
    r_samp = sc.choice(r_d, n, p = g/np.sum(g), rng=rng)

    # calculate the field term
    field_s = np.zeros(qd.shape, dtype='complex')
    for i in range(qd.shape[0]):
        for j in range(qd.shape[1]):
            field_s[i,j] = 1/n*np.sum(np.exp(1j*qd[i,j]*r_samp))

    return field_s

def radial_dist_py(phi, x=np.arange(1,5,0.005)):
    '''
    Calculate the radial distribution function for hard spheres using the
    Percus-Yevick approximation.

    This function and its helper functions is based on the code found here:
    https://github.com/FTurci/hard-spheres-utilities/blob/master/Percus-Yevick.py
    This method for calculating g(r) is described in the SI of:
    J. W. E. Drewitt, F. Turci, B. J. Heinen, S. G. Macleod, F. Qin, A. K.
    Kleppe, and O. T. Lord. Phys. Rev. Lett. 124

    Parameters:
    -----------
    phi: structcol.Quantity [dimensionless]
        volume fraction of particles or voids in matrix
    x: 1D numpy array
       dimensionless value defined as position over particle diameter (r/d)

    Returns:
    --------
    g_fcn(x): 1D numpy array
       The radial distribution function calculated at the specified x
       values.
    '''
    # number density
    if isinstance(phi, sc.Quantity):
        phi = phi.magnitude
    rho=6./np.pi*phi

    # get the direct correlation function c(r) from the analytic Percus-Yevick
    # solution, vectorizing the function
    c=np.vectorize(cc)

    # space discretization
    dr=0.005
    r=np.arange(1,1024*2+1,1 )*dr

    # reciprocal space discretization (highest available frequency)
    dk=1/r[-1]
    k=np.arange(1,1024*2+1,1 )*dk

    # direct correlation function c(r)
    c_direct=c(r,phi)

    # calculate the Fourier transform
    ft_c_direct=spherical_FT(c_direct, k,r,dr)

    # using the Ornstein-Zernike equation, calculate the structure factor
    ft_h=ft_c_direct/(1.-rho*ft_c_direct)

    # inverse Fourier transform
    h=inverse_spherical_FT(ft_h, k,r,dk)

    # radial distribution function
    gg=h+1

    # clean the r<1 region
    g=np.zeros(len(gg))
    g[r>=1]=gg[r>=1]

    # make g function from interpolation
    g_fcn=InterpolatedUnivariateSpline(r, g)

    return g_fcn(x)

def spherical_FT(f,k,r,dr):
    '''
    Spherical Fourier Transform (using the liquid isotropicity)
    '''
    ft=np.zeros(len(k))
    for i in range(len(k)):
        ft[i]=4.*np.pi*np.sum(r*np.sin(k[i]*r)*f*dr)/k[i]
    return ft

def inverse_spherical_FT(ff,k,r,dk):
    '''
    Inverse spherical Fourier Transform (using the liquid isotropicity)
    '''
    ift=np.zeros(len(r))
    for i in range(len(r)):
        ift[i]=np.sum(k*np.sin(k*r[i])*ff*dk)/r[i]/(2*np.pi**2)
    return ift

# functions to calcualte direct correlation function
# from Percus-Yevick. See D. Henderson "Condensed Matter Physics" 2009, Vol.
# 12, No. 2, pp. 127-135
# or M. S Wertheim "Exact Solutions of the Percus-Yevick Integral for Hard
# Spheres" PRL. Vol. 10, No. 8, 1963
def c0(eta):
    return -(1.+2.*eta)**2/(1.-eta)**4
def c1(eta):
    return 6.*eta*(1.+eta*0.5)**2/(1.-eta)**4
def c3(eta):
    return eta*0.5*c0(eta)
def cc(r,eta):
    if r>1:
        return 0
    else:
        return c0(eta)+c1(eta)*r +c3(eta)*r**3
