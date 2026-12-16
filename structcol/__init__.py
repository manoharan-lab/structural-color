# Copyright 2016, Vinothan N. Manoharan, Sofia Makgiriadou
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
The structural-color (structcol) python package includes theoretical models for
predicting the structural color from disordered colloidal samples (also known
as "photonic glasses").


Notes
-----
Based on work by Sofia Magkiriadou in the Manoharan Lab at Harvard University
[1]_

Requires pint:
PyPI: https://pypi.python.org/pypi/Pint/
Github: https://github.com/hgrecco/pint
Docs: https://pint.readthedocs.io/en/latest/

References
----------
[1] Magkiriadou, S., Park, J.-G., Kim, Y.-S., and Manoharan, V. N. “Absence of
Red Structural Color in Photonic Glasses, Bird Feathers, and Certain Beetles”
Physical Review E 90, no. 6 (2014): 62302. doi:10.1103/PhysRevE.90.062302

.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor :: Sofia Magkiriadou <sofia@physics.harvard.edu>.
"""

import numpy as np
import xarray as xr

# import into structcol namespace
from .metadata import Coord, Attr
from .quantity import LENGTH_UNIT, ureg, Quantity
from pymie import mie
from . import refractive_index as index
from .refractive_index import (Index, EffectiveIndex, ConstantIndex,
                               InterpolatedIndex)
from . import distribution
from .particle import Particle, Sphere, SphereDistribution
from . import structure, model


# make sure attributes are preserved during arithmetic operations
xr.set_options(keep_attrs=True)

# Global variable speed of light
# get this from Pint in a somewhat indirect way:
LIGHT_SPEED_VACUUM = Quantity(1.0, 'speed_of_light').to('m/s')

def _parse_input_coords(wavelen, thetas, phis=None):
    """Generate DataArray coordinates to be used as inputs to
    differential_cross_section() methods.

    Parameters
    ----------
    wavelen : array-like
        Wavelengths at which to calculate form factor
    thetas : array-like
        Scattering angles (theta) at which to calculate form factor.
    phis : array-like (optional, default None)
        Azimuthal angles (phi)

    Returns
    -------
    `xr.DataArray`:
        DataArrays that can be processed by scattering methods, which will then
        vectorize the calculations over the specified coordinates.

    Notes
    -----
    Standardizes units. All dimensional quantities are converted to
    preferred units and then magnitudes.

    """
    if not isinstance(wavelen, xr.DataArray):
        if not isinstance(wavelen, Quantity):
            # handle numpy arrays as input
            wavelen = Quantity(wavelen, LENGTH_UNIT)
        wavelen = wavelen.to_dataarray(Coord.WAVELEN)

    if not isinstance(thetas, xr.DataArray):
        if not isinstance(thetas, Quantity):
            thetas = Quantity(thetas, "rad")
        thetas = thetas.to_dataarray(Coord.THETAIDX)

    if phis is not None:
        if not isinstance(phis, xr.DataArray):
            if not isinstance(phis, Quantity):
                phis = Quantity(phis, "rad")
            phis = phis.to_dataarray(Coord.PHIIDX)

    return wavelen, thetas, phis


def refraction(angles, n_before, n_after):
    """
    Returns angles after refracting through an interface

    Parameters
    ----------
    angles: float or array of floats
        angles relative to normal before the interface
    n_before: float
        Refractive index of the medium light is coming from
    n_after: float
        Refractive index of the medium light is going to

    Notes
    -----
    We use the real parts of the indices, based on the assumption that
    absorption is weak (Im(n) << Re(n)). In this case, the transmitted wave is
    nearly homogeneous, and its direction is that of Re(k). In the
    single-scattering model and Monte Carlo simulations, absorption is
    accounted for separately, through the absorption coefficient in the bulk.

    """
    snell = np.real(n_before) / np.real(n_after) * xr.DataArray(np.sin(angles))
    snell = xr.where(abs(snell) > 1, np.nan, snell) # this avoids a warning
    return np.arcsin(snell)


def normalize(vec, return_nan=True):
    """
    normalize a vector

    Parameters
    ----------
    vec : array
        vector to normalize

    Returns
    -------
    array of normalized vector(s) components
    """
    magnitude = np.sqrt((np.abs(vec)**2).sum("component"))

    # we ignore divide by zero error here because we do not want an error
    # in the case where we try to normalize a null vector <0,0,0>
    with np.errstate(divide='ignore', invalid='ignore'):
        if (not return_nan) and magnitude.all() == 0:
            magnitude = magnitude.where(magnitude != 0, 1)
        return vec/magnitude


def select_events(inarray, events):
    """
    Selects the items of inarray according to event coordinates

    Parameters
    ----------
    inarray : `xr.DataArray`
        Should have "event" and "trajectory" coords
    events : array-like
        Non-zero entries correspond to the event of interest

    Returns
    -------
    selection : `xr.DataArray`
        The elements of inarray corresponding to non-zero event values.
        Unselected elements are marked with nan

    """
    return inarray.sel(event=events).where(events>0).drop_vars("event")


def size_parameter(n_medium, radius):
    """
    Calculates the size parameter x=k_medium*a needed for Mie calculations.

    Parameters
    ----------
    n_medium : `xr.DataArray`
        refractive index of medium at various wavelengths, as calculated by an
        `sc.Index` object.
    radius: array-like of structcol.Quantity [length] or `xr.DataArray`
        radius of particle.  If specified as DataArray, must be in preferred
        units

    Returns
    -------
    `xr.DataArray` (complex or float):
        DataArray of size parameters with dimensions WAVELEN and LAYER.  If
        volume fraction is one of the coordinates of n_medium (which should be
        the case if n_medium is an effective index), also returns VOLFRAC
        dimension.

    Notes
    -----
    This function expects n_medium to be a DataArray returned by an Index
    object, which will consist of index of refraction at various wavelengths.

    Since the size parameter is nondimensional, this function strips units,
    returning a pure DataArray (not a Quantity object)

    """

    if not isinstance(n_medium, xr.DataArray):
        raise ValueError("Index of medium must be a DataArray. "
                         "Ensure that you are using the output from an Index "
                         "object as input to this function.")

    wavelen = n_medium.coords[Coord.WAVELEN]
    if isinstance(radius, Quantity):
        radius = np.atleast_1d(radius.to_preferred().magnitude)
        radius = xr.DataArray(radius, coords={Coord.LAYER: range(len(radius))})
    elif isinstance(radius, xr.DataArray):
        if Coord.LAYER not in radius.coords:
            radius = radius.expand_dims({Coord.LAYER: [0]}, axis=-1)
    else:
        raise ValueError("radius must be specified as either sc.Quantity "
                         f"or DataArray, not {type(radius)}")

    sp = (2 * np.pi * n_medium / wavelen * radius)

    return sp


def wavevector(n_medium, d=None):
    """
    Calculates the wavevector in medium for Mie calculations.

    This function expects n_medium to be a DataArray returned by an Index
    object, which will consist of index of refraction at various wavelengths.

    Parameters
    ----------
    n_medium : `xr.DataArray`
        refractive index of medium at various wavelengths, as calculated by an
        `sc.Index` object.  Wavelengths (and possibly volume fractions, if an
        effective index was used to generate n_medium) are given in the
        coordinates.
    d : `sc.Quantity`
        length scale to nondimensionalize the wavevector.  If provided, the
        wavevector will be multiplied by this scale.

    Returns
    -------
    `xr.DataArray` :
        DataArray [float or complex] of wavevectors as a function of the
        coordinates in n_medium

    """

    if not isinstance(n_medium, xr.DataArray):
        raise ValueError("Index of medium must be a DataArray. "
                         "Ensure that you are using the output from an Index "
                         "object as input to this function.")

    wavelen = n_medium.coords[Coord.WAVELEN]
    units = n_medium.attrs[Attr.LENGTH_UNIT]

    k = 2 * np.pi * n_medium/wavelen
    if d is not None:
        k = k * d.to(units).magnitude

    return k


@ureg.check(None, "[length]", None)
def ql(n_medium, lengthscale, angles):
    """Calculates the nondimensional scattering wavevector in medium for
    structure factor calculations.

    This function expects n_medium to be a DataArray returned by an Index
    object, which will consist of index of refraction at various wavelengths.

    Parameters
    ----------
    n_medium : `xr.DataArray`
        refractive index of medium at various wavelengths, as calculated by an
        `sc.Index` object.  Wavelengths are given in the coordinates.
    lengthscale : sc.Quantity [length]
        lengthscale to use to calculate the size parameter.  For a sphere,
        this is the radius (will lead to diameter being used to
        nondimensionalize q)
    angles : `xr.DataArray`
        array of scattering angles. Must be specified in radians.

    Returns
    -------
    ndarray :
        `xr.DataArray` with dimensions wavelength, angle

    Notes
    -----
    The structure factor depends on the phase differences between waves
    scattered by different particles, which are set by Re(k). Im(k) attenuates
    the waves, but we assume absorption is weak so that this attenuation does
    not affect the structure factor. The criterion for weak absorption is that
    Im(k) times the distance over which particle positions are correlated is
    small.

    """
    # Use outer radius for multilayer particles (LAYER=-1)
    x = size_parameter(n_medium, lengthscale).isel({Coord.LAYER: -1},
                                                   drop=True)

    # See Notes for why we take the real part
    # (ql should automatically broadcast since angles is a DataArray)
    ql = 4*x.real*np.sin(angles/2)

    return ql


def _choice(a, size, p, rng):
    """Replacement for numpy's rng.choice() that can handle a multidimensional
    probability distribution.

    Parameters
    ----------
    a : int or array-like
        specifies values to be chosen. If int, values are numbers from 0 to a
    size : int or tuple
        output shape
    p : array-like
        probability distribution, with the last axis corresponding to the
        indices of the random variable
    rng: numpy.random.Generator object (default None)
        random number generator

    Notes
    -----
    The probability vector in numpy's rng.choice() must be 1D, because it
    relies on np.searchsorted(), which is limited to 1D arrays. This function
    uses the same method to sample as rng.choice(), which involves sampling
    from a uniform distribution and then inverting the CDF to convert to
    samples from the PDF. To extend the method to multidimensional
    probability distributions, it calls np.searchsorted() once for each
    distinct distribution in p.

    """
    # handle scalar a as in rng.choice()
    if np.isscalar(a):
        a = np.arange(a)

    # sample from uniform distribution
    y = rng.random(size)

    # compute CDF, assuming last axis corresponds to the random variable
    cdf = p.cumsum(axis=-1)
    # normalize
    cdf = cdf / cdf[..., [-1]]

    # Invert the CDF with np.searchsorted(), as rng.choice() does. Because
    # searchsorted() works only on 1D arrays, we loop over the distinct
    # distributions in p (its leading axes), and for each one look up all the
    # samples that share it (the axes of size 1 in p are broadcast against
    # the samples). The loop is short when p varies only along a few axes,
    # as it does in the Monte Carlo sampling, where p depends on wavelength
    # but not on event or trajectory. Comparing every sample to every value of
    # the CDF at once would require memory proportional to the number of
    # samples times the number of values.
    lead = (1,)*(y.ndim - (cdf.ndim - 1)) + cdf.shape[:-1]
    cdf = cdf.reshape(lead + cdf.shape[-1:])
    x = np.empty(y.shape, dtype=int)
    for idx in np.ndindex(*lead):
        samples = tuple(i if n > 1 else slice(None)
                        for i, n in zip(idx, lead))
        # use side="right" to be consistent with rng.choice()
        x[samples] = np.searchsorted(cdf[idx], y[samples], side="right")

    result = a[..., x]

    return result

def choice(a, size, p, rng):
    """xarray-based wrapper around sc._choice()

    """
    # TODO: infer actual sampling shape needed from dimensions of p and size,
    # assuming last axis in p corresponds to the random variable to be sampled
    # (for example, theta or phi)

    if not isinstance(p, xr.DataArray):
        return _choice(a, size, p, rng)
    else:
        return _choice(a.data, size, p.data, rng)


# Create a module-wide random number generator object that will be used by
# default in any functions that do random sampling. Users can override the
# default by passing their own rng to such functions. A user-specified rng is
# needed for testing and may be useful for parallel computation.
rng = np.random.default_rng()
