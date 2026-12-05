# Copyright 2016, Vinothan N. Manoharan, Sofia Makgiriadou, Victoria Hwang,
# Anna B. Stephenson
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
Classes for specifying geometry and optical properties of particles, as well as
methods for calculating form factors from such particles.

.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

import numpy as np
import scipy.linalg
import xarray as xr
import structcol as sc
from pymie import mie


class Particle:
    """Base class for specifying geometry and optical properties of a particle.

    Attributes
    ----------
    index : array-like[Index]
        Index object that returns index of particle at specified wavelengths.
        If array-like, specifies multiple refractive indices for different
        parts of the particle.
    size : `xr.DataArray`
        Size of particle. Specified as a `sc.Quantity` object and stored as a
        DataArray. The elements of the DataArray specify length scales
        corresponding to the structure of the particle. For example, for a
        multilayer sphere, the sizes are the radii of the different layers. For
        a (hypothetical) ellipsoid, the sizes might be the major and minor
        axes. DataArray should name these dimensions accordingly (this is
        handled by derived classes). Attribute `sc.Attr.LENGTH_UNIT` of
        DataArray gives the units of length.
    coords : dict (default None)
        Coordinate names and ranges to be used for the size DataArray.

    """
    @sc.ureg.check(None, None, '[length]', None)
    def __init__(self, index, size, coords=None):
        self.index = index
        # store sizes in internal units and strip units after saving them
        self.original_units = size.units
        self.size = xr.DataArray(size.to_preferred().magnitude, coords=coords)
        self.current_units = size.to_preferred().units
        self.size.attrs[sc.Attr.LENGTH_UNIT] = self.current_units

    @property
    def size_q(self):
        """Dimensions of particle, reported with units"""
        return sc.Quantity(self.size.to_numpy(),
                           self.size.attrs[sc.Attr.LENGTH_UNIT])

    def n(self, wavelen):
        """Calculate index as a function of vacuum wavelength

        Parameters
        ----------
        wavelen : array-like [sc.Quantity]
            wavelengths at which to calculate index of refraction

        Returns
        -------
        xr.DataArray
            Index of refraction at each specified wavelength
        """
        return self.index(wavelen)

    def index_list(self, index_matrix=None):
        """List of refractive indices that the particle comprises.

        If `index_matrix` is specified, this Index is appended to the list.
        This method is used along with `Particle.volume_fraction()` to
        calculate effective indices.

        Parameters
        ----------
        index_matrix: `sc.Index` object
            Index of the matrix surrounding the particle

        """
        if np.ndim(self.index) != 0:
            # this will unpack the index object irrespective of whether it is
            # an array or list, then repack it into a list
            index_list = [*self.index]
        else:
            index_list = [self.index]
        if index_matrix is not None:
            index_list.extend([index_matrix])
        return index_list

    def volume_fraction(self, total_volume_fraction=None):
        """Volume fractions of each material in the particle.  Must be
        implemented in derived classes (depends on the geometry of the
        particle).
        """
        raise NotImplementedError

    def form_factor(self, coords, index_external, distance=None):
        """Calculates form factor of the particle in a matrix with index of
        refraction `n_external`. Because the form factor depends on the
        particle, this method must be implemented in derived classes.

        """
        raise NotImplementedError


class Sphere(Particle):
    """Spherical homogeneous or layered particle.

    Notes
    -----
    Radii will be reported when you query the size of the particle.  If you
    want diameters, use the `Sphere.diameter` property.

    Attributes
    ----------
    index: list of Index objects
        Refractive index of particles or voids.  If specified as an array-like
        object, the refractive indices correspond to each layer in a multilayer
        sphere, from the innermost to the outermost layer.
    radii: list of sc.Quantity objects
        Radii of particles or voids, defined from the innermost to the
        outermost layer.

    """
    @sc.ureg.check(None, None, '[length]')
    def __init__(self, index, radius):
        index = np.atleast_1d(index)
        size = np.atleast_1d(radius)
        num_layers = len(index)

        if num_layers > 1:
            self.layered = True

            # check to make sure radii are sorted
            if not np.all(size[:-1] < size[1:]):
                raise ValueError("For a multilayer sphere, radii must be "
                                 "specified from smallest to largest.")
            # check to make sure we have the same number of elements in both
            # arrays
            if size.shape != index.shape:
                raise ValueError("Must specify index for each layer; got "
                                 f"{index.shape} indexes, {size.shape} radii")
            coords = {sc.Coord.LAYER: np.arange(num_layers)}
        else:
            self.layered = False
            # use scalars instead of arrays
            index = index.item()
            size = size.item()
            coords = None

        # store internal structure of sphere
        super().__init__(index, size, coords=coords)

    @property
    def radius(self):
        return self.size

    @property
    def diameter(self):
        return self.size*2

    @property
    def outer_radius(self):
        """Outer radius of the particle.  Used for calculating, for example,
        concentration of a layered sphere species"""
        if self.layered:
            return self.radius[-1]
        else:
            return self.radius

    @property
    def outer_diameter(self):
        """Outer diameter of the particle."""
        return self.outer_radius * 2

    @property
    def outer_radius_q(self):
        """Outer radius with dimensions"""
        return self.outer_radius.to_numpy() * self.current_units

    @property
    def radius_q(self):
        """Radius with units"""
        return self.size_q

    @property
    def diameter_q(self):
        """Diameter with units"""
        return self.size_q * 2

    @property
    def layers(self):
        """Number of layers in sphere"""
        return len(np.atleast_1d(self.index))

    def volume_fraction(self, total_volume_fraction=None):
        """Volume fraction of each material in the sphere.

        By default, returns volume fraction of each layer relative to the total
        volume of the sphere. If `total_volume_fraction` is specified, the
        volume fractions are multipled by this value, so that a different
        reference basis can be applied. Then a final value of
        (1-total_volume_fraction) is appended to the output array, so that the
        computed volume fractions sum to 1. This method is useful for
        calculating effective indices.

        Parameters
        ----------
        total_volume_fraction : float (optional)
            if specified, volume fractions are multiplied by this value, and
            the output is augmented to give the volume fraction of the medium
            around the spheres as as well.

        Returns
        -------
        `xr.DataArray` :
            Volume fraction of each layer

        """
        # must add zero to the list of radii for the volume calculation to work
        radii = np.insert(np.atleast_1d(self.radius), 0, 0)
        # volume fractions relative to sphere volume
        vf = (radii[1:]**3 - radii[:-1]**3) / radii[-1]**3
        if total_volume_fraction is not None:
            total_volume_fraction = np.atleast_1d(total_volume_fraction)
            total_vf = total_volume_fraction[:, np.newaxis]
            # rescale by total volume fraction and add the remaining
            # non-particle volume fraction
            vf = np.append(vf * total_vf, 1 - total_vf, axis=1)
            vf = xr.DataArray(vf, coords = {sc.Coord.VOLFRAC:
                                            total_volume_fraction,
                                            sc.Coord.MAT:
                                            range(self.layers+1)})
        else:
            vf = xr.DataArray(vf, coords = {sc.Coord.MAT: range(self.layers)})

        return vf

    def n(self, wavelen):
        """Calculate index as a function of vacuum wavelength

        Parameters
        ----------
        wavelen : array-like [sc.Quantity]
            wavelengths at which to calculate index of refraction

        Returns
        -------
        xr.DataArray
            Index of refraction at each specified wavelength for each layer in
            the particle (if layered)
        """
        if self.layered:
            return sc.index._indexes_from_list(self.index, wavelen)
        else:
            return super().n(wavelen)

    def number_density(self, volume_fraction):
        """Calculate number density of spheres

        """
        if self.layers > 1:
            radius = self.radius_q.max()
        else:
            radius = self.radius_q
        return 3.0 * volume_fraction / (4.0 * np.pi * radius**3)

    def form_factor(self, wavelength, thetas, index_external, phis=None,
                    polarization=mie.UNPOLARIZED):
        """Calculate form factor from Mie theory.

        Parameters
        ----------
        wavelength : `xr.DataArray`
            Wavelength of incident light in vacuum
        thetas : `xr.DataArray`
            Scattering angles theta (in radians)
        index_external : `sc.Index` object
            Index of refraction of the medium around the particle.  Can be an
            effective index.
        phis : `xr.DataArray`
            Azimuthal angles phi (in radians)
        polarization : `mie.UNPOLARIZED` or 2-tuple (default `mie.UNPOLARIZED`)
            Polarization state of the incident light: either `mie.UNPOLARIZED`
            or a Jones vector (E_x, E_y).  See `mie.calc_ang_scat()`.

        Returns
        -------
        `xr.DataArray` :
            Components of the form factor in the polarization channels parallel
            and perpendicular to the scattering plane, as a function of
            scattering angle, wavelength, and any other parameters specified as
            arrays. The sum of the two components is the form factor.

        Notes
        -----
        The calculation is done by the pymie routine `mie.calc_ang_scat()`,
        which returns the differential scattering cross-section
        nondimensionalized by |k|^2.

        """
        wavelen = sc.Quantity(wavelength.to_numpy(), sc.LENGTH_UNIT)
        n_ext = index_external(wavelen)
        n_particle = self.n(wavelen)

        m = sc.index.ratio(n_particle, n_ext)
        x = sc.size_parameter(n_ext, self.radius_q)

        # calculate form factor at radius of particle for absorbing systems
        if np.any(n_ext.imag > 0):
            kd = sc.size_parameter(n_ext, self.outer_radius_q)
            # don't need MAT coord on kd (which is always 0 because
            # outer_radius() returns a scalar)
            kd = kd.isel({sc.Coord.MAT: 0}, drop=True)
        else:
            kd = None

        form_factor = _form_factor(m, x, thetas, kd=kd, phis=phis,
                                   polarization=polarization)

        # add attributes to the DataArray
        if kd is not None:
            form_factor.attrs["kd"] = sc.wavevector(n_ext) * self.outer_radius
        form_factor.attrs["polarization"] = polarization
        form_factor.attrs[sc.Attr.LENGTH_UNIT] = wavelen.units

        return form_factor


class SphereDistribution:
    """Class to describe a continuous size distribution of spheres.

    Can handle any number of species. Each species has its own mean size,
    refractive index, number fraction, and polydispersity, and its sizes
    follow a Schulz distribution.

    Attributes
    ----------
    spheres : array-like of sc.Sphere objects
        Species of spherical particles that make up the structure.  Each size
        represents the mean size of a distribution.
    concentrations : array-like (structcol.Quantity [dimensionless])
        Number fractions of each species, which must sum to 1. For example, a
        system composed of 90 A particles and 10 B particles would have
        c = [0.9, 0.1]. Must have one element for each sphere. Species with
        zero concentration are kept and contribute nothing.
    polydispersities : array-like (structcol.Quantity [dimensionless])
        Polydispersity index of each species. Must have one element for each
        sphere. A polydispersity of zero means the species is monodisperse.
    mean_cubed_diameter : structcol.Quantity [length^3]
        Mean cubed diameter <d^3> = <d>^3 (1 + p^2)(1 + 2 p^2) of the Schulz
        distribution of each species, where <d> is the mean diameter and p the
        polydispersity of the Schulz distribution of each species
    """
    def __init__(self, spheres, concentrations, polydispersities):
        self.spheres = np.atleast_1d(spheres)
        self.num_species = len(self.spheres)

        if isinstance(concentrations, sc.Quantity):
            concentrations = concentrations.to('').magnitude
        concentrations = np.atleast_1d(concentrations).astype(float)
        if isinstance(polydispersities, sc.Quantity):
            polydispersities = polydispersities.to('').magnitude
        polydispersities = np.atleast_1d(polydispersities).astype(float)

        if (len(concentrations) != self.num_species
            or len(polydispersities) != self.num_species):
            raise ValueError("Must specify one concentration and one "
                             "polydispersity for each sphere")

        if not np.isclose(np.sum(concentrations), 1.0):
            raise ValueError("Concentrations must sum to 1")

        if np.any(polydispersities < 0):
            raise ValueError("Polydispersities must be nonnegative")

        self.concentrations = concentrations
        self.diameters = np.array([sphere.outer_diameter
                                   for sphere in self.spheres])
        self.pdi = polydispersities

        # For a Schulz distribution with mean diameter <d> and polydispersity p
        # (the standard deviation divided by the mean),
        #
        #     <d^3> = <d>^3 (1 + p^2)(1 + 2 p^2).
        #
        # This follows from writing <d^3> in terms of the mean, variance
        # (p^2 <d>^2), and skewness (2p) of the distribution, which is a gamma
        # distribution with shape parameter 1/p^2. Equivalently,
        # <d^3> = <d>^3 (t+2)(t+3)/(t+1)^2, where t = (1 - p^2)/p^2 (see
        # `structcol.model.size_distribution()`), but the expression in terms
        # of p also holds for a monodisperse species (p = 0).
        p = self.pdi
        self.mean_cubed_diameter = (self.diameters_q**3
                                    * (1 + p**2) * (1 + 2*p**2))

    @property
    def outer_radii(self):
        """Returns outer radii as a DataArray with coordinate
        `sc.Coord.SPECIES`
        """
        coords={sc.Coord.SPECIES: np.arange(self.num_species)}
        outer_r_da = xr.DataArray(self.diameters, coords=coords)/2
        outer_r_da.attrs[sc.Attr.LENGTH_UNIT] = self.spheres[0].current_units

        # drop species coord if only monospecies
        return outer_r_da.squeeze(drop=True)

    @property
    def has_layered(self):
        """Returns True if the distribution contains a layered sphere
        """
        return any(sphere.layered for sphere in self.spheres)

    @property
    def diameters_q(self):
        """Returns mean diameters with units

        """
        return self.diameters * self.spheres[0].current_units

    def number_density(self, volume_fraction):
        """Calculate the total number density of spheres of all species.

        Parameters
        ----------
        volume_fraction : float or array-like
            total volume fraction of all the spheres

        Returns
        -------
        structcol.Quantity [1/length^3]
            number density

        Notes
        -----
        The number density is rho = phi/(pi/6 sum_s c_s <d_s^3>), where c_s is
        the number fraction (concentration) of species s and <d_s^3> is the
        mean cubed diameter of its Schulz distribution.

        """
        return volume_fraction / (np.pi/6 * np.sum(self.concentrations
                                                   * self.mean_cubed_diameter))

    def volume_fraction(self, total_volume_fraction=None):
        """Volume fraction of each species.

        By default, returns the volume fraction of each species relative to
        the total volume of all the spheres. If `total_volume_fraction` is
        specified, the volume fractions are multiplied by this value, and a
        final value of (1-total_volume_fraction) is appended, so that the
        volume fractions sum to 1. Used with `index_list()` to calculate
        effective indices, in the same way as `Sphere.volume_fraction()`.

        Parameters
        ----------
        total_volume_fraction : float or array-like (optional)
            total volume fraction of all the spheres

        Returns
        -------
        `xr.DataArray` :
            Volume fraction of each species (and of the matrix, if
            `total_volume_fraction` is specified)

        Notes
        -----
        The volume of species s is proportional to c_s <d_s^3>, where c_s is
        its number fraction (concentration) and <d_s^3> is its mean cubed
        diameter.

        """
        if self.has_layered:
            raise NotImplementedError("Volume fractions of layered spheres in "
                                      "a SphereDistribution are not yet "
                                      "implemented")
        volumes = self.concentrations * self.mean_cubed_diameter
        vf = (volumes / np.sum(volumes)).magnitude
        if total_volume_fraction is not None:
            total_volume_fraction = np.atleast_1d(total_volume_fraction)
            total_vf = total_volume_fraction[:, np.newaxis]
            # rescale by total volume fraction and add the remaining
            # non-particle volume fraction
            vf = np.append(vf * total_vf, 1 - total_vf, axis=1)
            vf = xr.DataArray(vf, coords={sc.Coord.VOLFRAC:
                                          total_volume_fraction,
                                          sc.Coord.MAT:
                                          range(self.num_species+1)})
        else:
            vf = xr.DataArray(vf, coords={sc.Coord.MAT:
                                          range(self.num_species)})

        return vf

    def index_list(self, index_matrix=None):
        """List of the refractive indices of the species.

        If `index_matrix` is specified, this Index is appended to the list.
        Used with `volume_fraction()` to calculate effective indices, in the
        same way as `Particle.index_list()`.

        Parameters
        ----------
        index_matrix: `sc.Index` object
            Index of the matrix surrounding the spheres

        """
        if self.has_layered:
            raise NotImplementedError("Index lists of layered spheres in a "
                                      "SphereDistribution are not yet "
                                      "implemented")
        index_list = [sphere.index for sphere in self.spheres]
        if index_matrix is not None:
            index_list.append(index_matrix)
        return index_list

    def n(self, wavelen):
        """Calculate the index of each species as a function of vacuum
        wavelength.

        Parameters
        ----------
        wavelen : array-like [sc.Quantity]
            wavelengths at which to calculate index of refraction

        Returns
        -------
        xr.DataArray
            Index of refraction of each species (dimension `sc.Coord.SPECIES`)
            at each specified wavelength

        """
        if self.has_layered:
            raise NotImplementedError("Indices of layered spheres in a "
                                      "SphereDistribution are not yet "
                                      "implemented")
        n = sc.index._indexes_from_list(self.index_list(), wavelen)
        return n.rename({sc.Coord.MAT: sc.Coord.SPECIES})

    def discretize(self, num_sizes=16):
        """Discretizes the size distributions of all the species.

        The size distribution of each polydisperse species is discretized into
        `num_sizes` diameters using Gauss-Laguerre quadrature (see
        `schulz_quadrature()`). Each monodisperse species contributes a single
        diameter. The result can be used to calculate partial structure factors
        (see `structcol.structure.PercusYevickMixture`).

        Parameters
        ----------
        num_sizes : int (default 16)
            number of discrete sizes for each polydisperse species. The default
            is adequate when p x is less than about 1, where p is the
            polydispersity and x is the size parameter of the mean diameter at
            the shortest wavelength of interest (see Notes).

        Returns
        -------
        `xr.Dataset` (dims=size_index)
            Diameter ("diameter") and number fraction ("number_fraction") of
            each discretized component at each size index, with a coordinate
            `sc.Coord.SPECIES` that gives the species at each size index. The
            number fractions sum to 1. Attribute `sc.Attr.LENGTH_UNIT` of the
            diameters gives their units.

        Notes
        -----
        The quadrature reproduces the moments <d^n> of each distribution
        exactly for n up to 2*num_sizes - 1, but quantities such as the
        scattering amplitudes are not polynomials in d. How many sizes are
        needed depends mainly on the spread of size parameters within each
        species, p x, where p is the polydispersity and x = k<d>/2 is the size
        parameter of the mean diameter, with k the wavevector in the effective
        medium at the shortest wavelength of interest. For polystyrene spheres
        in water at a volume fraction of 0.5, the differential and total
        scattering cross sections calculated with the default of 16 sizes
        differ from converged results by less than about 1e-5 (relative) for
        p x up to 0.5, about 1e-4 for p x near 0.75, and up to 1e-3 for p x
        near 1. Doubling the number of sizes reduces the error by one to two
        orders of magnitude in these cases. For larger p x, for particles with
        higher index contrast, or for other conditions, check convergence by
        comparing results with num_sizes and 2*num_sizes.

        """
        if self.has_layered:
            raise NotImplementedError("Discretization of layered spheres in "
                                      "a SphereDistribution is not yet "
                                      "implemented")
        units = self.spheres[0].current_units
        diameters, number_fractions, species = [], [], []
        for s in range(self.num_species):
            # monodisperse species have their diameter directly appended as a
            # single discrete component
            if self.pdi[s] == 0:
                d = np.array([self.diameters[s]])
                x = np.array([1.0])
            # polydisperse species are discretized into size classes before
            # their diameters are appended
            else:
                d, x = schulz_quadrature(self.diameters_q[s], self.pdi[s],
                                         num_sizes)
                d = d.to(units).magnitude
            diameters.append(d)
            number_fractions.append(self.concentrations[s] * x)
            species.append(np.full(len(d), s))

        species = np.concatenate(species)
        coords = {sc.Coord.SIZEIDX: np.arange(len(species)),
                  sc.Coord.SPECIES: (sc.Coord.SIZEIDX, species)}
        diameter = xr.DataArray(np.concatenate(diameters),
                                dims=sc.Coord.SIZEIDX, coords=coords,
                                attrs={sc.Attr.LENGTH_UNIT: units})
        number_fraction = xr.DataArray(np.concatenate(number_fractions),
                                       dims=sc.Coord.SIZEIDX, coords=coords)
        return xr.Dataset({"diameter": diameter,
                           "number_fraction": number_fraction})

    def form_factor(self, wavelength, thetas, index_external,
                    phis=None,
                    polarization=mie.UNPOLARIZED,
                    num_components=50,
                    polydispersity_bound=1e-5):
        """
        Calculate the form factor for polydisperse systems.

        This is a specialized version of `Sphere.form_factor` which is applied
        to polydisperse systems under some approximations. See the docstring of
        `Sphere.form_factor` for parameters and return values.  num_components
        is the number of components to use in discretizing the size
        distribution. Polydispersities smaller than polydispersity_bound are
        replaced by polydispersity_bound, because the calculation divides by
        the polydispersity (results should not be changed significantly).

        """
        wavelen = sc.Quantity(wavelength.to_numpy(), sc.LENGTH_UNIT)
        n_ext = index_external(wavelen)

        # set up coords for DataArrays
        if self.has_layered:
            raise ValueError("Cannot handle polydispersity in core-shell ",
                             "particles")

        if len(self.spheres) == 2:
            if self.spheres[0].index != self.spheres[1].index:
                raise ValueError("Currently can handle only species with the "
                                 "same refractive index.")
        index_particle = self.spheres[0].index
        n_particle = index_particle(wavelen)

        # t is a measure of the width of the Schulz distribution, and
        # pdi is the polydispersity index
        pdi = np.maximum(self.pdi, polydispersity_bound)
        t = np.abs(1/(pdi**2)) - 1

        # define the range of diameters of the size distribution
        # (all of the below will be in preferred units)
        three_std_dev = 3*self.diameters/np.sqrt(t+1)
        min_diameter = self.diameters - three_std_dev
        min_diameter[min_diameter < 0] = 0.000001
        max_diameter = self.diameters + three_std_dev

        integral_list = []
        # for each mean diameter, calculate the Schulz distribution and
        # the size parameter x
        for d in np.arange(len(self.diameters)):
            # the diameter range is the range between the min diameter and
            # the max diameter of the Schulz distribution
            diameter_range = np.linspace(np.atleast_1d(min_diameter)[d],
                                         np.atleast_1d(max_diameter)[d],
                                         num_components)

            distr = sc.model.size_distribution(diameter_range,
                                               self.diameters[d],
                                               np.atleast_1d(t)[d])
            distr = xr.DataArray(distr, coords={"diameter": diameter_range})

            units = self.spheres[0].current_units

            # for absorbing systems, calculate the differential cross-section
            # at the mean diameter
            if np.any(np.abs(n_ext.imag) > 0):
                kd = sc.size_parameter(n_ext, self.diameters[d]/2 * units)
            else:
                kd = None

            # set up DataArrays for vectorized computation across all diameters
            m = sc.index.ratio(n_particle, n_ext)
            m = m.expand_dims({"diameter": diameter_range}, axis=1)
            if kd is not None:
                kd = kd.expand_dims({"diameter": diameter_range}, axis=1)
                kd = kd.isel({sc.Coord.MAT: 0}, drop=True)
            diameter_range = xr.DataArray(diameter_range,
                                          coords={"diameter": diameter_range})
            x = sc.size_parameter(n_ext, diameter_range/2)

            ff_vec = _form_factor(m, x, thetas, kd=kd, phis=phis,
                                  polarization=polarization)

            # it might seem reasonable to calculate the form factor of each
            # individual radius in the Schulz distribution (meaning that we
            # could use diameter_range[s] instead of distance_array[d]),
            # but this doesn't lead to reasonable results because we later
            # integrate the diff cross section at the mean radii, not at
            # each of the radii of the distribution. So we need to be
            # consistent with the distances we use for the integrand and
            # the integral. For now, we use the mean radii.

            # integrate product of form factors and Schulz distribution, then
            # multiply by the concentration of the mean diameter to get the
            # polydisperse form factor
            integrand = ff_vec * distr
            integral = (integrand.integrate(coord="diameter")
                        * self.concentrations[d])
            integral_list.append(integral)

        # the final polydisperse form factor as a function of angle is
        # calculated as the average of each mean diameter's form factor
        f = xr.concat(integral_list, dim="mean diameter").sum("mean diameter")
        d = xr.DataArray(self.diameters/2,
                         coords={sc.Coord.SPECIES: range(len(self.diameters))})
        kd = sc.wavevector(n_ext) * d
        if np.any(np.abs(n_ext.imag) > 0):
            f.attrs["kd"] = kd
        f.attrs["polarization"] = polarization
        f.attrs[sc.Attr.LENGTH_UNIT] = wavelen.units

        return f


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

    where t = (1 - p^2)/p^2 (see `structcol.model.size_distribution()`).
    Substituting x = (t+1) d/<d> turns an average over f into an integral
    with weight function x^t exp(-x) on [0, infinity), which is the weight
    function of the generalized Laguerre polynomials L_n^(t)(x). An N-point
    Gauss quadrature for this weight function therefore represents the
    distribution as N discrete components, with diameters
    d_k = <d> x_k/(t+1), where x_k are the quadrature nodes, and number
    fractions equal to the normalized quadrature weights. The quadrature is
    exact for polynomials of degree up to 2N - 1, so the moments <d^n> of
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


def _form_factor(m, x, angles, kd=None, phis=None,
                 polarization=mie.UNPOLARIZED):
    """Wrapper around pymie form-factor routines. Vectorizes calculation over
    coordinates in m and x DataArrays using xr.apply_ufunc(). Called internally
    by form_factor() methods.

    """
    # need to add the angular coords to the list of input_core_dims and
    # output_core_dims because they are not part of m or x, and thus are
    # technically not being broadcast over
    input_core_dims = [[sc.Coord.MAT], [sc.Coord.MAT], [sc.Coord.THETAIDX], []]
    if phis is None:
        output_core_dims = [[sc.Coord.THETAIDX, sc.Coord.POL]]
        input_core_dims.append([])
    else:
        output_core_dims = [[sc.Coord.THETAIDX, sc.Coord.PHIIDX, sc.Coord.POL]]
        input_core_dims.append([sc.Coord.PHIIDX])

    exclude_dims = {sc.Coord.MAT}

    kwargs = {"polarization": polarization}
    form_factor = xr.apply_ufunc(mie.calc_ang_scat,
                                 m, x, angles, kd, phis,
                                 kwargs=kwargs,
                                 output_core_dims=output_core_dims,
                                 input_core_dims=input_core_dims,
                                 exclude_dims=exclude_dims)

    # add polarization coordinates
    pol_coord = {sc.Coord.POL: ["par", "perp"]}
    form_factor = form_factor.assign_coords(pol_coord)

    # add non-index coordinate corresponding to angles (this is to allow
    # angles to be specified as 2D or higher array)
    form_factor = form_factor.assign_coords({sc.Coord.THETA: angles})
    if phis is not None:
        form_factor = form_factor.assign_coords({sc.Coord.PHI: phis})

    # standardize order of dims
    form_factor = form_factor.transpose(sc.Coord.POL, ...)

    return form_factor
