# Copyright 2016, Vinothan N. Manoharan, Sofia Makgiriadou, Victoria Hwang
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
Calculates optical properties of an amorphous colloidal suspension ("a photonic
glass") using a calculated structure factor, form factor, and Fresnel
coefficients, based on the single-scattering model in reference [1]_

References
----------
[1] Magkiriadou, S., Park, J.-G., Kim, Y.-S., and Manoharan, V. N. “Absence of
Red Structural Color in Photonic Glasses, Bird Feathers, and Certain Beetles”
Physical Review E 90, no. 6 (2014): 62302. doi:10.1103/PhysRevE.90.062302

.. moduleauthor :: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor :: Sofia Magkiriadou <sofia@physics.harvard.edu>
.. moduleauthor :: Victoria Hwang <vhwang@g.harvard.edu>
"""

import warnings
import numpy as np
import structcol as sc
from pymie import mie
from scipy.special import factorial
from scipy.integrate import trapezoid
import xarray as xr


class Model:
    """Base class for different types of single-scattering models.

    A Model object specifies the arrangement of components with different
    refractive indices and how to calculate the differential scattering
    cross-section of this structure. The Model class isn't used on its own but
    instead functions as a base class that can be subclassed to describe
    different types of arrangments, such as bicontinuous structures or glassy
    arrangments of spheres.

    Attributes
    ----------
    index_medium : `sc.Index` object
        index of refraction of medium around structure

    """
    def __init__(self, index_medium):
        self.index_medium = index_medium

    def differential_cross_section(self, *args, **kwargs):
        """Calculates differential scattering cross-section as a function of
        wavelength and angle. This method, which depends on the structure, must
        be implemented in derived classes that specify a structure.

        """
        raise NotImplementedError

    def scattering_cross_section(self, diff_cscat):
        """Calculate scattering cross-section by integrating the differential
        cross-section over all solid angles.

        Parameters
        ----------
        diff_cscat : `xr.DataArray`
            Differential scattering cross-sections, as returned by the
            `differential_cross_section()` method

        Returns
        -------
        `xr.DataArray` :
            scattering cross-section

        """
        cscat = _integrate_intensity(diff_cscat)

        return cscat

    def phase_function(self, diff_cscat):
        """Calculate phase function based on the differential scattering
        cross-section.

        Parameters
        ----------
        diff_cscat : `xr.DataArray`
            Differential scattering cross-sections, as returned by
            the `differential_cross_section()` method

        Returns
        -------
        `xr.DataArray`
            phase function (normalized differential scattering cross-section)
            for unpolarized light.

        Notes
        -----
        The phase function is the differential scattering cross-section
        (summed over both components) divided by the scattering cross section.

        """
        cscat_total = self.scattering_cross_section(diff_cscat)
        return diff_cscat.loc["total"] / cscat_total


class FormStructureModel(Model):
    """Class for defining a model in which scattering is calculated from the
    product of form factor and structure factor.

    Attributes
    ----------
    form_factor : Function (or None)
        Function or method used to calculate the form factor as a function of
        wavelength, angles, and the index external to the particle. If None,
        form factor will be set to unity when calculating the differential
        scattering cross section.
    structure_factor : `sc.structure.StructureFactor` object or None
        Structure factor used in the calculation.  If None, structure factor
        will be set to unity when calculating the differential scattering cross
        section.
    lengthscale : float (structcol.Quantity [length])
        Length scale to use to calculate the size parameter. Since the
        FormStructureModel is particle-agnostic, we don't assume this is equal
        to the radius (though it should be set to such for a sphere)
    index_external : `sc.Index` object
        Refractive index of the material outside the particles, which is
        needed to calculate the form factor.  Can be an effective index
        (`sc.EffectiveIndex` object).
    particle : `sc.Particle` or `sc.SphereDistribution` object
        If specified, allows number density and index of particle to be
        calculated.  Needed for calculations such as absoption and transport
        length.  volume_fraction must also be specified.
    volume_fraction : float
        volume fraction of particles that make up the structure.
    """
    def __init__(self, form_factor, structure_factor, lengthscale,
                 index_external, index_medium, particle=None,
                 volume_fraction=None):
        self.form_factor = form_factor
        if structure_factor is None:
            structure_factor = sc.structure.Constant(1.0)
        if isinstance(structure_factor, sc.structure.PercusYevickMixture):
            raise TypeError("PercusYevickMixture returns partial structure "
                            "factors, which FormStructureModel does not "
                            "handle")
        self.structure_factor = structure_factor
        self.lengthscale = lengthscale
        self.index_external = index_external
        if particle is not None:
            self.particle = particle
            if volume_fraction is None:
                raise ValueError("volume_fraction must be specified if "
                                 "particle is specified")
        if volume_fraction is not None:
            if isinstance(volume_fraction, sc.Quantity):
                volume_fraction = volume_fraction.magnitude
            self.volume_fraction = volume_fraction
        super().__init__(index_medium)

    def differential_cross_section(self, wavelen, thetas, phis=None,
                                   **ff_kwargs):
        """Calculate dimensionless differential scattering cross-section,
        including contributions from the structure factor. Need to multiply by
        1/k**2 to get the dimensional differential cross section.

        Parameters
        ----------
        wavelen : array-like
            Wavelength of incident light in vacuum
        thetas : array-like
            Scattering angles theta (in radians if not specified as a Quantity)
        index_external : `sc.Index` object
            Index of refraction of the medium around the particle.  Can be an
            effective index.
        phis : array-like (optional)
            Azimuthal angles phi (in radians if not specified as a Quantity)
        **ff_kwargs :
            Keyword arguments to pass to `form_factor()` method. Includes
            polarization. See `Sphere.form_factor()` and
            `SphereDistribution.form_factor()` for descriptions.

        Returns
        -------
        `xr.DataArray` :
            Components of the differential scattering cross section as a
            function of wavelength, angle, and other parameters. The components
            are the parallel and perpendicular channels and their sum
            ("total").

        """
        wavelen, thetas, phis = sc._parse_input_coords(wavelen, thetas, phis)

        # This is the heart of the single-scattering and Monte Carlo models! We
        # calculate the form and structure factors and multiply them to get the
        # differential scattering cross-sections.

        # calculate form factor
        if self.form_factor is None:
            # set form factor to 1, split equally between the two channels as
            # unpolarized light (will broadcast with structure factor)
            ff = xr.DataArray([0.5, 0.5],
                              coords={sc.Coord.POL: ["par", "perp"]})
        else:
            ff = self.form_factor(wavelen, thetas, self.index_external, phis,
                                  **ff_kwargs)

        # calculate structure factor
        n_ext = self.index_external(sc.Quantity(wavelen.to_numpy(),
                                                sc.LENGTH_UNIT))
        ql = sc.ql(n_ext, self.lengthscale, thetas)
        sf = self.structure_factor(ql)

        # differential cross-section is the product of form & structure factors
        diff_cscat = ff * sf

        # multiply by 1/|k|^2 to get a dimensional differential cross-section
        k = sc.wavevector(n_ext)
        diff_cscat = diff_cscat/np.abs(k)**2

        # calculate total and add to the dataarray
        diff_cscat_total = diff_cscat.sum(sc.Coord.POL)
        diff_cscat_total.coords[sc.Coord.POL] = "total"
        diff_cscat = xr.concat([diff_cscat, diff_cscat_total],
                               dim=sc.Coord.POL)

        if sc.Coord.THETA not in diff_cscat.coords:
            diff_cscat = diff_cscat.assign_coords({sc.Coord.THETA: thetas})

        # change to canonical dimension order
        diff_cscat = diff_cscat.transpose(sc.Coord.POL, ...)

        # store form-factor options in attributes, so that we don't have to
        # pass them again
        diff_cscat.attrs.update(ff_kwargs)
        # add kd to the attributes in case there is absorption in the matrix
        if np.any(n_ext.imag > 0):
            diff_cscat.attrs["kd"] = (k * self.lengthscale.magnitude)
        # and ensure length scale is present
        if sc.Attr.LENGTH_UNIT not in diff_cscat.attrs:
            diff_cscat.attrs[sc.Attr.LENGTH_UNIT] = sc.LENGTH_UNIT

        return diff_cscat

    @property
    def number_density(self):
        try:
            return self.particle.number_density(self.volume_fraction)
        except AttributeError:
            raise ValueError("Number density cannot be calculated for "
                             "this model.  Use a different model or specify "
                             "particle and volume_fraction")


class HardSpheres(FormStructureModel):
    """Model of scattering from a hard-sphere liquid or glass.

    Models scattering from a hard-sphere liquid or glass using the product of
    the Mie form factor and the Percus-Yevick structure factor for hard
    spheres.

    Attributes
    ----------
    sphere : `sc.Sphere` object
        Particles that make up the structure
    volume_fraction : float
        volume fraction of spheres that make up the structure
    index_matrix : `sc.Index` object
        Index of matrix material between the spheres.  Should be the actual
        index, not an effective index
    maxwell_garnett: boolean (optional, default False)
        If True, the model uses the Maxwell-Garnett formula to calculate the
        effective index. If False (default), the model uses the Bruggeman
        formula, which can be used for multilayer particles.
    ql_cutoff : float (optional)
        ql below which to use approximate solution to structure factor

    """
    def __init__(self, sphere, volume_fraction, index_matrix, index_medium,
                 maxwell_garnett=False, ql_cutoff=None):
        self.sphere = sphere
        self.index_matrix = index_matrix
        self.maxwell_garnett = maxwell_garnett

        # for a sphere we use the radius (outer radius if layered) to calculate
        # size parameter x
        lengthscale = self.sphere.outer_radius_q

        if isinstance(volume_fraction, sc.Quantity):
            volume_fraction = volume_fraction.to('').magnitude
        index_external = sc.EffectiveIndex.from_particle(self.sphere,
                                                         volume_fraction,
                                                         index_matrix,
                                                         maxwell_garnett =
                                                         self.maxwell_garnett)

        if ql_cutoff is None:
            structure_factor = sc.structure.PercusYevick(volume_fraction)
        else:
            structure_factor = sc.structure.PercusYevick(volume_fraction,
                                                         ql_cutoff = ql_cutoff)

        form_factor = self.sphere.form_factor
        super().__init__(form_factor, structure_factor, lengthscale,
                         index_external, index_medium,
                         volume_fraction=volume_fraction)

    @property
    def number_density(self):
        return self.sphere.number_density(self.volume_fraction)


class PolydisperseHardSpheres(FormStructureModel):
    """Model for scattering from a polydisperse hard-sphere liquid or glass.

    Can handle one or two species. If two species, each species can have its
    own polydispersity index. Models scattering using the Percus-Yevick
    structure factor for polydisperse hard spheres and Mie theory for the
    scattering amplitude.

    TODO: currently makes Rayleigh-Gans-Debye approximation implicitly.  Should
    be reimplemented to make use of partial structure factors rather than
    measurable structure factors.

    Attributes
    ----------
    sphere_dist : `sc.SphereDistribution` object
        Distribution of spherical particles that make up the structure.
    volume_fraction : float
        total volume fraction of all sphere species
    index_matrix : `sc.Index` object
        Index of matrix material between the spheres.  Should be the actual
        index, not an effective index

    """
    def __init__(self, sphere_dist, volume_fraction, index_matrix,
                 index_medium):
        if sphere_dist.num_species > 2:
            raise ValueError("PolydisperseHardSpheres can only handle one or "
                             "two species")

        self.sphere_dist = sphere_dist
        self.index_matrix = index_matrix

        # for a polydisperse system we use the first mean diameter (of the
        # bispecies system) to calculate size parameter x.  This is just a
        # convention.
        lengthscale = self.sphere_dist.spheres[0].radius_q

        # calculate effective index, assuming that sphere indices are the same
        sphere = self.sphere_dist.spheres[-1]
        index_external = sc.EffectiveIndex.from_particle(sphere,
                                                         volume_fraction,
                                                         index_matrix)

        structure_factor = sc.structure.Polydisperse(volume_fraction,
                                                     self.sphere_dist)
        form_factor = self.sphere_dist.form_factor
        super().__init__(form_factor, structure_factor, lengthscale,
                         index_external, index_medium,
                         volume_fraction=volume_fraction)

    @property
    def sphere(self):
        """Representative sphere, for calculations that need a single particle
        rather than a distribution.

        Used by the field-tracking Monte Carlo to calculate the Mie amplitude
        scattering matrix, and by the detector to correct the index for total
        internal reflection when the surface is rough. Polydispersity enters
        those calculations only through the structure factor and phase
        function, so a single representative species is enough.

        As with `lengthscale`, we use the first species by convention.

        """
        return self.sphere_dist.spheres[0]

    def scattering_cross_section(self, diff_cscat):
        """Special routine to calculate scattering cross section for
        polydisperse binary mixtures only.

        """
        wavelen = diff_cscat.coords[sc.Coord.WAVELEN].to_numpy()
        wavelen = sc.Quantity(wavelen, diff_cscat.attrs[sc.Attr.LENGTH_UNIT])
        k = sc.wavevector(self.index_external(wavelen))

        conc = self.sphere_dist.concentrations
        conc = xr.DataArray(conc,
                            coords={sc.Coord.SPECIES: range(len(conc))})

        if (np.any(np.abs(k.imag) > 0)
            and (len(self.sphere_dist.spheres) > 1)):
            # do concentration-average over components
            cscat = _integrate_intensity(diff_cscat)
            cscat_total = (cscat * conc).sum(sc.Coord.SPECIES)
            cscat_total.attrs[sc.Attr.LENGTH_UNIT] = wavelen.units
        else:
            cscat_total = super().scattering_cross_section(diff_cscat)

        return cscat_total

    @property
    def number_density(self):
        return self.sphere_dist.number_density(self.volume_fraction)


class HardSphereMixture(Model):
    """Model of scattering from a mixture of hard-sphere species, each of which
    may be polydisperse.

    The mixture can contain any number of species of homogeneous spheres, each
    with its own mean diameter, refractive index, number fraction, and
    polydispersity. The size distribution of each species is discretized (see
    `sc.SphereDistribution.discretize()`), and the differential scattering
    cross section is calculated from the Mie scattering amplitudes of the
    spheres at each discretized size ("size class", indexed by
    sc.Coord.SIZEIDX) and the Percus-Yevick partial structure factors between
    them (see `sc.structure.PercusYevickMixture`), without assuming that it
    factors into a form factor and a structure factor.

    Attributes
    ----------
    sphere_dist : `sc.SphereDistribution` object
        Species of spheres that make up the structure
    volume_fraction : float or array-like
        total volume fraction of all the spheres
    index_matrix : `sc.Index` object
        Index of matrix material between the spheres.  Should be the actual
        index, not an effective index
    index_external : `sc.EffectiveIndex` object
        Effective index of the sample, calculated from the indices and volume
        fractions of the species and the matrix
    mixture : `xr.Dataset`
        Diameters and number fractions of the spheres in each size class, as
        returned by `sc.SphereDistribution.discretize()`
    structure_factor : `sc.structure.PercusYevickMixture` object
        Partial structure factors between the spheres at each pair of size
        indices
    lengthscale : structcol.Quantity [length]
        number-averaged radius of all the spheres

    Notes
    -----
    For unpolarized incident light, the differential scattering cross
    section in each polarization channel is proportional to

        (1/2) sum_ij sqrt(x_i x_j) Re(A_i A_j*) S_ij,

    where x_i is the number fraction at size class index i, A_i is the
    scattering amplitude (S2 for the parallel channel and S1 for the
    perpendicular one; see Bohren and Huffman eq. 4.75), and S_ij are the
    partial structure factors. This expression follows from I = <|sum_l A_l
    exp(i q.r_l)|^2>, where the sum is over all particles, by grouping the
    particles by size class (see eq. 1 of Diaz Maier et al. [1]_). Because S_ij
    is real and symmetric, the sum is real. For one size component it reduces
    to |A|^2 S/2, the product of the form factor and the structure factor.

    If the effective medium absorbs, the differential cross section is
    multiplied by the attenuation factor exp(-2 Im(k) <a>), and the
    scattering cross section by the Sudiarta-Chylek factor, both evaluated at
    the number-averaged radius <a> (see `mie.calc_ang_scat()` and
    `mie.integrate_intensity()`). For a single monodisperse species, this is
    the same convention as in `HardSpheres`. For a mixture it is an
    approximation: the attenuation for size class j differs by a relative
    amount of about 2 Im(k)(a_j - <a>).

    Only unpolarized light is supported, so the differential cross section
    does not depend on the azimuthal angle phi, and the model cannot be used
    in Monte Carlo simulations that track fields or include fine surface
    roughness.

    References
    ----------
    [1] J. Diaz Maier, K. Gaus, and J. Wagner, "Measurable structure factors
    of dense dispersions containing polydisperse optically inhomogeneous
    particles," J. Appl. Cryst. 57, 1503-1513 (2024).

    """
    def __init__(self, sphere_dist, volume_fraction, index_matrix,
                 index_medium, num_sizes=16):
        """
        Parameters
        ----------
        sphere_dist : `sc.SphereDistribution` object
            Species of spheres that make up the structure
        volume_fraction : float or array-like
            total volume fraction of all the spheres
        index_matrix : `sc.Index` object
            Index of matrix material between the spheres
        index_medium : `sc.Index` object
            Index of the medium around the sample
        num_sizes : int (default 16)
            number of discrete sizes for each polydisperse species (see
            `sc.SphereDistribution.discretize()`)

        """
        self.sphere_dist = sphere_dist
        self.index_matrix = index_matrix
        if isinstance(volume_fraction, sc.Quantity):
            volume_fraction = volume_fraction.to('').magnitude
        self.volume_fraction = volume_fraction
        self.index_external = sc.EffectiveIndex.from_particle(sphere_dist,
                                                              volume_fraction,
                                                              index_matrix)

        self.mixture = sphere_dist.discretize(num_sizes)
        # dimensionalize the discrete sizes, which should be in standard units
        diameters = sc.Quantity(self.mixture["diameter"].to_numpy(),
                                self.mixture["diameter"]
                                .attrs[sc.Attr.LENGTH_UNIT])
        self.structure_factor = sc.structure.PercusYevickMixture(
            volume_fraction, diameters,
            self.mixture["number_fraction"].to_numpy())
        # The partial structure factors are calculated as a function of q<d>,
        # where <d> is the number-averaged diameter. So the `lengthscale`
        # attribute of the structure factor is the diameter. However, the
        # length scale needed to nondimensionalize k in the calculation of the
        # Sudiarta-Chylek factor is the radius. The radius is also used to
        # calculate the size parameter. So we set the model length scale to the
        # radius.
        self.lengthscale = self.structure_factor.lengthscale/2

        super().__init__(index_medium)

    def differential_cross_section(self, wavelen, thetas, phis=None):
        """Calculate the differential scattering cross section of the mixture
        for unpolarized light.

        Parameters
        ----------
        wavelen : array-like
            Wavelength of incident light in vacuum
        thetas : array-like
            Scattering angles theta (in radians if not specified as a Quantity)
        phis : None
            Must be None. For unpolarized light the differential cross section
            does not depend on phi. The argument is accepted so that the model
            has the same interface as other models.

        Returns
        -------
        `xr.DataArray` :
            Components of the differential scattering cross section as a
            function of wavelength, angle, and other parameters. The components
            are the intensities in the parallel and perpendicular channels and
            their sum ("total").

        """
        if phis is not None:
            raise NotImplementedError("HardSphereMixture supports only "
                                      "unpolarized light, for which the "
                                      "cross section does not depend on phi")
        wavelen, thetas, _ = sc._parse_input_coords(wavelen, thetas)
        wavelen = sc.Quantity(wavelen.to_numpy(), sc.LENGTH_UNIT)
        n_ext = self.index_external(wavelen)
        k = sc.wavevector(n_ext)

        # relative index and size parameter of the spheres at each size index
        n_particle = self.sphere_dist.n(wavelen).isel(
            {sc.Coord.SPECIES: self.mixture[sc.Coord.SPECIES]})
        m = sc.index.ratio(n_particle, n_ext)
        x = sc.size_parameter(n_ext, self.mixture["diameter"]/2)

        amplitudes = _amplitude_scattering_matrix(m, x, thetas)

        # amplitudes A_i weighted by sqrt(x_i)
        a_i = np.sqrt(self.mixture["number_fraction"]) * amplitudes
        a_j = a_i.rename({sc.Coord.SIZEIDX: sc.Coord.SIZEIDX2}).conj()

        # partial structure factors S_ij
        ql = sc.ql(n_ext, self.lengthscale, thetas)
        s_ij = self.structure_factor(ql)

        # (1/2) sum_ij sqrt(x_i x_j) Re(A_i A_j*) S_ij, where the factor of
        # 1/2 is for unpolarized light (see Notes)
        diff_cscat = xr.dot(a_i, a_j, s_ij,
                            dim=[sc.Coord.SIZEIDX, sc.Coord.SIZEIDX2]).real/2

        # multiply by 1/|k|^2 to get a dimensional differential cross-section
        diff_cscat = diff_cscat/np.abs(k)**2

        # in an absorbing medium, attenuate the scattered intensity to the
        # number-averaged radius, and store kd so that the Sudiarta-Chylek
        # factor is applied when integrating (see Notes)
        kd = k * self.lengthscale.to_preferred().magnitude
        absorbing = np.any(n_ext.imag > 0)
        if absorbing:
            diff_cscat = diff_cscat * np.exp(-2*kd.imag)

        diff_cscat_total = diff_cscat.sum(sc.Coord.POL)
        diff_cscat_total.coords[sc.Coord.POL] = "total"
        diff_cscat = xr.concat([diff_cscat, diff_cscat_total],
                               dim=sc.Coord.POL)

        if sc.Coord.THETA not in diff_cscat.coords:
            diff_cscat = diff_cscat.assign_coords({sc.Coord.THETA: thetas})
        # put polarization coordinate first
        diff_cscat = diff_cscat.transpose(sc.Coord.POL, ...)

        diff_cscat.attrs["polarization"] = mie.UNPOLARIZED
        if absorbing:
            diff_cscat.attrs["kd"] = kd
        diff_cscat.attrs[sc.Attr.LENGTH_UNIT] = sc.LENGTH_UNIT

        return diff_cscat

    @property
    def number_density(self):
        return self.sphere_dist.number_density(self.volume_fraction)


class Detector:
    """Class to describe far-field detector used in single-scattering
    calculations.

    Attributes
    ----------
    theta_min, theta_max : structcol.Quantity [angle]
        Specifies the angular range over which to integrate the scattered
        signal. The angles are the scattering angles (polar angle, measured
        from the incident light direction) after the light exits into the
        medium. The model will correct for refraction at the interface to
        map this range of exit angles onto the range of scattering angles from
        the particles.
    phi_min, phi_max : structcol.Quantity [angle] (optional)
        Specifies the azimuthal angular range over which to integrate the
        scattered signal. The angles are the azimuthal angles (measured from
        the incident light direction) after the light exits into the medium.
        The model will correct for refraction at the interface to map this
        range of exit angles onto the range of scattering angles from the
        particles.

    """
    @sc.ureg.check(None, "[]", "[]", "[]", "[]")
    def __init__(self,
                 theta_min=sc.Quantity(np.pi/2, 'rad'),
                 theta_max=sc.Quantity(np.pi, 'rad'),
                 phi_min=sc.Quantity(0, 'rad'),
                 phi_max=sc.Quantity(2*np.pi, 'rad')):
        # store in radians and discard units
        self.theta_min = theta_min.to('rad').magnitude
        self.theta_max = theta_max.to('rad').magnitude
        self.phi_min = phi_min.to('rad').magnitude
        self.phi_max = phi_max.to('rad').magnitude


class HemisphericalReflectanceDetector(Detector):
    """A Detector that captures all light scattered into the reflection
    hemisphere.

    Attributes
    ----------
    None

    """
    def __init__(self):
        super().__init__(theta_min=sc.Quantity('90.0 deg'),
                         theta_max=sc.Quantity('180.0 deg'),
                         phi_min=sc.Quantity('0.0 deg'),
                         phi_max=sc.Quantity('360.0 deg'))


@sc.ureg.check(None, '[length]', None, None, '[]', None, '[]')
def reflection(model, wavelen,
               thickness=None,
               detector=HemisphericalReflectanceDetector(),
               incident_angle=sc.Quantity('0.0 deg'),
               num_angles=200,
               small_angle=sc.Quantity('1.0 deg')):
    """
    Calculate fraction of light reflected from an amorphous colloidal
    suspension (a "photonic glass").

    Parameters
    ----------
    model : `sc.Model` object
        Model to use for calculating differential scattering cross-section
    wavelen : array of structcol.Quantity [length]
        Wavelength of light in the medium (which is usually air or vacuum)
    thickness : structcol.Quantity [length] (optional)
        Thickness of system.  If unspecified, assumed to be infinite.
    detector : `sc.model.Detector` object (optional)
        Specifies the angles at which the reflectance is measured.  If
        unspecified, a hemispherical reflectance detector is used
    incident_angle : structcol.Quantity [angle] (optional)
        Incident angle, measured from the normal
    num_angles : integer
        Number of angles to use in evaluation of the cross-section, which is
        done by numerical integration (fixed quadrature). The default value
        (200) seems to do OK for 280-nm-diameter spheres, but could use more
        testing.
    small_angle : structcol.Quantity [dimensionless] (optional)
        Because of numerical instabilities, some structure factor calculations
        may return nan when evaluated at q=0. This doesn't matter when
        calculating the scattering cross section because sin(0) = 0, so the
        contribution of the differential scattering cross section at theta = 0
        to the total cross section is zero. However, errors or warnings may
        appear due to the nan calculation. To prevent such errors or warnings,
        set small_angle equal to some minimum angle at which to calculate the
        structure factor (and, by extension, the total cross-section). The
        default value is chosen to give good agreement with Mie theory for a
        single sphere, but it may not be reasonable for all calculations.

    Returns
    -------
    `xr.Dataset`: containing the following DataArrays, all as a function of
        input wavelengths and volume fractions for unpolarized light:
        - "reflectance": fraction of light reflected
        - "g": asymmetry parameter
        - "lstar": transport length
        - "cscat": integrated scattering cross-section
        - "cscat_transport": transport cross-section

    Notes
    -----
    Uses eqs. 5 and 6 from [1]_. If the system has absorption (either in the
    particle or the matrix), the model uses adapted versions of eqs. 5 and 6.
    The function uses an effective refractive index of the sample (computed
    with either the Bruggeman or the Maxwell-Garnett formulas) to calculate the
    scattering from individual spheres within the matrix. It also uses the
    effective refractive index to calculate the Fresnel coefficients at the
    boundary between the medium (referred to as "air" in the reference) and
    the sample.

    References
    ----------
    [1] Magkiriadou, S., Park, J.-G., Kim, Y.-S., and Manoharan, V. N. “Absence
    of Red Structural Color in Photonic Glasses, Bird Feathers, and Certain
    Beetles” Physical Review E 90, no. 6 (2014): 62302.
    doi:10.1103/PhysRevE.90.062302
    """
    wavelen = wavelen.to_preferred()
    n_sample = model.index_external(wavelen)
    n_medium = model.index_medium(wavelen)
    if isinstance(model, HardSpheres):
        n_particle = model.sphere.n(wavelen)
    elif isinstance(model, PolydisperseHardSpheres):
        n_particle = model.sphere_dist.spheres[0].n(wavelen)
    else:
        if hasattr(model, "particle"):
            if isinstance(model.particle, sc.Sphere):
                n_particle = model.particle.n(wavelen)
            if isinstance(model.particle, sc.SphereDistribution):
                n_particle = model.particle.spheres[0].n(wavelen)
        else:
            n_particle = None
    if thickness is not None:
        thickness = thickness.to_preferred().magnitude

    # calculate transmission and reflection coefficients at first interface
    # between medium and sample
    # (TODO: include correction for reflection off the back interface of the
    # sample)
    r_medium_sample, t_medium_sample = fresnel_coeffs(n_medium, n_sample,
                                                      incident_angle)

    theta_refr_min, theta_refr_max = detector.theta_min, detector.theta_max
    phi_min, phi_max = detector.phi_min, detector.phi_max
    small_angle = small_angle.to('rad').magnitude
    # Because the detector is in the medium, it captures only the scattered
    # light that is refracted into its angular range. Here we map the range of
    # angles captured by the detector (theta_refr_min, theta_refr_max) to a
    # range of scattering angles in the sample (theta_scat_min, theta_scat_max)
    # by accounting for refraction at the sample-medium interface.
    # (Snell's law: n_medium sin(theta_refr) = n_sample sin(alpha),
    # where alpha = pi - theta)
    # TODO: use n_sample.real or abs(n_sample)?
    sin_alpha_min = np.sin(np.pi-theta_refr_min) * n_medium / np.abs(n_sample)
    sin_alpha_max = np.sin(np.pi-theta_refr_max) * n_medium / np.abs(n_sample)
    # calculate the corresponding scattered angles, where they exist.  Note
    # that the following code also handles two special cases:
    #
    # 1. if sin_alpha_min >= 1, any backscattered light will exit the medium at
    # an angle larger than theta_min. Thus theta_scat_min is pi/2.
    #
    # 2. If sin_alpha_max >= 1, any backscattered light will exit the medium at
    # angles larger than theta_max (this can only happen if theta_max is less
    # than pi, i.e. dark-field detection, and n_medium>n_sample). In this case,
    # we set theta_scat_max = np.pi/2, and only fresnel reflection can
    # contribute to the signal.
    out_min = np.ones_like(sin_alpha_min) * np.pi/2
    asin_alpha_min = np.arcsin(sin_alpha_min, where = (sin_alpha_min <= 1),
                               out=out_min)
    out_max = np.ones_like(sin_alpha_max) * np.pi/2
    asin_alpha_max = np.arcsin(sin_alpha_max, where = (sin_alpha_max <= 1),
                               out=out_max)
    theta_scat_min = np.pi - asin_alpha_min
    theta_scat_max = np.pi - asin_alpha_max

    # integrate form_factor*structure_factor*transmission
    # coefficient*sin(theta) over angles to get sigma_detected (eq 5)
    #
    # first calculate angular range for each wavelength (and other dimensions)
    angles = np.linspace(theta_scat_min.to_numpy(),
                         theta_scat_max.to_numpy(),
                         num_angles, axis=-1)
    # the actual angles will vary with wavelength and other parameters, since
    # the index of refraction varies with such. Therefore the theta coordinate
    # varies too. pymie (which uses numpy) can handle a multidimensional theta,
    # but for xarray to convert properly to numpy, we need to specify theta as
    # an index in the coords.
    coords = theta_scat_min.coords.copy()
    coords[sc.Coord.THETAIDX] = range(angles.shape[-1])
    angles = xr.DataArray(angles, coords=coords)

    angles_tot = np.linspace(0.0 + small_angle, np.pi, num_angles)

    transmission = fresnel_coeffs(n_sample, n_medium, np.pi-angles).loc["t"]

    # calculate the differential cross section in the detected range of angles
    # and in the total angles. We calculate it at a distance = radius when
    # there is absorption in the system, neglecting the near fields. When there
    # isn't absorption, the distance does not enter the calculation.
    diff_cs_detected = model.differential_cross_section(wavelen, angles)
    diff_cs_total = model.differential_cross_section(wavelen, angles_tot)

    # integrate the differential cross sections to get the total cross section.
    # The detected cross section includes the Fresnel transmission coefficients
    # of each polarization channel at the entrance and exit interfaces
    integrand = diff_cs_detected * t_medium_sample * transmission
    cscat_detected = _integrate_intensity(integrand, phi_min=phi_min,
                                          phi_max=phi_max)
    cscat_total = _integrate_intensity(diff_cs_total)
    cosines = np.cos(diff_cs_total.coords[sc.Coord.THETA])
    asymmetry = _integrate_intensity(diff_cs_total * cosines)
    # calculate transport cscat
    transport_cscat = _integrate_intensity(diff_cs_total * (1-cosines))

    if (isinstance(model, PolydisperseHardSpheres) and
        len(model.sphere_dist.concentrations) > 1):
        # When the system is binary and absorbing, we integrate the
        # polydisperse differential cross section at the surface of each
        # component (meaning at a distance of each mean radius). Then we do
        # a number average the total cross sections.
        concentration = model.sphere_dist.concentrations
        conc = xr.DataArray(concentration,
                            coords = {sc.Coord.SPECIES:
                                      range(len(concentration))})
        cscat_detected = (cscat_detected * conc).sum(sc.Coord.SPECIES)
        cscat_total = (cscat_total * conc).sum(sc.Coord.SPECIES)
        # Similarly, we calculate the asymmetry parameter integrating at
        # the surface of each mean component of the binary mixture and then
        # average
        asymmetry = (asymmetry * conc).sum(sc.Coord.SPECIES)
        transport_cscat = (transport_cscat * conc).sum(sc.Coord.SPECIES)

    asymmetry_parameter = asymmetry/cscat_total

    # calculate the transport length. Requires number density, which must be
    # specified if using FormStructureModel
    try:
        rho = model.number_density.magnitude
    except ValueError:
        warnings.warn("Number density cannot be calculated for model. "
                      "Transport length will not be returned. ")
        rho = None
        transport_length = None
    else:
        # Calculate the transport length for unpolarized light (see eq. 5 of
        # Kaplan, Dinsmore, Yodh, Pine, PRE 50(6): 4827, 1994)
        # TODO is this cscat or cext_tot?
        transport_length = 1/(1.0-asymmetry_parameter)/rho/cscat_total

    # calculate the absorption cross section. Requires particle index or number
    # density, which must be specified if using FormStructureModel
    if np.any(np.abs(n_sample.imag) > 0.0) and rho is not None:
        # The absorption coefficient can be calculated from the imaginary
        # component of the sample's refractive index
        # (below, we ensure proper broadcasting against other dims in n_sample,
        # such as volume_fraction)
        wavelen_da = xr.DataArray(wavelen.magnitude,
                                  coords={sc.Coord.WAVELEN: wavelen.magnitude})
        mu_abs = 4 * np.pi * n_sample.imag / wavelen_da
        cabs_total = mu_abs / rho
    elif (isinstance(model, HardSphereMixture)
          and np.all(np.abs(n_sample.imag) == 0.0)):
        # The effective index of a mixture is calculated from the indices of
        # all of its species, so it is real only if no species absorbs
        cabs_total = 0
    elif np.all(np.abs(n_sample.imag) == 0.0) and n_particle is not None:
        if isinstance(model, HardSpheres):
            x = sc.size_parameter(n_sample, model.sphere.radius_q)
        else:
            x = sc.size_parameter(n_sample, model.lengthscale)
        m = sc.index.ratio(n_particle, n_sample)
        cross_sections = mie.calc_cross_sections(m.to_numpy(), x.to_numpy())
        k = sc.wavevector(n_sample)
        cabs_total = cross_sections[2] / np.abs(k)**2
    else:
        warnings.warn("Absorption cross-section cannot be calculated for "
                      "model.")
        cabs_total = 0

    cext_total = cscat_total + cabs_total

    # now eq. 6 for the total reflection
    if thickness is None:
        # assume semi-infinite sample
        factor = 1.0
    elif rho is not None:
        # use Beer-Lambert law to account for attenuation
        factor = ((1.0 - np.exp(-rho * cext_total * thickness))
                  * cscat_total/cext_total)
    else:
        # Assume infinite thickness
        warnings.warn("Number density cannot be calculated for model. "
                      "Assuming infinite thickness")
        factor = 1.0

    reflectance = (cscat_detected/cext_total) * factor

    # if the detector captures specular reflections, include them in the
    # reflectance. For unpolarized light, half the incident intensity is in
    # each polarization channel
    specular_angle = np.pi - incident_angle
    if theta_refr_min < specular_angle <= theta_refr_max:
        reflectance = reflectance + r_medium_sample.sum(sc.Coord.POL) / 2

    model_output = xr.Dataset({"reflectance": reflectance,
                               "g": asymmetry_parameter,
                               "lstar": transport_length,
                               "cscat": cscat_total,
                               "cscat_transport": transport_cscat})

    return model_output


def absorption_cross_section(form_type, m, diameters, n_matrix, x,
                             wavelen, n_particle, concentration=None,
                             pdi=None):         # pragma: no cover
    """
    Calculate the absorption cross section.
    Note: this function is currently NOT used anywhere in this package.

    Parameters
    ----------
    form_type: str or None
        type of particle geometry to calculate the form factor. Can be 'sphere'
        or None.
    m: float
        complex particle relative refractive index, n_particle/n_sample
    diameters: ndarray(structcol.Quantity [length])
        Only for polydisperse systems. Mean diameters of each species of
        particles (can be one for a monospecies or two for bispecies).
    n_matrix : float (structcol.Quantity [dimensionless])
        Refractive index of the matrix (will be the index of the sample when
        running the model).
    x: float
        size parameter
    wavelen : float (structcol.Quantity [length])
        Wavelength of light in vacuum.
    n_particle: float (structcol.Quantity [dimensionless])
        Refractive index of the scatterer.
    concentration : 2-element array (structcol.Quantity [dimensionless])
        'Number' concentration of each scatterer if the system is binary. For
        ex, a system composed of 90 A particles and 10 B particles would have
        c = [0.9, 0.1]. For polydisperse monospecies systems, specify the
        concentration as [1.0, 0.0].
    pdi : 2-element array (structcol.Quantity [dimensionless])
        Polydispersity index of each scatterer if the system is polydisperse.
        For polydisperse monospecies systems, specify the pdi as a 2-element
        array with repeating values (for example, [0.01, 0.01]).

    Returns
    -------
    float (2-tuple):
        absorption cross section.
    """

    if np.abs(n_matrix.imag) == 0.:
        cabs_total = sc.Quantity(0.0, 'um^2')

    if form_type == 'polydisperse':
        if concentration is None or pdi is None:
            raise ValueError('must specify concentration and pdi '
                             'for absorbing polydisperse systems')
        if len(np.atleast_1d(m)) > 1:
            raise ValueError('cannot handle polydispersity in '
                             'core-shell particles')

        # if the pdi is zero, assume it's very small (we get the same results)
        # because otherwise we get a divide by zero error
        pdi = sc.Quantity(np.atleast_1d(pdi).astype(float), pdi.units)
        np.atleast_1d(pdi)[np.atleast_1d(pdi) < 1e-5] = 1e-5

        # t is a measure of the width of the Schulz distribution, and
        # pdi is the polydispersity index
        t = np.abs(1/(pdi**2)) - 1

        # define the range of diameters of the size distribution
        three_std_dev = 3*diameters/np.sqrt(t+1)
        min_diameter = diameters - three_std_dev
        min_diameter[min_diameter.magnitude < 0] = sc.Quantity(0.0,
                                                               diameters.units)
        max_diameter = diameters + three_std_dev

        cabs_poly = np.empty(len(np.atleast_1d(diameters)))

        # for each mean diameter, calculate the Schulz distribution and
        # the size parameter x_poly
        for d in np.arange(len(np.atleast_1d(diameters))):
            # the diameter range is the range between the min diameter and
            # the max diameter of the Schulz distribution
            diameter_range = np.linspace(np.atleast_1d(min_diameter)[d],
                                         np.atleast_1d(max_diameter)[d], 50)
            distr = size_distribution(diameter_range,
                                      np.atleast_1d(diameters)[d],
                                      np.atleast_1d(t)[d])
            x_poly = sc.size_parameter(n_matrix,
                                       sc.Quantity(diameter_range/2,
                                                   diameters.units))

            # for polydisperse mu_abs calculation
            x_scat = sc.size_parameter(n_particle, diameters[d]/2)

            cabs_magn = np.empty(len(diameter_range))

            # for each diameter in the distribution, calculate the detected
            # and the total form factors for absorbing systems
            for s in np.arange(len(diameter_range)):
                # if the system has absorption, use the absorption formula from
                # Mie for polydisperse mu_abs calculation
                nstop = mie._nstop(np.array(x_poly[s]).max())
                coeffs = mie._scatcoeffs(m, x_poly[s], nstop)
                internal_coeffs = mie._internal_coeffs(m, x_poly[s], nstop)

                cabs = mie._cross_sections_complex_medium_fu(coeffs[0],
                                                coeffs[1],
                                                internal_coeffs[0],
                                                internal_coeffs[1],
                                                sc.Quantity(diameter_range[s]/2,
                                                            diameters.units),
                                                n_particle,
                                                n_matrix, x_scat,
                                                x_poly[s],
                                                wavelen)[1]
                cabs_magn[s] = cabs.magnitude
            # integrate and multiply the mu_abs by the concentrations to get
            # the polydisperse mu_abs
            cabs_poly[d] = (trapezoid(cabs_magn*distr, x=diameter_range)
                            * np.atleast_1d(concentration)[d])
        cabs_total = sc.Quantity(np.sum(cabs_poly), cabs.units)

    if form_type is None:
        cabs_total = sc.Quantity(0.0, 'um^2')

    if form_type == 'sphere':
        radius = diameters[0]/2
        # calculate total absorption cross section
        nstop = mie._nstop(np.array(x).max())
        # if the index ratio m is an array with more than 1 element, it's a
        # multilayer particle
        if len(np.atleast_1d(m)) > 1:
            coeffs = mie._scatcoeffs_multi(m, x)
            cabs_total = mie._cross_sections_complex_medium_sudiarta(coeffs[0],
                                                                     coeffs[1],
                                                                     x,
                                                                     radius)[1]
            if cabs_total.magnitude < 0.0:
                cabs_total = 0.0 * cabs_total.units
        else:
            coeffs = mie._scatcoeffs(m, x, nstop)
            internal_coeffs = mie._internal_coeffs(m, x, nstop)
            x_scat = sc.size_parameter(n_particle, radius)

            cabs_total = mie._cross_sections_complex_medium_fu(
                                                        coeffs[0], coeffs[1],
                                                        internal_coeffs[0],
                                                        internal_coeffs[1],
                                                        radius, n_particle,
                                                        n_matrix, x_scat,
                                                        x, wavelen)[1]
    return(cabs_total)


def size_distribution(diameter_range, mean, t):
    """
    Calculate the Schulz distribution for polydisperse systems. When the
    polydispersity is small, the Schulz distribution tends to a Gaussian.

    Parameters
    ----------
    diameter_range: array
        Range of diameters of the distribution.
    mean: 1-element array
        Mean diameter of the distribution.
    t: 1-element array
        'Width' of the distribution. t = (1 - p**2) / p**2, where p is the
        polydispersity index.

    Returns
    -------
    Schulz distribution.

    """
    if isinstance(diameter_range, sc.Quantity):
        diameter_range = diameter_range.magnitude
    if isinstance(diameter_range, sc.Quantity):
        diameter_range = diameter_range.magnitude
    if isinstance(mean, sc.Quantity):
        mean = mean.magnitude
    if isinstance(t, sc.Quantity):
        t = t.magnitude
    if isinstance(t, sc.Quantity):
        t = t.magnitude

    if t <= 100:
        schulz = (((t+1)/mean)**(t+1) * diameter_range**t / factorial(t)
                  * np.exp(-diameter_range/mean*(t+1)))
        norm = trapezoid(schulz, x=diameter_range)
        distr = schulz / norm
    else:
        std_dev = diameter_range / np.sqrt(t+1)
        distr = (np.exp(-(diameter_range - mean)**2 / (2 * std_dev**2))
                 / np.sqrt(2*np.pi*std_dev**2))
        norm = trapezoid(distr, x=diameter_range)
        distr = distr/norm
    return(distr)


def fresnel_coeffs(n1, n2, incident_angle):
    """
    Calculates Fresnel coefficients for the reflected and transmitted intensity
    of parallel (p) and perpendicular (s) polarized light incident on a
    boundary between two dielectric, nonmagnetic materials.

    Parameters
    ----------
    n1 : `xr.DataArray`
        refractive index of the first medium along the direction of
        propagation, as calculated by an `sc.Index` object. Wavelengths are
        given in the coordinates.
    n2: `xr.DataArray`
        as with n1, but for the second medium along the direction of
        propagation
    incident_angle: array-like
        incident angle, measured from the normal. If anything other than an
        `sc.Quantity` object is passed, the values are assumed to be in
        radians. Note that, depending on the geometry, the incident angle may
        or may not be equal to the scattering angle.

    Returns
    -------
    `xr.DataArray` :
        Reflection and transmission coefficients for the intensity, as a
        function of polarization (parallel (p) or perpendicular (s)),
        wavelength, and incident angle

    """
    theta = incident_angle
    if isinstance(incident_angle, sc.Quantity):
        incident_angle = incident_angle.to("rad").magnitude
    if not isinstance(incident_angle, xr.DataArray):
        theta = xr.DataArray(incident_angle, coords={sc.Coord.INCIDENT:
                                                     incident_angle})
    if np.any(theta > np.pi/2.0):
        raise ValueError("Unphysical angle of incidence.  Angle must be "
                         "less than or equal to 90 degrees with respect to "
                         "the normal.")

    # see, e.g., http://www.ece.rutgers.edu/~orfanidi/ewa/ch07.pdf
    # equations 7.4.2 for fresnel coefficients in terms of the incident
    # angle only
    # take the absolute value inside the square root because sometimes
    # this value is very close to 0 and negative due to numerical precision
    root = np.sqrt(np.abs(n2**2 - (n1 * np.sin(theta))**2))
    costheta = np.cos(theta)
    r_par = (np.abs((n1*root - n2**2 * costheta)/ \
                    (n1*root + n2**2 * costheta)))**2
    r_perp = (np.abs((n1*costheta - root) / \
                     (n1*costheta + root)))**2

    # construct DataArray
    r = xr.concat([r_par, r_perp], dim=sc.Coord.POL)
    r.coords[sc.Coord.POL] = ["par", "perp"]

    # handle case of total internal reflection
    ms = (n2/n1)
    if np.any(ms.real < 1):
        # theta < arcsin(n2/n1) is condition for no TIR. We keep the values
        # where this condition holds, and replace with 1 for TIR angles
        r = r.where(theta < np.arcsin(ms), 1)

    # assemble both r and t=1-r into a DataArray
    coeffs = xr.concat([r, 1-r], dim=sc.Coord.FRESNEL)
    coeffs.coords[sc.Coord.FRESNEL] = ["r", "t"]

    return coeffs


def _integrate_intensity(diff_cscat, phi_min=0, phi_max=2*np.pi):
    """xarray wrapper around mie.integrate_intensity(). Returns the cross
    section, integrated over both polarization channels.

    """
    kd = diff_cscat.attrs.get("kd")
    if kd is None:
        kd = 1
    polarization = diff_cscat.attrs.get("polarization", mie.UNPOLARIZED)
    thetas = diff_cscat.coords[sc.Coord.THETA]
    dscat_input_dims = [sc.Coord.THETAIDX]
    if sc.Coord.PHI in diff_cscat.coords:
        phis = diff_cscat.coords[sc.Coord.PHI].to_numpy()
        dscat_input_dims.append(sc.Coord.PHIIDX)
    else:
        phis = None
    dscat_input_dims.append(sc.Coord.POL)

    kwargs = {"polarization": polarization, "phis": phis,
              "phi_min": phi_min, "phi_max": phi_max}
    sigmas = xr.apply_ufunc(mie.integrate_intensity,
                            diff_cscat.sel({sc.Coord.POL: ["par", "perp"]}),
                            thetas, kd,
                            kwargs=kwargs,
                            input_core_dims=[dscat_input_dims,
                                             [sc.Coord.THETAIDX], []])

    return sigmas


def _amplitude_scattering_matrix(m, x, thetas):
    """xarray wrapper around mie.amplitude_scattering_matrix(). Returns the
    diagonal elements of the amplitude scattering matrix, S2 and S1, along a
    polarization dimension, as the "par" and "perp" channels.

    """
    S1, S2 = xr.apply_ufunc(mie.amplitude_scattering_matrix, m, x, thetas,
                            input_core_dims=[[sc.Coord.MAT], [sc.Coord.MAT],
                                             [sc.Coord.THETAIDX]],
                            output_core_dims=[[sc.Coord.THETAIDX],
                                              [sc.Coord.THETAIDX]])
    amplitudes = xr.concat([S2, S1], dim=sc.Coord.POL)

    return amplitudes.assign_coords({sc.Coord.POL: ["par", "perp"]})
