# Copyright 2016, Vinothan N. Manoharan, Victoria Hwang, Sofia Magkiriadou,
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
Tests for the Particle class and subclasses (in structcol/particle.py)

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

import numpy as np
from numpy.testing import assert_equal, assert_allclose
from scipy.special import roots_genlaguerre
import pytest
import structcol as sc
from pymie import mie
import xarray as xr
from pint.errors import DimensionalityError

class TestParticle():
    """Tests for the Particle class and derived classes
    """
    wavelen = sc.Quantity(np.linspace(400, 800, 100), 'nm')
    def test_particle_construction(self):
        index = 1.445
        size = sc.Quantity(150, 'nm')

        # particle construction without units or with wrong units should fail
        with pytest.raises(DimensionalityError):
            my_particle = sc.Particle(sc.ConstantIndex(index),
                                                0.15)
        with pytest.raises(DimensionalityError):
            my_particle = sc.Particle(sc.ConstantIndex(index),
                                                sc.Quantity(0.15, 'kg'))

        my_particle = sc.Particle(sc.ConstantIndex(index), size)
        # make sure index is stored and calculated correctly
        n = my_particle.n(self.wavelen)
        assert_equal(n, np.ones_like(self.wavelen)*index)
        # check stored units
        assert n.attrs[sc.Attr.LENGTH_UNIT] == size.to_preferred().units

        # make sure size is stored as DataArray with the correct dimensions and
        # units
        assert isinstance(my_particle.size, xr.DataArray)
        assert my_particle.size.shape == ()
        assert (my_particle.size.attrs[sc.Attr.LENGTH_UNIT]
                == size.to_preferred().units)

        # make sure reported units of size are correct
        assert_equal(size.to_preferred().magnitude, my_particle.size_q.magnitude)

    def test_sphere_construction(self):
        radius = sc.Quantity(150, 'nm')

        # test that both index and radius must be specified:
        # A missing argument raises TypeError in pint >= 0.26 (KeyError in
        # earlier versions, from pint's argument checking)
        with pytest.raises((KeyError, TypeError)):
            my_sphere = sc.Sphere(sc.index.polystyrene)
        with pytest.raises(DimensionalityError):
            my_sphere = sc.Sphere(sc.index.polystyrene, 0.15)

        my_sphere = sc.Sphere(sc.index.polystyrene, radius)

        # test that index works as expected
        n = my_sphere.n(self.wavelen)
        xr.testing.assert_equal(n, sc.index.polystyrene(self.wavelen))
        assert n.attrs[sc.Attr.LENGTH_UNIT] == radius.to_preferred().units

        # make sure diameter is correct
        assert_equal(radius.to_preferred().magnitude * 2,
                     my_sphere.diameter_q.magnitude)
        assert_equal(radius.to_preferred().magnitude,
                     my_sphere.radius_q.magnitude)
        assert_equal(radius.to_preferred().magnitude * 2,
                     my_sphere.diameter.to_numpy())
        assert_equal(radius.to_preferred().magnitude,
                     my_sphere.radius.to_numpy())

        # check that the particle is not marked as layered either in object or
        # in size array
        assert not my_sphere.layered
        assert sc.Coord.LAYER not in my_sphere.radius

        # test outer diameter and radius
        assert my_sphere.outer_diameter == 2*radius.to_preferred().magnitude
        assert my_sphere.outer_radius == radius.to_preferred().magnitude
        assert my_sphere.current_units == radius.to_preferred().units
        assert my_sphere.outer_radius_q == radius.to_preferred()
        assert isinstance(my_sphere.outer_radius_q, sc.Quantity)

    def test_core_shell_single_wavelength(self):
        index = [sc.index.vacuum, sc.index.polystyrene]
        radii = sc.Quantity([0.15, 0.16], 'um')

        my_core_shell = sc.Sphere(index, radii)
        assert my_core_shell.layered
        assert len(my_core_shell.radius.coords[sc.Coord.LAYER]) == 2

        # test that index works as expected
        wavelen = sc.Quantity(400, 'nm')
        n = my_core_shell.n(wavelen)
        xr.testing.assert_equal(n.sel({sc.Coord.LAYER: 0}, drop=True),
                                sc.index.vacuum(wavelen))

    def test_layered_sphere(self):
        index = [sc.index.vacuum, sc.index.polystyrene, sc.index.water]
        radii = sc.Quantity([0.15, 0.16, 0.18], 'um')
        radii_wrong_order = sc.Quantity([0.15, 0.17, 0.14], 'um')
        radii_too_many = sc.Quantity([0.15, 0.16, 0.17, 0.18], 'um')
        radii_too_few = sc.Quantity(0.15, 'um')

        with pytest.raises(ValueError):
            my_layered_sphere = sc.Sphere(index, radii_wrong_order)
        with pytest.raises(ValueError):
            my_layered_sphere = sc.Sphere(index, radii_too_many)
        with pytest.raises(ValueError):
            my_layered_sphere = sc.Sphere(index, radii_too_few)

        my_layered_sphere = sc.Sphere(index, radii)
        assert_equal(radii.to_preferred().magnitude, my_layered_sphere.size)
        assert_equal((radii.to_preferred() * 2).magnitude,
                     my_layered_sphere.diameter_q.magnitude)
        assert_equal((radii.to_preferred() * 2).units,
                     my_layered_sphere.diameter_q.units)
        assert my_layered_sphere.layered

        # test that index works as expected
        n = my_layered_sphere.n(self.wavelen)
        xr.testing.assert_equal(n.sel({sc.Coord.LAYER: 0}, drop=True),
                                sc.index.vacuum(self.wavelen))
        xr.testing.assert_equal(n.sel({sc.Coord.LAYER: 1}, drop=True),
                                sc.index.polystyrene(self.wavelen))
        xr.testing.assert_equal(n.sel({sc.Coord.LAYER: 2}, drop=True),
                                sc.index.water(self.wavelen))
        assert n.attrs[sc.Attr.LENGTH_UNIT] == radii.to_preferred().units

        # test number of layers
        assert my_layered_sphere.layers == len(radii)
        # test that size array has the proper number of layers too
        num_layers = len(my_layered_sphere.radius.coords[sc.Coord.LAYER])
        assert num_layers == len(radii)

        # test outer diameter and radius
        assert (my_layered_sphere.outer_diameter ==
                2*radii[-1].to_preferred().magnitude)
        assert (my_layered_sphere.outer_radius ==
                radii[-1].to_preferred().magnitude)
        assert my_layered_sphere.outer_radius_q == radii[-1].to_preferred()
        assert isinstance(my_layered_sphere.outer_radius_q, sc.Quantity)
        assert my_layered_sphere.current_units == radii.to_preferred().units

    def test_volume_fraction(self):
        """test that calculations of volume fraction for each layer work

        """
        index = [sc.index.vacuum, sc.index.polystyrene, sc.index.fused_silica,
                 sc.index.water]
        # can do the calculation by hand for the following radii
        radii = sc.Quantity([0.1, 0.2, 0.3, 1.0], 'um')
        my_layered_sphere = sc.Sphere(index, radii)
        vf = my_layered_sphere.volume_fraction()
        vf_expected = xr.DataArray([0.1**3, 0.2**3 - 0.1**3, 0.3**3 - 0.2**3,
                                    1 - 0.3**3],
                                   coords = {sc.Coord.MAT : range(4)})
        xr.testing.assert_equal(vf, vf_expected)

        # try with total volume fraction specified
        vf = my_layered_sphere.volume_fraction(total_volume_fraction=1)
        vf_expected = xr.DataArray([0.1**3, 0.2**3 - 0.1**3, 0.3**3 - 0.2**3,
                                    1 - 0.3**3, 0],
                                   coords = {sc.Coord.MAT : range(5)})
        # drop the volume fraction dim, which has shape 1
        xr.testing.assert_equal(vf.squeeze(drop=True), vf_expected)

        # try with a different value of total volume fraction
        vf = my_layered_sphere.volume_fraction(total_volume_fraction=0.5)
        vf_expected = vf_expected * 0.5
        vf_expected[-1] = 1-0.5
        xr.testing.assert_equal(vf.squeeze(drop=True), vf_expected)

        # test with a nonlayered sphere
        radius = sc.Quantity(150, 'nm')
        sphere = sc.Sphere(sc.index.polystyrene, radius)

        vf = sphere.volume_fraction()
        vf_expected = xr.DataArray([1.0], coords={sc.Coord.MAT: range(1)})
        xr.testing.assert_equal(vf.squeeze(drop=True),
                                vf_expected.squeeze(drop=True))

        phi = 0.3256687
        vf = sphere.volume_fraction(total_volume_fraction=phi)
        vf_expected = xr.DataArray([phi, 1-phi],
                                   coords={sc.Coord.MAT: range(2)})
        xr.testing.assert_equal(vf.squeeze(drop=True), vf_expected)

        # should not work with a generic Particle
        particle = sc.Particle(sc.index.polystyrene, radius)
        with pytest.raises(NotImplementedError):
            particle.volume_fraction()

        # test vectorization over total volume fraction for both sphere and
        # layered sphere
        volume_fractions = np.array([0.1, 0.25, 0.3, 0.5, 0.9, 1])
        for particle in [sphere, my_layered_sphere]:
            vf = particle.volume_fraction(volume_fractions)
            assert vf.sizes[sc.Coord.MAT] == particle.layers+1
            assert vf.sizes[sc.Coord.VOLFRAC] == volume_fractions.shape[0]

    def test_index_list(self):
        """test that index_list method reports correct results

        """
        # test for multilayer sphere
        indexes = [sc.index.vacuum, sc.index.polystyrene,
                   sc.index.fused_silica, sc.index.water]
        radii = sc.Quantity([0.1, 0.2, 0.3, 1.0], 'um')
        my_layered_sphere = sc.Sphere(indexes, radii)
        index_list = my_layered_sphere.index_list()
        assert index_list == indexes
        assert isinstance(index_list, list)

        # multilayer sphere, method used with matrix index specified
        index_matrix = sc.index.vacuum
        index_list = my_layered_sphere.index_list(index_matrix)
        assert index_list == list(indexes) + [index_matrix]
        # make sure that lists/arrays are not nested
        for index in index_list:
            assert isinstance(index, sc.Index)

        # should work also for a generic particle
        my_particle = sc.Particle(indexes, radii)
        index_list = my_particle.index_list(index_matrix)
        assert index_list == list(indexes) + [index_matrix]

        # test with a nonlayered sphere
        radius = sc.Quantity(150, 'nm')
        sphere = sc.Sphere(sc.index.polystyrene, radius)
        index_list = sphere.index_list(index_matrix)
        assert index_list == [sc.index.polystyrene, index_matrix]

    def test_form_factor(self):
        """Test that we get the same results from calling the
        Sphere.form_factor() method as we do from calling pymie directly.

        """
        # The pymie/tests/test_mie.py::test_form_factor test checks that the
        # Mie calculation gives the correct results for these parameters. Here
        # we just check to see if we get the same results as pymie
        wavelen = sc.Quantity("658.0 nm")
        radius = sc.Quantity("0.85 um")
        index_matrix = sc.ConstantIndex(1.00)
        n_matrix = index_matrix(wavelen)
        index_particle = sc.ConstantIndex(1.59 + 1e-4 * 1.0j)
        sphere = sc.Sphere(index_particle, radius)
        angles = sc.Quantity(np.linspace(0, 180., 19),
                             "deg").to("rad").magnitude

        wavelength, thetas, _ = sc._parse_input_coords(wavelen, angles)
        ff = sphere.form_factor(wavelength, thetas, index_matrix)

        m = sc.index.ratio(sphere.n(wavelen), index_matrix(wavelen)).to_numpy()
        x = sc.size_parameter(index_matrix(wavelen), radius).to_numpy()
        iparperp_mie = mie.calc_ang_scat(m, x, angles)

        assert_equal(ff.loc["par"].to_numpy(), iparperp_mie[..., 0])
        assert_equal(ff.loc["perp"].to_numpy(), iparperp_mie[..., 1])

        # test calculations for gold, which has a high imaginary refractive
        # index.  Again, pymie/tests/test_mie.py::test_absorbing_materials()
        # checks that the Mie calculation gives the correct results for these
        # parameters. Here we just check to see if we get the same results as
        # pymie
        wavelen = sc.Quantity("658.0 nm")
        x = np.array([[10.0]])
        radius = x/(2*np.pi/wavelen)
        index_matrix = sc.ConstantIndex(1.00)
        gold_index = sc.ConstantIndex(0.1425812 + 3.6813284 * 1.0j)
        sphere = sc.Sphere(gold_index, radius)
        angles = sc.Quantity(np.linspace(0, 90., 10),
                             "deg").to("rad").magnitude

        wavelength, thetas, _ = sc._parse_input_coords(wavelen, angles)
        ff = sphere.form_factor(wavelength, thetas, index_matrix)

        m = sc.index.ratio(sphere.n(wavelen), index_matrix(wavelen)).to_numpy()
        iparperp_mie = mie.calc_ang_scat(m, x, angles)

        assert_equal(ff.loc["par"].to_numpy(), iparperp_mie[..., 0])
        assert_equal(ff.loc["perp"].to_numpy(), iparperp_mie[..., 1])

        # Test absorbing matrix.
        # Although Sphere.form_factor() calls the same function
        # (calc_ang_scat) used here, the results may not be equal if
        # units are converted in different ways. So to test for equality, we
        # first convert radius and distance to preferred units.
        radius = sc.Quantity("120.0 nm").to_preferred()
        sphere = sc.Sphere(sc.ConstantIndex(1.5+0.001j), radius)
        distance = radius
        index_matrix = sc.ConstantIndex(1.0+0.001j)
        angles = sc.Quantity(np.linspace(0, 90., 10),
                             "deg").to("rad").magnitude

        m = sc.index.ratio(sphere.n(wavelen), index_matrix(wavelen)).to_numpy()
        x = sc.size_parameter(index_matrix(wavelen), radius).to_numpy()
        k = 2 * np.pi * index_matrix(wavelen).to_numpy() / wavelen
        k = k.to_preferred()
        kd = (k*distance).to("").magnitude

        wavelength, thetas, _ = sc._parse_input_coords(wavelen, angles)
        ff = sphere.form_factor(wavelength, thetas, index_matrix)

        # check shape (should include size-1 dimension for wavelength)
        assert ff.shape == (2, 1, len(angles))

        iparperp_mie = mie.calc_ang_scat(m, x, angles, kd)

        assert_equal(ff.loc["par"].to_numpy(), iparperp_mie[..., 0])
        assert_equal(ff.loc["perp"].to_numpy(), iparperp_mie[..., 1])

        # test layered particle
        index = [sc.index.vacuum, sc.index.polystyrene, sc.index.pmma]
        wavelen = sc.Quantity("658.0 nm").to_preferred()
        radii = sc.Quantity([0.10, 0.16, 0.25], "um").to_preferred()
        sphere = sc.Sphere(index, radii)
        angles = sc.Quantity(np.linspace(0, 180., 19),
                             "deg").to("rad").magnitude
        index_matrix = sc.index.water

        wavelength, thetas, _ = sc._parse_input_coords(wavelen, angles)
        ff = sphere.form_factor(wavelength, thetas, index_matrix)

        m = sc.index.ratio(sphere.n(wavelen), index_matrix(wavelen)).to_numpy()
        x = sc.size_parameter(index_matrix(wavelen), radii).to_numpy()
        iparperp_mie = mie.calc_ang_scat(m, x, angles)

        assert_equal(ff.loc["par"].to_numpy(), iparperp_mie[..., 0])
        assert_equal(ff.loc["perp"].to_numpy(), iparperp_mie[..., 1])

    def test_vectorized_form_factor(self):
        # test that we can calculate the form factor for several wavelengths
        # simultaneously.
        num_wavelengths = 10
        num_angles = 19
        wavelen = sc.Quantity(np.linspace(400, 800, num_wavelengths), "nm")
        sphere = sc.Sphere(sc.index.polystyrene,
                                 sc.Quantity("0.125 um"))
        index_matrix = sc.index.water
        angles = sc.Quantity(np.linspace(0, 180., num_angles),
                             "deg").to("rad").magnitude

        wavelength, thetas, _ = sc._parse_input_coords(wavelen, angles)
        form_sphere = sphere.form_factor(wavelength, thetas, index_matrix)

        # make sure shape is correct
        assert form_sphere.shape == (2, num_wavelengths, num_angles)

        ff_loop = []
        # test that we get same values from a loop
        for i in range(num_wavelengths):
            wavelength, thetas, _ = sc._parse_input_coords(wavelen[i], angles)
            ff = sphere.form_factor(wavelength, thetas, index_matrix)
            # have to convert the scalar wavelength dimension to a list so
            # xr.concat will work and put the dimensions in the right order
            wavelen_coord = np.atleast_1d(ff.coords[sc.Coord.WAVELEN])
            ff.coords[sc.Coord.WAVELEN] = wavelen_coord
            ff_loop.append(ff)
        ff_loop = xr.concat(ff_loop, dim=sc.Coord.WAVELEN)

        xr.testing.assert_equal(form_sphere, ff_loop)

class TestSphereDistribution():
    """Tests for the SphereDistribution class.
    """
    wavelen = sc.Quantity(400, 'nm')
    angles = sc.Quantity(np.linspace(0, 180., 19), 'deg').to("rad").magnitude

    def test_spheredistribution_construction(self):
        radius = sc.Quantity(130, 'nm')
        concentration = 1.0
        pdi = 0.15

        # test construction with monospecies
        sphere1 = sc.Sphere(sc.index.polystyrene, radius)
        dist = sc.SphereDistribution(sphere1, concentration, pdi)

        with pytest.raises(ValueError, match=r"Concentrations must"):
            dist = sc.SphereDistribution(sphere1, 0.5, pdi)
        dist = sc.SphereDistribution(sphere1, 1.0, pdi)
        assert not dist.has_layered
        assert dist.outer_radii == sphere1.radius

        # test construction with layered sphere
        index = [sc.index.vacuum, sc.index.polystyrene]
        radii = sc.Quantity([0.15, 0.16], 'um')

        sphere2 = sc.Sphere(index, radii)
        dist = sc.SphereDistribution(sphere2, concentration, pdi)
        assert dist.has_layered
        outer_radii = xr.DataArray(radii[-1].to_preferred().magnitude)
        xr.testing.assert_equal(dist.outer_radii, outer_radii)

        # test construction with two spheres, one layered
        concentrations = [0.1, 0.5]
        pdi = [0.15, 0]
        with pytest.raises(ValueError, match=r"Concentrations must"):
            dist = sc.SphereDistribution([sphere1, sphere2],
                                                  concentrations, pdi)
        concentrations = [0.5, 0.5]
        dist = sc.SphereDistribution([sphere1, sphere2],
                                              concentrations, pdi)
        assert dist.has_layered

        dist_diameters_expected = [2*radius.to_preferred().magnitude,
                                   2*radii[-1].to_preferred().magnitude]
        assert_equal(dist.diameters, dist_diameters_expected)
        assert_equal(dist.concentrations, concentrations)
        outer_radii = xr.DataArray(np.array(dist_diameters_expected)/2,
                                   coords={sc.Coord.SPECIES: np.arange(2)})
        xr.testing.assert_equal(dist.outer_radii, outer_radii)

        # zero polydispersity for species 2 should be stored as given
        assert_equal(dist.pdi, pdi)

        # polydispersities must be nonnegative
        with pytest.raises(ValueError, match=r"nonnegative"):
            dist = sc.SphereDistribution([sphere1, sphere2],
                                         concentrations, [0.15, -0.1])

        # more species than concentrations or polydispersities
        with pytest.raises(ValueError, match=r"one concentration and one"):
            dist = sc.SphereDistribution([sphere1, sphere2, sphere1],
                                         concentrations, pdi)

    def test_spheredistribution_multispecies(self):
        """Tests that construction with more than two species works, including
        when there are species with zero concentration.

        """
        spheres = [sc.Sphere(sc.index.polystyrene, sc.Quantity(r, "nm"))
                   for r in [50, 100, 150]]

        # three species, with concentrations that sum to 1 only to within
        # roundoff (0.7 + 0.2 + 0.1 = 0.9999999999999999)
        dist = sc.SphereDistribution(spheres, [0.7, 0.2, 0.1],
                                     [0.1, 0.2, 0.3])
        assert dist.num_species == 3
        assert_equal(dist.concentrations, [0.7, 0.2, 0.1])
        assert_equal(dist.pdi, [0.1, 0.2, 0.3])

        # a species with zero concentration is kept, and contributes nothing
        # (here, to the number density)
        dist = sc.SphereDistribution(spheres, [0.6, 0.0, 0.4],
                                     [0.1, 0.2, 0.3])
        assert dist.num_species == 3
        assert_equal(dist.concentrations, [0.6, 0.0, 0.4])
        dist_without = sc.SphereDistribution([spheres[0], spheres[2]],
                                             [0.6, 0.4], [0.1, 0.3])
        assert_allclose(dist.number_density(0.5).to("um^(-3)").magnitude,
                        dist_without.number_density(0.5)
                        .to("um^(-3)").magnitude, rtol=1e-14)

        # there must be one concentration and one polydispersity per sphere
        with pytest.raises(ValueError, match=r"one concentration and one"):
            sc.SphereDistribution(spheres[0], [1.0, 0.0], 0.1)
        with pytest.raises(ValueError, match=r"one concentration and one"):
            sc.SphereDistribution(spheres[0], 1.0, [0.1, 0.1])

    def test_spheredistribution_volume_fraction(self):
        """Tests that volume fractions of the species are proportional to the
        number fraction of each species times its mean cubed diameter.

        """
        sphere_small = sc.Sphere(sc.index.polystyrene, sc.Quantity(50, "nm"))
        sphere_large = sc.Sphere(sc.index.fused_silica,
                                 sc.Quantity(100, "nm"))

        # equal numbers of monodisperse spheres whose diameters differ by a
        # factor of 2 have volumes in the ratio 1:8. The tolerances in this
        # test allow for roundoff in a few arithmetic operations
        dist = sc.SphereDistribution([sphere_small, sphere_large], [0.5, 0.5],
                                     [0, 0])
        vf = dist.volume_fraction()
        assert vf.dims == (sc.Coord.MAT,)
        assert_allclose(vf.to_numpy(), [1/9, 8/9], rtol=1e-14)

        # the mean cubed diameter of an exponential distribution
        # (polydispersity 1) is 6 times the cube of the mean diameter, so
        # equal numbers of monodisperse spheres and exponentially distributed
        # spheres with the same mean diameter have volumes in the ratio 1:6
        dist = sc.SphereDistribution([sphere_small, sphere_small], [0.5, 0.5],
                                     [0, 1])
        assert_allclose(dist.volume_fraction().to_numpy(), [1/7, 6/7],
                        rtol=1e-14)

        # with a total volume fraction, the species volume fractions should
        # be scaled by it, and the matrix should fill the remaining volume
        dist = sc.SphereDistribution([sphere_small, sphere_large], [0.5, 0.5],
                                     [0, 0])
        phi = np.array([0.3, 0.5])
        vf = dist.volume_fraction(phi)
        assert vf.dims == (sc.Coord.VOLFRAC, sc.Coord.MAT)
        assert_allclose(vf.to_numpy(),
                        [[0.3/9, 0.3*8/9, 0.7], [0.5/9, 0.5*8/9, 0.5]],
                        rtol=1e-14)

        # a species with zero concentration should occupy no volume
        dist = sc.SphereDistribution([sphere_small, sphere_large], [1.0, 0.0],
                                     [0.1, 0.2])
        assert_equal(dist.volume_fraction(0.5).to_numpy(), [[0.5, 0, 0.5]])

    def test_spheredistribution_effective_index(self):
        """The effective index of a distribution should reduce to that of a
        single sphere when the species have the same index or when only one
        species is present.

        """
        index_matrix = sc.index.water
        wavelen = sc.Quantity([400, 500, 600], "nm")
        phi = np.array([0.2, 0.5])
        sphere1 = sc.Sphere(sc.index.polystyrene, sc.Quantity(50, "nm"))
        sphere2 = sc.Sphere(sc.index.polystyrene, sc.Quantity(150, "nm"))
        sphere3 = sc.Sphere(sc.index.fused_silica, sc.Quantity(150, "nm"))
        n_single = sc.EffectiveIndex.from_particle(sphere1, phi,
                                                   index_matrix)(wavelen)

        # The effective index is found by solving the Bruggeman equation
        # numerically from the same initial guess. Splitting one material into
        # two with the same index, or adding one with zero volume fraction,
        # changes the equation only by roundoff, so the solutions should agree
        # to near machine precision
        for dist in [sc.SphereDistribution([sphere1, sphere2], [0.7, 0.3],
                                           [0.1, 0]),
                     sc.SphereDistribution([sphere1, sphere3], [1.0, 0.0],
                                           [0.1, 0])]:
            n_eff = sc.EffectiveIndex.from_particle(dist, phi,
                                                    index_matrix)(wavelen)
            assert_allclose(n_eff.to_numpy(), n_single.to_numpy(),
                            rtol=1e-12)

        # with species of different indices, the effective index should lie
        # between those of the single-species systems
        dist = sc.SphereDistribution([sphere1, sphere3], [0.5, 0.5], [0, 0])
        n_eff = sc.EffectiveIndex.from_particle(dist, phi,
                                                index_matrix)(wavelen)
        n_silica = sc.EffectiveIndex.from_particle(sphere3, phi,
                                                   index_matrix)(wavelen)
        assert np.all(n_eff.real < n_single.real)
        assert np.all(n_eff.real > n_silica.real)

    def test_spheredistribution_n(self):
        """n of each species should be indexed by species and match the
        n of the corresponding sphere.

        """
        wavelen = sc.Quantity([400, 500, 600], "nm")
        spheres = [sc.Sphere(sc.index.polystyrene, sc.Quantity(50, "nm")),
                   sc.Sphere(sc.index.fused_silica, sc.Quantity(150, "nm"))]
        dist = sc.SphereDistribution(spheres, [0.5, 0.5], [0.1, 0])
        n = dist.n(wavelen)
        assert n.dims == (sc.Coord.SPECIES, sc.Coord.WAVELEN)
        for s, sphere in enumerate(spheres):
            assert_equal(n.isel({sc.Coord.SPECIES: s}).to_numpy(),
                         sphere.n(wavelen).to_numpy())

    def test_spheredistribution_layered_not_implemented(self):
        """Species-level optical properties are not yet implemented for
        layered spheres.

        """
        layered = sc.Sphere([sc.index.vacuum, sc.index.polystyrene],
                            sc.Quantity([0.15, 0.16], "um"))
        dist = sc.SphereDistribution(layered, 1.0, 0.1)
        with pytest.raises(NotImplementedError):
            dist.volume_fraction(0.5)
        with pytest.raises(NotImplementedError):
            dist.index_list(sc.index.water)
        with pytest.raises(NotImplementedError):
            dist.n(sc.Quantity(400, "nm"))

    def test_spheredistribution_discretize(self):
        """Tests that discretizing a distribution gives a mixture of discrete
        sizes with the same number fraction, mean diameter, and mean cubed
        diameter for each species as the original distribution.

        """
        spheres = [sc.Sphere(sc.index.polystyrene, sc.Quantity(100, "nm")),
                   sc.Sphere(sc.index.fused_silica, sc.Quantity(50, "nm"))]
        concentrations = [0.3, 0.7]
        num_sizes = 16
        pdi = [0.2, 0]
        dist = sc.SphereDistribution(spheres, concentrations, pdi)
        mixture = dist.discretize(num_sizes)

        # the polydisperse species should have num_sizes discrete size classes,
        # and the monodisperse species one size, with the diameter of its
        # sphere
        assert mixture["diameter"].dims == (sc.Coord.SIZEIDX,)
        counts = mixture["diameter"].groupby(sc.Coord.SPECIES).count()
        assert_equal(counts.to_numpy(), [num_sizes, 1])
        assert_allclose(mixture["diameter"].sel(species=1).to_numpy(),
                        dist.diameters[1], rtol=1e-14)

        # The number fractions and moments of each species should be exact,
        # because the quadrature is exact for moments up to 2*num_sizes - 1.
        # As in TestSchulzQuadrature, rtol=1e-12 allows for roundoff on
        # different platforms
        c = mixture["number_fraction"]
        d = mixture["diameter"]
        c_by_species = c.groupby(sc.Coord.SPECIES).sum()
        assert_allclose(c_by_species.to_numpy(), concentrations, rtol=1e-12)
        assert_allclose(((c * d).groupby(sc.Coord.SPECIES).sum()
                         / c_by_species).to_numpy(),
                        dist.diameters, rtol=1e-12)
        # the discrete mixture should therefore have the same number density
        # as the distribution
        number_density = 0.5 / (np.pi/6 * (c * d**3).sum())
        assert_allclose(number_density.to_numpy(),
                        dist.number_density(0.5).to_preferred(), rtol=1e-12)

        # a species with zero concentration should be kept, with zero number
        # fraction at each of its sizes
        dist = sc.SphereDistribution(spheres, [1.0, 0.0], [0.2, 0.1])
        mixture = dist.discretize(num_sizes)
        assert mixture.sizes[sc.Coord.SIZEIDX] == 2*num_sizes
        assert_equal(mixture["number_fraction"].sel(species=1).to_numpy(), 0)

        # layered spheres are not yet supported
        layered = sc.Sphere([sc.index.vacuum, sc.index.polystyrene],
                            sc.Quantity([0.15, 0.16], "um"))
        with pytest.raises(NotImplementedError):
            sc.SphereDistribution(layered, 1.0, 0).discretize()

    def test_spheredistribution_formfactor(self):
        concentrations = [0.5, 0.5]
        pdi = [0.1, 0.2]
        index_external = sc.index.water

        radius1 = sc.Quantity(150, 'nm')
        index1 = sc.index.polystyrene
        sphere1 = sc.Sphere(index1, radius1)

        # shouldn't work with two spheres with different refractive indices
        radius2 = sc.Quantity(180, 'nm')
        index2 = sc.index.fused_silica
        sphere2 = sc.Sphere(index2, radius2)

        dist = sc.SphereDistribution([sphere1, sphere2],
                                              concentrations, pdi)

        wavelength, thetas, _ = sc._parse_input_coords(self.wavelen, self.angles)
        with pytest.raises(ValueError, match=r"Currently can handle"):
            dist.form_factor(wavelength, thetas, index_external)

        # shouldn't work when one or both spheres are layered
        radius2 = sc.Quantity([0.15, 0.16], 'um')
        index2 = [sc.index.vacuum, sc.index.polystyrene]

        sphere2 = sc.Sphere(index2, radius2)
        dist = sc.SphereDistribution(sphere2, 1.0, pdi[0])
        with pytest.raises(ValueError, match=r"Cannot handle polydispersity"):
            dist.form_factor(wavelength, thetas, index_external)

        dist = sc.SphereDistribution([sphere1, sphere2],
                                              concentrations, pdi)
        with pytest.raises(ValueError, match=r"Cannot handle polydispersity"):
            dist.form_factor(wavelength, thetas, index_external)

        # should work with one species
        dist = sc.SphereDistribution(sphere1, 1.0, 0.0)
        # when polydispersity is small, should be close to monodisperse form
        # factor
        polyff = dist.form_factor(wavelength, thetas, index_external)
        monoff = sphere1.form_factor(wavelength, thetas, index_external)
        xr.testing.assert_allclose(polyff, monoff)

    def test_spheredistribution_number_density(self):
        """Tests that the number density of a mixture is the total volume
        fraction divided by the mean sphere volume, pi/6 sum_s c_s <d_s^3>.

        One species has polydispersity p = 1, for which the Schulz
        distribution is exponential, f(d) = exp(-d/<d>)/<d>, and
        <d^3> = 3! <d>^3 = 6 <d>^3. The other is monodisperse, so
        <d^3> = <d>^3.

        """
        phi = np.array([0.1, 0.5])
        small = sc.Sphere(sc.index.polystyrene, sc.Quantity("50 nm"))
        large = sc.Sphere(sc.index.polystyrene, sc.Quantity("150 nm"))
        concentrations = np.array([0.7, 0.3])
        dist = sc.SphereDistribution([small, large], concentrations,
                                     [1.0, 0.0])

        mean_d = np.array([0.1, 0.3])  # um
        mean_cubed_diameter = mean_d**3 * np.array([6, 1])
        expected = phi/(np.pi/6 * np.sum(concentrations * mean_cubed_diameter))

        rho = dist.number_density(phi)
        # differences come only from roundoff
        assert_allclose(rho.to("um^(-3)").magnitude, expected, rtol=1e-12)


class TestSchulzQuadrature():
    """Tests for the discretization of the Schulz distribution"""

    @pytest.mark.parametrize("polydispersity", [0.5, 0.1, 0.01, 1e-4])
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

        diameters, x = sc.particle.schulz_quadrature(mean, polydispersity,
                                                     num_components)
        d = (diameters/mean).to("").magnitude

        n = np.arange(2*num_components)
        moments = np.array([np.sum(x * d**k) for k in n])
        expected = np.array([np.prod((t + np.arange(1, k+1))/(t + 1))
                             for k in n])

        # the moments should agree to within 1e-14 for polydispersities from
        # 1e-4 to 0.5; the tolerance allows for roundoff on other platforms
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

        diameters, x = sc.particle.schulz_quadrature(mean, polydispersity,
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
        diameters, x = sc.particle.schulz_quadrature(sc.Quantity("200 nm"),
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

    @pytest.mark.parametrize("polydispersity", [0, 1, -0.1, 1.5])
    def test_invalid_polydispersity(self, polydispersity):
        with pytest.raises(ValueError):
            sc.particle.schulz_quadrature(sc.Quantity("200 nm"),
                                          polydispersity, 8)
