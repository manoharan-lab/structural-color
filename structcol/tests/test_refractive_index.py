# Copyright 2016, Vinothan N. Manoharan, Victoria Hwang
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
Tests for the refractive_index module of structcol

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
"""

import structcol as sc
from numpy.testing import assert_equal, assert_almost_equal
from pint.errors import DimensionalityError
import numpy as np
import xarray as xr
import pytest

class TestIndex:
    """Tests for the Index class"""
    wavelen = sc.Quantity(np.linspace(400, 800, 100), "nm")

    def test_index_from_function(self):
        # test that making an Index object from a function works
        def fake_index_relation(wavelen, fake_index=None):
            if fake_index is None:
                return np.ones_like(wavelen) * 1.0
            else:
                return np.ones_like(wavelen) * fake_index

        my_index = sc.Index(fake_index_relation)
        assert_equal(my_index(self.wavelen), np.ones_like(self.wavelen) * 1.0)

        # check that scalar wavelength works
        single_wavelength_n = my_index(sc.Quantity("400.0 nm"))
        assert_equal(single_wavelength_n.to_numpy(), 1.0)
        # and that we return an xarray DataArray object even for single
        # wavelength
        assert isinstance(single_wavelength_n, xr.DataArray)
        assert (single_wavelength_n.attrs[sc.Attr.LENGTH_UNIT] ==
                sc.Quantity(1, "nm").to_preferred().units)
        assert (sc.Coord.WAVELEN in single_wavelength_n.coords.keys())

        # check that keyword is set when creating Index object
        my_index = sc.Index(fake_index_relation, fake_index=3.33)
        assert_equal(my_index(self.wavelen), np.ones_like(self.wavelen) * 3.33)

        # check that wavelengths with no units give error
        with pytest.raises(ValueError, match="wavelen must be either"):
            my_index(np.linspace(400, 800, 100))

    def test_dimensions(self):
        # try inputs with various dimensions to make sure the appropriate
        # exceptions are thrown and the index is always dimensionless
        with pytest.raises(ValueError):
            def fake_index_func(wavelen):
                return 1.4 * sc.Quantity(500, "nm")/(wavelen*wavelen)
            my_index = sc.Index(fake_index_func)
            my_index(sc.Quantity("400 nm"))

        # test with weird but OK units
        def fake_index_func(wavelen):
            return 1.4 + sc.Quantity(0.5, "nm*um")/(wavelen*wavelen)
        my_index = sc.Index(fake_index_func)
        assert_equal(my_index(sc.Quantity("400 nm")).to_numpy(), 1.403125)

        def fake_index_func(wavelen):
            return 1.4 + sc.Quantity(0.000005, "nm*m")/(wavelen*wavelen)
        assert_equal(my_index(sc.Quantity("400 nm")).to_numpy(), 1.403125)

        # ensure that we get the same result with different units for the
        # wavelength
        assert_equal(my_index(sc.Quantity("500 nm")),
                     my_index(sc.Quantity("0.5 um")))

        assert_equal(my_index(sc.Quantity("5e-5 cm")),
                     my_index(sc.Quantity("5e-7 m")))

        # test with xarray input
        wavelen = xr.DataArray(np.linspace(0.4, 0.8, 11),
                               dims=sc.Coord.WAVELEN)
        my_index(wavelen)

    @pytest.mark.parametrize("radd", [False, True])
    def test_add(self, radd):
        """Test that addition of Index objects and addition of scalars to Index
        objects works correctly.

        """
        def check_add_index(initial, constant):
            # radd determines whether object is on right of addition sign
            if radd:
                index = constant + initial
            else:
                index = initial + constant
            if isinstance(constant, str):
                expected = initial(self.wavelen) + float(constant)
            else:
                expected = initial(self.wavelen) + constant
            xr.testing.assert_equal(index(self.wavelen), expected)
            # make sure that computed indexes are not Quantity objects
            assert not isinstance(index(self.wavelen).data, sc.Quantity)

        # adding complex, float, string, int should all work
        check_add_index(sc.index.polystyrene, constant = 1.33 + 0.1j)
        check_add_index(sc.index.water, constant = 0.1555)
        check_add_index(sc.index.pmma, constant = "0.55")
        check_add_index(sc.index.vacuum, constant = int(1))

        # adding sc.Quantity will work for left addition but not right addition
        # since sc.Quantity defines its own left addition operator, which gets
        # called when sc.Quantity is on the left of the addition sign
        if radd is False:
            check_add_index(sc.index.fused_silica,
                            constant = sc.Quantity("0.1"))
            check_add_index(sc.index.fused_silica,
                            constant = sc.Quantity(0.1j, ""))

        # test with Index object from dispersion relation
        index = sc.index.polystyrene + sc.index.vacuum
        expected = (sc.index.polystyrene(self.wavelen) +
                    sc.index.vacuum(self.wavelen))
        xr.testing.assert_equal(index(self.wavelen), expected)

        # test with constant Index object
        constant = sc.ConstantIndex(0.01j)
        index = sc.index.fused_silica + constant
        expected = (sc.index.fused_silica(self.wavelen) +
                    constant(self.wavelen))
        xr.testing.assert_equal(index(self.wavelen), expected)

        # adding another type of object should not work
        with pytest.raises(TypeError):
            index = sc.index.polystyrene + np.ones(3)
        with pytest.raises(TypeError):
            index = sc.index.polystyrene + {}
        with pytest.raises(TypeError):
            index = sc.index.polystyrene + [1.3]

    @pytest.mark.parametrize("rmul", [False, True])
    def test_mul(self, rmul):
        """Test that multiplication of Index objects by scalars works correctly.

        """
        def check_mul_index(initial, scalar):
            # rmul determines whether object is on right of multiplication sign
            if rmul:
                index = scalar * initial
            else:
                index = initial * scalar
            if isinstance(scalar, str):
                expected = initial(self.wavelen) * float(scalar)
            else:
                expected = initial(self.wavelen) * scalar
            xr.testing.assert_equal(index(self.wavelen), expected)
            # make sure that computed indexes are not Quantity objects
            assert not isinstance(index(self.wavelen).data, sc.Quantity)

        # adding complex, float, string, int should all work
        check_mul_index(sc.index.polystyrene, 1.33 + 0.1j)
        check_mul_index(sc.index.water, 0.1555)
        check_mul_index(sc.index.pmma, "0.55")
        check_mul_index(sc.index.vacuum, int(1))

        # as with addition, multiplying by sc.Quantity will work for left but
        # not right multiplication (see above)
        if rmul is False:
            check_mul_index(sc.index.fused_silica, sc.Quantity("0.1"))
            check_mul_index(sc.index.fused_silica, sc.Quantity(0.1j, ""))

        # multiplying by another type of object should not work
        with pytest.raises(TypeError):
            index = sc.index.polystyrene * sc.index.vacuum
        with pytest.raises(TypeError):
            index = sc.index.polystyrene * np.ones(3)
        with pytest.raises(TypeError):
            index = sc.index.polystyrene * {}
        with pytest.raises(TypeError):
            index = sc.index.polystyrene * [1.3]

    def test_linear_combination(self):
        """Test that linear combinations of index objects works

        """
        scalar = 3
        constant = 0.001j
        combo = scalar * sc.index.vacuum + constant
        expected = sc.ConstantIndex(3 + constant)
        xr.testing.assert_equal(combo(self.wavelen), expected(self.wavelen))


class TestConstantIndex():
    """Tests for the ConstantIndex class

    """
    wavelen = sc.Quantity(np.linspace(400, 800, 100), "nm")

    def test_constant_index_objects(self):
        # test that making an index object from a constant works
        my_index = sc.ConstantIndex(1.88)
        assert_equal(my_index(self.wavelen), np.ones_like(self.wavelen) * 1.88)

        # test that complex index works
        my_index = sc.ConstantIndex(1.88 + 0.1j)
        assert_equal(my_index(self.wavelen), (np.ones_like(self.wavelen)
                                              * (1.88 + 0.1j)))

        # check that giving dimensional constant gives error
        with pytest.raises(ValueError):
            my_index = sc.ConstantIndex(sc.Quantity(1.45, "um"))
            my_index(self.wavelen)

        # check that wavelengths with wrong units gives error
        with pytest.raises(DimensionalityError):
            my_index(sc.Quantity("400 kg"))

        # test that dimensions of index are stripped
        my_index = sc.ConstantIndex(sc.Quantity(1.33, ""))
        assert not isinstance(my_index(sc.Quantity("400 nm")), sc.Quantity)

class TestInterpolatedIndex():
    """Tests for the InterpolatedIndex class

    """
    wavelen = sc.Quantity(np.linspace(400, 800, 100), "nm")

    def test_interpolated_index_objects(self):
        # test that making an index object from a data works as expected

        # Test that output calculations match input data
        wavelength = sc.Quantity(np.array([400.0, 500.0, 600.0]), "nm")
        data = np.array([1.5,1.55,1.6])
        assert_equal(sc.InterpolatedIndex(wavelength, data)(wavelength), data)

        # Test that it also works for complex values
        data_complex = np.array([1.5+0.01j,1.55+0.02j,1.6+0.03j])
        assert_equal(sc.InterpolatedIndex(wavelength, data_complex)(wavelength),
                     data_complex)

        # generate "data" over visible range from existing dispersion formula
        wavelength_data = sc.Quantity(np.linspace(400, 800, 10), "nm")
        index_data = sc.index.water(wavelength_data)

        # next construct interpolating function
        interpolated_index_linear = sc.InterpolatedIndex(wavelength_data,
                                                         index_data,
                                                         kind="linear")
        interpolated_index_cubic = sc.InterpolatedIndex(wavelength_data,
                                                        index_data,
                                                        kind="cubic")

        # linear should roughly agree; cubic should have better agreement
        assert_almost_equal(interpolated_index_linear(self.wavelen).to_numpy(),
                            sc.index.water(self.wavelen).to_numpy(), decimal=3)
        assert_almost_equal(interpolated_index_cubic(self.wavelen).to_numpy(),
                            sc.index.water(self.wavelen).to_numpy(), decimal=5)

        # test that specifying wavelength in the wrong units gives error
        with pytest.raises(DimensionalityError):
            index_data = sc.index.water(wavelength_data)
            wavelength_wrong = wavelength_data.magnitude *  sc.Quantity("kg")
            index = sc.InterpolatedIndex(wavelength_wrong, index_data)

        # test that dimensions of index are stripped
        index_data = sc.Quantity(sc.index.water(wavelength_data).to_numpy(),
                                 "")
        interpolated_index = sc.InterpolatedIndex(wavelength_data, index_data)
        assert not isinstance(interpolated_index(sc.Quantity("400 nm")),
                              sc.Quantity)

        # test that exception is thrown if lengths of arrays are not identical
        index_data = index_data[1:]
        with pytest.raises(ValueError):
            interpolated_index = sc.InterpolatedIndex(wavelength_data,
                                                      index_data)


class TestEffectiveIndex():
    """Tests for the EffectiveIndex class and related effective_index function

    """
    def test_effective_index_objects(self):
        # test that we can build an effective index object and that it returns
        # expected results
        num_wavelengths = 10
        wavelen = sc.Quantity(np.linspace(400, 800, num_wavelengths), "nm")
        index_particle = [sc.index.polystyrene, sc.index.fused_silica,
                          sc.index.ethanol, sc.index.pmma, sc.index.rutile]
        index_matrix = sc.index.water + 0.001j

        radius = sc.Quantity(np.array([100, 120, 140, 150, 160]), "nm")
        sphere = sc.Sphere(index_particle, radius)
        vf_array = sphere.volume_fraction(total_volume_fraction=0.5)
        index_list = index_particle + [index_matrix]

        index_eff = sc.EffectiveIndex(index_list, vf_array,
                                      maxwell_garnett=False)
        n_eff_from_object = index_eff(wavelen)

        n_eff_from_func = sc.index.effective_index(index_list, vf_array,
                                                   wavelen,
                                                   maxwell_garnett=False)

        xr.testing.assert_equal(n_eff_from_object, n_eff_from_func)


    def test_effective_index(self):
        # test that at low volume fractions, Maxwell-Garnett and Bruggeman
        # roughly match for a non-core-shell particle
        wavelen = sc.Quantity(500.0, "nm")
        index_particle = sc.ConstantIndex(2.7)
        index_matrix = sc.ConstantIndex(2.2)
        vf = xr.DataArray(np.array([0.001, 1-0.001]),
                          coords={sc.Coord.MAT: range(2)})

        neff_mg = sc.index.effective_index([index_particle, index_matrix], vf,
                                           wavelen, maxwell_garnett=True)
        neff_bg = sc.index.effective_index([index_particle, index_matrix], vf,
                                           wavelen, maxwell_garnett=False)

        xr.testing.assert_allclose(neff_mg, neff_bg)

        # test that the non-core-shell particle with Maxwell-Garnett matches
        # with core-shell (with shell index matched to matrix) with Bruggeman
        # at low volume fractions
        indices = np.array([index_particle, index_matrix, index_matrix])
        vf2 = xr.DataArray(np.array([0.001, 0.1, (1-0.001-0.1)]),
                           coords={sc.Coord.MAT: range(3)})
        neff_bg2 = sc.index.effective_index(indices, vf2, wavelen,
                                            maxwell_garnett=False)

        xr.testing.assert_allclose(neff_mg, neff_bg2)
        xr.testing.assert_allclose(neff_bg, neff_bg2)

        # test that the effective indices for a non-core-shell and a core-shell
        # of shell index matched to matrix using Bruggeman at intermediate
        # volume fractions
        vf3 = xr.DataArray([0.5, 1-0.5],
                           coords = {sc.Coord.MAT: range(2)})
        neff_bg3 = sc.index.effective_index([index_particle, index_matrix],
                                            vf3, wavelen,
                                            maxwell_garnett=False)

        vf3_cs = xr.DataArray(np.array([0.5, 0.1, (1-0.5-0.1)]),
                              coords = {sc.Coord.MAT: range(3)})
        neff_bg3_cs = sc.index.effective_index([index_particle, index_matrix,
                                                index_matrix], vf3_cs, wavelen,
                                               maxwell_garnett=False)

        xr.testing.assert_allclose(neff_bg3, neff_bg3_cs)

        # repeat the tests using complex indices
        index_particle_complex = sc.ConstantIndex(2.7+0.001j)
        index_matrix_complex = sc.ConstantIndex(2.2+0.001j)

        neff_mg_complex = sc.index.effective_index([index_particle_complex,
                                                    index_matrix_complex], vf,
                                                   wavelen,
                                                   maxwell_garnett=True)
        neff_bg_complex = sc.index.effective_index([index_particle_complex,
                                                    index_matrix_complex], vf,
                                                   wavelen,
                                                   maxwell_garnett=False)

        xr.testing.assert_allclose(neff_mg_complex, neff_bg_complex)

        # test that the non-core-shell particle with Maxwell-Garnett matches
        # with the core-shell of shell index matched to matrix with Bruggeman
        # at low volume fractions
        indices = [sc.ConstantIndex(2.7+0.001j),
                   sc.ConstantIndex(2.2+0.001j)]
        neff_bg2_complex = sc.index.effective_index(indices +
                                                    [index_matrix_complex],
                                                    vf2, wavelen,
                                                    maxwell_garnett=False)

        xr.testing.assert_allclose(neff_mg_complex, neff_bg2_complex)
        xr.testing.assert_allclose(neff_bg_complex, neff_bg2_complex)

        # test that the effective indices for a non-core-shell and a core-shell
        # of shell index matched to matrix match using Bruggeman at
        # intermediate volume fractions
        neff_bg3_complex = sc.index.effective_index([index_particle_complex,
                                                     index_matrix_complex],
                                                    vf3, wavelen,
                                                    maxwell_garnett=False)

        neff_bg3_cs_complex = sc.index.effective_index(indices +
                                                       [index_matrix_complex],
                                                       vf3_cs, wavelen,
                                                       maxwell_garnett=False)

        xr.testing.assert_allclose(neff_bg3_complex, neff_bg3_cs_complex)

    @pytest.mark.parametrize("index_particle", [sc.index.polystyrene,
                                                sc.ConstantIndex(2.2+0.001j)])
    def test_effective_index_from_sphere(self, index_particle):
        # test construction of an EffectiveIndex object from a Sphere object
        wavelen = sc.Quantity(np.linspace(400, 800, 20), "nm")

        radius = sc.Quantity(0.35, "um")
        sphere = sc.Sphere(index_particle, radius)
        volume_fraction = 0.2
        index_matrix = sc.index.water
        index_eff = sc.EffectiveIndex.from_particle(sphere, volume_fraction,
                                                    index_matrix)
        n_eff = index_eff(wavelen)

        # here's what we should get
        index_list = [index_particle, index_matrix]
        vf_array = xr.DataArray([[volume_fraction, 1-volume_fraction]],
                                coords={sc.Coord.VOLFRAC: [volume_fraction],
                                        sc.Coord.MAT: np.arange(2)})
        index_eff_calculated = sc.EffectiveIndex(index_list, vf_array)
        n_eff_calculated = index_eff_calculated(wavelen)

        xr.testing.assert_equal(n_eff, n_eff_calculated)

    def test_multimaterial_bruggeman(self):
        """Tests the Bruggeman approximation for three or more materials
        """
        # five layers, all same index.  Total volume fraction is 1, so result
        # should not depend on index of matrix
        wavelen = sc.Quantity(500.0, "nm")
        index = sc.ConstantIndex(1.33)
        layers = 5
        index_particle = [index]*layers
        index_matrix = sc.ConstantIndex(1.0)
        vf = xr.DataArray([1/layers]*layers + [0],
                          coords={sc.Coord.MAT: range(layers+1)})
        n_eff = sc.index.effective_index(index_particle + [index_matrix], vf,
                                         wavelen)
        # drop volume fraction dimension before comparing
        n_eff = n_eff.isel({sc.Coord.VOLFRAC: 0}, drop=True)
        xr.testing.assert_allclose(n_eff, index(wavelen))

        wavelen = sc.Quantity(np.linspace(400, 800, 10), "nm")
        # three layers, outer layer same as matrix.  Should return same as two
        # layers
        index_matrix = sc.ConstantIndex(1.33)
        index_particle = [sc.ConstantIndex(1.0), sc.ConstantIndex(1.59),
                          sc.ConstantIndex(1.33)]
        vf = xr.DataArray(np.array([0.2, 0.2, 0.2, 1-0.6]),
                          coords={sc.Coord.MAT: range(4)})
        n_threelayer_eff = sc.index.effective_index(index_particle +
                                                    [index_matrix], vf,
                                                    wavelen)

        # two layers
        index_particle = [sc.ConstantIndex(1.0), sc.ConstantIndex(1.59)]
        vf = xr.DataArray(np.array([0.2, 0.2, 1-0.4]),
                          coords={sc.Coord.MAT: range(3)})
        n_twolayer_eff = sc.index.effective_index(index_particle +
                                                  [index_matrix], vf,
                                                  wavelen)
        xr.testing.assert_allclose(n_threelayer_eff, n_twolayer_eff)

    def test_vectorized_maxwell_garnett(self):
        """Tests whether Maxwell-Garnett works on multiple wavelengths at once

        """
        # since indices are constant, should get same result at all wavelengths
        # as at a single wavelength
        wavelen = sc.Quantity(np.linspace(400.0, 800.0, 10), "nm")
        index_particle = sc.ConstantIndex(1.33)
        index_matrix = sc.ConstantIndex(1.00)
        vf = xr.DataArray(np.array([0.5, 0.5]),
                          coords={sc.Coord.MAT: range(2)})
        n_mg_vector = sc.index.effective_index([index_particle, index_matrix],
                                               vf, wavelen,
                                               maxwell_garnett=True)
        single_wavelen = sc.Quantity(400.0, "nm")
        n_mg_single = sc.index.effective_index([index_particle, index_matrix],
                                               vf, single_wavelen,
                                               maxwell_garnett=True)
        xr.testing.assert_equal(n_mg_vector,
                                (n_mg_single.to_numpy()
                                 * xr.ones_like(n_mg_vector)))

    def test_vectorized_bruggeman(self):
        """Tests that Bruggeman effective index works on multiple wavelengths
        at once.

        """
        num_wavelengths = 10
        wavelen = sc.Quantity(np.linspace(400, 800, num_wavelengths), "nm")
        index_particle = sc.ConstantIndex(1.33)
        num_layers = 5
        index_list = [index_particle] * num_layers
        radius = sc.Quantity(np.array([100, 120, 140, 150, 160]), "nm")
        # radius shouldn't matter for this calculation
        sphere = sc.Sphere(index_list, radius)
        vf_array = sphere.volume_fraction(total_volume_fraction=1.0)
        index_matrix = sc.ConstantIndex(1.00)

        n_effective = sc.index.effective_index(index_list + [index_matrix],
                                               vf_array, wavelen,
                                               maxwell_garnett=False)
        # ensure that result is purely real
        assert np.issubdtype(n_effective.dtype, np.floating)
        # test that we get the right values; since the matrix volume fraction
        # is zero, the effective index should be 1.33. Test also that coords
        # are correct.
        coords = {sc.Coord.WAVELEN: wavelen.to_preferred().magnitude,
                  sc.Coord.VOLFRAC: np.atleast_1d(1.0)}
        expected = np.ones((num_wavelengths, 1))*1.33
        xr.testing.assert_equal(n_effective,
                                xr.DataArray(expected, coords=coords))

        # now test that this works with an actual dispersion relation
        wavelen = sc.Quantity(np.linspace(400, 800, 10), "nm")
        # we add a small imaginary part to the particle index
        index = sc.index.polystyrene + 0.0001j
        index_matrix = sc.index.water
        vf = 0.5
        sphere = sc.Sphere(index, sc.Quantity(100, "nm"))
        vf_array = sphere.volume_fraction(total_volume_fraction=vf)
        n_effective_vectorized = sc.index.effective_index([index,
                                                           index_matrix],
                                                          vf_array, wavelen,
                                                          maxwell_garnett =
                                                          False)
        # ensure that result is complex
        assert np.issubdtype(n_effective_vectorized.dtype, np.complexfloating)

        # do same calculation using a for loop
        n_effective = [sc.index.effective_index([index, index_matrix],
                                                vf_array, wl,
                                                maxwell_garnett=False)
                       for wl in wavelen]

        # agreement shouldn't necessarily be exact because of tolerance of
        # scipy.optimize.root
        xr.testing.assert_allclose(n_effective_vectorized,
                                   xr.concat(n_effective,
                                             dim=sc.Coord.WAVELEN))

    @staticmethod
    def _bruggeman_two_component(n1, n2, f1):
        """Analytic Bruggeman effective index for two components, from the
        root of the quadratic equation for eps_eff with nonnegative imaginary
        part

        """
        eps1, eps2 = n1**2, n2**2
        b = (3*f1 - 1)*eps1 + (2 - 3*f1)*eps2
        eps_eff = (b + np.sqrt(b**2 + 8*eps1*eps2))/4
        return np.sqrt(eps_eff)

    def test_bruggeman_wavelength_dependent_absorption(self):
        """Test that the imaginary part of the Bruggeman effective index is
        preserved at wavelengths where a component absorbs, when the same
        component does not absorb at other wavelengths (as for a dye).

        """
        wavelen = sc.Quantity(np.array([450., 600.]), "nm")
        index_particle = sc.InterpolatedIndex(
            sc.Quantity(np.array([400., 500., 550., 700.]), "nm"),
            np.array([1.59 + 0.01j, 1.59 + 0.01j, 1.59, 1.59]))
        sphere = sc.Sphere(index_particle, sc.Quantity(100, "nm"))
        volume_fraction = 0.5
        n_eff = sc.EffectiveIndex.from_particle(sphere, volume_fraction,
                                                sc.index.water)(wavelen)

        expected = self._bruggeman_two_component(
            index_particle(wavelen).to_numpy(),
            sc.index.water(wavelen).to_numpy(), volume_fraction)

        # rtol set by the tolerance of the numerical root finder
        np.testing.assert_allclose(n_eff.to_numpy().squeeze(), expected,
                                   rtol=1e-6)

    def test_bruggeman_clipping_preserves_imaginary_part(self):
        """Test that when the real part of the Bruggeman effective index is
        clipped to 1, the imaginary part is unchanged.

        """
        wavelen = sc.Quantity(np.array([500.]), "nm")
        # an absorbing component with Re(n) < 1 mixed with vacuum gives
        # Re(n_eff) < 1
        index_particle = sc.ConstantIndex(0.9 + 0.1j)
        sphere = sc.Sphere(index_particle, sc.Quantity(100, "nm"))
        volume_fraction = 0.5
        n_eff = sc.EffectiveIndex.from_particle(sphere, volume_fraction,
                                                sc.index.vacuum)(wavelen)

        expected = self._bruggeman_two_component(0.9 + 0.1j, 1.0,
                                                 volume_fraction)
        assert expected.real < 1

        # rtol set by the tolerance of the numerical root finder
        np.testing.assert_allclose(n_eff.to_numpy().squeeze().imag,
                                   expected.imag, rtol=1e-6)

    @pytest.mark.parametrize("maxwell_garnett", [True, False])
    def test_effective_index_vectorization_over_volfrac(self, maxwell_garnett):
        """Test that effective index calculations can be vectorized over both
        wavelength and volume fraction for both Maxwell-Garnett and Bruggeman.

        """
        wavelen = sc.Quantity(np.linspace(400, 800, 23), "nm")
        # choose a matrix with dispersion
        index_matrix = sc.index.water
        volume_fraction = np.array([0.05, 0.25, 0.35, 0.5, 0.6])
        sphere = sc.Sphere(sc.index.polystyrene, sc.Quantity(0.2, "um"))
        index_effective = sc.EffectiveIndex.from_particle(sphere,
                                                          volume_fraction,
                                                          index_matrix,
                                                          maxwell_garnett =
                                                          maxwell_garnett)

        # vectorized calculation
        n_ext = index_effective(wavelen)

        # check against loop
        n_ext_loop = []
        for vf in volume_fraction:
            index_effective = sc.EffectiveIndex.from_particle(sphere, vf,
                                                              index_matrix,
                                                              maxwell_garnett =
                                                              maxwell_garnett)
            n_ext_loop.append(index_effective(wavelen))
        n_ext_loop = xr.concat(n_ext_loop, sc.Coord.VOLFRAC)
        xr.testing.assert_allclose(n_ext, n_ext_loop)


def test_ratio():
    """Tests calculation of index ratios

    """
    wavelen = sc.Quantity(np.linspace(400, 800, 10), "nm")
    n_particle = sc.index.polystyrene(wavelen)
    n_matrix = sc.index.water(wavelen)
    ratio = sc.index.ratio(n_particle, n_matrix)
    # make sure we get a DataArray with the right dimensions
    assert isinstance(ratio, xr.DataArray)
    assert ratio.sizes == {sc.Coord.WAVELEN: len(wavelen), sc.Coord.MAT: 1}
    assert_equal(ratio.to_numpy().squeeze(), (n_particle/n_matrix).to_numpy())

    # single wavelength, single layer
    ratio = sc.index.ratio(n_particle[0], n_matrix[0])
    assert ratio.sizes == {sc.Coord.WAVELEN: 1, sc.Coord.MAT: 1}
    assert_equal(ratio.to_numpy().squeeze(),
                 (n_particle[0]/n_matrix[0]).to_numpy().item())

    # (single wavelength, multiple layers) should give shape
    # [1, num_layers]
    num_layers = 35
    index_particle = num_layers*[sc.index.polystyrene]
    n_particle = sc.index._indexes_from_list(index_particle, wavelen[0])
    ratio = sc.index.ratio(n_particle.isel(wavelength=0), n_matrix[0])
    assert ratio.sizes == {sc.Coord.WAVELEN: 1, sc.Coord.MAT: num_layers}

    # make sure we get exceptions if we don't give the right inputs
    with pytest.raises(ValueError):
        ratio = sc.index.ratio(n_particle.to_numpy(), n_matrix)
    # exception if indexes evaluated at different sets of wavelengths
    with pytest.raises(ValueError):
        ratio = sc.index.ratio(sc.index.polystyrene(wavelen[:-1]), n_matrix)
    with pytest.raises(ValueError):
        wavelen[0] = sc.Quantity(401, "nm")
        ratio = sc.index.ratio(sc.index.polystyrene(wavelen), n_matrix)

# the next few tests make sure that the various dispersion formulas give values
# of n close to those listed by refractiveindex.info (or other source) at the
# boundaries of the visible spectrum.  This is mostly to make sure that the
# coefficients of the dispersion formulas are entered properly

def test_water():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.water(sc.Quantity("0.40930 um")),
                        1.3427061376724)
    assert_almost_equal(sc.index.water(sc.Quantity("0.80700 um")),
                        1.3284883366632)

def test_npmma():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.pmma(sc.Quantity("0.42 um")),
                        1.5049521933717)
    assert_almost_equal(sc.index.pmma(sc.Quantity("0.804 um")),
                        1.4866523830528)

def test_nps():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.polystyrene(sc.Quantity("0.4491 um")),
                        1.6137854760669)
    assert_almost_equal(sc.index.polystyrene(sc.Quantity("0.7998 um")),
                        1.5781660671827)

def test_rutile():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.rutile(sc.Quantity("0.4300 um")),
                        2.8716984534676)
    assert_almost_equal(sc.index.rutile(sc.Quantity("0.8040 um")),
                        2.5187663081355)

def test_fused_silica():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.fused_silica(sc.Quantity("0.3850 um")),
                        1.4718556531995)
    assert_almost_equal(sc.index.fused_silica(sc.Quantity("0.8050 um")),
                        1.4532313266004)

def test_zirconia():
    # values from refractiveindex.info
    assert_almost_equal(sc.index.zirconia(sc.Quantity(".405 um")),
                       2.3135169070958)
    assert_almost_equal(sc.index.zirconia(sc.Quantity(".6350 um")),
                        2.1593242574339)

def test_vacuum():
    assert_equal(sc.index.vacuum(sc.Quantity("0.400 um")).to_numpy(), 1.0)
    assert_equal(sc.index.vacuum(sc.Quantity("0.800 um")).to_numpy(), 1.0)

def test_cargille():
    cargille = sc.Index(sc.index.n_cargille, i=1, series="AAA")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.31088240)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.30360329)

    cargille = sc.Index(sc.index.n_cargille, i=1, series="AA")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.415307193)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.398543173)

    cargille = sc.Index(sc.index.n_cargille, i=1, series="A")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.47737625)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.45833825)

    cargille = sc.Index(sc.index.n_cargille, i=1, series="B")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.70461318)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.63185900)

    cargille = sc.Index(sc.index.n_cargille, i=1, series="E")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.54540541)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.4973228289)

    cargille = sc.Index(sc.index.n_cargille, i=0, series="acrylic")
    assert_almost_equal(cargille(sc.Quantity("0.400 um")), 1.50703048)
    assert_almost_equal(cargille(sc.Quantity("0.700 um")), 1.48783572)

