# Copyright 2016, Vinothan N. Manoharan, Victoria Hwang, Annie Stephenson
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
Tests for the structure module

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>
"""

import structcol as sc
from structcol import montecarlo as mc
from structcol import detector as det
import numpy as np
import xarray as xr

from numpy.testing import assert_equal, assert_almost_equal, assert_allclose
import pytest


class TestStructureFactor():
    """Tests for the StructureFactor class and derived classes.
    """
    ql = np.arange(0.1, 20, 0.01)
    phi = np.array([0.15, 0.3, 0.45])

    def test_structure_factor_base_class(self):
        structure_factor = sc.structure.StructureFactor()
        with pytest.raises(NotImplementedError):
            structure_factor.calculate(self.ql)
        # test that __call__ method works
        with pytest.raises(NotImplementedError):
            structure_factor(self.ql)

    @pytest.mark.parametrize("constant", [0.1, 1, 10])
    def test_constant_structure_factor(self, constant):
        structure_factor = sc.structure.Constant(constant)
        s = structure_factor(self.ql)
        assert isinstance(s, xr.DataArray)
        assert_equal(s.to_numpy(), np.ones_like(self.ql)*constant)

    def test_percus_yevick(self):
        """Tests the object version of the Percus-Yevick structure factor
        """

        # test how function handles dimensionless arguments
        structure_factor = sc.structure.PercusYevick(sc.Quantity("0.4"))
        s = structure_factor(sc.Quantity("0.1"))
        # scalars should work
        structure_factor = sc.structure.PercusYevick(0.4)
        s = structure_factor(0.1)

        # now calculate for arrays of phi and ql
        structure_factor = sc.structure.PercusYevick(self.phi)
        s = structure_factor(self.ql)

        # ensure that we are broadcasting correctly
        assert s.shape == (self.ql.shape[0], self.phi.shape[0])

        # make sure that calculation works with ql specified as DataArray
        ql = xr.DataArray(self.ql, coords = {"ql": self.ql})
        s = structure_factor(ql)
        assert s.shape == (self.ql.shape[0], self.phi.shape[0])

        # compare to values from Cipelletti, Trappe, and Pine, "Scattering
        # Techniques", in "Fluids, Colloids and Soft Materials: An Introduction
        # to Soft Matter Physics", 2016 (plot on page 137) (I extracted values
        # from the plot using a digitizer
        # (http://arohatgi.info/WebPlotDigitizer/app/). They are probably good
        # to only one decimal place, so this is a fairly crude test.)

        # max values of S(ql) at different phi
        max_vals = s.max(dim="ql")
        # values of ql at which S(ql) has max
        max_qls = s.idxmax(dim="ql")
        assert_almost_equal(max_vals[0], 1.17, decimal=1)
        assert_almost_equal(max_vals[1], 1.52, decimal=1)
        assert_almost_equal(max_vals[2], 2.52, decimal=1)
        assert_almost_equal(max_qls[0], 6.00, decimal=1)
        assert_almost_equal(max_qls[1], 6.37, decimal=1)
        assert_almost_equal(max_qls[2], 6.84, decimal=1)

        # compare to values from before refactoring
        ql = np.linspace(0.1, 20, 20)
        phi = 0.6

        structure_factor = sc.structure.PercusYevick(phi)
        s = structure_factor(ql)

        s_expected = [0.005292811521054822, 0.005782178319680089,
                      0.007377121990596123, 0.01122581884358338,
                      0.02133597659701994, 0.056320860137596386,
                      0.2842109080529606, 6.548734687715668, 0.655686067757609,
                      0.34078069018365464, 0.37117597252527373,
                      0.6743611932043811, 1.6508200842297407,
                      1.5730675915964172, 0.8423480630021749,
                      0.6431921078170443, 0.706599972588693,
                      1.0009844486818578, 1.3548268525788216,
                      1.2077694027197434]

        assert_almost_equal(s.squeeze(), s_expected)

        # test that structure factor converges to low-ql approximation at small
        # ql (but not so small that solution becomes numerically unstable).
        # Use a variety of volume fractions to test
        phi = np.linspace(0.05, 0.6, 10)
        structure_factor = sc.structure.PercusYevick(phi, ql_cutoff=0.01)
        s = structure_factor(ql)

        # generate structure factor with higher cutoff, so that below
        # ql_cutoff, the structure factor should be using the approximate
        # solution to the direct correlation function
        structure_factor_approx = sc.structure.PercusYevick(phi, ql_cutoff=0.2)
        s_approx = structure_factor_approx(ql)
        assert_almost_equal(s.sel(ql=0.1).to_numpy(),
                            s_approx.sel(ql=0.1).to_numpy())

    def test_percus_yevick_small_ql(self):
        """The Percus-Yevick structure factor should be accurate on both sides
        of the cutoff between the analytical solution and the Taylor expansion
        of the direct correlation function.

        The reference values were calculated by evaluating the analytical
        solution (eqs. 1, 3-6 of Xiao et al. 2021; see the PercusYevick
        docstring) with 60 significant digits, using mpmath:

            import mpmath as mp
            mp.mp.dps = 60

            def s_py(phi, x):
                phi, x = mp.mpf(phi), mp.mpf(x)
                alpha = (1 + 2*phi)**2/(1 - phi)**4
                beta = -6*phi*(1 + phi/2)**2/(1 - phi)**4
                gamma = phi*(1 + 2*phi)**2/(2*(1 - phi)**4)
                rho_c = (-24*phi/x**6
                         * (x*mp.sin(x)*(x**2*(alpha + 2*beta + 4*gamma)
                                         - 24*gamma)
                            - 2*x**2*beta
                            - mp.cos(x)*(x**4*(alpha + beta + gamma)
                                         - 2*x**2*(beta + 6*gamma)
                                         + 24*gamma)
                            + 24*gamma))
                return 1/(1 - rho_c)

            s_expected = [[float(s_py(phi, ql)) for ql in
                           ["0.02", "0.04", "0.05", "0.07", "0.1"]]
                          for phi in ["0.1", "0.3", "0.5"]]

        At 60 digits, the cancellation that makes the analytical solution
        imprecise in double precision at small ql has no effect.

        """
        phi = np.array([0.1, 0.3, 0.5])
        ql = np.array([0.02, 0.04, 0.05, 0.07, 0.1])
        s_expected = [[0.45563445428307, 0.4556628179040986,
                       0.45568409137959676, 0.455740823830964,
                       0.4558613956621554],
                      [0.09379193337498455, 0.09380054660476478,
                       0.09380700712252475, 0.09382423766536466,
                       0.09386086462423945],
                      [0.015625449226321947, 0.015626796996155903,
                       0.015627807912987, 0.015630504066120203,
                       0.015636235202705025]]

        s = sc.structure.PercusYevick(phi)(ql)

        # with the default cutoff, the error on either side of the cutoff is
        # at most about 1e-8 for volume fractions between 0.01 and 0.6 (see
        # the PercusYevick docstring)
        assert_allclose(s.transpose(sc.Coord.VOLFRAC, ...).to_numpy(),
                        s_expected, atol=2e-8)

    def test_paracrystal(self):
        """Tests the object version of the paracrystalline structure factor
        """
        volfrac = np.arange(0.1, 0.7, 0.1)
        sigma = np.arange(0, 0.5, 0.05)

        structure_factor = sc.structure.Paracrystal(volfrac, sigma=sigma)
        ql = np.linspace(0.05, 0.6, 10)
        s = structure_factor(ql)
        # TODO add tests to check that we are getting the right values

    def test_percus_yevick_polydisperse(self):
        """Tests the object version of the polydisperse structure factor.
        """
        # first test that the analytical structure factor for polydisperse
        # systems matches Percus-Yevick in the monodisperse limit
        ql = 5.0
        phi = 0.5

        # Percus-Yevick monodisperse
        monodisperse_structure_factor = sc.structure.PercusYevick(phi)
        s_py = monodisperse_structure_factor(ql)

        # Polydisperse Percus-Yevick
        d = sc.Quantity("100.0 nm")
        c = 1.0
        pdi = 1e-5

        # index doesn't matter here
        sphere = sc.Sphere(sc.index.vacuum, d/2)
        dist = sc.SphereDistribution(sphere, c, pdi)

        polydisperse_structure_factor = sc.structure.Polydisperse(phi, dist)
        s_poly = polydisperse_structure_factor(ql)

        assert_almost_equal(s_py, s_poly)

        # test that structure factor matches the calculations in Figure 1 of
        # Ginoza and Yasutomi, Journal of the Physical Society of Japan 1999.

        # Figure 1 curve A peaks and valleys, from digitized figure 1 (includes
        # the spurious peaks)
        ql = np.array([0.2909090909090909, 3.2, 5.03030303030303,
                       5.721212121212122, 6.484848484848484, 7.430303030303031,
                       8.824242424242424, 8.993939393939394, 9.078787878787878,
                       9.163636363636364, 9.515151515151516,
                       12.533333333333333, 15.078787878787878,
                       15.454545454545455, 15.89090909090909,
                       18.921212121212122])
        s_expected = np.array([0.09974380871050384, 0.20905209222886423,
                               0.7405636208368915, 1.2064901793339027,
                               1.5125533731853118, 1.2092228864218617,
                               0.869000853970965, 0.9209222886421862,
                               0.9960717335610589, 0.9209222886421862,
                               0.8321093082835184, 1.1081127241673783,
                               0.9468830059777967, 0.9947053800170794,
                               0.9359521776259607, 1.042527754056362])

        # results shouldn't depend on d but we need to input anyway
        d = sc.Quantity("100.0 nm")
        c = 1.0
        phi = 0.3
        # in the paper, D_sigma is the square of the relative deviation, so
        # D_sigma=1e-4 corresponds to pdi=1e-2
        pdi = 1e-2

        # index doesn't matter here
        sphere = sc.Sphere(sc.index.vacuum, d/2)
        dist = sc.SphereDistribution(sphere, c, pdi)

        polydisperse_structure_factor = sc.structure.Polydisperse(phi, dist)
        s_poly = polydisperse_structure_factor(ql)
        # since plot is digitized, we expect agreement only to 1 decimal place
        assert_almost_equal(s_poly.to_numpy().squeeze(), s_expected, decimal=1)

        # test vectorization over phi and ql
        structure_factor = sc.structure.Polydisperse(self.phi, dist)
        s = structure_factor(self.ql)
        assert s.sizes == {sc.Coord.VOLFRAC: self.phi.shape[0],
                           "ql": self.ql.shape[0]}

        # make sure that calculation works with ql specified as DataArray
        ql = xr.DataArray(self.ql, coords = {"ql": self.ql})
        s = structure_factor(ql)
        assert s.sizes == {sc.Coord.VOLFRAC: self.phi.shape[0],
                           "ql": self.ql.shape[0]}

        # ensure that we get same results from a loop
        s_loop = []
        for phi in self.phi:
            structure_factor = sc.structure.Polydisperse(phi, dist)
            s_loop.append(structure_factor(self.ql))
        s_loop = xr.concat(s_loop, sc.Coord.VOLFRAC)
        xr.testing.assert_equal(s, s_loop)

    def test_structure_factor_percus_yevick_core_shell(self):
        """Test that the structure factor is the same for core-shell particles
        and non-core-shell particles at low volume fraction (assuming the core
        diameter is the same as the particle diameter for the non-core-shell
        case)

        """
        wavelen = sc.Quantity("400.0 nm")
        angles = sc.Quantity(np.pi, "rad")
        index_matrix = sc.ConstantIndex(1.0)

        # Structure factor for non-core-shell particles
        radius = sc.Quantity("100.0 nm")
        index_particle = sc.ConstantIndex(1.5)
        sphere = sc.Sphere(index_particle, radius)
        volume_fraction = 0.0001         # IS VF TOO LOW?
        volume_fraction_da = sphere.volume_fraction(total_volume_fraction =
                                                    volume_fraction)
        n_sample = sc.index.effective_index([index_particle, index_matrix],
                                            volume_fraction_da, wavelen)
        x = sc.size_parameter(n_sample, radius)
        qa = 4*x*np.sin(angles/2)
        structure_factor = sc.structure.PercusYevick(volume_fraction)
        s = structure_factor(qa)

        # Structure factor for core-shell particles with core size equal to
        # radius of non-core-shell particle
        radius_cs = sc.Quantity(np.array([100.0, 105.0]), "nm")
        index_particle = [sc.ConstantIndex(1.5), sc.ConstantIndex(1.0)]
        sphere_cs = sc.Sphere(index_particle, radius_cs)
        volume_fraction_da = sphere_cs.volume_fraction(total_volume_fraction =
                                                       volume_fraction)

        n_sample_cs = sc.index.effective_index(index_particle + [index_matrix],
                                               volume_fraction_da, wavelen)
        x_cs = sc.size_parameter(n_sample_cs, radius_cs[1])
        qa_cs = 4*x_cs*np.sin(angles/2)
        structure_factor_cs = sc.structure.PercusYevick(volume_fraction)
        s_cs = structure_factor_cs(qa_cs)

        assert_almost_equal(s, s_cs, decimal=5)

    def test_structure_factor_interpolated(self):
        ql = np.array([1, 2])
        ql_data = np.array([0.5, 2.5])
        s_data = np.array([1, 1])
        structure_factor = sc.structure.Interpolated(s_data, ql_data)
        s = structure_factor(ql).to_numpy()
        assert_equal(s[0], 1)


class TestPercusYevickMixture():
    """Tests for the partial structure factors of hard-sphere mixtures"""

    def test_single_species(self):
        """A mixture with one species should have the same structure factor as
        the monodisperse Percus-Yevick structure factor.

        """
        phi = np.array([0.1, 0.3, 0.5])
        d = sc.Quantity("0.2 um")
        # start at qd = 0.1 because the monodisperse PercusYevick class loses
        # precision at small qd. Claude compared the result (without the Taylor
        # series approximation, which is used below qd=0.01) to a calculation
        # using 60-digit precision and found that PercusYevick.calculate()'s
        # error is up to 1e-8 at qd = 0.05 and 3e-10 at qd = 0.1, whereas it
        # found that PercusYevickMixture is accurate to 1e-12 at qd = 0.1
        qd = np.linspace(0.1, 30, 300)

        s_mono = sc.structure.PercusYevick(phi)(qd)
        s_mix = sc.structure.PercusYevickMixture(phi, d, [1.0])(qd)

        # residual differences come from roundoff in the cancellation of the
        # small-q terms (see above)
        assert_allclose(s_mix.squeeze().to_numpy(),
                        s_mono.to_numpy(), atol=1e-9)

    def test_identical_species(self):
        """Splitting a single species into two species with identical
        diameters should not change the structure.

        The total structure factor of a mixture is
            S = sum_ij sqrt(x_i x_j) S_ij,
        where x_i is the number fraction of species i (Ginoza and Yasutomi,
        Phys. Rev. E 59, 2060 (1999)). If the two species are identical, S must
        equal the structure factor of the single species. And if they also have
        equal number fractions, exchanging the labels of the species changes
        nothing, so S_11 = S_22.

        """
        phi = 0.4
        x = np.array([0.5, 0.5])
        qd = np.linspace(0.05, 30, 300)

        s = sc.structure.PercusYevickMixture(phi, sc.Quantity("0.2 um"),
                                             [1.0])(qd).squeeze()
        s_ij = sc.structure.PercusYevickMixture(phi,
                                                sc.Quantity([0.2, 0.2], "um"),
                                                x)(qd).squeeze()
        s_total = (np.sqrt(np.outer(x, x)) * s_ij).sum((sc.Coord.SIZEIDX,
                                                        sc.Coord.SIZEIDX2))

        # roundoff in PercusYevickMixture is below 1e-10 for qd >= 0.05
        assert_allclose(s_total.to_numpy(), s.to_numpy(), atol=1e-9)
        # partial structure factors should be equal for equal number fractions
        assert_allclose(s_ij[:, 0, 0].to_numpy(), s_ij[:, 1, 1].to_numpy(),
                        atol=1e-9)

    def test_dilute_limit(self):
        """Partial structure factors should approach the Kronecker delta in the
        dilute limit, where there are no correlations between particles.

        """
        phi = 1e-8
        d = sc.Quantity([0.2, 0.02], "um")
        ql = np.linspace(0.05, 30, 300)
        s_ij = sc.structure.PercusYevickMixture(phi, d, [0.5, 0.5])(ql)

        # Set tolerance to 10^-6 because S_ij - delta_ij is proportional to phi
        # at low phi (first order term in Taylor expansion). Claude calculates
        # a coefficient of at most 8 at these diameters, so atol should be set
        # to be larger than 1e-8 * 8
        assert_allclose(s_ij.squeeze().to_numpy(),
                        np.broadcast_to(np.eye(2), (len(ql), 2, 2)),
                        atol=1e-6)

    def test_against_mixscatter(self):
        """Compare to partial structure factors for a three-species mixture
        calculated with mixscatter 0.2.5 (the code accompanying Diaz Maier et
        al., J. Appl. Cryst. 57, 1503 (2024)) using

            from mixscatter.mixture import Mixture
            from mixscatter.liquidstructure import PercusYevick
            mixture = Mixture(radii, number_fractions)
            S = PercusYevick(wavevector=q, mixture=mixture,
                             volume_fraction_total=phi
                             ).partial_structure_factor

        with radii and q in micrometers and inverse micrometers.

        """
        radii = sc.Quantity(np.array([0.1, 0.0125, 0.06]), "um")
        x = np.array([0.2, 0.7, 0.1])
        phi = 0.4
        q = sc.Quantity(np.array([0.5, 5.0, 20.0, 50.0]), "1/um")

        s_expected = np.array(
            [[[0.09625076367538055, -0.11208208163023552, -0.23355734319766283],
              [-0.11208208168360433, 1.159784320756819, 0.10147589879954941],
              [-0.23355734315456975, 0.10147589855254283, 0.9990348290361646]],
             [[0.10158663033907166, -0.11634051318265469, -0.2378053005710935],
              [-0.11634051318265891, 1.1620158004179717, 0.10105870991128182],
              [-0.2378053005710921, 0.10105870991126362, 0.9965350806743235]],
             [[0.2625475011721964, -0.2235655020911028, -0.31680177148378075],
              [-0.2235655020911028, 1.2106907394660427, 0.08991400014107082],
              [-0.3168017714837807, 0.08991400014107076, 0.9457103659736575]],
             [[0.7434473470909518, 0.13079129189261912, 0.021652822577539504],
              [0.1307912918926191, 0.9959302792929934, -0.07282882113946619],
              [0.02165282257753951, -0.07282882113946619, 1.054876539945387]]])

        structure_factor = sc.structure.PercusYevickMixture(phi, 2*radii, x)
        ql = (q * structure_factor.lengthscale).to("").magnitude
        s_ij = structure_factor(ql)

        # At q = 0.5/um the mixscatter values are not symmetric to within
        # 2.5e-10 (compare S_12 and S_21), which sets the scale of their
        # roundoff error
        assert_allclose(s_ij.squeeze().to_numpy(), s_expected, atol=1e-9)

    def test_dimensions(self):
        """Partial structure factors should broadcast over wavevectors and
        volume fractions and have the size-index dimensions last."""
        phi = np.array([0.2, 0.4])
        ql = xr.DataArray(np.linspace(1, 50, 7), dims="q")
        d = sc.Quantity([0.2, 0.05], "um")
        s_ij = sc.structure.PercusYevickMixture(phi, d, [0.5, 0.5])(ql)
        assert s_ij.dims == ("q", sc.Coord.VOLFRAC, sc.Coord.SIZEIDX,
                             sc.Coord.SIZEIDX2)
        assert s_ij.shape == (7, 2, 2, 2)
        # partial structure factors are symmetric in the size indices
        assert_allclose(s_ij.to_numpy(),
                        np.swapaxes(s_ij.to_numpy(), -1, -2), atol=1e-12)

    def test_input_errors(self):
        d = sc.Quantity([0.2, 0.05], "um")
        with pytest.raises(ValueError):
            sc.structure.PercusYevickMixture(0.4, d, [1.0])
        with pytest.raises(ValueError):
            sc.structure.PercusYevickMixture(0.4, d, [0.5, 0.6])


@pytest.mark.slow
def test_structure_factor_data_reflectances():
    """
    Tests that the reflectance (calculated from single-scattering model and
    Monte Carlo model) match expected values for a structure factor that comes
    from "data" (in this case, data generated from the PY function). The
    parameters, setup, and expected values come from the
    structure_factor_data_tutorial notebook.

    """

    wavelengths = sc.Quantity(np.arange(400, 800, 20), "nm")
    radius = sc.Quantity("0.5 um")
    volume_fraction = 0.5
    index_particle = sc.index.fused_silica
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum
    sphere = sc.Sphere(index_particle, radius)
    thickness = sc.Quantity("50 um")

    # generate structure factor "data" from Percus-Yevick model
    ql_data = np.arange(0.001, 75, 0.1)
    structure_factor = sc.structure.PercusYevick(volume_fraction)
    s_data = structure_factor(ql_data)

    # make interpolated structure factor
    structure_factor_interpolated = sc.structure.Interpolated(s_data, ql_data)

    # make model (we specify volume_fraction and particle to avoid warnings
    # about not being able to calculate transport length).  Also need to
    # explicitly calculate effective index.
    index_external = sc.EffectiveIndex.from_particle(sphere, volume_fraction,
                                                   index_matrix)
    model = sc.model.FormStructureModel(sphere.form_factor,
                                        structure_factor_interpolated,
                                        sphere.radius_q,
                                        index_external, index_medium,
                                        particle=sphere,
                                        volume_fraction=volume_fraction)

    refl = sc.model.reflection(model, wavelengths, thickness=thickness)
    reflectance_expected = [0.02776632370015263, 0.025862410582306178,
                            0.02804132579281817, 0.029567824927529483,
                            0.02883201740020668, 0.02489322299891402,
                            0.025529207080894668, 0.0313209850678431,
                            0.034468516429692606, 0.031091754929536804,
                            0.026184798431381887, 0.025578270586409414,
                            0.029741968447070125, 0.03553369792759859,
                            0.039927975180883306, 0.04145348535377456,
                            0.040166711576661615, 0.037305165165199786,
                            0.03432092904706069, 0.03218808662896649]

    # squeeze out the singlet volume fraction dimension before comparing
    assert_almost_equal(refl.reflectance.squeeze(),
                        reflectance_expected)

    # calculate reflectance from Monte Carlo model
    seed = 1
    rng = np.random.RandomState([seed])
    ntrajectories = 500
    nevents = 500
    wavelengths = sc.Quantity(np.arange(400, 800, 20), "nm")
    radius = sc.Quantity("0.5 um")
    volume_fraction = 0.5
    sphere = sc.Sphere(index_particle, radius)
    boundary = "film"
    thickness = sc.Quantity("50 um")

    ql_data = np.arange(0.001, 75, 0.1)
    structure_factor = sc.structure.PercusYevick(volume_fraction)
    s_data = structure_factor(ql_data)

    reflectance = xr.DataArray(np.zeros((wavelengths.size, 1)),
                               coords={"wavelength":
                                       wavelengths.to_preferred().magnitude,
                                       "volume_fraction": [volume_fraction]})
    for i in range(wavelengths.size):

        sim = mc.Simulation(model, wavelengths[i], nevents, ntrajectories,
                            boundary, rng=rng)
        sim.run()

        reflectance_i, _ = det.calc_refl_trans(sim, thickness)
        reflectance[i] = reflectance_i.squeeze(drop=True)

    reflectance_expected = [0.7990764415171167, 0.798232449498304,
                            0.7448337289557644, 0.7845984953671274,
                            0.7648794482547352, 0.7697354119607052,
                            0.7264003775765137, 0.7111825296973595,
                            0.764524597667098, 0.7268486482897827,
                            0.710612919128875, 0.6805917511005012,
                            0.6788456949779975, 0.6737847810763264,
                            0.7245807269172537, 0.7197844777627377,
                            0.6788992818726407, 0.6793757453618912,
                            0.6569174696607457, 0.6541464506088603]

    assert_almost_equal(reflectance.to_numpy().squeeze(), reflectance_expected)
