# Copyright 2016, Vinothan N. Manoharan, Annie Stephenson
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
Tests for the montecarlo model (in structcol/montecarlo.py)

.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>
.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

import structcol as sc
from structcol import montecarlo as mc
from structcol import event_distribution as ed
from structcol import detector as det
import numpy as np
import xarray as xr
from numpy.testing import (assert_equal, assert_almost_equal,
                           assert_array_less, assert_allclose)


class TestEventDistribution():
    """Tests for the functions in event_distribution.py. This class sets up a
    simulation on a film of particles and runs it.

    """
    # Monte Carlo parameters
    ntrajectories = 300
    # number of scattering events in each trajectory
    nevents = 30

    # source/detector properties
    wavelength = sc.Quantity(np.array(550.0), "nm")

    # sample properties
    particle_radius = sc.Quantity("140.0 nm")
    volume_fraction = 0.56
    thickness = sc.Quantity("10.0 um")
    boundary = "film"

    # indices of refraction
    index_particle = sc.index.polystyrene
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum
    n_medium = index_medium(wavelength)

    # Calculate the phase function and scattering and absorption coefficients
    # from the single scattering model (this absorption coefficient is of the
    # scatterer, not of an absorber added to the system)
    particle = sc.Sphere(index_particle, particle_radius)
    model = sc.model.HardSpheres(particle, volume_fraction, index_matrix,
                                 index_medium)

    # set up a seeded random number generator that will give consistent results
    # between numpy versions.
    seed = 1
    rng = np.random.RandomState([seed])

    # Initialize and run the simulation
    sim = mc.Simulation(model, wavelength, nevents, ntrajectories, boundary,
                        rng=rng)
    sim.run()

    trajectories = sim.traj

    # Calculate the effective refractive index of the sample
    n_sample = model.index_external(wavelength)

    refl_indices, trans_indices, stuck_indices, tir_indices,\
        inc_refl_per_traj,_,_, refl_per_traj, trans_per_traj,\
        trans_frac, refl_frac,\
        refl_fresnel,\
        trans_fresnel,\
        reflectance,\
        transmittance,\
        _,_ = det.calc_refl_trans(sim, thickness, return_extra = True)

    refl_events, trans_events = ed.calc_refl_trans_event(refl_per_traj,
                                                         inc_refl_per_traj,
                                                         trans_per_traj,
                                                         refl_indices,
                                                         trans_indices,
                                                         nevents)

    def test_refl_events(self):
        """
        Tests whether the event distribution is what we expect from a
        simulation on a film of particles.
        """
        # sum of refl_events should be less than reflectance because it doesn't
        # contain correction terms for fresnel (and stuck for cases where that
        # matters)
        assert_array_less(self.refl_events.sum("event"), self.reflectance)

        # trajectories always propagate into the sample for first event, so
        # none can be reflected
        refl_1 = self.refl_events.sel(event=1)
        assert_equal(refl_1, xr.zeros_like(refl_1))

        # trajectories cannot be transmitted at interface before first
        # scattering event
        trans_0 = self.trans_events.sel(event=0)
        assert_equal(trans_0, xr.zeros_like(trans_0))

        # test that reflectance matches
        R_expected = 0.19767503408872927

        assert_almost_equal(self.reflectance, R_expected)

        # now check event distribution
        refl_events_expected = [0.0194201213692633, 0.0, 0.009838531797503625,
                                0.0272294324878385, 0.019608754928590263,
                                0.01821648561859069, 0.02178649793880284,
                                0.013076365975009968, 0.02257977666835093,
                                0.012791062473730217, 0.0031877280748767974,
                                0.0065562984429415345, 0.0032379788378444677,
                                0.0, 0.0, 0.0, 0.0, 0.0029775675896183966, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        trans_events_expected = [0.0, 0.5723766084786257, 0.056159293825045135,
                                 0.04693043970184212, 0.021275781235312926,
                                 0.03142353289868044, 0.015377931981581161,
                                 0.018793038599449627, 0.009640972554827256,
                                 0.0, 0.005976159426754006,
                                 0.0028211937024884663, 0.0, 0.0, 0.0, 0.0,
                                 0.006367204933268167, 0.0,
                                 0.003188225302505022, 0.0, 0.0, 0.0,
                                 0.003081064104588903, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        assert_allclose(self.refl_events.to_numpy().squeeze(),
                            refl_events_expected)
        assert_allclose(self.trans_events.to_numpy().squeeze(),
                            trans_events_expected)

    def test_fresnel_events(self):
        '''
        Tests whether the event distribution is what we expect from a
        simulation on a film of particles, using two types of corrections for
        fresnel-reflected trajectories.
        '''
        # test method 1: adding fresnel reflected weights to average event
        refl_events_fresnel_avg = \
            ed.calc_refl_event_fresnel_avg(self.refl_events, self.refl_indices,
                                           self.trans_indices,
                                           self.refl_fresnel,
                                           self.trans_fresnel,
                                           self.refl_frac, self.trans_frac,
                                           self.nevents)

        # values from before refactoring the calc_refl_event_fresnel_avg()
        # function to use xarray
        refl_events_fresnel_avg_expected = np.array([0.0194201213692633, 0.0,
                                                     0.009838531797503625,
                                                     0.036663551996783186,
                                                     0.02228425382138933,
                                                     0.020315039848285407,
                                                     0.023390913871540436,
                                                     0.014338829030687422,
                                                     0.023576757910558042,
                                                     0.014157242241772377,
                                                     0.003429886454393963,
                                                     0.006908821728851302,
                                                     0.00410476073767195,
                                                     0.0004981971724973787,
                                                     0.0001489454048858824,
                                                     0.00010718338314118381,
                                                     2.877983193848957e-05,
                                                     0.002999382591108244,
                                                     0.00018884169748188342,
                                                     0.0,
                                                     8.037429293076663e-05,
                                                     0.0, 0.0,
                                                     7.031942679902599e-05,
                                                     0.00018753549084688602,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0, 0.0, 0.0, 0.0, 0.0,
                                                     0.0])

        assert_allclose(refl_events_fresnel_avg.to_numpy().squeeze(),
                        refl_events_fresnel_avg_expected,
                        rtol=1e-14)

        # test method 2: adding fresnel reflected weights to sampled events
        pdf_refl, pdf_trans = ed.calc_pdf_scat(self.refl_events,
                                               self.trans_events, self.nevents)
        refl_events_fresnel_samp = \
            ed.calc_refl_event_fresnel_pdf(self.refl_events,
                                           pdf_refl, pdf_trans,
                                           self.refl_indices,
                                           self.trans_indices,
                                           self.refl_fresnel,
                                           self.trans_fresnel,
                                           self.refl_frac,
                                           self.trans_frac,
                                           self.nevents, rng=self.rng)

        refl_events_fresnel_samp_expected = [0.0194201213692633, 0.0,
                                             0.009838531797503625,
                                             0.039339050889582255,
                                             0.019640670175199593,
                                             0.019820901551328287,
                                             0.02178649793880284,
                                             0.015527443490614454,
                                             0.024440733785150874,
                                             0.012955888705210326,
                                             0.004450191130554251,
                                             0.00766495900193616,
                                             0.0036853847307917902,
                                             0.00010718338314118381,
                                             0.00030574213570991077,
                                             2.877983193848957e-05,
                                             5.0791279550056086e-05,
                                             0.003126512994504279, 0.0,
                                             2.1815001489847424e-05, 0.0,
                                             0.00018884169748188342,
                                             7.031942679902599e-05,
                                             0.00018753549084688602, 0.0, 0.0,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                             8.037429293076663e-05, 0.0, 0.0,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                             0.0, 0.0, 0.0, 0.0]

        # check that values match previous results
        assert_almost_equal(refl_events_fresnel_samp.to_numpy().squeeze(),
                            refl_events_fresnel_samp_expected)

        # next two tests should pass for any random number seed
        # check that average and sampling give same total
        assert_almost_equal(np.sum(refl_events_fresnel_avg),
                            np.sum(refl_events_fresnel_samp))

        # check that reflectance from monte carlo gives same as fresnel
        # reflected summed reflectance from event distribution
        # TODO these should be equal to more decimals. Need to look into this.
        assert_almost_equal(self.reflectance,
                            np.sum(refl_events_fresnel_avg), decimal=1)


    def test_tir_events(self):
        """Check that totally internally reflected trajectories match what we
        expect from a simulation on a film of particles.

        """
        tir_all,\
        tir_all_refl,\
        tir_single,\
        tir_single_refl,\
        tir_indices_single = ed.calc_tir(self.tir_indices, self.refl_indices,
                                         self.trans_indices,
                                         self.inc_refl_per_traj,
                                         self.n_sample, self.n_medium,
                                         self.boundary, self.trajectories,
                                         self.thickness)

        # the reflected tir's should always be less than total tir's
        assert_array_less(np.sum(tir_single_refl), np.sum(tir_single))
        assert_array_less(np.sum(tir_all_refl), np.sum(tir_all))

        # test against the values produced by event_distribution_tutorial
        # notebook.
        tir_all_expected = [0.0, 0.0, 0.08666105640938222,
                            0.049996763313105125, 0.01999870532524205,
                            0.02666494043365607, 0.009999352662621025,
                            0.006666235108414017, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        tir_all_refl_expected = [0.0, 0.0, 0.0, 0.005774208388690343,
                                 0.013009907038308278, 0.011519032857099595,
                                 0.018180851141047342, 0.013018636818639054,
                                 0.0191439271808191, 0.006446325396081339,
                                 0.0031552903260572904, 0.006531442756071144,
                                 0.00321666141928341, 0.0, 0.0, 0.0, 0.0,
                                 0.002898622009567492, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0]
        tir_single_expected = [0.0, 0.0, 0.08666105640938222, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0]
        tir_single_refl_expected = [0.0, 0.0, 0.0, 0.005774208388690343,
                                    0.009765427486338152, 0.006332360965503693,
                                    0.008857652896141032, 0.003266053940868692,
                                    0.0032336583281114342,
                                    0.006446325396081339, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        tir_indices_single_expected = [0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0,
                                       0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0,
                                       0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0,
                                       2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2,
                                       0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
                                       0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0,
                                       0]

        assert_allclose(tir_all.to_numpy().squeeze(), tir_all_expected)
        assert_allclose(tir_all_refl.to_numpy().squeeze(),
                        tir_all_refl_expected)
        assert_allclose(tir_single.to_numpy().squeeze(), tir_single_expected)
        assert_allclose(tir_single_refl.to_numpy().squeeze(),
                        tir_single_refl_expected)
        assert_allclose(tir_indices_single.to_numpy().squeeze(),
                        tir_indices_single_expected)

class TestEventDistributionWavelength():
    """Tests that MC simulations at different wavelengths return expected
    results. Based on the parameters, setup, and calculation in
    event_distribution_tutorial.ipynb.

    """
    ntrajectories = 300
    nevents = 20

    wavelengths = sc.Quantity(np.arange(400, 810, 20), "nm")

    particle_radius = sc.Quantity("140 nm")
    volume_fraction = 0.56
    thickness = sc.Quantity("10 um")
    boundary = "film"

    # indices of refraction
    index_particle = sc.index.polystyrene
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum
    n_medium = index_medium(wavelengths)

    particle = sc.Sphere(index_particle, particle_radius)
    model = sc.model.HardSpheres(particle, volume_fraction, index_matrix,
                                 index_medium)

    def test_event_distribution_wavelength_mc(self):
        """Test calculation of reflectance and event distribution at several
        wavelengths.

        """
        seed = 1
        rng = np.random.RandomState([seed])

        # run monte carlo, vectorized over wavelength
        sim = mc.Simulation(self.model, self.wavelengths, self.nevents,
                            self.ntrajectories, self.boundary, rng=rng)
        sim.run()

        ################### Calculate reflection and transmission
        trajectories = sim.traj
        refl_indices, trans_indices, stuck_indices, tir_indices,\
            inc_refl_per_traj,_,_, refl_per_traj, trans_per_traj,\
            trans_frac, refl_frac,\
            refl_fresnel, trans_fresnel,\
            reflectance, transmittance,\
            _,_ = det.calc_refl_trans(sim, self.thickness,
                                      return_extra = True)

        ################### Calculate event distributions ####################
        refl_events, trans_events = \
            ed.calc_refl_trans_event(refl_per_traj, inc_refl_per_traj,
                                     trans_per_traj, refl_indices,
                                     trans_indices, self.nevents)

        # total internal reflection
        n_sample = self.model.index_external(self.wavelengths)
        tir_all_events,\
            tir_all_refl_events,\
            tir_single_events,\
            tir_single_refl_events,\
            tir_indices_single_events = ed.calc_tir(tir_indices,
                                                    refl_indices,
                                                    trans_indices,
                                                    inc_refl_per_traj,
                                                    n_sample,
                                                    self.n_medium,
                                                    self.boundary,
                                                    trajectories,
                                                    self.thickness)

        R_expected = [0.4110333845237717, 0.46544428246842307,
                      0.3998190591996078, 0.35835844764072006,
                      0.399333027566104, 0.2712184131909029,
                      0.2367778855107216, 0.2093220358855978,
                      0.19404978822173344, 0.2320293379388683,
                      0.2169657049921283, 0.23124231803630402,
                      0.2874473142391496, 0.24396002947239265,
                      0.1777988460326413, 0.13881954506899433,
                      0.12972271575086486, 0.1176016346918268,
                      0.07788983404395172, 0.1175591995028192,
                      0.09751774349762271]

        # Because we specify a seed for the rng, the stored values should be
        # reproduced exactly on the same platform. The tolerance allows for
        # roundoff on other platforms.
        assert_allclose(reflectance.to_numpy().squeeze(), R_expected,
                        rtol=1e-12)

        tir_sum_expected = [0.015590895844885586, 0.011725453445981254,
                            0.019305587192211697, 0.012037476549358894,
                            0.031893456991360335, 0.018933671011469443,
                            0.030468569016755296, 0.03727339814401589,
                            0.05321670279818504, 0.05000668024113005,
                            0.042102975711814705, 0.022363358214831267,
                            0.030123123477913055, 0.02520799680489234,
                            0.009581863902602721, 0.022798415722743513,
                            0.018344690926118522, 0.01632383879452364,
                            0.006518730239745983, 0.030975875198601448,
                            0.012331881571368048]

        # same tolerance as for the reflectance
        assert_allclose((tir_single_refl_events.sum("event"))
                        .to_numpy().squeeze(),
                        tir_sum_expected, rtol=1e-12)

    def test_event_distribution_angle_mc(self):
        """As in test_event_distribution_wavelength_mc(), but tests
        reflectance and event distribution as a function of angle.

        """
        seed = 1
        rng = np.random.RandomState([seed])

        nevents = 30
        wavelength = sc.Quantity(np.array(550.0), "nm")

        theta_range = sc.Quantity(np.arange(125., 150, 2), "degrees")

        refl_events_list = []
        reflectance_list = []

        # Initialize the simulation
        sim = mc.Simulation(self.model, wavelength, nevents,
                            self.ntrajectories, self.boundary, rng=rng)

        # Create step size distribution
        step = sim.sample_step()

        for j in range(theta_range.size):
            # Generate a matrix of all the randomly sampled angles first
            angles = sim.sample_angles()

            # need nevents-1 because the first event doesn't involve a change in
            # direction.
            theta = (np.ones((nevents-1, self.ntrajectories))
                     * theta_range[j].to('rad').magnitude)

            # broadcast to correct coordinates
            angles["theta"] = (xr.ones_like(angles["phi"])
                               * xr.DataArray(theta,
                                              dims=["event", "trajectory"]))

            # reset sim to initial conditions
            sim.reset()

            # Run photons
            sim.absorb(step)
            sim.scatter(angles)
            sim.move(step)

            ################### Calculate reflection and transmition
            refl_indices, trans_indices, stuck_indices, tir_indices,\
                inc_refl_per_traj,_,_, refl_per_traj, trans_per_traj,\
                trans_frac, refl_frac,\
                refl_fresnel, trans_fresnel,\
                reflectance, _,_,_= det.calc_refl_trans(sim, self.thickness,
                                                        return_extra = True)

            reflectance_list.append(reflectance)

            ################### Calculate event distribution #####################

            refl_events, trans_events = \
                ed.calc_refl_trans_event(refl_per_traj, inc_refl_per_traj,
                                         trans_per_traj,
                                         refl_indices,
                                         trans_indices,
                                         nevents)

            refl_events_list.append(refl_events)

        refl_events = xr.concat(refl_events_list, "wavelength", join="outer")

        # test only the reflectance after a single scattering event (as a function
        # of theta)
        single_scat_exp = [0.0, 0.0, 0.0, 0.09974426350612026,
                           0.25118066985708576, 0.2722522111225256,
                           0.2804520567677616, 0.28531679318257497,
                           0.29105264855840757, 0.2927140372185537,
                           0.2970475654200059, 0.2978873193745992,
                           0.2982835378340286]

        assert_almost_equal(refl_events.sel(event=2).to_numpy().squeeze(),
                            single_scat_exp)
