# Copyright 2016, Vinothan N. Manoharan, Victoria Hwang, Solomon Barkley,
# Annie Stephenson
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
Tests for the montecarlo model (in structcol/montecarlo.py).  Tests of
calculated reflectance are in test_detector.py

.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
.. moduleauthor:: Solomon Barkley <barkley@g.harvard.edu>
.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>
.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

import structcol as sc
from .. import montecarlo as mc
from .. import detector as det
import numpy as np
import xarray as xr
from numpy.testing import assert_equal, assert_almost_equal, assert_allclose
import pytest
from pymie import mie


class TestSampling():
    """Tests of the discrete sampling algorithm that replaces numpy
    rng.choice()

    """
    def test_choice_1d(self):
        """Test that sc.choice() returns the same results as rng.choice() for a
        1D probability vector

        """
        num_samples = 100

        # assign linearly increasing probabilities
        num_choices = 53
        p = np.linspace(0, 1, num_choices)
        p = p/p.sum()

        seed = 1
        rng = np.random.default_rng([seed])
        rng_choices = rng.choice(num_choices, num_samples, p=p)

        # reseed before sampling with function in montecarlo.py
        seed = 1
        rng = np.random.default_rng([seed])
        sc_choices = sc.choice(num_choices, num_samples, p, rng=rng)

        assert_equal(sc_choices, rng_choices)

    def test_choice_multidimensional(self):
        """Test that sc.choice() returns the same results as rng.choice() for a
        multidimensional probability distribution

        """
        nevents = 15
        ntraj = 23

        # assign random probabilities in 3D array
        seed = 1
        rng = np.random.default_rng([seed])
        num_choices = 31
        p = rng.random((nevents, ntraj, num_choices))
        # normalize
        p = p/p.sum(axis=-1)[..., np.newaxis]

        # use loop to generate samples from rng.choice()
        seed = 1
        rng = np.random.default_rng([seed])
        rng_choices = np.zeros((nevents, ntraj))
        for i in range(nevents):
            for j in range(ntraj):
                rng_choices[i,j] = rng.choice(num_choices, p=p[i, j, :])

        # vectorized version using sc.choice()
        seed = 1
        rng = np.random.default_rng([seed])
        sc_choices = sc.choice(num_choices, (nevents, ntraj), p, rng)

        assert_equal(sc_choices, rng_choices)


class TestSimulation():
    """Tests for the Simulation class and methods

    """
    # Define a system to be used for the tests
    nevents = 3
    ntrajectories = 4
    radius = sc.Quantity('150.0 nm')
    volume_fraction = 0.5

    angles = sc.Quantity(np.linspace(0.01, np.pi, 200), 'rad')
    wavelen = sc.Quantity('400.0 nm')
    index_particle = sc.ConstantIndex(1.5)
    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.ConstantIndex(1.0)
    index_medium = sc.ConstantIndex(1.0)

    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)
    n_sample = model.index_external(wavelen)

    # Index of the scattering event and trajectory corresponding to the reflected
    # photons
    refl_index = np.array([2, 0, 2])

    def test_sampling(self):
        # Test that calc_scat() runs. Since this test just looks to see whether
        # sampling angles and steps works, it's better if we don't give it a
        # seeded random number generator, so that we can ensure that sampling
        # works with the default generator.
        sim = mc.Simulation(self.model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")

        # Test that 'sample_angles' runs
        sim.sample_angles()

        # Test that 'sample_step' runs
        sim.sample_step()

        # Test that 'run' works
        sim.run()

    def test_sample_angles_rayleigh(self):
        """Test that the sampler for the 2D phase function (which samples
        angles for the fields MC model) produces the correct marginal
        distributions for the sampled angles.

        We marginalize the samples over theta or phi and compare their means to
        the means of the marginal distributions calculated analytically. To
        make the math straightforward, we compare to the results for a small
        sphere in the Rayleigh limit in the dilute limit (structure factor =
        1).

        The phase function is the differential scattering cross section,
        normalized by the scattering cross section (B&H p. 72 top paragraph):

            p(theta, phi) = (1/C_sca) dC_sca/dOmega = |X|^2 / (k^2 C_sca),

        where X is the vector scattering amplitude. For incident light
        polarized along x, with phi measured from the x axis (B&H eq. 4.75 and
        p. 121),

            |X|^2 = |S2(theta)|^2 cos^2(phi) + |S1(theta)|^2 sin^2(phi).

        In the Rayleigh limit, S1 = 3/2 a_1 and S2 = 3/2 a_1 cos(theta) (B&H
        eq. 5.4), where a_1 is a constant.  That makes sense, because for a
        dipole illuminated by x-polarized light, the intensity in the parallel
        channel is proportional to cos^2(theta) and the intensity in the
        perpendicular channel is constant.  Thus |X|^2 is proportional to

            cos^2(theta) cos^2(phi) + sin^2(phi) = 1 - sin^2(theta) cos^2(phi)

        Substituting cos^2(theta) = 1 - sin^2(theta) and using cos^2(phi) +
        sin^2(phi) = 1, then normalizing by the integral over the sphere, gives

            p(theta, phi) = 3/(8 pi) (1 - sin^2(theta) cos^2(phi))

        Integrating over theta with the solid-angle element sin(theta) dtheta
        dphi gives the marginal distribution of phi,

            f(phi) = (1 - cos(2 phi)/2) / (2 pi),

        so <cos(2 phi)> = -1/4. Integrating over phi gives the marginal
        distribution of theta,

            f(theta) = 3/8 (1 + cos^2(theta)) sin(theta),

        so <cos^2(theta)> = 2/5.

        """
        wavelen = sc.Quantity('600.0 nm')
        # size parameter about 0.05 to be close to Rayleigh limit
        sphere = sc.Sphere(sc.ConstantIndex(1.5), sc.Quantity('5.0 nm'))
        # dilute, so that the structure factor is 1
        model = sc.model.HardSpheres(sphere, 1e-6, sc.ConstantIndex(1.0),
                                     sc.ConstantIndex(1.0))
        # 2 events give one sampled event per trajectory, so we get 20000
        # samples
        sim = mc.Simulation(model, wavelen, 2, 20000, "film", fields=True,
                            rng=np.random.default_rng(1))
        angles = sim.sample_angles()

        # compare means of sampled angles to the means of the analytical
        # marginal distributions. For 20000 samples, the standard errors on the
        # means are 0.005 for cos(2 phi) and 0.002 for cos^2(theta), and the
        # tolerances are about 4 standard errors
        assert_allclose(np.cos(2*angles.phi).mean(), -1/4, atol=0.02)
        assert_allclose((np.cos(angles.theta)**2).mean(), 2/5, atol=0.01)


    @pytest.mark.parametrize("reset", [True, False])
    def test_initialization(self, reset):
        """Ensure that trajectory shapes are correct and that initial values are
        inserted where they should be

        """
        sim = mc.Simulation(self.model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")
        if reset:
            sim.reset()
        # check for correct shapes in both trajectory object and initial state
        assert sim.traj.sizes["component"] == 3
        assert sim.traj.sizes["event"] == self.nevents + 1
        assert sim.traj.sizes["trajectory"] == self.ntrajectories
        assert "event" not in sim.initial_state.sizes
        assert sim.initial_state.sizes["trajectory"] == self.ntrajectories
        # make sure all the coords in the sample index have been passed through
        # (should include wavelength and volume fraction)
        for coord in self.n_sample.coords:
            assert coord in sim.traj.coords
            assert coord in sim.initial_state

        xr.testing.assert_equal(sim.traj.sel(event=0), sim.initial_state)

    def test_simulation(self):
        """Tests that the Simulation object initializes and that
        Simulation.absorb(), Simulation.scatter(), and Simulation.move() return
        correct results.

        """
        # Initialize runs
        nevents = 2
        ntrajectories = 3

        # Create a Simulation object
        sim = mc.Simulation(self.model, self.wavelen, nevents, ntrajectories,
                            "film")

        # Test the absorb function
        sim.mu_abs = (1/sc.Quantity(10.0, 'um')).to_preferred().magnitude
        # step size is 1 in all events and trajectories
        step = xr.DataArray([[1, 1, 1], [1, 1, 1]],
                            coords={"event": range(nevents),
                                    "trajectory": range(ntrajectories)})
        sim.absorb(step)
        # since step size is given (not sampled), this test should produce a
        # deterministic result
        assert_almost_equal(sim.traj["weight"]
                            .squeeze(drop=True).to_numpy(),
                            np.array([[ 1.0, 1.0, 1.0],
                                      [ 0.90483742,  0.90483742,  0.90483742],
                                      [ 0.81873075,  0.81873075,  0.81873075]]))

        # Make up some test theta and phi. Note that event 0 is assumed to be
        # propagation straight into the film, so we specify only event 1
        theta = xr.DataArray([[np.pi, np.pi, np.pi]],
                             coords = {"event": [1],
                                       "trajectory": range(ntrajectories)})
        phi = xr.DataArray([[0., 0., 0.]], coords=theta.coords)

        angles = xr.Dataset({"theta": theta, "phi": phi})

        # Test the scatter function. Should also produce a deterministic result
        sim.scatter(angles)

        # Expected propagation directions
        kx = np.array([[0., 0., 0.], [0., 0., 0.]])
        ky = np.array([[0., 0., 0.], [0., 0., 0.]])
        kz = np.array([[1., 1., 1.], [-1., -1., -1.]])
        k = np.array([kx, ky, kz])

        # sin(pi) is 1.2e-16 rather than 0 in floating point, so kx differs
        # from 0 by about that much
        assert_allclose(sim.traj["direction"].dropna("event")
                        .squeeze(drop=True).to_numpy(),
                        k, atol=1e-15)

        # Test the move function.  Should also produce a deterministic result since
        # step sizes are given.
        sim.move(step)
        assert_equal(sim.traj["position"].sel(component="z")
                     .squeeze(drop=True),
                     np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))

        # check to make sure there are NaNs in the direction after the final
        # event (we keep track of the end position of the trajectory at
        # nevents+1 but not the direction)
        direction = sim.traj["direction"].isel(event=-1).to_numpy().squeeze()
        assert_equal(direction, np.full_like(direction, np.nan))

    def test_hard_sphere_mixture(self):
        """Tests that a simulation of a mixture with a single monodisperse
        species has the same scattering coefficient and phase function as one
        of a hard-sphere liquid of the same spheres.

        """
        dist = sc.SphereDistribution(self.sphere, 1.0, 0)
        mixture_model = sc.model.HardSphereMixture(dist, self.volume_fraction,
                                                   self.index_matrix,
                                                   self.index_medium)
        sim = mc.Simulation(mixture_model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")
        sim_hs = mc.Simulation(self.model, self.wavelen, self.nevents,
                               self.ntrajectories, "film")

        # The two models calculate the Percus-Yevick structure factor with
        # different formulas, whose roundoff errors grow at small q<d>. At the
        # smallest angle used in the simulation (0.01 rad), they differ by
        # about 3e-8
        assert_allclose(sim.mu_scat.to_numpy(), sim_hs.mu_scat.to_numpy(),
                        rtol=1e-9)
        assert_allclose(sim.p.to_numpy(), sim_hs.p.to_numpy(), rtol=1e-7)

        # fine roughness and tracking fields are not supported
        with pytest.raises(NotImplementedError):
            mc.Simulation(mixture_model, self.wavelen, self.nevents,
                          self.ntrajectories, "film", fine_roughness=0.5)
        with pytest.raises(NotImplementedError):
            mc.Simulation(mixture_model, self.wavelen, self.nevents,
                          self.ntrajectories, "film", fields=True)


class TestAbsorption():
    """Tests of the absorption coefficient used in the Monte Carlo simulation

    """
    wavelen = sc.Quantity(np.array([400., 550., 700.]), "nm")
    wavelen_da = xr.DataArray(wavelen.to_preferred().magnitude,
                              coords={sc.Coord.WAVELEN:
                                      wavelen.to_preferred().magnitude})
    nevents = 2
    ntrajectories = 2

    # homogeneous particle with significant absorption and core-shell with
    # significant absorption in the core
    homogeneous = sc.Sphere(sc.ConstantIndex(1.59 + 0.01j),
                            sc.Quantity(150, "nm"))
    core_shell = sc.Sphere([sc.ConstantIndex(1.59 + 0.05j),
                            sc.ConstantIndex(1.45)],
                           sc.Quantity([100, 150], "nm"))

    @pytest.mark.parametrize("sphere", [homogeneous, core_shell])
    def test_dilute_absorbing_spheres(self, sphere):
        """Test that for a dilute suspension of absorbing spheres in a
        nonabsorbing matrix, the absorption coefficient is the number density
        times the absorption cross section of a sphere from Mie theory. The
        spheres are large enough that the cross section differs from its
        quasistatic (dipole) value by about 20-25%. The effective index, which
        is calculated from a quasistatic effective-medium theory, does not
        account for this difference.  So the absorption coefficient calculated
        by structcol must rely on more than the effective-medium calculation.

        """
        volume_fraction = 1e-4
        index_matrix = sc.index.water
        model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                     sc.index.vacuum)
        sim = mc.Simulation(model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")

        n_matrix = index_matrix(self.wavelen)
        m = sc.index.ratio(sphere.n(self.wavelen), n_matrix)
        x = sc.size_parameter(n_matrix, sphere.radius_q)
        k = 2*np.pi*n_matrix/self.wavelen_da
        cabs = mie.calc_cross_sections(m.to_numpy(), x.to_numpy())[2]/k**2
        number_density = model.number_density.to_preferred().magnitude
        mu_abs = sim.mu_abs.isel({sc.Coord.VOLFRAC: 0}, drop=True)

        # rtol set by interactions between spheres, which change the absorption
        # by a relative amount of order the volume fraction
        xr.testing.assert_allclose(mu_abs, number_density*cabs,
                                   rtol=10*volume_fraction)

    @pytest.mark.parametrize("sphere, index_matrix",
        [(sc.Sphere(sc.ConstantIndex(1.59 + 0.01j), sc.Quantity(1, "nm")),
          sc.index.vacuum),
         (sc.Sphere(sc.index.polystyrene, sc.Quantity(1, "nm")),
          sc.ConstantIndex(1.33 + 0.01j))])
    def test_small_spheres(self, sphere, index_matrix):
        """Test that for homogeneous spheres much smaller than the wavelength,
        the absorption coefficient is determined by the imaginary part of the
        effective index at any volume fraction, as in a homogeneous absorbing
        medium. For particles that respond like dipoles, the effective-medium
        theory accounts for the absorption, including the effects of
        interactions between particles at high volume fraction, so the
        absorption coefficient should follow from the effective index alone.

        Layered spheres are not tested because currently the effective index
        treats each layer as a separate component, which does not give the
        dipole response of a layered sphere.

        """
        volume_fraction = np.array([0.1, 0.3, 0.55])
        model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                     sc.index.vacuum)
        sim = mc.Simulation(model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")

        n_eff = model.index_external(self.wavelen)
        mu_abs = 4*np.pi*n_eff.imag/self.wavelen_da

        # finite-size corrections to the absorption are of relative order
        # (ka)^2, which is about 4e-4 for a 1-nm sphere at 400 nm
        xr.testing.assert_allclose(sim.mu_abs, mu_abs, rtol=1e-3)

    def test_dilute_absorbing_mixture(self):
        """Test that for a dilute mixture of two species of absorbing spheres
        in a nonabsorbing matrix, the absorption coefficient is the sum of the
        number density of each species times its absorption cross section from
        Mie theory.  In the dilute limit, each species should absorb
        independently.

        """
        spheres = [sc.Sphere(sc.ConstantIndex(1.59 + 0.01j),
                             sc.Quantity(radius, "nm"))
                   for radius in [100, 200]]
        number_fractions = np.array([0.7, 0.3])
        dist = sc.SphereDistribution(spheres, number_fractions, [0, 0])
        volume_fraction = 1e-4
        index_matrix = sc.index.water
        model = sc.model.HardSphereMixture(dist, volume_fraction,
                                           index_matrix, sc.index.vacuum)
        sim = mc.Simulation(model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")

        n_matrix = index_matrix(self.wavelen)
        k = 2*np.pi*n_matrix/self.wavelen_da
        cabs = sum(fraction
                   * mie.calc_cross_sections(
                       sc.index.ratio(sphere.n(self.wavelen),
                                      n_matrix).to_numpy(),
                       sc.size_parameter(n_matrix,
                                         sphere.radius_q).to_numpy())[2]
                   for sphere, fraction in zip(spheres, number_fractions))
        cabs = cabs/k**2
        number_density = model.number_density.to_preferred().magnitude
        mu_abs = sim.mu_abs.isel({sc.Coord.VOLFRAC: 0}, drop=True)

        # rtol set by interactions between spheres, which change the absorption
        # by a relative amount of order the volume fraction
        xr.testing.assert_allclose(mu_abs, number_density*cabs,
                                   rtol=10*volume_fraction)

    @pytest.mark.xfail(strict=True)
    def test_dilute_energy_balance(self):
        """Test that for a dilute suspension of absorbing spheres in an
        absorbing matrix, the power that each sphere removes from the incident
        beam is accounted for by scattering and absorption in the simulation:
        (mu_scat + mu_abs - 2 Im(k_matrix))/N, where N is the number density,
        should equal the extinction cross section of a sphere in the matrix
        [Bohren and Gilra]. This requires that the scattering and absorption
        cross sections be normalized, like the extinction cross section, by
        the incident intensity at the center of the sphere, where the
        simulation evaluates the weight of the packet.

        """
        volume_fraction = 1e-4
        index_matrix = sc.ConstantIndex(1.33 + 0.01j)
        sphere = self.homogeneous
        model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                     sc.index.vacuum)
        sim = mc.Simulation(model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")

        n_matrix = index_matrix(self.wavelen)
        m = sc.index.ratio(sphere.n(self.wavelen), n_matrix)
        x = sc.size_parameter(n_matrix, sphere.radius_q)
        k = 2*np.pi*n_matrix/self.wavelen_da
        cext = (mie.calc_cross_sections(m.to_numpy(), x.to_numpy())[1]
                / np.abs(k)**2)
        number_density = model.number_density.to_preferred().magnitude
        mu_ext = (sim.mu_scat + sim.mu_abs).isel({sc.Coord.VOLFRAC: 0},
                                                 drop=True)
        cext_sim = (mu_ext - 2*k.imag)/number_density

        # rtol set by interactions between spheres, which change the
        # extinction by a relative amount of order the volume fraction
        xr.testing.assert_allclose(cext_sim, cext, rtol=10*volume_fraction)

    def test_particle_requires_effective_index(self):
        """Test that the absorption coefficient of a model with an absorbing
        particle cannot be calculated if the external index is not an
        effective index, since the correction to the absorption assumes that
        it is.

        """
        sphere = self.homogeneous
        model = sc.model.FormStructureModel(sphere.form_factor, None,
                                            sphere.radius_q,
                                            sc.ConstantIndex(1.33),
                                            sc.index.vacuum, particle=sphere,
                                            volume_fraction=0.1)
        with pytest.raises(ValueError):
            model.absorption_coefficient(self.wavelen)

    @pytest.mark.parametrize("model",
        [sc.model.HardSpheres(sc.Sphere(sc.index.polystyrene,
                                        sc.Quantity(150, "nm")),
                              np.array([0.1, 0.55]), sc.index.water,
                              sc.index.vacuum),
         sc.model.HardSphereMixture(
             sc.SphereDistribution([sc.Sphere(sc.index.polystyrene,
                                              sc.Quantity(radius, "nm"))
                                    for radius in [100, 150]],
                                   [0.5, 0.5], [0.05, 0]),
             0.5, sc.index.water, sc.index.vacuum)])
    def test_nonabsorbing(self, model):
        """Test that the absorption coefficient is exactly zero when no
        component absorbs. Roundoff can make the Mie absorption cross section
        of a nonabsorbing sphere slightly negative, and a negative absorption
        coefficient makes the weights in the simulation grow without bound.

        """
        sim = mc.Simulation(model, self.wavelen, self.nevents,
                            self.ntrajectories, "film")
        assert np.all(sim.mu_abs == 0)


class TestVectorization():
    """Tests that Simulations vectorize over wavelength and volume fraction

    """
    # Define a system to be used for the tests
    nevents = 20
    ntrajectories = 10000
    radius = sc.Quantity("150.0 nm")
    volume_fraction = 0.5

    num_wavelen = 10
    wavelen = sc.Quantity(np.linspace(400, 800, num_wavelen), "nm")
    thickness = sc.Quantity(10, "um")

    index_particle = sc.ConstantIndex(1.5)
    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.ConstantIndex(1.0)
    index_medium = sc.ConstantIndex(1.0)

    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    @pytest.mark.parametrize("boundary, fields", [("film", False),
                                                  ("film", True),
                                                  ("sphere", False)])
    def test_vectorized_mc(self, boundary, fields):
        """Tests that Monte Carlo simulations vectorize over wavelength
        """
        # we'll use the default RNG here (more advanced than
        # np.random.RandomState) since we're not comparing to previously
        # simulated values
        seed = 1
        rng = np.random.default_rng([seed])

        if boundary == "film":
            sample_diameter = None
        else:
            sample_diameter = sc.Quantity(10, "um")

        # reduce trajectories for fields simulation
        if fields is True:
            nevents = 20
            ntrajectories = 1000
            # set max 15% error for this number of trajectories
            tolerance = 0.15
        else:
            nevents = self.nevents
            ntrajectories = self.ntrajectories
            # with larger number of trajectories, tolerance is tighter
            tolerance = 0.05

        # we set incidence_theta_data and incidence_phi_data so that random
        # numbers are not generated for angles
        incidence_theta_data = np.zeros(ntrajectories)
        incidence_phi_data = np.zeros(ntrajectories)

        # vectorized simulation
        sim_vec = mc.Simulation(self.model, self.wavelen, nevents,
                                ntrajectories, boundary=boundary,
                                fields=fields,
                                sample_diameter=sample_diameter,
                                incidence_theta_data=incidence_theta_data,
                                incidence_phi_data=incidence_phi_data,
                                rng=rng)

        # ensure that simulation runs when vectorized over wavelength
        sim_vec.run()

        # reseed RNG before doing comparisons
        rng = np.random.default_rng([seed])

        # do looped calculation
        looped_initials = []
        traj_loop = []
        reflectance_loop = []
        transmittance_loop = []

        for i in range(self.num_wavelen):
            sim_loop = mc.Simulation(self.model, self.wavelen[i], nevents,
                                     ntrajectories, boundary=boundary,
                                     fields=fields,
                                     sample_diameter=sample_diameter,
                                     incidence_theta_data=incidence_theta_data,
                                     incidence_phi_data=incidence_phi_data,
                                     rng=rng)
            sim_loop.run()
            looped_initials.append(sim_loop.initial_state)
            traj_loop.append(sim_loop.traj)

            refl, trans = det.calc_refl_trans(sim_loop, self.thickness)
            reflectance_loop.append(refl)
            transmittance_loop.append(trans)

        looped_initials = xr.concat(looped_initials, sc.Coord.WAVELEN)
        traj_loop = xr.concat(traj_loop, sc.Coord.WAVELEN)
        reflectance_loop = xr.concat(reflectance_loop, sc.Coord.WAVELEN)
        transmittance_loop = xr.concat(transmittance_loop, sc.Coord.WAVELEN)

        # test that dimensions and sizes are the same
        assert sim_vec.initial_state.sizes == looped_initials.sizes

        # initial states should be the same only for the first wavelength;
        # other wavelengths will have the same initial state for the vectorized
        # calculation and different initial states for the looped calculation
        xr.testing.assert_equal(sim_vec.initial_state.isel(wavelength=0),
                                looped_initials.isel(wavelength=0))

        # ensure initial states are in fact the same for each wavelength in the
        # vectorized calculation
        diff = sim_vec.initial_state-sim_vec.initial_state.isel(wavelength=0)
        xr.testing.assert_equal(diff, xr.zeros_like(diff))

        # check that vectorized and loop calculations are within a few percent
        refl_vec, trans_vec = det.calc_refl_trans(sim_vec, self.thickness)
        xr.testing.assert_allclose(refl_vec, reflectance_loop, rtol=tolerance)
        xr.testing.assert_allclose(trans_vec, transmittance_loop,
                                   rtol=tolerance)

        # check that vectorized calc_refl_trans gives same results as loop
        # (we do this by inserting the concatenated trajectories from the
        # looped calculations into the vectorized Simulation object, then
        # running calc_refl_trans()
        sim_vec.traj = traj_loop
        reflectance, transmittance = det.calc_refl_trans(sim_vec,
                                                        self.thickness)
        xr.testing.assert_equal(reflectance, reflectance_loop)
        xr.testing.assert_equal(transmittance, transmittance_loop)
