# Copyright 2018, Vinothan N. Manoharan, Annie Stephenson, Victoria Hwang,
# Solomon Barkley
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
Tests for the montecarlo model for sphere geometry (in
structcol/montecarlo.py). Also makes use of phase_func_sphere.py.

.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
.. moduleauthor:: Solomon Barkley <barkley@g.harvard.edu>
.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>

"""

import structcol as sc
from structcol import phase_func_sphere as pfs
from .. import montecarlo as mc
from .. import detector as det
import numpy as np
import xarray as xr
from numpy.testing import assert_almost_equal, assert_equal, assert_allclose
import pytest


# Define a system to be used for the tests
nevents = 3
ntrajectories = 4
radius = sc.Quantity('150.0 nm')
assembly_radius = 5
volume_fraction = 0.5
angles = sc.Quantity(np.linspace(0.01,np.pi, 200), 'rad')
wavelen = sc.Quantity('400.0 nm')
index_particle = sc.ConstantIndex(1.5)
index_matrix = sc.ConstantIndex(1.0)

sphere = sc.Sphere(index_particle, radius)

# Index of the scattering event and trajectory corresponding to the reflected
# photons
refl_index = np.array([2,0,2])

def test_calc_refl_trans():
    # this test should give deterministic results
    index_small_n = sc.ConstantIndex(1.0)
    index_large_n = sc.ConstantIndex(2.0)
    index_medium = sc.index.vacuum

    # test absoprtion and stuck without fresnel
    z_pos = np.array([[0,0,0,0],[1,1,1,1],[-1,11,2,11],[-2,12,4,12]],
                     dtype=float)
    x_pos = np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], dtype=float)
    y_pos = np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], dtype=float)
    nevents = z_pos.shape[0] - 1
    ntrajectories = z_pos.shape[1]
    pos_coords = {"component": ["x", "y", "z"],
                  "event": range(nevents+1),
                  "trajectory": range(ntrajectories)}
    r0 = xr.DataArray([x_pos, y_pos, z_pos], coords=pos_coords)
    k0 = xr.zeros_like(r0.isel(event=slice(0, -1)))
    k0.loc["z"] = np.array([[1,1,1,1],[-1,1,1,1],[-1,1,1,1]])

    weights = xr.DataArray([[1., 1., 1., 1.],
                            [.8, .8, .9, .8],
                            [.7, .3, .7, 0],
                            [.1, .1, .5, 0]],
                           coords=r0.sel(component="x", drop=True).coords)
    trajectories = xr.Dataset({"position": r0,
                               "direction": k0,
                               "weight": weights})
    # other dimensions needed to specify trajectories Dataset
    expanded_dims = {"wavelength": [wavelen.to_preferred().magnitude],
                     "volume_fraction": [volume_fraction]}
    trajectories = trajectories.expand_dims(expanded_dims)

    # set up a dummy simulation and insert the trajectories
    # (index match particle so that effective index is same as matrix)
    particle = sc.Sphere(index_small_n, radius)
    model = sc.model.HardSpheres(particle, volume_fraction, index_small_n,
                                 index_medium)
    sim = mc.Simulation(model, wavelen, nevents, ntrajectories, "sphere",
                        sample_diameter = assembly_radius*2)
    sim.traj = trajectories

    refl, trans = det.calc_refl_trans(sim, assembly_radius)
    expected_trans_array = np.array([0., .3, 0.25, 0])/ntrajectories #calculated manually
    expected_refl_array = np.array([.7, 0., .25, 0.])/ntrajectories #calculated manually
    assert_almost_equal(refl, np.sum(expected_refl_array))
    assert_almost_equal(trans, np.sum(expected_trans_array))

    # test fresnel as well
    # (need to change index of sample to be higher than that of medium)
    particle = sc.Sphere(index_large_n, radius)
    model = sc.model.HardSpheres(particle, volume_fraction, index_large_n,
                                 index_medium)
    sim = mc.Simulation(model, wavelen, nevents, ntrajectories, "sphere",
                        sample_diameter = assembly_radius*2)
    sim.traj = trajectories

    refl, trans = det.calc_refl_trans(sim, assembly_radius)
    expected_trans_array = np.array([0.0345679, .25185185, 0.22222222, 0.])/ntrajectories #calculated manually
    expected_refl_array = np.array([.69876543, 0.12592593, 0.33333333, 0.11111111])/ntrajectories #calculated manually
    assert_almost_equal(refl, np.sum(expected_refl_array))
    assert_almost_equal(trans, np.sum(expected_trans_array))

    # test steps in z longer than sample thickness
    z_pos = np.array([[0,0,0,0],[1,1,14,12],[-1,11,2,11],[-2,12,4,12]],
                     dtype=float)
    r0 = xr.DataArray([x_pos, y_pos, z_pos], coords=pos_coords)
    trajectories = xr.Dataset({"position": r0,
                               "direction": k0,
                               "weight": weights})
    trajectories = trajectories.expand_dims(expanded_dims)

    # (go back to small index for matrix and particle)
    particle = sc.Sphere(index_small_n, radius)
    model = sc.model.HardSpheres(particle, volume_fraction, index_small_n,
                                 index_medium)
    sim = mc.Simulation(model, wavelen, nevents, ntrajectories, "sphere",
                        sample_diameter = assembly_radius*2)
    sim.traj = trajectories

    refl, trans= det.calc_refl_trans(sim, assembly_radius)
    expected_trans_array = np.array([0., .3, .9, .8])/ntrajectories #calculated manually
    expected_refl_array = np.array([.7, 0., 0., 0.])/ntrajectories #calculated manually
    assert_almost_equal(refl, np.sum(expected_refl_array))
    assert_almost_equal(trans, np.sum(expected_trans_array))

    # test tir
    z_pos = np.array([[0,0,0,0],[1,1,1,1],[-1,11,2,11],[-2,12,4,12]],
                     dtype=float)
    r0 = xr.DataArray([x_pos, y_pos, z_pos], coords=pos_coords)
    weights = xr.ones_like(r0.sel(component="x", drop=True))
    trajectories = xr.Dataset({"position": r0,
                               "direction": k0,
                               "weight": weights})
    trajectories = trajectories.expand_dims(expanded_dims)
    sim.traj = trajectories

    # ignore warning that too many trajectories did not exit the sample
    with pytest.warns(UserWarning, match = "Increase Nevents"):
        refl, trans = det.calc_refl_trans(sim, assembly_radius,
                                          run_fresnel_traj=True)
    # since the tir=True reruns the stuck trajectory, we don't know whether it will end up reflected or transmitted
    # all we can know is that the end refl + trans > 0.99
    assert_almost_equal(refl + trans, xr.ones_like(refl))

def test_get_angles_sphere():
    nevents = 3
    ntrajectories = 4
    z_pos = np.array([[0,0,0,0],[1,1,1,1],[-1,11,2,11],[-2,12,4,12]],
                     dtype=float)
    x_pos = np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,-0,0,0]], dtype=float)
    y_pos = np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], dtype=float)
    positions = xr.DataArray([x_pos, y_pos, z_pos],
                             coords = {"component": ["x", "y", "z"],
                                       "event": range(nevents + 1),
                                       "trajectory": range(ntrajectories)})

    kx = np.zeros((3,4), dtype=float)
    ky = np.zeros((3,4), dtype=float)
    kz = np.array([[1,1,1,1],[-1,1,1,1],[-1,1,1,1]], dtype=float)
    directions = xr.DataArray([kx, ky, kz],
                              coords=positions.isel(event=slice(0, -1)).coords)

    weights = xr.DataArray(np.ones((4, 4)),
                           coords =
                           positions.sel(component="x", drop=True).coords)

    trajectories = xr.Dataset({"position": positions,
                               "direction": directions,
                               "weight": weights})

    indices = xr.DataArray(np.array([1,1,1,1], dtype=float),
                           coords = {"trajectory": range(ntrajectories)})
    thetas, _ = det.get_angles(indices, 'sphere', trajectories, assembly_radius,
                               init_dir = 1)

    # indices are all 1, meaning to look at the 0th values of the k array
    assert_almost_equal(np.sum(thetas), 0)

def test_index_match():
    ntrajectories = 2
    nevents = 3
    wavelen = sc.Quantity('600.0 nm')
    radius = sc.Quantity('0.140 um')
    microsphere_radius = sc.Quantity('10.0 um')
    volume_fraction = sc.Quantity(0.55,'')
    index_particle = sc.ConstantIndex(1.6)
    index_matrix = sc.ConstantIndex(1.6)
    index_medium = sc.ConstantIndex(1.0)

    seed = 1
    rng = np.random.RandomState([seed])
    sphere = sc.Sphere(index_particle, radius)
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # initialize all at center top edge of the sphere going down
    r0_sphere = xr.DataArray(np.zeros((3, nevents+1, ntrajectories)),
                             coords = {"component": ["x", "y", "z"],
                                       "event": range(nevents+1),
                                       "trajectory": range(ntrajectories)})
    k0_sphere = xr.zeros_like(r0_sphere.isel(event=slice(0, -1)))
    k0_sphere[2,0,:] = 1
    W0_sphere = xr.ones_like(r0_sphere.sel(component="x", drop=True))

    # make dummy simulation object and replace trajectories in the object with
    # the ones that we've set up
    sim = mc.Simulation(model, wavelen, nevents, ntrajectories, "sphere",
                        sample_diameter = microsphere_radius*2, rng=rng)
    trajectories_sphere = xr.Dataset({"position": r0_sphere,
                                      "direction": k0_sphere,
                                      "weight": W0_sphere})
    expanded_dims = {"wavelength": [wavelen.to_preferred().magnitude],
                     "volume_fraction": [volume_fraction]}
    trajectories_sphere = trajectories_sphere.expand_dims(expanded_dims)
    sim.traj = trajectories_sphere

    # now run the simulation
    sim.run()

    # calculate reflectance
    refl_sphere, trans = det.calc_refl_trans(sim, microsphere_radius,
                                             run_fresnel_traj = True,
                                             max_stuck = 0.0001)

    # calculated by hand from fresnel infinite sum
    refl_fresnel_int = 0.053 # calculated by hand
    refl_exact = refl_fresnel_int + (1-refl_fresnel_int)**2*refl_fresnel_int/(1-refl_fresnel_int**2)

    # under index-matched conditions, the step sizes are huge (bigger than the
    # sample size), and the light is scattered into the forward direction. As a
    # result, the reflectance is essentially deterministic, even though the
    # seed is not set for the random number generator.
    assert_almost_equal(refl_sphere, refl_exact*xr.ones_like(refl_sphere),
                        decimal=3)

def test_reflection_sphere_mc():
    """
    Tests whether the reflectance is what we expect from a simulation on a
    sphere containing particles. The parameters, setup, and expected values
    come from the montecarlo_tutorial notebook (might need to set the seed in
    the notebook to get these values).
    """

    seed = 1
    rng = np.random.RandomState([seed])
    ntrajectories = 100
    nevents = 100
    wavelen = sc.Quantity('600 nm')
    radius = sc.Quantity('0.125 um')
    assembly_diameter = sc.Quantity('10 um')
    index_particle = sc.ConstantIndex(1.54)
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum
    boundary = 'sphere'

    sphere = sc.Sphere(index_particle, radius)
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # Initialize and run the simulation for a sphere
    sim = mc.Simulation(model, wavelen, nevents, ntrajectories, boundary,
                        plot_initial = False,
                        sample_diameter = assembly_diameter,
                        spot_size = assembly_diameter,
                        rng=rng)
    sim.run()

    # Calculate reflectance and transmittance without fresnel reflected
    # trajectories
    R, T = det.calc_refl_trans(sim, assembly_diameter, plot_exits = False)

    R_expected = 0.25860388928613126
    T_expected = 0.7413961107138687

    assert_almost_equal(R, R_expected)
    assert_almost_equal(T, T_expected)

    # test with Fresnel reflections
    # Calculate reflectance and transmittance
    # (need to pass rng here because run_fresnel_traj=True will run additional
    # MC simulations)
    R, T = det.calc_refl_trans(sim, assembly_diameter, run_fresnel_traj = True,
                               rng=rng)

    R_expected = 0.25154090615284663
    T_expected = 0.7484590938471533

    assert_almost_equal(R, R_expected)
    assert_almost_equal(T, T_expected)


@pytest.mark.slow
def test_multiscale_mc():
    """
    Tests whether the reflectance is what we expect from a simulation on a bulk
    collection of spheres containing particles. The parameters, setup, and
    expected values come from the multiscale_montecarlo_tutorial.ipynb notebook
    """

    seed = 1
    rng = np.random.RandomState([seed])

    wavelengths = sc.Quantity(np.arange(400., 801.,15),'nm')

    # Geometric properties of sample
    particle_radius = sc.Quantity('0.110 um')
    volume_fraction_particles = 0.5
    volume_fraction_bulk = 0.55
    sphere_boundary_diameter = sc.Quantity(10,'um')
    bulk_thickness = sc.Quantity('50 um')
    boundary = 'sphere'
    boundary_bulk = 'film'

    # Refractive indices
    index_particle = sc.index.vacuum
    index_matrix = sc.index.fused_silica + 9e-4*1j
    index_matrix_bulk = sc.index.vacuum
    n_matrix_bulk = index_matrix_bulk(wavelengths)
    index_medium = sc.index.vacuum

    particle = sc.Sphere(index_particle, particle_radius)

    # number of trajectories to run with a spherical boundary
    ntrajectories = 2000
    # number of scattering events for each trajectory in a spherical boundary
    nevents = 300
    # number of trajectories to run in the bulk film
    ntrajectories_bulk = 2000
    # number of events to run in the bulk film
    nevents_bulk = 300

    # initialize quantities we want to save as a function of wavelength
    trajectories = []

    # set up scattering model
    model = sc.model.HardSpheres(particle, volume_fraction_particles,
                                 index_matrix, index_medium)

    # loop through wavelengths
    for i in range(wavelengths.size):
        # Initialize and run the simulation
        sim = mc.Simulation(model, wavelengths[i], nevents, ntrajectories,
                            boundary,
                            sample_diameter = sphere_boundary_diameter, rng=rng)
        sim.run()
        trajectories.append(sim.traj)
    trajectories = xr.concat(trajectories, sc.Coord.WAVELEN)

    # set up dummy simulation to hold combined trajectories object for analysis
    # (don't pass rng; we don't want to affect next simulation)
    sim = mc.Simulation(model, wavelengths, nevents, ntrajectories,
                        boundary, sample_diameter = sphere_boundary_diameter)
    sim.traj = trajectories

    # Calculate reflection and transmission
    (refl_indices, trans_indices, stuck_indices, tir_indices,
     _, _, _,
     refl_per_traj, trans_per_traj,
     _,_,_,_,
     reflectance_sphere,
     _, norm_refl, norm_trans) = \
         det.calc_refl_trans(sim, sphere_boundary_diameter,
                             run_fresnel_traj = False,
                             return_extra = True)

    ### Calculate phase function and lscat ###
    # use output of calc_refl_trans to calculate phase function, mu_scat,
    # and mu_abs for the bulk
    p_bulk, mu_scat_bulk, mu_abs_bulk = \
        pfs.calc_scat_bulk(refl_per_traj, trans_per_traj, refl_indices,
                           trans_indices, norm_refl, norm_trans,
                           volume_fraction_bulk, sphere_boundary_diameter,
                           n_matrix_bulk, wavelengths, plot=False,
                           phi_dependent=False)

    # test that reflectance and phase function at backscattering angle are
    # as expected
    R_sphere_expected = [0.3713352714718549, 0.3889842941308395,
                         0.4062693231020039, 0.38930496713018337,
                         0.3843825959908679, 0.32322119264909793,
                         0.29603809252380575, 0.23338996041065768,
                         0.16465847286329838, 0.128814085550034,
                         0.10981971380220602, 0.08152967492350535,
                         0.07320715541403006, 0.05293129654771522,
                         0.04680814094011637, 0.03874835993953198,
                         0.03957117072136526, 0.0304703449782183,
                         0.02814793323668577, 0.02291615901007975,
                         0.02551474090978856, 0.02151183989058991,
                         0.01993440752602216, 0.01656742634151134,
                         0.01878320251478047, 0.01657138149016082,
                         0.01505825274908608]

    # phase function at backscattering
    pfb_expected = [0.00342722592225705, 0.00330682179188956,
                    0.00295070007274997, 0.00278774904809895,
                    0.00258192559790974, 0.00247497636344036,
                    0.00261227317353969, 0.00281848852488545,
                    0.00313056206676957, 0.00365619713534757,
                    0.00336987319979846, 0.00376879112131307,
                    0.00396207420124618, 0.00391645542748406,
                    0.00387525203501602, 0.00417524417853574,
                    0.00407032119582966, 0.00429349340574875,
                    0.0043016393313792, 0.00462844761277418,
                    0.00453209936765159, 0.00460408224091599,
                    0.00476175246343021, 0.00464138836261833,
                    0.00475949476453971, 0.00488500963867713,
                    0.00476702926156946]

    assert_allclose(reflectance_sphere.to_numpy().squeeze(), R_sphere_expected)
    assert_allclose(p_bulk.sel({sc.Coord.THETAIDX: 100}).to_numpy().squeeze(),
                    pfb_expected)

    # now look at bulk film
    # initialize some quantities we want to save as a function of wavelength
    trajectories = []
    # particle doesn't matter here but is needed to set up model object
    dummy_particle = sc.Sphere(index_particle, radius)
    model = sc.model.HardSpheres(dummy_particle, volume_fraction_particles,
                                 index_matrix_bulk, index_medium)

    for i in range(wavelengths.size):
        # Initialize the simulation
        sim = mc.Simulation(model, wavelengths[i], nevents_bulk,
                            ntrajectories_bulk, boundary_bulk, rng=rng)

        # insert scattering quantities calculated for bulk system into object
        wavelen = wavelengths[i].to_preferred().magnitude
        sim.p = p_bulk.sel(wavelength = [wavelen])
        p_leading = sim.p.isel({sc.Coord.THETAIDX:0}, drop=True)
        sim.leading_coords = p_leading.coords
        sim.leading_dims = p_leading.dims
        sim.leading_shape = p_leading.shape
        sim.mu_scat = mu_scat_bulk.sel(wavelength = [wavelen])
        sim.mu_abs = mu_abs_bulk.sel(wavelength = [wavelen])

        # TODO: change the below to include absorption (using sim.run()). Test
        # values will need to be updated

        # Sample angles
        angles = sim.sample_angles()

        # Calculate step size
        step = sim.sample_step()

        # Run photons
        sim.scatter(angles)
        sim.move(step)

        trajectories.append(sim.traj)

    trajectories = xr.concat(trajectories, sc.Coord.WAVELEN)

    # set up dummy simulation to hold combined trajectories object for analysis
    sim = mc.Simulation(model, wavelengths, nevents_bulk,
                        ntrajectories_bulk, boundary_bulk)
    sim.traj = trajectories

    # calculate bulk reflectance
    reflectance_bulk, _ = det.calc_refl_trans(sim, bulk_thickness)

    # these numbers look a little strange (multiply them by the number of
    # trajectories, and they all become integers). That's because there's no
    # absorption in this simulation, so every trajectory has a weight of 1 when
    # it exits the sample.  The reflectance is then an integer number of
    # trajectories divided by the number of trajectories.

    R_bulk_expected = [0.7465000001285249, 0.7670000001085779,
                       0.7890000000890417, 0.7520000001230078,
                       0.7575000001176128, 0.736000000139392,
                       0.706000000172872, 0.6400000002592001,
                       0.5505000004041005, 0.4970000005060179,
                       0.4325000006441126, 0.3795000007700405,
                       0.3535000008359246, 0.2815000010324847,
                       0.2270000011950581, 0.20850000125294457,
                       0.2090000012513621, 0.14950000144670061,
                       0.15400000143143214, 0.12000000154880008,
                       0.14800000145180814, 0.1145000015682206,
                       0.13000000151380017, 0.0815000016872846,
                       0.1090000015877621, 0.0815000016872846,
                       0.07750000170201266]

    assert_allclose(reflectance_bulk.to_numpy().squeeze(), R_bulk_expected)


@pytest.mark.slow
def test_multiscale_polydispersity_mc():
    """
    Tests whether the reflectance is what we expect from a simulation on a
    polydisperse bulk collection of spheres containing particles. The
    parameters, setup, and expected values come from the
    multiscale_polydispersity_tutorial.ipynb notebook

    """
    seed = 1
    rng = np.random.RandomState([seed])

    # sphere simulation
    wavelengths = sc.Quantity(np.arange(400., 801., 10),'nm')

    # Geometric properties of the sample
    num_diams = 3

    sphere_boundary_diam_mean = sc.Quantity(10,'um')
    pdi = 0.2
    particle_radius = sc.Quantity(160,'nm')
    volume_fraction_bulk = 0.63
    volume_fraction_particles = 0.55
    bulk_thickness = sc.Quantity('50 um')
    boundary = 'sphere'
    boundary_bulk = 'film'

    index_particle = sc.index.vacuum
    index_matrix = sc.index.polystyrene + 2e-5*1j
    index_matrix_bulk = sc.index.vacuum
    n_matrix_bulk = index_matrix_bulk(wavelengths)
    index_medium = sc.index.vacuum

    particle = sc.Sphere(index_particle, particle_radius)

    ntrajectories = 500
    nevents = 300
    ntrajectories_bulk = 1000
    nevents_bulk = 300

    # calculate diameter list to sample from
    sphere_boundary_diameters = pfs.calc_diam_list(num_diams,
                                                   sphere_boundary_diam_mean,
                                                   pdi, plot = False,
                                                   equal_spacing = False)

    # test that sphere boundaries are what we expect
    sbd_expected = sc.Quantity(np.array([7.470784641068447, 9.595993322203672,
                                         12.101836393989982]), 'um')

    assert_almost_equal(sphere_boundary_diameters.magnitude,
                        sbd_expected.magnitude)

    p_bulk = np.zeros((sphere_boundary_diameters.size, wavelengths.size, 200))
    mu_scat_bulk = np.zeros((sphere_boundary_diameters.size, wavelengths.size))
    mu_abs_bulk = np.zeros((sphere_boundary_diameters.size, wavelengths.size))

    # set up scattering model
    model = sc.model.HardSpheres(particle, volume_fraction_particles,
                                 index_matrix, index_medium)

    for j in range(sphere_boundary_diameters.size):
        for i in range(wavelengths.size):
            # Initialize and run the simulation
            sim = mc.Simulation(model, wavelengths[i], nevents, ntrajectories,
                                boundary,
                                sample_diameter = sphere_boundary_diameters[j],
                                rng=rng)
            sim.run()

            # Calculate reflection and transmition
            (refl_indices, trans_indices, stuck_indices, tir_indices,
             _, _, _,
             refl_per_traj, trans_per_traj,
             _,_,_,_,
             reflectance,
             _, norm_refl, norm_trans) = \
                 det.calc_refl_trans(sim,
                                     sphere_boundary_diameters[j],
                                     run_fresnel_traj = False,
                                     return_extra = True)

            ### Calculate phase function and lscat ###
            p_bulk[j,i,:], mu_scat_bulk[j,i], mu_abs_bulk[j,i] = \
                pfs.calc_scat_bulk(refl_per_traj, trans_per_traj, refl_indices,
                                   trans_indices, norm_refl, norm_trans,
                                   volume_fraction_bulk,
                                   sphere_boundary_diameters[j],
                                   n_matrix_bulk[i], wavelengths[i],
                                   plot=False, phi_dependent=False)

    # sample
    sphere_diams_sampled = pfs.sample_diams(pdi,
                                            sphere_boundary_diameters,
                                            sphere_boundary_diam_mean,
                                            ntrajectories_bulk,
                                            nevents_bulk, rng=rng)

    # test that the number of samples for each diameter matches what is
    # in the notebook
    num_samples = np.unique(sphere_diams_sampled,
                            return_counts=True)[1]
    num_samples_expected = np.array([74692, 150504, 74804])
    assert_equal(num_samples, num_samples_expected)

    reflectance_bulk_poly = []

    model = sc.model.HardSpheres(particle, volume_fraction_particles,
                                 index_matrix_bulk, index_medium)
    for i in range(wavelengths.size):
        # Initialize the simulation
        sim = mc.Simulation(model, wavelengths[i], nevents_bulk,
                            ntrajectories_bulk, boundary_bulk, rng=rng)

        # Sample angles and calculate step size based on sampled radii
        angles, step = pfs.sample_angles_step_poly(nevents_bulk,
                                                   ntrajectories_bulk,
                                                   p_bulk[:,i,:],
                                                   sphere_diams_sampled,
                                                   mu_scat_bulk[:,i],
                                                   param_list =
                                                   sphere_boundary_diameters,
                                                   rng=rng)

        # insert scattering quantities calculated for bulk system into object
        sim.mu_abs = mu_abs_bulk[0, i]

        # Run photons. Note: polydisperse absorption does not currently work in
        # the bulk so we arbitrarily use index 0, assuming that all scattering
        # events have the same amount of absorption
        sim.absorb(step)
        sim.scatter(angles)
        sim.move(step)

        # calculate reflectance
        reflectance, transmittance = \
            det.calc_refl_trans(sim, bulk_thickness)

        reflectance_bulk_poly.append(reflectance)

    reflectance_bulk_poly = xr.concat(reflectance_bulk_poly, sc.Coord.WAVELEN)

    # test reflectance from the bulk polydisperse sample
    R_expected = [0.6005150726289367, 0.5984935051876046, 0.5328551353549686,
                  0.55775164038512, 0.5834139415109907, 0.5488144568415401,
                  0.5286807709310974, 0.5558849409617432, 0.5019909368925671,
                  0.557924767543216, 0.5137282024759665, 0.5042219460418975,
                  0.5603872709952719, 0.5212158397609772, 0.5136968161707115,
                  0.5558219827307631, 0.5628337539921053, 0.5652399898620916,
                  0.5837430920533134, 0.6001183415179892, 0.6480686457067453,
                  0.6290656934438011, 0.6438560350220253, 0.6814193156176298,
                  0.678286164417933, 0.7107528304821134, 0.7312514537789887,
                  0.7141850348410372, 0.7345683013835713, 0.7084439424963122,
                  0.6723037488751591, 0.6359223148173323, 0.5885236534227342,
                  0.5800029716668957, 0.5464148329929024, 0.5462498978053373,
                  0.5385623505810971, 0.41018908773630547, 0.40474229514642956,
                  0.38118666446727284, 0.35360863837684026]

    assert_almost_equal(reflectance_bulk_poly.to_numpy().squeeze(), R_expected)


@pytest.mark.slow
def test_multiscale_color_mixing_mc():
    """
    Tests whether the reflectance is what we expect from a simulation on a bulk
    collection of two types of spheres with different internal particle sizes.
    The parameters, setup, and expected values come from the
    multiscale_color_mixing_tutorial.ipynb notebook

    """
    seed = 1
    rng = np.random.RandomState([seed])

    # Properties of the source
    wavelengths = sc.Quantity(np.arange(400., 801.,10),'nm')

    # Geometric properties of the sample
    # radii of the two species of particles
    particle_radii = sc.Quantity([130, 160],'nm')
    # volume fraction of the spheres in the bulk film
    volume_fraction_bulk = 0.63
    # volume fraction of the particles in the sphere boundary
    volume_fraction_particles = 0.55
    # diameter of sphere boundary in bulk film
    sphere_boundary_diameter = sc.Quantity('10 um')
    bulk_thickness = sc.Quantity('50 um')
    # geometry of sample
    boundary = 'sphere'
    # geometry of the bulk sample
    boundary_bulk = 'film'

    # Refractive indices
    index_particle = sc.index.vacuum
    index_matrix = sc.index.polystyrene + 2e-5*1j
    index_matrix_bulk = sc.index.vacuum
    n_matrix_bulk = index_matrix_bulk(wavelengths)
    index_medium = sc.index.vacuum

    # Monte Carlo parameters
    ntrajectories = 2000
    nevents = 300
    ntrajectories_bulk = 2000
    nevents_bulk = 300

    p_bulk = np.zeros((particle_radii.size, wavelengths.size, 200))

    mu_scat_bulk = np.zeros((particle_radii.size, wavelengths.size))
    mu_abs_bulk = np.zeros((particle_radii.size, wavelengths.size))

    for j in range(particle_radii.size):
        particle = sc.Sphere(index_particle, particle_radii[j])

        # set up scattering model
        model = sc.model.HardSpheres(particle, volume_fraction_particles,
                                     index_matrix, index_medium)

        for i in range(wavelengths.size):
            sim = mc.Simulation(model, wavelengths[i], nevents, ntrajectories,
                                boundary,
                                sample_diameter = sphere_boundary_diameter,
                                rng=rng)

            angles = sim.sample_angles()

            step = sim.sample_step()

            sim.absorb(step)
            sim.scatter(angles)
            sim.move(step)

            (refl_indices, trans_indices, stuck_indices, tir_indices,
             _, _, _,
             refl_per_traj, trans_per_traj,
             _,_,_,_,
             reflectance,
             _, norm_refl, norm_trans) = \
                 det.calc_refl_trans(sim,
                                     sphere_boundary_diameter,
                                     run_fresnel_traj = False,
                                     return_extra = True)

            p_bulk[j,i,:], mu_scat_bulk[j,i], mu_abs_bulk[j,i] = \
                pfs.calc_scat_bulk(refl_per_traj, trans_per_traj, refl_indices,
                                   trans_indices, norm_refl, norm_trans,
                                   volume_fraction_bulk,
                                   sphere_boundary_diameter, n_matrix_bulk[i],
                                   wavelengths[i], plot=False,
                                   phi_dependent=False)

    # sample
    prob = np.array([0.5, 0.5]) # fraction of each sphere color type
    sphere_type_sampled = pfs.sample_concentration(prob, ntrajectories_bulk,
                                                   nevents_bulk, rng=rng)

    # test that the number of samples for each sphere type matches what is
    # in the notebook
    num_samples = np.unique(sphere_type_sampled,
                            return_counts=True)[1]
    num_samples_expected = np.array([299530, 300470])
    assert_equal(num_samples, num_samples_expected)

    # calculate reflectance of bulk film with spheres of two different colors
    reflectance_bulk_mix = []
    # particle doesn't matter here but is needed to set up model object
    dummy_particle = sc.Sphere(index_particle, radius)
    model = sc.model.HardSpheres(dummy_particle, volume_fraction_particles,
                                 index_matrix_bulk, index_medium)
    for i in range(wavelengths.size):
        # Initialize the simulation
        sim = mc.Simulation(model, wavelengths[i], nevents_bulk,
                            ntrajectories_bulk, boundary_bulk, rng=rng)

        angles, step = pfs.sample_angles_step_poly(nevents_bulk,
                                                   ntrajectories_bulk,
                                                   p_bulk[:,i,:],
                                                   sphere_type_sampled,
                                                   mu_scat_bulk[:,i],
                                                   rng=rng)

        # insert scattering quantities calculated for bulk system into object
        sim.mu_abs = mu_abs_bulk[0, i]

        # Run photons
        # Note: we assume that all scattering events
        # have the same amount of absorption
        sim.absorb(step)
        sim.scatter(angles)
        sim.move(step)

        # calculate reflectance
        reflectance, transmittance = \
            det.calc_refl_trans(sim, bulk_thickness)

        reflectance_bulk_mix.append(reflectance)

    reflectance_bulk_mix = xr.concat(reflectance_bulk_mix, sc.Coord.WAVELEN)

    R_expected = [0.5482774841812333, 0.5525641719113388, 0.5355261245097622,
                  0.5505335382183176, 0.5601100390202631, 0.5607200933598302,
                  0.5509549694021458, 0.5737352321187419, 0.5603200190603199,
                  0.6236024243707677, 0.613086679557399, 0.6422554169360128,
                  0.6677651844458151, 0.6827502355369642, 0.6954331906709369,
                  0.7103142205177806, 0.7096342435579082, 0.723980134391833,
                  0.6872129940941465, 0.6735857441850712, 0.654733681964392,
                  0.6338682731687155, 0.5986956927238417, 0.5875788606485814,
                  0.5498303308481391, 0.5493571421297982, 0.5233341360229478,
                  0.5123282546062672, 0.5056605382241085, 0.47975420608838565,
                  0.45819690308635874, 0.4379257817466856, 0.4052163538957193,
                  0.4108288159727265, 0.35138050144259436, 0.348510536846768,
                  0.29966152068852026, 0.2778123471766538, 0.25667041455442685,
                  0.2498994941091743, 0.2357840036566956]

    assert_almost_equal(reflectance_bulk_mix.to_numpy().squeeze(), R_expected)
