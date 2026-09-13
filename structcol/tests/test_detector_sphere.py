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
    R_sphere_expected = [0.3776139181743585, 0.39535431960289136,
                         0.41287197373490825, 0.3953880273063524,
                         0.39064683932974764, 0.3285746302390308,
                         0.3014093190245317, 0.2383946584284699,
                         0.16852038986232248, 0.13230764110625515,
                         0.11290149449778766, 0.08368574366990672,
                         0.07545614909497456, 0.0546278952957068,
                         0.048170945843160035, 0.03994710279512685,
                         0.04082829905184278, 0.03149208323563389,
                         0.028994538118094004, 0.023541166707935143,
                         0.026250637777294514, 0.022122214433377217,
                         0.020448348928568515, 0.016935270156453755,
                         0.019145505827165416, 0.01693273345950225,
                         0.015307397185730315]

    # phase function at backscattering
    pfb_expected = [0.003437364949919034, 0.003318297844699907,
                    0.0029601191924429155, 0.002797697785115794,
                    0.0025908039130710203, 0.002481893448534041,
                    0.002616677807777755, 0.002821383066752541,
                    0.0031315995463713064, 0.00365624081044389,
                    0.003368798661159984, 0.003762037752728976,
                    0.003957619939630693, 0.003909021984202451,
                    0.003867709859323684, 0.004167461685235833,
                    0.004065092055145087, 0.004274261729599809,
                    0.0042884637867772165, 0.004622393609565203,
                    0.004519758193386381, 0.0045927579344038,
                    0.004751476432614545, 0.004628826811398198,
                    0.004752388392613604, 0.004878507950433734,
                    0.004756498821809422]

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

    R_bulk_expected = [0.7525000001225127, 0.771000000104882,
                       0.7925000000861125, 0.7540000001210319,
                       0.7615000001137647, 0.7410000001341619,
                       0.7125000001653126, 0.6455000002513404,
                       0.5555000003951607, 0.507000000486098,
                       0.4395000006283204, 0.3890000007466421,
                       0.35950000082048067, 0.28450000102388057,
                       0.2330000011765781, 0.21500000123245006,
                       0.2140000012355921, 0.1580000014179281,
                       0.1580000014179281, 0.12500000153125013,
                       0.15200000143820808, 0.12050000154704063,
                       0.13150000150858462, 0.08500000167445013,
                       0.11050000158242061, 0.0835000016799446,
                       0.07950000169464067]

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
    R_expected = [0.6159053994808857, 0.61350079828393, 0.5484797532644887,
                  0.57368009625262, 0.5976423474371655, 0.565450544817054,
                  0.5434664540342753, 0.5711430486772454, 0.5183618371468695,
                  0.5730288189150669, 0.5282537998072931, 0.5198056427345442,
                  0.5755751904592342, 0.5352755243283674, 0.5289582287981383,
                  0.5684483706463406, 0.5765843752061456, 0.5787119513568126,
                  0.5968899770403746, 0.6117473597980739, 0.6589060546397478,
                  0.6408776247149064, 0.6543161468425721, 0.6914060603092764,
                  0.6876764049701918, 0.7175289803153468, 0.7375807729463053,
                  0.720233028273921, 0.7409424510502611, 0.714287179044135,
                  0.6783385811104927, 0.6420932854926582, 0.5950495152104264,
                  0.5862231214962754, 0.5520079030122085, 0.5521563902462505,
                  0.5437874555569262, 0.41506086603522074, 0.4101688544056709,
                  0.38674366985501185, 0.359208713439508]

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

    R_expected = [0.5638371832386764, 0.5680101246481999, 0.5509110080542037,
                  0.5662481031166986, 0.5750964433521502, 0.5755259027166347,
                  0.566156516879067, 0.587383483887467, 0.5743735871904201,
                  0.6363785523680361, 0.6255378073973684, 0.6532028335222082,
                  0.6780045417861397, 0.692065730285379, 0.7042073457298601,
                  0.7187470817036594, 0.7168940745348783, 0.7305118148725165,
                  0.6931276934935428, 0.6791515974692188, 0.6599321128941618,
                  0.6393708363150258, 0.6042928511808966, 0.5933133165191541,
                  0.5548754886935333, 0.5548064966669841, 0.5289951281713559,
                  0.5178198367776541, 0.5113499647105242, 0.485540287555898,
                  0.46460250076416537, 0.4450881884932289, 0.41182318107135246,
                  0.41746989359100806, 0.35827247128025563, 0.355980285424618,
                  0.3067421288991138, 0.28456173686542413, 0.26422773440554753,
                  0.25644747855540734, 0.2428253588140751]

    assert_almost_equal(reflectance_bulk_mix.to_numpy().squeeze(), R_expected)
