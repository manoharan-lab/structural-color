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
    R_sphere_expected = [0.3718825784982571, 0.38952571560364596,
                         0.4069069207185646, 0.38969977531156635,
                         0.3845737370456496, 0.32418063883170084,
                         0.2961471696303911, 0.23299487742926378,
                         0.16493876888850934, 0.12903044673194802,
                         0.10988409390866669, 0.0814544196032643,
                         0.07349539674229572, 0.05296430534782492,
                         0.04684049937754557, 0.03890358967711451,
                         0.03959337515239778, 0.03049175591561117,
                         0.02823516658242154, 0.02338421829554719,
                         0.02552528825966761, 0.02152323835776799,
                         0.0199477659325939, 0.01656851607384292,
                         0.01879395853788173, 0.01657757179094491,
                         0.01506293095617388]

    # phase function at backscattering
    pfb_expected = [0.00342565306140394, 0.00329773511593472,
                    0.00294940578495666, 0.00278738355258635,
                    0.00258184322376674, 0.00248409636282564,
                    0.00261077304126917, 0.00281808202904149,
                    0.00312772767138889, 0.00364633966088777,
                    0.00336871084296093, 0.00377774079637545,
                    0.00396858377916487, 0.00391681593508365,
                    0.00387580022214389, 0.0041627807261033,
                    0.004070173494858,   0.00429338171560027,
                    0.00429114438625359, 0.0046179792047727,
                    0.00453160117545771, 0.00460408010582844,
                    0.00476244358613597, 0.00464122042127603,
                    0.00475978550701213, 0.00488426067408408,
                    0.00476658536106521]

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

    R_bulk_expected = [0.7460000001290319, 0.7665000001090445,
                       0.7895000000886203, 0.7515000001235046,
                       0.7575000001176128, 0.7355000001399206,
                       0.706000000172872, 0.6400000002592001,
                       0.5510000004032021, 0.49750000050501253,
                       0.4325000006441126, 0.37900000077128215,
                       0.3540000008346322, 0.28200000103104805,
                       0.22800000119196806, 0.21100000124504206,
                       0.2090000012513621, 0.15000000144500014,
                       0.15400000143143214, 0.12150000154352461,
                       0.14850000145010464, 0.1145000015682206,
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
    R_expected = [0.6005122199239337, 0.5985017488060317, 0.5328645157035589,
                  0.5577604217633072, 0.5834220700872055, 0.5488714790502103,
                  0.5286886563177116, 0.5558837091650545, 0.5019996958770363,
                  0.557932785559943, 0.5137357568823202, 0.504303502735568,
                  0.5607586542998062, 0.5212232275171893, 0.5137006340643253,
                  0.5558063273210627, 0.5628402603466256, 0.5652463101173926,
                  0.5837491311093568, 0.6000822971653389, 0.6480738763843603,
                  0.629071050011617, 0.6438605328471033, 0.6814317692487017,
                  0.678290294065365, 0.7107557874462046, 0.7312539961446034,
                  0.7141430004830728, 0.7345723302691636, 0.7084463833737242,
                  0.6723062294588495, 0.6359245736942091, 0.588526278202568,
                  0.5800054463392668, 0.5464167231436483, 0.5462519363602134,
                  0.5385644077475529, 0.4101910908859207, 0.4047441857405657,
                  0.381188796483385, 0.3536106129926267]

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

    R_expected = [0.5482855180297164, 0.5525791623523431, 0.5355265453872875,
                  0.550554260101042, 0.5601172899380151, 0.5607239752965805,
                  0.5509553575837682, 0.5737415832186097, 0.5607657537781349,
                  0.6236044061971613, 0.6133243838260072, 0.6416191631399396,
                  0.6677483451066969, 0.6828329849504863, 0.6950969433685198,
                  0.7103176164655408, 0.7107471967626533, 0.7230030675994312,
                  0.6872154921296088, 0.6735879764199096, 0.6547299501464381,
                  0.6338701816407778, 0.5986976638620165, 0.5875806919299142,
                  0.5498322183565026, 0.5493591876648878, 0.5233361208365179,
                  0.5127043962055681, 0.5037923230987958, 0.47975631241465966,
                  0.458199023112538, 0.4379282155404518, 0.40521860601340154,
                  0.4108310587843841, 0.35138283058696146, 0.3485131283529528,
                  0.29973466830837037, 0.2778146544249361, 0.25667270645103646,
                  0.24990170169147108, 0.23578635766869216]

    assert_almost_equal(reflectance_bulk_mix.to_numpy().squeeze(), R_expected)
