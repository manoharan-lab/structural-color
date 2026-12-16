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
Tests for the phase calculations in montecarlo model

.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>

"""

import structcol as sc
from .. import montecarlo as mc
from .. import detector as det
from .. import detector_polarization_phase as detp
from pymie import mie
import numpy as np
import xarray as xr
from numpy.testing import assert_almost_equal, assert_allclose
import pytest

def test_2pi_shift():
    # test that phase mod 2Pi is the same as phase.
    # This test should pass irrespective of the state of the random number
    # generator, so we do not need to explicitly specify a seed.

    # incident light wavelength
    wavelength = sc.Quantity('600.0 nm')

    # sample parameters
    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    n_imag = 2.1e-4
    index_particle = sc.index.polystyrene + n_imag*1j
    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum
    thickness = sc.Quantity('50.0 um')
    boundary = 'film'

    # Monte Carlo parameters
    ntrajectories = 10
    nevents = 30

    # set up scattering model
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # Initialize and run simulation
    sim = mc.Simulation(model, wavelength, nevents, ntrajectories, boundary,
                        fields=True)
    sim.run()

    # calculate reflectance
    trajectories = sim.traj
    refl_trans_result = det.calc_refl_trans(sim, thickness,
                                            return_extra=True)

    refl_indices = refl_trans_result[0]
    refl_per_traj = refl_trans_result[5]
    reflectance_fields, _ = detp.calc_refl_fields(trajectories, refl_indices,
                                                  refl_per_traj)

    # now do mod 2pi
    trajectories["fields"] = trajectories.fields*np.exp(2*np.pi*1j)
    reflectance_fields_shift, _ = detp.calc_refl_fields(trajectories,
                                                        refl_indices,
                                                        refl_per_traj)

    assert_almost_equal(reflectance_fields, reflectance_fields_shift,
                        decimal=15)


def test_intensity_coherent():
    # tests that the intensity of the summed fields correspond to the equation
    # for coherent light: Ix = E_x1^2 + E_x2^2 + 2E_x1*E_x2

    # this test isn't based on random values, so should produce deterministic
    # results.

    # construct 2 identical trajectories that exit at same event
    ntrajectories = 2
    nevents = 2
    z_pos = np.array([[0,0],[1,1],[-1,-1]])
    x_pos = np.zeros_like(z_pos)
    y_pos = np.zeros_like(z_pos)
    positions = xr.DataArray([x_pos, y_pos, z_pos],
                             coords = {"component": ["x", "y", "z"],
                                       "event": range(nevents+1),
                                       "trajectory": range(ntrajectories)})
    kz = np.array([[1,1],[-1,1]])
    directions = xr.DataArray([kz,kz,kz],
                              coords =
                              positions.isel(event=slice(0, -1)).coords)

    weights = xr.DataArray(np.array([[1, 1],[1, 1],[1, 1]]),
                           coords =
                           positions.sel(component="x", drop=True).coords)

    fields = xr.DataArray(np.zeros((3, nevents+1, ntrajectories),
                                   dtype = complex),
                          coords = positions.coords)
    fields[:,0,:] = 0.5
    fields[:,1,:] = 1
    fields[:,2,:] = 1.5

    trajectories = xr.Dataset({"position": positions,
                               "direction": directions,
                               "weight": weights,
                               "fields": fields})

    # calculate reflectance from fields model
    refl_per_traj = xr.DataArray(np.array([0.5, 0.5]),
                                 coords={"trajectory": range(ntrajectories)})
    refl_indices = xr.DataArray(np.array([2, 2]),
                                coords={"trajectory": range(ntrajectories)})
    refl_fields, _ = detp.calc_refl_fields(trajectories, refl_indices,
                                       refl_per_traj)
    intensity_incident = np.sum(trajectories.weight[0,:])
    intensity = refl_fields * intensity_incident

    # Calculate I = (E1 + E2)*(E1 + E2) = E1*E1 + E2*E2 + E1*E2 + E2*E1
    ev = 1
    field_x = np.sqrt(trajectories.weight[ev,:])*trajectories.fields[0,ev+1,:]
    field_y = np.sqrt(trajectories.weight[ev,:])*trajectories.fields[1,ev+1,:]
    field_z = np.sqrt(trajectories.weight[ev,:])*trajectories.fields[2,ev+1,:]
    intensity_x = (np.conj(field_x[0])*field_x[0]
                   + np.conj(field_x[1])*field_x[1]
                   + np.conj(field_x[0])*field_x[1]
                   + np.conj(field_x[1])*field_x[0])
    intensity_y = (np.conj(field_y[0])*field_y[0]
                   + np.conj(field_y[1])*field_y[1]
                   + np.conj(field_y[0])*field_y[1]
                   + np.conj(field_y[1])*field_y[0])
    intensity_z = (np.conj(field_z[0])*field_z[0]
                   + np.conj(field_z[1])*field_z[1]
                   + np.conj(field_z[0])*field_z[1]
                   + np.conj(field_z[1])*field_z[0])
    intensity_2 = intensity_x + intensity_y + intensity_z

    # compare values
    assert_almost_equal(intensity, intensity_2, decimal=15)

def test_pi_shift_zero():
    # tests if a pi shift leads to zero intensity. This test should produce a
    # deterministic result.

    # construct 2 trajectories with relative pi phase shift that exit at same
    # event
    ntrajectories = 2
    nevents = 2
    z_pos = np.array([[0,0],[1,1],[-1,-1]])
    x_pos = np.array([[0,0],[1,1],[-1,-1]])
    y_pos = np.zeros_like(x_pos)
    positions = xr.DataArray([x_pos, y_pos, z_pos],
                             coords = {"component": ["x", "y", "z"],
                                       "event": range(nevents+1),
                                       "trajectory": range(ntrajectories)})
    kz = np.array([[1,1],[-1,1]])
    directions = xr.DataArray([kz,kz,kz],
                              coords =
                              positions.isel(event=slice(0, -1)).coords)

    weights = xr.DataArray(np.array([[1, 1],[1, 1],[1, 1]]),
                           coords =
                           positions.sel(component="x", drop=True).coords)

    fields = xr.DataArray(np.zeros((3, nevents+1, ntrajectories),
                                   dtype = complex),
                          coords = positions.coords)

    fields[:,2,0] = 1
    fields[:,2,1] = np.exp(np.pi*1j)

    trajectories = xr.Dataset({"position": positions,
                               "direction": directions,
                               "weight": weights,
                               "fields": fields})

    # calculate reflectance phase
    refl_per_traj = xr.DataArray(np.array([0.5, 0.5]),
                                 coords={"trajectory": range(ntrajectories)})
    refl_indices = xr.DataArray(np.array([2, 2]),
                                coords={"trajectory": range(ntrajectories)})
    refl_fields, _ = detp.calc_refl_fields(trajectories, refl_indices,
                                           refl_per_traj)

    # check whether reflectance phase is 0
    assert_almost_equal(refl_fields, 0, decimal=15)


def test_field_normalized():
    # calculate fields and directions

    # This test should pass regardless of the state of the random number
    # generator, so we do not need to specify an explicit seed.

    # incident light wavelength
    wavelength = sc.Quantity('600.0 nm')

    # sample parameters
    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    index_imag = sc.ConstantIndex(2.1e-4*1j)
    index_particle = sc.index.polystyrene + index_imag

    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum

    boundary = 'film'

    # Monte Carlo parameters
    ntrajectories = 10
    nevents = 10

    # set up scattering model
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # Initialize and run simulation
    sim = mc.Simulation(model, wavelength, nevents, ntrajectories,
                        boundary, fields=True)
    sim.run()

    # take the dot product
    field_mag = np.sqrt((sim.traj.fields.real**2
                        + sim.traj.fields.imag**2)
                        .sum("component"))

    assert_almost_equal(np.sum(field_mag)/(ntrajectories*(nevents+1)), 1,
                        decimal=15)

def _polystyrene_model():
    """Shared sample for the geometry tests below."""
    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    index_imag = sc.ConstantIndex(2.1e-4*1j)
    index_particle = sc.index.polystyrene + index_imag
    sphere = sc.Sphere(index_particle, radius)

    return sc.model.HardSpheres(sphere, volume_fraction, sc.index.vacuum,
                                sc.index.vacuum)


# The initial direction of propagation is along z only at normal incidence on a
# flat surface. When the light enters at an angle, or when coarse surface
# roughness tilts the local surface normal, the incident field has to be rotated
# into the transverse basis of the initial direction, or it is not transverse.
@pytest.mark.parametrize("kwargs", [
    {},
    {"incidence_theta_min": sc.Quantity('0 deg'),
     "incidence_theta_max": sc.Quantity('16 deg')},
    {"coarse_roughness": 0.01},
], ids=["normal_incidence", "oblique_incidence", "coarse_roughness"])
def test_field_perp_direction(kwargs):
    # calculate fields and directions

    # This test should pass regardless of the state of the random number
    # generator, so we do not need to specify an explicit seed.

    # incident light wavelength
    wavelength = sc.Quantity('600.0 nm')

    boundary = 'film'

    # Monte Carlo parameters
    ntrajectories = 200
    nevents = 10

    # set up scattering model
    model = _polystyrene_model()

    # Initialize and run simulation
    sim = mc.Simulation(model, wavelength, nevents, ntrajectories, boundary,
                        fields=True, **kwargs)
    sim.run()

    # direction at event=n and field at event=n+1 should be orthogonal
    dot_prod = xr.dot(sim.traj.direction.shift(event=1, fill_value=0),
                      sim.traj.fields.sel(event=slice(1, None)),
                      dim="component")

    # equivalent code for numpy arrays
    # dot_prod = (trajectories.direction[0,:,:]*trajectories.fields[0,1:,:] +
    #            trajectories.direction[1,:,:]*trajectories.fields[1,1:,:] +
    #            trajectories.direction[2,:,:]*trajectories.fields[2,1:,:])

    # check every trajectory and event, not just the sum, so that violations of
    # opposite sign cannot cancel
    assert_allclose(np.abs(dot_prod).max().item(), 0., atol=1e-13)


def test_scattering_angle_matches_sampled_theta():
    """
    The angle between successive directions of propagation must equal the
    sampled scattering angle theta at every event.

    theta and phi are defined relative to the previous direction of propagation
    and scattering plane, so the per-event rotations have to be composed as
    M_n = M_(n-1).R_n. Composing them the other way round, as k_n = R_n.k_(n-1),
    rotates about the global axes instead, and then the angle between
    successive directions equals theta only for the first event.
    """
    wavelength = sc.Quantity('600.0 nm')
    ntrajectories = 300
    nevents = 8
    model = _polystyrene_model()

    for fields in (False, True):
        rng = np.random.default_rng(7)
        sim = mc.Simulation(model, wavelength, nevents, ntrajectories, 'film',
                            fields=fields, rng=rng)

        # run the pieces by hand so we can compare the sampled angles against
        # the directions they produced
        angles = sim.sample_angles(rng=rng)
        if fields:
            *local_fields, alpha = sim.calc_local_fields(angles)
            sim.scatter(angles, effective_azimuth=alpha)
        else:
            sim.scatter(angles)

        k = sim.traj["direction"]
        theta = angles["theta"]
        for n in range(1, nevents):
            cos_angle = xr.dot(k.sel(event = n), k.sel(event = n-1), dim = ("component"))
            assert_allclose(np.arccos(cos_angle.to_numpy()), theta.sel(event = n).to_numpy(), atol=1e-12,
                            err_msg=f"fields={fields}, event {n}")


@pytest.mark.parametrize("wavelengths, index", [
    ([600.0], 0),
    pytest.param([500.0, 600.0, 700.0], 2)])
def test_field_matches_amplitude_scattering_matrix(wavelengths, index):
    """
    The field must obey the textbook scattering rule when it is reconstructed
    from the trajectory directions alone.

    For a scattering event taking k_in to k_out, the scattering plane normal is
    s ~ k_in x k_out, the parallel directions are p = s x k, and the field
    transforms as

        E_out = S2 (E_in . p_in) p_out + S1 (E_in . s) s

    with S1, S2 evaluated at the actual geometric scattering angle
    arccos(k_in . k_out). This ties together the sampled angles, the directions
    and the fields, so it catches errors in the geometry that
    test_field_perp_direction cannot: that test only checks the field and the
    direction against each other, and passes even when both are wrong in the
    same way.

    The comparison is made through the overlap
    |<E_pred|E_model>| / (|E_pred| |E_model|), which is insensitive to the
    overall complex phase and normalization that the model applies.

    When the simulation is vectorized over wavelength, the rule must hold at
    each wavelength, with S1 and S2 evaluated at that wavelength. We check the
    last of several wavelengths.
    """
    wavelengths = sc.Quantity(wavelengths, 'nm')
    ntrajectories = 300
    nevents = 7
    model = _polystyrene_model()

    sim = mc.Simulation(model, wavelengths, nevents, ntrajectories, 'film',
                        fields=True, coherent=False,
                        rng=np.random.default_rng(11))
    sim.run()

    wavelength = wavelengths[index]
    traj = sim.traj.isel({sc.Coord.WAVELEN: index})
    k = (traj["direction"].squeeze()
         .transpose("component", "event", "trajectory").to_numpy())
    fields = (traj["fields"].squeeze()
              .transpose("component", "event", "trajectory").to_numpy())

    m = sc.index.ratio(model.sphere.n(wavelength),
                       model.index_external(wavelength))
    x = sc.size_parameter(model.index_external(wavelength),
                          model.sphere.radius_q)

    # field at event n+1 comes from the field at event n and the scattering
    # event that takes direction event n-1 to direction event n
    #
    # Every einsum in this loop is the same contraction, "ij,ij->j": a dot
    # product over the component axis i, taken separately for each trajectory
    # j. Written out it is just
    #
    #     np.einsum("ij,ij->j", a, b) == sum(a[i, :]*b[i, :] for i in range(3))
    #
    # which can be substituted in anywhere below to check the einsum. The
    # xarray equivalent, used in test_scattering_angle_matches_sampled_theta
    # above, is xr.dot(a, b, dim="component"); here the arrays have already
    # been converted to numpy so that they can be passed to pymie.
    for n in range(1, nevents - 1):
        k_in, k_out = k[:, n-1, :], k[:, n, :]
        # per-trajectory dot product k_in . k_out, i.e. cos of the deflection
        theta = np.arccos(np.clip(np.einsum("ij,ij->j", k_in, k_out), -1, 1))
        # equivalently:
        # cos_theta = sum(k_in[i, :]*k_out[i, :] for i in range(3))
        # theta = np.arccos(np.clip(cos_theta, -1, 1))

        S1, S2 = mie.amplitude_scattering_matrix(m.to_numpy(), x.to_numpy(),
                                                 theta)[:2]
        S1, S2 = S1[0], S2[0]

        perp = np.cross(k_in, k_out, axis=0)
        perp = perp/np.linalg.norm(perp, axis=0)
        par_in = np.cross(perp, k_in, axis=0)
        par_out = np.cross(perp, k_out, axis=0)

        field_in = fields[:, n, :]
        # the two einsums project the incoming field onto the in-plane and
        # perpendicular directions; each is a per-trajectory dot product
        predicted = (S2*np.einsum("ij,ij->j", field_in, par_in)*par_out
                     + S1*np.einsum("ij,ij->j", field_in, perp)*perp)
        # equivalently:
        # E_par = sum(field_in[i, :]*par_in[i, :] for i in range(3))
        # E_perp = sum(field_in[i, :]*perp[i, :] for i in range(3))
        # predicted = S2*E_par*par_out + S1*E_perp*perp
        actual = fields[:, n+1, :]

        norm = (np.linalg.norm(predicted, axis=0)
                * np.linalg.norm(actual, axis=0))
        valid = norm > 0
        # per-trajectory dot product of the predicted field with the
        # conjugate of the model's field, which is the unnormalized overlap
        overlap = (np.abs(np.einsum("ij,ij->j", predicted,
                                    np.conj(actual)))[valid]/norm[valid])
        # equivalently:
        # inner = sum(predicted[i, :]*np.conj(actual)[i, :] for i in range(3))
        # overlap = np.abs(inner)[valid]/norm[valid]

        assert_allclose(overlap, 1., atol=1e-10,
                        err_msg=f"field event {n+1} disagrees with Mie theory")


def test_local_fields_do_not_underflow():
    """
    The field in the local scattering-plane basis must not underflow.

    calc_local_fields() multiplies by the Mie amplitudes at every event, and
    |S| ~ 1e-2 is typical, so without renormalization the field decays
    geometrically and reaches exactly zero after roughly 230 events. Both the
    published simulations use nevents=300.
    """
    wavelength = sc.Quantity('600.0 nm')
    nevents = 300
    model = _polystyrene_model()

    sim = mc.Simulation(model, wavelength, nevents, 100, 'film', fields=True,
                        coherent=False, rng=np.random.default_rng(2))
    sim.run()

    magnitude = np.sqrt((np.abs(sim.traj.fields)**2).sum("component"))
    # every event after the light has entered the sample should carry a
    # normalized field
    assert_allclose(magnitude.isel(event=slice(1, None)).min().item(), 1.,
                    atol=1e-10)

@pytest.mark.slow
def test_field_reflectance_mc():
    """
    Tests whether the reflectance for the fields model is what we expect from a
    simulation on a film of particles. The parameters, setup, and
    expected values come from the fields_montecarlo_tutorial.ipynb notebook.
    """

    seed = 1
    rng = np.random.RandomState([seed])

    wavelength = sc.Quantity('600 nm')

    # sample parameters
    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    index_imag = sc.ConstantIndex(2.1e-4*1j)
    index_particle = sc.index.polystyrene + index_imag

    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum

    thickness = sc.Quantity('800 um')
    boundary = 'film'

    ntrajectories = 2000
    nevents = 300

    # set up scattering model
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # Initialize and run simulation
    sim = mc.Simulation(model, wavelength, nevents, ntrajectories, boundary,
                        coherent=False, fields=True, fine_roughness=0, rng=rng)
    sim.run()

    trajectories = sim.traj

    # calculate reflectance including phase
    refl_trans_result = det.calc_refl_trans(sim, thickness,
                                            return_extra=True)

    reflectance = refl_trans_result[13]
    refl_indices = refl_trans_result[0]
    refl_per_traj = refl_trans_result[5]

    refl_fields, _ = detp.calc_refl_fields(sim, refl_indices, refl_per_traj)

    # These values changed when the per-event rotations in Simulation.scatter()
    # were composed as M_n = M_(n-1).R_n instead of k_n = R_n.k_(n-1); see
    # test_scattering_angle_matches_sampled_theta. Note that refl_fields is the
    # coherent sum over trajectories for a *single* realization, which
    # fluctuates by a factor of a few from run to run (see the averaging
    # section of fields_montecarlo_tutorial.ipynb), so this pins a noisy
    # quantity and is a change detector rather than a physical check.
    # refl_fields_expected moved from 0.1658499030784423 when
    # calc_refl_fields() started folding the mirror parity of the film's
    # periodic extension out of the exit field. refl_intensity_expected did
    # not, and cannot: it comes from the trajectory weights, which the fold
    # does not touch.
    #
    # Values changed again when the sampler was fixed to sample from the
    # correct joint distribution of theta and phi.
    #
    # refl_fields_expected changed again when pymie began to evaluate the
    # incident power factor in integrate_intensity() without cancellation,
    # which changes mu_scat by about 1e-9.
    #
    # changed again when absorption coefficient calculation changed
    #
    # changed again when the scattering cross section in an absorbing medium
    # was normalized at the center of the particle
    #
    # changed again when real part of the index (rather than absolute value)
    # was used to calculate refraction
    #
    # changed again when ql was changed to use real part of x
    #
    # changed again when propagation phase was changed to use Re(k)
    refl_fields_expected = 0.28346020939090505
    refl_intensity_expected = 0.4090994959720037

    assert_allclose(refl_fields, refl_fields_expected)
    assert_allclose(reflectance, refl_intensity_expected)


def test_field_co_cross_mc():
    """
    Tests whether the co- and cross-polarized reflectances for the fields model
    match stored values. The setup follows fields_montecarlo_tutorial.ipynb,
    but the simulation here is vectorized over wavelength, so the values differ
    from those in the notebook.
    """

    seed = 1
    rng = np.random.RandomState([seed])

    wavelengths = sc.Quantity(np.arange(440, 780, 20), 'nm')

    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    index_imag = sc.ConstantIndex(2.1e-5*1j)
    index_particle = sc.index.polystyrene + index_imag

    sphere = sc.Sphere(index_particle, radius)
    index_matrix = sc.index.vacuum
    index_medium = sc.index.vacuum

    thickness = sc.Quantity('80 um')
    boundary = 'film'

    ntrajectories = 500
    nevents = 150

    # polarization detector parameters
    det_theta = sc.Quantity('10 deg')

    # set up scattering model
    model = sc.model.HardSpheres(sphere, volume_fraction, index_matrix,
                                 index_medium)

    # Initialize and run simulation, vectorized over wavelength
    sim = mc.Simulation(model, wavelengths, nevents, ntrajectories,
                        boundary, fields=True, coherent=False, rng=rng)
    sim.run()

    refl_trans_result = det.calc_refl_trans(sim, thickness,
                                            return_extra=True)
    refl_intensity = refl_trans_result[13]
    refl_indices = refl_trans_result[0]
    refl_per_traj = refl_trans_result[5]

    # calculate reflectance contribution from each polarization component
    refl = detp.calc_refl_co_cross_fields(sim, refl_indices,
                                          refl_per_traj, det_theta)

    # R_field_expected and R_co_expected moved when calc_refl_fields() started
    # folding the mirror parity of the film's periodic extension out of the
    # exit field (see test_unfold_parity_matches_exit_direction). R_expected
    # and R_cross_expected did not, and cannot: the fold is unitary on each
    # trajectory, so it leaves the incoherent reflectance alone, and it flips
    # only Ez, so it leaves the cross-polarized channel alone. R_cross_expected
    # below is bit-for-bit the pre-fix array.
    #
    # All values changed later, when the sampler was fixed to sample from the
    # correct joint distribution of theta and phi.
    #
    # All values changed again when the simulation was vectorized over
    # wavelength, which changes the random number stream.
    #
    # R_field_expected changed again when pymie began to evaluate the incident
    # power factor in integrate_intensity() without cancellation, which
    # changes mu_scat by about 1e-9. The coherent sum over trajectories
    # amplifies this to changes of up to 1.4e-3.
    #
    # changed again when the scattering cross section in an absorbing medium
    # was normalized at the center of the particle
    #
    # changed again when real part of the index (rather than absolute value)
    # was used to calculate refraction
    R_expected = [0.6794973332106862, 0.6783957649458877, 0.6817384427289117,
                  0.6329370740509209, 0.5979804047055256, 0.5522215939625603,
                  0.5571047748431177, 0.5522174686664281, 0.5933870446071903,
                  0.6167601457504686, 0.596394770159546, 0.5652977415555506,
                  0.5019065855019412, 0.4923891577162175, 0.4442457437941214,
                  0.3627314982425744, 0.3245766111874462]
    R_field_expected = [0.7949455469519981, 2.0643839959196804,
                        0.22053427457228705, 0.5173567579318337,
                        0.44468936074491344, 0.7645801980806117,
                        0.9947331662845856, 1.161825125068817,
                        0.5665574681900288, 0.8200687518430507,
                        0.8204773598967458, 1.333084865977148,
                        0.5862374171092571, 0.07301153872048785,
                        0.5980991052548037, 0.8437422623133846,
                        0.41315530919943017]
    R_co_expected = [0.5668226990007383, 0.5620827856040737,
                     0.02751086492772574, 0.05932176653024158,
                     0.18829274002818278, 0.40662453628203626,
                     0.236394874569479, 0.7837266336644445, 0.1974236773830981,
                     0.2252783218223925, 0.6045574518331116, 1.0,
                     0.1798819598856455, 0.05335160975288049,
                     0.37245605740790494, 0.4982591873649665,
                     0.2813304772109632]
    R_cross_expected = [0.0009029078847514496, 1.0, 0.1405101207583685,
                        0.2567587014758013, 0.15340131045804725,
                        0.09574020071333973, 0.5713307412734003,
                        0.11409348796345932, 0.14040183889266927,
                        0.09817714747229764, 0.006221754424491701,
                        0.007325719678909068, 0.29450936684951967,
                        0.0011411705306128132, 0.08281198979661683,
                        0.10621695235582038, 0.044074138805259344]

    # drop volume fraction coordinate before comparing
    refl = refl.squeeze(drop=True)
    refl_intensity = refl_intensity.squeeze(drop=True)

    # TODO: check that incoherent reflectance from fields model and intensity
    # model are close (need to figure out what tolerance to use; these may not
    # be that close for a small number of trajectories)
    # assert_allclose(refl["intensity"], refl_intensity)

    assert_allclose(refl["intensity"], R_expected)
    # reduced tolerances from default to 1e-3 because of test failures on MacOS
    assert_allclose(refl["field"], R_field_expected, rtol=1e-3)
    assert_allclose(refl["co"]/np.max(refl["co"]), R_co_expected, rtol=3e-2)
    assert_allclose(refl["cross"]/np.max(refl["cross"]), R_cross_expected,
                    rtol=3e-2)


def test_fields_intensity_matches_no_fields():
    """
    Reflectance from trajectories propagated *with* fields must agree with
    reflectance from trajectories propagated without them.

    The fields are not used in this calculation: the reflectance comes from the
    trajectory weights either way. What differs is the azimuthal angle used to
    propagate the direction. Without fields it is the sampled phi; with fields
    it is alpha = gamma + phi, where gamma is the polarization angle of the
    incoming field. Both must give the same reflectance for an isotropic
    sample, since an isotropic medium cannot make the total reflectance depend
    on the incident polarization.

    This is a statistical test, so it averages over several seeds and compares
    against the combined standard error. The seeds are fixed so that it is
    reproducible.
    """
    wavelengths = sc.Quantity(np.array([500., 600., 700.]), 'nm')

    radius = sc.Quantity('0.140 um')
    volume_fraction = 0.55
    index_particle = sc.index.polystyrene + sc.ConstantIndex(2.1e-5*1j)
    sphere = sc.Sphere(index_particle, radius)
    model = sc.model.HardSpheres(sphere, volume_fraction, sc.index.vacuum,
                                 sc.index.vacuum)

    thickness = sc.Quantity('80 um')
    ntrajectories = 1000
    nevents = 100
    nseeds = 5

    def reflectance(fields, seed):
        """Reflectance at each wavelength, from a simulation vectorized over
        wavelength"""
        sim = mc.Simulation(model, wavelengths, nevents, ntrajectories, 'film',
                            fields=fields, coherent=False,
                            rng=np.random.default_rng(seed))
        sim.run()
        result = det.calc_refl_trans(sim, thickness, return_extra=True)
        return result[13].squeeze("volume_fraction").to_numpy()

    # shape (nseeds, number of wavelengths)
    with_fields = np.array([reflectance(True, seed) for seed in range(nseeds)])
    without = np.array([reflectance(False, seed) for seed in range(nseeds)])

    difference = with_fields.mean(axis=0) - without.mean(axis=0)
    error = np.sqrt(with_fields.std(axis=0, ddof=1)**2
                    + without.std(axis=0, ddof=1)**2)/np.sqrt(nseeds)

    for i in range(wavelengths.size):
        # 4 sigma, so that the test is not flaky if the seeds are ever changed,
        # while still catching the ~0.6 rad per-event geometry error that a
        # wrongly composed rotation introduces
        assert np.abs(difference[i]) < 4*error[i], (
            f"at {wavelengths[i]}: reflectance with fields "
            f"{with_fields[:, i].mean():.5f} vs without "
            f"{without[:, i].mean():.5f}, difference {difference[i]:+.5f} "
            f"+- {error[i]:.5f} ({difference[i]/error[i]:+.1f} sigma)")


# ---------------------------------------------------------------------------
# The mirror parity of the film's periodic extension.
#
# find_exits() does not reflect an internally reflected packet; it unfolds the
# trajectory into a periodic extension of the film and lets the packet travel
# straight on into the next tile. The map back to the physical film is one
# mirror reflection in z per boundary crossed. That map is an isometry, so
# every scalar built from the geometry is exactly right and the direction-only
# model needs no correction. But it is an *improper* isometry, so the stored
# field, a polar vector, has the wrong sign on its z component in a tile of odd
# parity, and has to be mapped back before it is combined with anything in
# laboratory coordinates.
# ---------------------------------------------------------------------------

def _parity_from_positions(traj, thickness):
    """
    Tile of the periodic extension the packet travels in on the way into each
    event, counted from the positions.

    Written out here rather than imported, so that the tests below check the
    sign(kz) rule the model actually uses against an independent route to the
    same quantity instead of re-running the same code. The tests assume
    z_low = 0, which _film_with_tir() sets.

    The shift is what makes this the tile the packet is travelling *in* rather
    than the one it has just entered: event n rides the segment from position
    n-1 to position n, and the boundary is crossed on that segment.
    """
    z = traj["position"].sel(component="z", drop=True)
    return np.floor(z/thickness.to_preferred().magnitude).shift(event=1)


def _film_with_tir(seed=17, ntrajectories=800, nevents=60):
    """A film simulation in which a good fraction of trajectories are TIR'd."""
    wavelength = sc.Quantity('600.0 nm')
    thickness = sc.Quantity('50 um')
    model = _polystyrene_model()

    sim = mc.Simulation(model, wavelength, nevents, ntrajectories, 'film',
                        fields=True, rng=np.random.default_rng(seed))
    sim.run()
    extra = det.calc_refl_trans(sim, thickness, return_extra=True)
    parity = _parity_from_positions(sim.traj, thickness)
    return sim, thickness, extra, parity


def test_unfold_parity_matches_exit_direction():
    """
    The sign(kz) rule the model folds by must agree with the parity counted
    from the positions.

    calc_refl_fields() does not count tiles. It uses the fact that a reflected
    trajectory physically leaves through the top of the film, so its physical
    kz is negative, and a transmitted one leaves through the bottom, so its
    physical kz is positive; since physical kz is (-1)**parity times the stored
    kz, the sign of the stored kz *is* the mirror to undo. That needs neither
    the thickness nor z_low.

    This checks the two routes against each other. They agree for every single
    trajectory. It also pins the off-by-one: using the tile the packet lands in
    rather than the one it travels in gets this right only for the few percent
    that never crossed a boundary.
    """
    sim, thickness, extra, parity = _film_with_tir()
    refl_indices, trans_indices = extra[0], extra[1]

    kz = (sim.traj["direction"].sel(component="z", drop=True)
          .squeeze().transpose("event", "trajectory").to_numpy())
    par = parity.squeeze().transpose("event", "trajectory").to_numpy()

    for indices, name, sign_wanted in ((refl_indices, "reflected", -1),
                                       (trans_indices, "transmitted", +1)):
        i = indices.squeeze().to_numpy().astype(int)
        exited = i > 0
        assert exited.sum() > 100, f"too few {name} trajectories to test"

        traj = np.arange(i.size)[exited]
        # direction event i-1 is the one the packet rides into exit event i
        kz_exit = kz[i[exited] - 1, traj]
        # +1 in an even tile, -1 in an odd one
        flip = 1 - 2*(par[i[exited], traj] % 2)

        physical = flip*kz_exit
        assert np.all(np.sign(physical) == sign_wanted), (
            f"{(np.sign(physical) != sign_wanted).sum()} of {exited.sum()} "
            f"{name} trajectories have the wrong physical exit direction")


def test_parity_correction_folds_the_exit_field():
    """
    calc_refl_fields() with a parity must sum exactly the folded fields.

    Reconstructing the physical exit field independently -- select the field at
    the exit event and negate its z component where the parity is odd -- must
    reproduce the total field the function returns. This pins the plumbing: the
    right event index, the right component, and the fold applied before the
    coherent sum rather than after it.
    """
    sim, thickness, extra, parity = _film_with_tir()
    refl_indices, refl_per_traj = extra[0], extra[5]

    ntraj = sim.traj.sizes["trajectory"]
    field = sc.select_events(np.sqrt(refl_per_traj*ntraj)*sim.traj.fields,
                             refl_indices)
    flip = 1 - 2*(sc.select_events(parity, refl_indices) % 2)
    expected = (field*xr.where(field.coords["component"] == "z", flip, 1.)
                ).sum("trajectory")

    tot_field, _, _ = detp.calc_refl_fields(sim, refl_indices, refl_per_traj,
                                            components=True)

    assert_allclose(tot_field.to_numpy(), expected.to_numpy(), atol=1e-13)

    # and the correction is not vacuous on this sample
    odd = (sc.select_events(parity, refl_indices) % 2 == 1)
    assert odd.sum().item() > 50, "no odd-parity trajectories to correct"


def test_parity_preserves_invariants():
    """
    The fold flips only Ez, so three things must not move at all.

    The mirror is a unitary operation on each trajectory's field, so it cannot
    change any per-trajectory magnitude: the incoherent reflectance, which sums
    |E|**2 before summing over trajectories, is untouched. And because only the
    z component flips, the cross-polarized channel is untouched at every
    detection angle, and the co-polarized channel is untouched at normal
    detection. This is exactly why the bug stayed hidden, and it is a sharp
    regression guard.
    """
    sim, thickness, extra, parity = _film_with_tir()
    refl_indices, refl_per_traj = extra[0], extra[5]

    unfolded = dict(sim=sim.traj, refl_indices=refl_indices,
                    refl_per_traj=refl_per_traj)
    folded = dict(sim=sim, refl_indices=refl_indices,
                  refl_per_traj=refl_per_traj)

    _, incoherent_before = detp.calc_refl_fields(**unfolded)
    _, incoherent_after = detp.calc_refl_fields(**folded)
    assert_allclose(incoherent_after.to_numpy(), incoherent_before.to_numpy(),
                    atol=0, rtol=0)

    for det_theta in (0, 10, 30, 45, 60):
        angle = sc.Quantity(det_theta, 'deg')
        before = detp.calc_refl_co_cross_fields(**unfolded, det_theta=angle)
        after = detp.calc_refl_co_cross_fields(**folded, det_theta=angle)

        assert_allclose(after["cross"].to_numpy(), before["cross"].to_numpy(),
                        atol=1e-13,
                        err_msg=f"cross channel moved at {det_theta} deg")
        if det_theta == 0:
            assert_allclose(after["co"].to_numpy(), before["co"].to_numpy(),
                            atol=1e-13,
                            err_msg="co channel moved at normal detection")
        else:
            assert not np.allclose(after["co"].to_numpy(),
                                   before["co"].to_numpy()), (
                f"co channel did not move at {det_theta} deg, but Ez "
                "contributes there")


def test_fold_trajectories_maps_into_the_film():
    """
    Folding must put every position back inside the film.

    fold_trajectories() replaces shift_traj_tir(), which negated z instead of
    folding it and so did not satisfy this for any tile beyond the first.
    """
    sim, thickness, extra, parity = _film_with_tir()
    folded = det.fold_trajectories(sim.traj, thickness)

    z = folded["position"].sel(component="z", drop=True)
    limit = thickness.to_preferred().magnitude
    assert float(z.min()) >= -1e-9
    assert float(z.max()) <= limit + 1e-9

    # and the unfolded original really did leave the film, or this proves
    # nothing
    z_unfolded = sim.traj["position"].sel(component="z", drop=True)
    assert float(z_unfolded.min()) < -1e-9
    assert float(z_unfolded.max()) > limit + 1e-9


def test_fold_trajectories_is_identity_inside_the_film():
    """Events that never left the first tile must come back untouched."""
    sim, thickness, extra, parity = _film_with_tir()
    folded = det.fold_trajectories(sim.traj, thickness)

    z = sim.traj["position"].sel(component="z", drop=True)
    inside = np.floor(z/thickness.to_preferred().magnitude) == 0
    assert inside.sum().item() > 1000

    for name in ("position", "direction", "fields"):
        before = sim.traj[name].sel(component="z", drop=True).where(inside)
        after = folded[name].sel(component="z", drop=True).where(inside)
        if name == "fields":
            # the field at event n carries the parity of event n-1
            keep = inside.shift(event=1, fill_value=False)
            before = sim.traj[name].sel(component="z", drop=True).where(keep)
            after = folded[name].sel(component="z", drop=True).where(keep)
        assert_allclose(np.nan_to_num(after.to_numpy()),
                        np.nan_to_num(before.to_numpy()), atol=1e-15,
                        err_msg=f"{name} changed inside the film")


def test_fold_trajectories_keeps_the_field_transverse():
    """
    The fold must move the field and the direction together.

    The field at event n is transverse to direction event n-1, and both carry
    the same tile parity, so folding must preserve E . k exactly. If the two
    were folded with parities that differ by one, this breaks immediately.
    """
    sim, thickness, extra, parity = _film_with_tir()
    folded = det.fold_trajectories(sim.traj, thickness)

    dot = xr.dot(folded["direction"].shift(event=1, fill_value=0),
                 folded["fields"].sel(event=slice(1, None)), dim="component")
    assert_allclose(np.abs(dot).max().item(), 0., atol=1e-13)


def test_fold_trajectories_does_not_modify_its_input():
    """
    shift_traj_tir() wrote its result back into the caller's trajectory, so
    every later calculation -- including a second calc_refl_trans and the
    fields -- silently used corrupted data. The replacement must not.
    """
    sim, thickness, extra, parity = _film_with_tir()
    before = sim.traj.copy(deep=True)

    det.fold_trajectories(sim.traj, thickness)
    xr.testing.assert_identical(sim.traj, before)

    # and the same for a full detector run, which is where it used to happen
    det.calc_refl_trans(sim, thickness, detector=True,
                        det_theta=sc.Quantity('16 deg'),
                        det_len=sc.Quantity('2.3 cm'),
                        det_dist=sc.Quantity('13.1 cm'),
                        return_extra=True)
    xr.testing.assert_identical(sim.traj, before)


def test_sphere_fields_are_not_folded():
    """
    The fold is applied for a film and must not be applied for a sphere.

    The sphere geometry does not unfold, so its stored trajectory is already
    the physical one. The sign(kz) rule the film uses would be actively wrong
    here: refraction at the curved boundary can flip the sign of kz relative to
    the stored direction, so a few percent of reflected trajectories leave with
    a positive stored kz and no mirror to undo. Passing the Simulation must
    therefore give the same answer as passing the bare trajectory Dataset.
    """
    wavelength = sc.Quantity('600.0 nm')
    diameter = sc.Quantity('10 um')
    model = _polystyrene_model()

    sim = mc.Simulation(model, wavelength, 60, 500, 'sphere', fields=True,
                        sample_diameter=diameter,
                        rng=np.random.default_rng(0))
    sim.run()
    extra = det.calc_refl_trans(sim, diameter, return_extra=True)
    refl_indices, refl_per_traj = extra[0], extra[5]

    assert (refl_indices > 0).sum().item() > 50

    # the rule would flip some of these if it were applied, so this is not a
    # vacuous comparison
    kz = sc.select_events(sim.traj["direction"].sel(component="z", drop=True)
                          .shift(event=1), refl_indices)
    would_flip = (np.real(kz) > 0) & (refl_indices > 0)
    assert would_flip.sum().item() > 0, (
        "no reflected sphere trajectory has positive stored kz, so this test "
        "cannot tell whether the fold was applied")

    # compare against the sum built by hand with no fold at all, so that this
    # does not depend on how the film/sphere decision is made internally
    ntraj = sim.traj.sizes["trajectory"]
    field = sc.select_events(np.sqrt(refl_per_traj*ntraj)*sim.traj.fields,
                             refl_indices)
    expected = field.sum("trajectory")

    tot_field, _, _ = detp.calc_refl_fields(sim, refl_indices, refl_per_traj,
                                            components=True)
    assert_allclose(tot_field.to_numpy(), expected.to_numpy(), atol=1e-13)
