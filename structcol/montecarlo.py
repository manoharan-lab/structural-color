# -*- coding: utf-8 -*-
# Copyright 2016 Vinothan N. Manoharan, Victoria Hwang, Anna B. Stephenson,
# Solomon Barkley
#
# This file is part of the structural-color python package.
#
# This package is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This package is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this package.  If not, see <http://www.gnu.org/licenses/>.

"""
This package uses a Monte Carlo approach to model multiple scattering of
photons in a medium.

References
----------
[1] K. Wood, B. Whitney, J. Bjorkman, M. Wolff. “Introduction to Monte Carlo
Radiation Transfer” (July 2013).
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
.. moduleauthor:: Annie Stephenson <stephenson@g.harvard.edu>
.. moduleauthor:: Solomon Barkley <barkley@g.harvard.edu>
.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>

"""

import structcol as sc
from pymie import mie
from . import refraction
from . import normalize
import numpy as np
from numpy.random import random as random
import xarray as xr
import matplotlib.pyplot as plt
import itertools
import copy

eps = 1.e-9

class Simulation:
    """Input parameters and methods for running a Monte Carlo simulation.

    Attributes
    ----------
    nevents : int
        number of scattering events
    ntrajectories : int
        number of trajectories
    p : array_like (structcol.Quantity [dimensionless])
        Phase function from either Mie theory or single scattering model.
    mu_scat : float or 2-element array (structcol.Quantity [1/length])
        Scattering coefficient from single scattering model.
    mu_scat_mie : float
        When fine_roughness is larger than 0, we also calculate a scattering
        coefficient from Mie theory and store as mu_scat_mie.
    mu_abs : float (structcol.Quantity [1/length])
        Absorption coefficient of the sample as an effective medium.
    initial_state : `xr.Dataset`
        Initial state of the photon packets in the simulation. Contains
        "position" (array of initial position vectors in cartesian
        coordinates), "direction" (array of initial propagation directions),
        "weight" (array of initial photon packet weights). May also contain
        "fields" (initial electric fields of photon packets).  The initial
        positions are randomized within an area on the x-y plane commensurate
        with the diameter of a sphere (if using a sphere geometry). The initial
        z-positions correspond to the top of the film or sphere boundary.  The
        initial directions are set according to the illumination parameters.
        Initial packet weights are set to 1.
    traj : `xr.Dataset`
        Monte Carlo trajectories.  As with initial_state, traj Contains
        "position", "direction", "weight", and (optionally) "fields", but for
        all events in every trajectory.
    coarse_roughness : float
    fine_roughness : float
        Fine and coarse roughness (see constructor).  If coarse_roughness is
        nonzero, the `Simulation.initial_state` and `Simulation.traj` Datasets
        also contains "kz0_rot" and "kz0_refl":
            - kz0_rot: Initial z-directions that are rotated to account for the
              fact that coarse surface roughness changes the angle of incidence
              of light. Thus these are the incident z-directions relative to
              the local normal to the surface.
            - kz0_refl: z-directions of the Fresnel reflected light after it
              hits the sample surface for the first time. These directions are
              in the global coordinate system.

    Methods
    -------
    absorb(mu_abs, step_size)
        calculate absorption at each scattering event with given absorption
        coefficient and step size.
    scatter(angles)
        calculate directions of propagation after each scattering event with
        given randomly sampled scattering and azimuthal angles.
    move(mu_scat, step_size)
        calculate new positions of the trajectory with given scattering
        coefficient, obtained from either Mie theory or the single scattering
        model.
    run()
    calc_local_fields(angles)
        propagate the field through the scattering events in the local
        scattering-plane basis of each event, and return the azimuthal
        rotations needed to get from one scattering plane to the next
        accounting for the additional rotation from the non-zero polarization
        angle after each scattering event.
    calc_fields(angles, step, local_fields, alpha)
        rotate the local fields into global coordinates and add the phase
        accumulated along the path.
    plot_coord(ntraj, three_dim=False)
        plot positions of trajectories as a function of number scattering
        events.

    Notes
    -----
    Each event consists of a step of a photon packet along a direction. For
    each event, we keep track of the (1) starting position of the photon
    packet; (2) weight of the packet at the starting position; (3) its
    direction; (4) its step size. In event 0, the weight is equal to 1 and the
    direction is fixed, rather than sampled. In subsequent events, the
    direction and step size are sampled, and the values are used to calculation
    the starting position and weight for the next event. Although there are
    `nevents` steps and directions, there are `nevents+1` positions and weights
    (and fields) because we calculate the position and weight (and field) of
    each packet after the last step.

    The dimension names and coords of the DataArrays in Simulation.traj are as
    follows:
    - position:  component x,y,z, event 0:nevents+1, trajectory 0:ntraj
    - weight:                     event 0:nevents+1, trajectory 0:ntraj
    - direction: component x,y,z, event 0:nevents,   trajectory 0:ntraj
    - step:                       event 0:nevents,   trajectory 0:ntraj
    - field:     component x,y,z, event 0:nevents+1, trajectory 0:ntraj

    Note that the step (or step_size) array is not stored by the class, but
    instead is specified as an argument to the move() and absorb() methods.
    Also note that in the Simulation.traj Dataset, all of these DataArrays are
    aligned, so that nans are inserted where there is no data (e.g. for
    direction.sel(event=nevents+1))

    Note also that the packet weight represents the fraction of that particular
    packet that is propagated through the sample. It does not represent the
    packet's weight relative to other photons. The weight array is initialized
    to 1 because we start with the full weight of the initial photons. To
    make the relative weights of photons different, introduce a new variable
    (e.g., relative intensity), rather than changing the
    intialization of the weights array.

    The phase function is given by:
        p = diff. scatt. cross section / cscat
    The single scattering model calculates the differential cross section and
    the total cross section. In a non-absorbing system, we can choose to
    calculate these from Mie theory:
        diff. scat. cross section = S11 / k^2
        p = S11 / (k^2 * cscat)
        (Bohren and Huffmann, chapter 13.3)
    When there is fine roughness, we assume that light goes from the index
    of the matrix to the index of the scatterer. Thus we assume that fine
    roughness particles are not embedded in an effective medium.

    Simulations can be vectorized over wavelength. In this case, the initial
    state is broadcast, so that the same initial state is used for each
    wavelength (and any other leading dimensions).

    """
    def __init__(self, model, wavelen, nevents, ntraj, boundary,
                 rng=None,
                 initial_state=None,
                 incidence_theta_min=sc.Quantity(0.,'rad'),
                 incidence_theta_max=sc.Quantity(0.,'rad'),
                 incidence_theta_data=None,
                 incidence_phi_min=sc.Quantity(0.,'rad'),
                 incidence_phi_max=sc.Quantity(2*np.pi,'rad'),
                 incidence_phi_data=None,
                 min_angle = 0.01,
                 num_thetas = 200,
                 plot_initial=False,
                 spot_size=sc.Quantity('1.0 um'),
                 sample_diameter=None,
                 fine_roughness=0.0,
                 coarse_roughness=0.,
                 coherent=False,
                 polarized=True,
                 fields=False):
        """Constructor for Simulation object.

        Sets the trajectories' initial conditions (position, direction,
        weight, and polarization if set to True).
        The initial positions are determined randomly in the x-y plane.

        If boundary is a sphere, the initial z-positions are confined to the
        surface of a sphere. If boundary is a film, the initial z-positions are
        set to zero.

        If incidence_theta_min and incidence_theta_max are both set to 0, the
        initial propagation direction is set to be 1 at z, meaning that the
        photon packets point straight down in z. The initial directions are
        corrected for refraction, for either type of boundary and for any
        incidence angle.

        Parameters
        ----------
        model : `sc.Model` object
            scattering model to use
        wavelen : float (structcol.Quantity [length])
            Wavelength of light in vacuum
        nevents : int
            Number of scattering events in each trajectory
        ntraj : int
            Number of trajectories
        boundary : string
            Geometrical boundary for Monte Carlo calculations. Current options
            are 'film' or 'sphere'
        rng : numpy.random.Generator object (default None)
            If not specified, use the default generator initialized on loading
            the package
        initial_state : `xr.Dataset`
            Initial direction, position, and weights for the simulation.  If
            not provided, these are set according to the incidence parameters.
        incidence_theta_min : float (structcol.Quantity [angle])
            Minimum value for theta when it incides onto the sample.
            Should be >= 0 and < pi/2.
        incidence_theta_max : float (structcol.Quantity [angle])
            Maximum value for theta when it incides onto the sample.
            Should be >= 0 and < pi/2.
        incidence_theta_data : array (structcol.Quantity [angle]) (optional)
            Array of values for the incident theta for each trajectory. Length
            of the array must therefore be the same as number of trajectories.
            If None, the code will randomly sample theta angles from a uniform
            distribution between incidence_theta_min and incidence_theta_max.
            If user does not specify units, values must be in radians.
        incidence_phi_min : float (structcol.Quantity [angle])
            Minimum value for phi when it incides onto the sample.
            Should be >= 0 and <= pi.
        incidence_phi_max : float (structcol.Quantity [angle])
            Maximum value for phi when it incides onto the sample.
            Should be >= 0 and <= pi.
        incidence_phi_data : array (structcol.Quantity [angle]) (optional)
            Array of values for the incident phi for each trajectory. Length of
            the array must therefore be the same as number of trajectories. If
            None, the code will randomly sample phi angles from a uniform
            distribution between incidence_phi_min and incidence_phi_max.  If
            user does not specify units, values must be in radians.
        min_angle : float
            min_angle to prevent numerical artifacts associated with
            calculating structure factor at theta=0
        num_thetas : int
            Sets the number of thetas at which phase function p will be
            calculated.
        plot_initial : boolean
            If plot_initial is set to True, function will create a 3d plot
            showing initial positions and directions of trajectories before
            entering the sphere and directly after refraction correction upon
            entering the sphere.
        spot_size : float (structcol.Quantity [length])
            For film sample, side length of a square spot size. For sphere
            sample diameter of a circular spot size.
        sample_diameter : None or float (structcol.Quantity [length])
            Diameter of the sample. Default is None. Should be None if sample
            geometry is a film. Should be float equal to the sphere diameter if
            sample is a sphere.
        fine_roughness : float
            When the sample has surface roughness that is comparable to the
            wavelength of light, then the first step is calculated with Mie
            theory because light "sees" the Mie scatterer first instead of the
            sample as a whole. After taking the first step, light is inside the
            sample and is scattered in in the usual way, with the phase
            function based on the effective medium approximation. This
            parameter should be between 0 and 1 and corresponds to the fraction
            of the sample area that has fine roughness. For ex, a value of 0.3
            means that 30% of incident light will hit fine surface roughness
            (e.g. will "see" a Mie scatterer first). The rest of the light will
            see a smooth surface, which could be flat or have coarse roughness
            (long in the lengthscale of light).
        coarse_roughness : float
            Coarse surface roughness should be included when the roughness is
            large on the scale of the wavelength of light. This means that
            light encounters a locally smooth surface that has a slope relative
            to the z=0 plane. Then the model corrects the Fresnel reflection
            and refraction to account for the different angles of incidence due
            to the roughness. The coarse_roughness parameter is the rms slope
            of the surface. If included, it should be larger than 0. There is
            no upper bound, but when the coarse roughness tends to infinity,
            the surface becomes too "spiky" and light can no longer hit it,
            which reduces the reflectance down to 0.
        fields : boolean
            If True, also tracks the electric fields of trajectories. The
            trajectories are then those of light with the incident
            polarization set by `polarized`, because phi is sampled from its
            distribution for polarized light (see `sample_angles()`). The
            intensity results (from the trajectory weights) of a fields
            simulation are therefore the incoherent results for that
            incident polarization, not necessarily for unpolarized light.
            For a film at normal incidence the total reflectance is the
            same for any incident polarization by symmetry, but
            angle-resolved quantities can differ.
        coherent : boolean
            If True, assumes the intial relative phases between trajectories
            are zero. If coherent is set to True while fields is set to False,
            then the coherent value is ignored, since there can be no coherence
            without taking into account the fields.
        polarized : boolean (default True)
            Polarization of the incident light, used only if fields is True.
            If True, each packet is initially polarized along x. If False,
            each packet initially has equal x and y amplitudes with random
            phases, so that the ensemble of packets is unpolarized, although
            each packet is elliptically polarized.

        Returns
        -------
        None

        Notes
        -----
        For sphere boundary, incidence angle currently must be 0

        References
        ----------
        B. van Ginneken, M. Stavridi, J. J. Koenderink, “Diffuse and specular
        reflectance from rough surfaces”, Applied Optics, 37, 1 (1998) (has
        definition of rsm slope of the surface).

        """

        wavelen = wavelen.to_preferred()
        self.wavelen = wavelen
        self.model = model

        n_sample = model.index_external(wavelen)
        n_medium = model.index_medium(wavelen)

        self.coarse_roughness = coarse_roughness
        if fine_roughness > 1 or fine_roughness < 0:
            raise ValueError("fine roughness fraction must be between 0 and 1")
        self.fine_roughness = fine_roughness
        self.min_angle = min_angle
        self.num_thetas = num_thetas

        # Define scattering angles at which the phase function will be
        # calculated (typically from a small angle to pi). A non-zero small
        # angle may be needed because S(q=0) can be subject to numerical
        # artifacts. To prevent any errors or warnings, set the minimum value
        # of angles to be a small value, such as 0.01.
        angles = np.linspace(min_angle, np.pi, num_thetas)

        if fields and isinstance(model, sc.model.HardSphereMixture):
            raise NotImplementedError("Tracking fields is not yet "
                                      "implemented for HardSphereMixture")

        # calculate scattering quantities using the Model object
        dscat = model.differential_cross_section(wavelen, angles)
        cscat = model.scattering_cross_section(dscat)
        self.p = model.phase_function(dscat)
        # store the differential cross section, which sample_angles() uses to
        # sample phi when fields are tracked
        self.dscat = dscat

        # calculate scattering and absorption coefficients in standard units
        self.mu_scat = (model.number_density.to_preferred().magnitude * cscat)
        self.mu_abs = model.absorption_coefficient(wavelen)

        # store leading dimensions (any dimensions to broadcast over, such as
        # wavelength or volume fraction).  These are determined by phase func
        p_leading = self.p.isel({sc.Coord.THETAIDX:0}, drop=True)
        self.leading_coords = p_leading.coords
        self.leading_dims = p_leading.dims
        self.leading_shape = p_leading.shape

        # if there is fine surface roughness, also calculate and return the
        # scatt coeff from Mie theory. We assume that fine roughness particles
        # are in the matrix and not in the effective sample medium.
        if fine_roughness > 0.:
            if isinstance(model, sc.model.HardSphereMixture):
                raise NotImplementedError("Fine roughness is not yet "
                                          "implemented for "
                                          "HardSphereMixture")
            # We use the same form factor and lengthscale from the existing
            # model. Just need to change the external index to that of the
            # matrix and change the structure factor to a constant. We copy the
            # model to avoid modifying the original
            roughness_model = copy.deepcopy(model)
            roughness_model.index_external = roughness_model.index_matrix
            roughness_model.structure_factor = sc.structure.Constant(1.0)

            dscat = roughness_model.differential_cross_section(wavelen, angles)
            cscat_total_mie = roughness_model.scattering_cross_section(dscat)
            mu_scat_mie = (roughness_model.number_density.to_preferred()
                           .magnitude * cscat_total_mie)

            self.mu_scat_mie = mu_scat_mie

        self.nevents = nevents
        self.ntrajectories = ntraj
        self.boundary = boundary

        if rng is None:
            self.rng = sc.rng
        else:
            self.rng = rng

        # get the spot size magnitude to multiply by initial x and y positions
        spot_size_magnitude = spot_size.to_preferred().magnitude

        if boundary == 'film':
            # raise error if user inputs a value for sphere diameter
            if sample_diameter is not None:
                raise ValueError("for film geometry, sample_diameter must be "
                                 "set to None")
            # randomly choose positions on interval [0,1] for x and y
            r0 = self.rng.random((2, ntraj))
            # set z coordinate to 0 for initial position
            r0 = np.concatenate([r0, np.zeros((1, ntraj))])

            # initialize the incident angles theta and phi. The user can input
            # data or sample randomly from a uniform distribution between a min
            # and a max incident angles.
            if incidence_theta_data is not None:
                if len(incidence_theta_data) != ntraj:
                    raise ValueError("length of incidence_theta_data must be "
                                     "equal to number of trajectories")
                theta = incidence_theta_data
            else:
                incidence_theta_min = incidence_theta_min.to('rad').magnitude
                incidence_theta_max = incidence_theta_max.to('rad').magnitude
                theta = self.rng.uniform(incidence_theta_min,
                                         incidence_theta_max, ntraj)

            if incidence_phi_data is not None:
                if len(incidence_phi_data) != ntraj:
                    raise ValueError("length of incidence_phi_data must be "
                                     "equal to number of trajectories")
                phi = incidence_phi_data
            else:
                incidence_phi_min = incidence_phi_min.to('rad').magnitude
                incidence_phi_max = incidence_phi_max.to('rad').magnitude
                phi = self.rng.uniform(incidence_phi_min, incidence_phi_max,
                                       ntraj)

            sinphi = np.sin(phi)
            cosphi = np.cos(phi)

        elif boundary == 'sphere':
            # raise error if user forgets to input a value for sphere diameter
            if sample_diameter is None:
                raise ValueError("for sphere geometry, sample_diameter must "
                                 "be a physical quantity, not None")

            if isinstance(sample_diameter, sc.Quantity):
                sample_radius = sample_diameter.to_preferred().magnitude/2
            else:
                sample_radius = sample_diameter/2

            # randomly choose r on interval [0,1] and scale by spot size radius
            r = np.sqrt(self.rng.random(ntraj)) * spot_size_magnitude/2

            # randomly choose th on interval [0,2*pi]
            th = 2*np.pi*self.rng.random(ntraj)

            # convert to x and y, so that the points are randomly distributed
            # across the cross sectional area of the sphere
            # for details, see:
            # https://mathworld.wolfram.com/DiskPointPicking.html
            x = r * np.cos(th)
            y = r * np.sin(th)
            # calculate z-positions from x- and y-positions
            z = sample_radius - np.sqrt(sample_radius**2 - x**2 - y**2)
            r0 = np.array([x, y, z])

            # find the minus normal vectors of the sphere at initial positions
            r0_magnitude = np.sqrt(x**2 + y**2 + (z - sample_radius)**2)
            # neg_normal should have shape [3, ntraj]
            neg_normal = np.array([-x / r0_magnitude,
                                   -y / r0_magnitude,
                                   -(z - sample_radius)/r0_magnitude])
            # solve for theta and phi for these samples
            theta = np.arccos(neg_normal[2])
            cosphi, sinphi = neg_normal[0:-1] / np.sin(theta)

        else:
            raise ValueError("boundary must be of type 'film' or 'sphere'")

        # If there is no coarse roughness (e.g. surface is flat)
        if coarse_roughness == 0:
            # Refraction of incident light upon entering the sample
            theta = refraction(theta, n_medium, n_sample)
            theta = theta.rename({"dim_0": "trajectory"})
            theta.coords["trajectory"] = range(ntraj)
        else:
            theta = xr.DataArray(theta, coords={"trajectory": range(ntraj)})
            theta = theta.expand_dims(n_sample.coords)

        # Set up position DataArray. Shape is (..., 3, nevents+1,
        # ntrajectories). The last entry is the position after the final event
        position = xr.DataArray(0.0, dims=["component", "event", "trajectory"],
                                coords = {"component": ["x", "y", "z"],
                                          "event": range(nevents+1),
                                          "trajectory": range(ntraj)})
        # add dimensions and coords from refractive index (includes wavelength)
        position = position.expand_dims(n_sample.coords).copy()
        # set initial position. Note that the initial position is broadcast
        # over all the leading dimensions, so that the same initial state is
        # used for (for example) each wavelength
        position.loc[dict(event=0)] = r0

        sintheta = np.sin(theta)
        costheta = np.cos(theta)

        # calculate new directions using refracted theta and initial phi
        kx, ky, kz = (sintheta * cosphi), (sintheta * sinphi), costheta
        k0 = xr.concat([kx, ky, kz], dim = "component")
        k0.coords["component"] = ["x", "y", "z"]

        # set up direction DataArray. Shape is (..., 3, nevents,
        # ntrajectories). Should have one fewer entry than position DataArray
        # because we don't track direction in the last event.
        direction = xr.zeros_like(position.isel(dict(event=slice(0, -1))))
        # initial state should be broadcast over leading dimensions
        direction.loc[dict(event=0)] = k0

        # as noted in docstring, weights are set to 1 for the first event.  The
        # remaining 1s in the array will be overwritten during the simulation
        weight = xr.ones_like(position.sel(component='x', drop=True))

        # set up trajectory Dataset.  Wait to include directions until after
        # we've accounted for coarse roughness
        self.traj = xr.Dataset({"position": position,
                                "weight": weight})

        if coarse_roughness == 0:
            # plot the initial positions and directions of the trajectories
            if plot_initial and (boundary == 'sphere'): # pragma: no cover
                fig = plt.figure()
                ax = fig.add_subplot(111, projection='3d')
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                ax.set_zlabel('z')
                ax.set_ylim([-sample_radius, sample_radius])
                ax.set_xlim([-sample_radius, sample_radius])
                ax.set_zlim([0, sample_radius])
                ax.set_title('Initial Positions')
                ax.view_init(-164,-155)
                X, Y, Z, U, V, W = [x, y, z, kx, ky, kz]
                ax.quiver(X, Y, Z, U, V, W, color = 'g')

                X, Y, Z, U, V, W = [x, y, z, np.zeros(ntraj), np.zeros(ntraj),
                                    np.ones(ntraj)]
                ax.quiver(X, Y, Z, U, V, W)

                # draw wireframe hemisphere
                u, v = np.mgrid[0:2*np.pi:20j, np.pi/2:0:10j]
                x = sample_radius*np.cos(u)*np.sin(v)
                y = sample_radius*np.sin(u)*np.sin(v)
                z = sample_radius-sample_radius*np.cos(v)
                ax.plot_wireframe(x, y, z, color=[0.8,0.8,0.8])

        # if the surface has coarse roughness
        else:
            args = [direction, n_medium, n_sample, coarse_roughness, boundary]
            direction, kz0_rot, kz0_refl = coarse_roughness_enter(*args,
                                                                  rng=self.rng)
            self.traj["kz0_rot"] = kz0_rot
            self.traj["kz0_refl"] = kz0_refl

        self.traj["direction"] = direction

        if fields:
            # The field is initialized with nevents+1 because we want to save
            # the value of the field from before the photon enters the sample.
            # Shape should be (..., 3, nevents+1, ntraj)
            fields = xr.zeros_like(position).astype(complex)

            # initialize the incident field along x if polarized is True,
            # otherwise with equal x and y amplitudes (see `polarized` above).
            # Phases are random unless coherent is True
            if coherent:
                phase = np.zeros((2,ntraj))
            else:
                phase = self.rng.random((2, ntraj))*2*np.pi
            if polarized:
                fields.loc[dict(event=0, component="x")] = np.exp(phase[0]*1j)
            else:
                fields.loc[dict(event=0, component=slice("x","y"))] = \
                    np.exp(phase*1j)

            fields.loc[dict(event=0)] = normalize(fields.sel(event=0))

            # first step into the sample has the same field vector as before
            fields.loc[dict(event=1)] = fields.sel(event=0)

            # note that same initial values are broadcast to all wavelengths
            # (and other leading dimensions)
            self.traj["fields"] = fields

        # save initial state
        self.initial_state = self.traj.sel(event=0)

    def reset(self):
        """Resets trajectories to initial state.
        """
        # fill existing traj array with nans
        self.traj = xr.full_like(self.traj, np.nan)
        # now copy initial positions
        self.traj.loc[dict(event=0)] = self.initial_state
        if "fields" in self.traj:
            self.traj.fields.loc[dict(event=1)] = self.traj.fields.sel(event=0)

    def run(self, rng=None):
        """Run the simulation.

        Parameters
        ----------
        rng: numpy.random.Generator object (default None)
            Random number generator. If not specified, use the generator stored
            in the Simulation object

        Returns
        -------
        None

        """
        # Sample trajectory angles
        angles = self.sample_angles(rng=rng)
        # Sample step sizes
        step = self.sample_step(rng=rng)

        fields = "fields" in self.traj

        if fields:
            # When fields are tracked, phi is sampled from its distribution for
            # light polarized along x (see sample_angles()), so phi is measured
            # from the incoming polarization rather than from the previous
            # scattering plane. The rotation that actually takes one scattering
            # plane to the next is alpha = gamma + phi, where gamma is the
            # polarization angle of the incoming field relative to the previous
            # scattering plane.
            #
            # gamma depends only on the field, not on the direction, so we can
            # propagate the field in its local basis first, calculate alpha,
            # then use the resulting alpha to propagate the direction self-
            # consistently. Both must use alpha, otherwise the field and the
            # direction of propagation end up in frames that differ by the
            # accumulated gamma rotations.
            *local_fields, alpha = self.calc_local_fields(angles)
            self.scatter(angles, effective_azimuth=alpha)
        else:
            self.scatter(angles)

        self.move(step)
        self.absorb(step)

        # rotate the fields into global coordinates and add the propagation
        # phase
        if fields:
            self.calc_fields(angles, step, local_fields, alpha)

    def sample_angles(self, rng=None):
        """Samples scattering angles (theta) and azimuthal angles (phi)

        Theta is sampled from the phase function for unpolarized light. If
        fields are tracked, phi is then sampled from its conditional
        distribution given theta, and phi represents the azimuth from the
        polarization direction. Otherwise phi is sampled from a uniform
        distribution.

        Parameters
        ----------
        rng : numpy.random.Generator object (default None)
            Random number generator. If not specified, use the generator stored
            in the Simulation object

        Returns
        -------
        sampled_angles : `xr.Dataset` (dims=..., event, trajectory)
            Sampled scattering and azimuthal angles ("theta", "phi"), and the
            index of each sampled theta on the grid of scattering angles
            ("theta_index")

        Notes
        -----
        The phase function p(theta, phi) is the differential scattering cross
        section divided by the scattering cross section C_sca (B&H p. 72),
        normalized so that its integral over all solid angles is 1 (per B&H
        convention -- other conventions differ). It is a probability density
        per unit solid angle Omega. Because d(Omega) = sin(theta) d(theta)
        d(phi), the joint probability density is

            f(theta, phi) = p(theta, phi) sin(theta),

        and the marginal and conditional distributions for (theta, phi) must be
        calculated from f, not from p. We factor f as

            f(theta, phi) = f(theta) f(phi | theta),

        and sample theta from the marginal distribution f(theta) and then phi
        from the conditional distribution f(phi | theta).

        For unpolarized light, the phase function is independent of phi, and so
        (by normalization) we have

            f(theta, phi) = 2 pi p(theta) sin(theta) f(phi),

        where p(theta) is the phase function for unpolarized light. We
        therefore sample theta from f(theta) evaluated on the grid of theta
        values used to calculate the phase function, where

            f(theta) = 2 pi p(theta) sin(theta)

        and we sample phi from the uniform distribution f(phi) = 1/(2 pi).

        For light polarized along x, with phi measured from the x axis, the
        phase function is (following B&H eq. 4.75)

            p(theta, phi) = (|S2|^2 cos^2(phi) + |S1|^2 sin^2(phi))
                            / (k^2 C_sca).

        Note that in the form-structure model, |S1|^2 and |S2|^2 come from the
        Mie amplitude scattering matrix and are multiplied by the structure
        factor, which depends only on theta. Integrating f(theta, phi) over phi
        and using the integral of cos^2(phi) or sin^2(phi) from 0 to 2 pi,
        which is pi, gives the marginal distribution of theta:

            f(theta) = pi (|S2|^2 + |S1|^2) sin(theta) / (k^2 C_sca)
                     = 2 pi p(theta) sin(theta).

        Note that this is the *same* marginal distribution as for unpolarized
        light. What changes in this case is the sampling distribution for phi,
        which is now conditional on theta.

        To find the conditional distribution f(phi | theta), we divide
        f(theta, phi) by f(theta) and use cos^2(phi) = (1 + cos(2 phi))/2
        and sin^2(phi) = (1 - cos(2 phi))/2:

            f(phi | theta) = (1 + beta(theta) cos(2 phi)) / (2 pi),

        where

            beta(theta) = (|S2|^2 - |S1|^2) / (|S2|^2 + |S1|^2).

        Because |beta| <= 1, f(phi | theta) is nonnegative. Note that the
        structure factor cancels from beta.

        For the fields model, we sample theta from the same marginal
        distribution as for unpolarized light, and we use the sampled values
        for both the intensity and the field calculations. We then sample phi
        from f(phi | theta) by rejection: we draw a trial phi uniformly from
        [0, 2 pi) and accept it with probability

            (1 + beta cos(2 phi)) / (1 + |beta|),

        which is f(phi | theta) divided by its maximum value, (1 + |beta|)/(2
        pi). Rejected samples are drawn again. The accepted values must, by
        construction, be distributed according to f(phi | theta). The algorithm
        converges quickly because on average at least half of the trials are
        accepted, since the average acceptance probability is 1/(1 + |beta|) >=
        1/2.

        Finally, note that the conditional distribution of phi is derived for
        linearly polarized light, even though the polarization is generally
        elliptical after a scattering event. This is the approximation we use
        in the fields model (see note under `calc_local_fields()`).

        """
        if rng is None:
            rng = self.rng

        # The direction for the first event is defined upon initialization
        # so we only need to sample nevents-1.
        nsamples = self.nevents-1
        ntraj = self.ntrajectories
        sampling_shape = self.leading_shape + (nsamples, ntraj)

        p = self.p
        thetas = p.coords["theta"]

        # random numbers for sampling phi if fields are not tracked. These are
        # drawn before theta is sampled so that the random number stream, and
        # therefore the results, are the same as in previous versions
        rand = rng.random(sampling_shape)

        # Marginal distribution of theta, f(theta) = 2 pi p(theta) sin(theta)
        prob = p * np.sin(thetas)*2*np.pi
        # normalize to make it add up to 1
        prob_norm = prob/prob.sum(sc.Coord.THETAIDX)

        # expand and transpose to ensure proper broadcasting in sc.choice()
        prob_norm = (prob_norm.expand_dims(("event", "trajectory"))
                     .transpose(*self.leading_dims, "event", "trajectory",
                                ...))

        # Randomly sample the index of the scattering angle theta (we need the
        # index to look up beta below)
        theta_ind = sc.choice(p.coords[sc.Coord.THETAIDX], sampling_shape,
                              prob_norm, rng=rng)
        theta = thetas.to_numpy()[theta_ind]

        if "fields" in self.traj:
            # Sample phi from f(phi | theta) = (1 + beta cos(2 phi))/(2 pi),
            # with beta = (|S2|^2 - |S1|^2)/(|S2|^2 + |S1|^2), by rejection
            # (see Notes)
            beta = ((self.dscat.loc["par"] - self.dscat.loc["perp"])
                    / self.dscat.loc["total"])
            # put theta as last axis and insert events and trajectories axes.
            # Shape of beta is (..., 1, 1, num_thetas)
            beta = (beta.transpose(*self.leading_dims, sc.Coord.THETAIDX)
                    .to_numpy()[..., np.newaxis, np.newaxis, :])
            # look up beta at the sampled value of theta. Afterward, beta is a
            # 1D array flattened from (..., nevents-1, ntraj) containing beta
            # at each sampled angle for every event and trajectory
            beta = np.take_along_axis(beta, theta_ind[..., np.newaxis],
                                      axis=-1)[..., 0].ravel()

            # rejection sampling
            phi = np.empty(beta.size)
            pending = np.arange(beta.size)
            while pending.size > 0:
                trial = 2*np.pi*rng.random(pending.size)
                b = beta[pending]
                # accept with probability f(phi | theta) divided by its maximum
                accept = (rng.random(pending.size) * (1 + np.abs(b))
                          < 1 + b*np.cos(2*trial))
                phi[pending[accept]] = trial[accept]
                pending = pending[~accept]
            phi = phi.reshape(sampling_shape)
        else:
            # Randomly sample azimuthal angle phi from uniform distribution
            # [0 - 2pi]
            phi = 2*np.pi*rand

        # Assign coords, setting event number correctly (note again that we did
        # not sample angles for event 0)
        theta = xr.DataArray(theta,
                             dims = (self.leading_dims
                                     + ("event", "trajectory")),
                             coords = {"event": range(1, self.nevents),
                                       "trajectory": range(ntraj)})
        theta = theta.assign_coords(self.leading_coords)
        sampled_angles = xr.Dataset(
            {"theta": theta,
             "theta_index": xr.DataArray(theta_ind, coords=theta.coords),
             "phi": xr.DataArray(phi, coords=theta.coords)})

        return sampled_angles

    def sample_step(self, rng=None):
        """Samples step sizes from exponential distribution.

        Parameters
        ----------
        rng : `numpy.random.Generator` object (default None)
            Random number generator. If not specified, use the generator stored
            in the Simulation object

        Returns
        -------
        step : array-like
            Sampled step sizes for all trajectories and scattering events.

        """
        if rng is None:
            rng = self.rng
        nevents = self.nevents
        ntraj = self.ntrajectories

        # Generate array of random numbers from 0 to 1
        sampling_shape = self.leading_shape + (nevents, ntraj)
        rand = xr.DataArray(rng.random(sampling_shape),
                            dims = self.leading_dims + ("event", "trajectory"))

        # sample step sizes
        step = -np.log(1.0-rand) / self.mu_scat

        # If there is fine surface roughness, sample the first step from Mie
        # theory for the number of trajectories set by fine_roughness
        if self.fine_roughness > 0:
            ntraj_mie = int(round(ntraj * self.fine_roughness))
            rand_ntraj = xr.DataArray(rng.random(ntraj_mie),
                                      dims=["trajectory"])
            step.loc[dict(event=0, trajectory=slice(0, ntraj_mie))] = \
                -np.log(1.0-rand_ntraj) / self.mu_scat_mie

        # assign event, trajectory coords (leading coords should have already
        # been transferred from mu_scat)
        step = step.assign_coords({"event": range(nevents),
                                   "trajectory": range(ntraj)})

        return step

    def absorb(self, step_size):
        """
        Calculates absorption of photon packet due to traveling the sample
        between scattering events. Absorption is modeled as a reduction of a
        photon packet's weight using Beer-Lambert's law.

        Parameters
        ----------
        step_size: array-like
            Step size of packet (sampled from scattering lengths), in units
            specified by sc.LENGTH_UNIT

        """
        # shift event coord so that step size maps correctly onto weight (the
        # weight at event n is determined by the step at event n-1)
        step = xr.DataArray(step_size)
        step.coords["event"] = range(1, self.nevents + 1)

        mu_abs = self.mu_abs

        # beer lambert
        weight = (self.traj["weight"].sel(event=0)
                  * np.exp(-(mu_abs * step.cumsum("event"))))
        self.traj["weight"].loc[dict(event=slice(1, None))] = weight

    def _initial_basis(self):
        """
        Rotation matrices taking the lab (x, y, z) basis into the local
        (parallel, perpendicular, propagation) basis of each trajectory's
        initial direction.

        The third column of each matrix is the initial direction of
        propagation, so that the basis is consistent with the ones built up in
        `scatter()`. The first two columns are the transverse basis in which
        the incident field components are expressed; they come from the minimal
        rotation taking zhat to the initial direction, which is a rotation
        about the normal to the plane of incidence. That is the correct
        geometric part of refraction at the entrance surface: it leaves the
        component perpendicular to the plane of incidence alone and rotates the
        component lying in that plane.

        At normal incidence this is the identity, which is what the code
        assumed before. It matters when the initial direction is tilted, either
        because the light is incident at an angle or because there is coarse
        surface roughness; without it the field is not perpendicular to the
        direction of propagation.

        Note that this does not include the Fresnel transmission amplitudes,
        which differ for the two components and so rotate the polarization
        slightly on top of this. That correction is second order in the angle
        of incidence and is not currently modeled.

        Returns
        -------
        M0 : `np.ndarray` (shape=(..., 3, 3, ntraj))
            Rotation matrices, indexed as [..., row, column, trajectory]

        """
        k0 = (self.traj["direction"].isel(event=0)
              .transpose(..., "component", "trajectory").to_numpy())
        kx, ky, kz = k0[..., 0, :], k0[..., 1, :], k0[..., 2, :]

        # sine of the polar angle of the initial direction, and the unit vector
        # along its transverse projection
        sintheta0 = np.sqrt(kx**2 + ky**2)
        # avoid dividing by zero when the direction is along z. There the
        # rotation is about any transverse axis, so we pick x arbitrarily
        safe = np.where(sintheta0 == 0, 1., sintheta0)
        ux = np.where(sintheta0 == 0, 1., kx/safe)
        uy = np.where(sintheta0 == 0, 0., ky/safe)

        # this is R_z(phi0).R_y(theta0).R_z(-phi0), the rotation about
        # zhat x k0 that takes zhat to k0. Its third column is k0 by
        # construction.
        M0 = np.array(
            [[kz*ux**2 + uy**2, (kz - 1)*ux*uy, kx],
             [(kz - 1)*ux*uy, kz*uy**2 + ux**2, ky],
             [-sintheta0*ux, -sintheta0*uy, kz]])
        # move the row and column axes to just before the trajectory axis
        return np.moveaxis(M0, (0, 1), (-3, -2))

    def scatter(self, angles, effective_azimuth=None):
        """Calculates the directions of propagation after scattering.

        At a scattering event, a photon packet adopts a new direction of
        propagation, which is randomly sampled from the phase function. The new
        direction of propagation also changes the polarization direction.

        Parameters
        ----------
        angles : `xr.Dataset` (dims=..., event, trajectory)
            Scattering (theta) and azimuthal (phi) angles sampled from the
            phase function ("theta", "phi"). Theta and phi are angles that are
            defined with respect to the previous corresponding direction of
            propagation. Thus, they are defined in a local spherical coordinate
            system. All have dimensions of (nevents, ntrajectories).
        effective_azimuth : `xr.DataArray` (dims=..., event, traj), optional
            Azimuthal angle to rotate the scattering plane by, used in place of
            the sampled phi. This is needed when fields are tracked: there phi
            is sampled from its distribution for light polarized along x, so
            the sampled phi is measured from the incoming polarization
            direction rather than from the previous scattering plane. The
            rotation from the previous scattering plane to the current one is
            then alpha = gamma + phi, where gamma is the polarization angle of
            the incoming field. See `calc_local_fields()`, which computes
            alpha. If None (the default), the sampled phi is used, which is
            correct whenever phi is sampled uniformly.

        """
        theta = angles["theta"]
        if effective_azimuth is None:
            phi = angles["phi"]
        else:
            phi = effective_azimuth
        # shape of theta and phi is (..., nevents-1, ntraj)
        theta = theta.transpose(..., "event", "trajectory").to_numpy()
        phi = phi.transpose(..., "event", "trajectory").to_numpy()
        kn = self.traj["direction"]

        # Calculate the new propagation direction by rotation about the y-axis
        # by angle theta followed by rotation about the z-axis by angle phi
        # see pg 105 in A.B. Stephenson lab notebook 1 for derivation and
        # notes

        # M is the cumulative rotation from the lab basis into the local
        # (parallel, perpendicular, propagation) basis of each event, so that
        # M_n = M_(n-1).R_n. Its columns are the parallel, perpendicular and
        # propagation directions of that event, which is why the new direction
        # is simply its third column.
        #
        # Composing the rotations this way, rather than applying R directly to
        # the previous direction vector, is what makes theta and phi (or alpha)
        # the angles relative to the previous direction and scattering plane,
        # as the docstring above specifies. Applying R to the previous
        # direction instead rotates about the global axes, so the angle between
        # successive directions is not the sampled theta except for the first
        # event.
        M = self._initial_basis()

        fields = "fields" in self.traj
        if fields:
            # calc_fields() needs the whole history to rotate the scattered
            # fields from their local bases into lab coordinates. Storing it
            # here means the field and the direction are rotated by exactly the
            # same matrices, so the field stays perpendicular to the direction
            # of propagation by construction rather than by two code paths
            # happening to agree.
            basis = np.empty(M.shape[:-1] + (self.nevents, M.shape[-1]))
            basis[..., 0, :] = M

        # could vectorize this loop if numpy had a cumulative matrix product
        # ufunc.  But np.cumprod only does element by element.
        for n in np.arange(1, self.nevents):
            # R_n is the product of the rotation matrices R_z(phi).R_y(theta)
            # (or R_z(alpha).R_y(theta) if an azimuth was passed in) for event
            # n, expressed in the local basis of the previous event. Its shape
            # is (..., 3, 3, ntraj). We calculate the sines and cosines one
            # event at a time so that the rotation matrices for all events are
            # never stored at once. Note theta[..., n-1, :] is the angle for
            # event n because theta has nevents-1 events and kn has nevents+1.
            st, ct = np.sin(theta[..., n-1, :]), np.cos(theta[..., n-1, :])
            sp, cp = np.sin(phi[..., n-1, :]), np.cos(phi[..., n-1, :])
            R_n = np.stack([np.stack([ct*cp, -sp, st*cp], axis=-2),
                            np.stack([ct*sp, cp, st*sp], axis=-2),
                            np.stack([-st, np.zeros_like(sp), ct], axis=-2)],
                           axis=-3)

            # Compose the rotation for the current event onto the accumulated
            # basis. We use numpy for performance. The overhead of xr.dot() is
            # too costly in a loop.
            #
            # The einsum is the ordinary matrix product M.R_n, taken separately
            # for each trajectory: the free indices i and k label the rows and
            # columns of the 3x3 frame, l labels the trajectory, and j is
            # summed over. Written out,
            #
            #     M_new[i, k] = sum_j M[i, j] * R_n[j, k].
            #
            # The explicit equivalent below is much slower but shows the
            # contraction directly, and can be swapped in to check the einsum:
            #
            # M_new = np.zeros_like(M)
            # for i in range(3):
            #     for k in range(3):
            #         for j in range(3):
            #             M_new[..., i, k, :] += (
            #                 M[..., i, j, :]
            #                 * R_n[..., j, k, :])
            # M = M_new
            M = np.einsum("...ijl, ...jkl -> ...ikl", M, R_n)
            kn.data[..., n, :] = M[..., :, 2, :]
            if fields:
                basis[..., n, :] = M

        # Update all the directions of the trajectories
        self.traj["direction"] = kn
        if fields:
            self.basis = basis

    def _polarization_angle(self, Epar, Eperp):
        """
        Real-valued orientation angle gamma of the polarization ellipse of a
        Jones vector (Epar, Eperp), relative to the par/perp basis it is
        expressed in.

        Defined via the Stokes parameters Q = |Epar|^2 - |Eperp|^2 and
        U = 2*Re(Epar * conj(Eperp)) as gamma = 0.5*arctan2(U, Q). Unlike the
        naive gamma = arctan(Eperp/Epar), this is real-valued even when Epar
        and Eperp have different complex phases (elliptical polarization), and
        it is invariant under multiplying (Epar, Eperp) by any common complex
        scalar (e.g. an isotropic propagation phase factor) since such a factor
        scales both Q and U by the same real, positive |scalar|**2.

        Note that this keeps only the orientation of the polarization ellipse
        and discards its ellipticity (the Stokes V parameter). That is exact
        for linearly polarized light and approximate otherwise; see the note on
        the approximation in `calc_local_fields()`.

        Parameters
        ----------
        Epar, Eperp : array-like
            Complex field components in some par/perp basis.

        Returns
        -------
        gamma : array-like
            Real-valued angle (radians) of the polarization ellipse, defined
            mod pi.

        """
        Q = np.abs(Epar)**2 - np.abs(Eperp)**2
        U = 2 * np.real(Epar * np.conj(Eperp))
        return 0.5 * np.arctan2(U, Q)

    def calc_local_fields(self, angles):
        """Propagates the field through the scattering events, keeping it in
        the local (parallel, perpendicular) scattering-plane basis of each
        event, and returns the effective azimuthal rotations needed to get from
        one scattering plane to the next accounting for the additional rotation
        of the polarization direction.

        Assumes the incident light propagates along +z and (for polarized
        light) is polarized along +x.

        Here is an outline of how it is implemented:

        We start by expressing the incoming field in the scattering plane basis
        of the upcoming event. When fields are tracked, phi is sampled from its
        distribution for light polarized along x (see `sample_angles()`), so
        the sampled phi is measured from the incoming polarization direction,
        not from the previous scattering plane. The incoming polarization is
        itself at an angle gamma from the parallel axis of the previous
        scattering plane, so the basis must be rotated by the cumulative angle

            alpha = gamma + phi

        about the propagation direction. This is a rotation of the basis, so
        the field components rotate by -alpha relative to the new basis.

        Once the field is in the scattering plane basis, we multiply it by the
        amplitude scattering matrix, which is diagonal in this basis. This
        gives the amplitude scattering vector (the amplitudes of the
        scattered field components.) We then recalculate gamma, now relative to
        this event's own local basis, and the process repeats.

        The returned alpha must be used to propagate the direction vector in
        scatter() as well for self-consistency.
        Rotating the field basis by gamma while leaving the
        direction rotated by phi alone would leave the field non-transverse.

        Known approximation: the distribution that phi is sampled from is
        derived for *linearly* polarized light, and gamma keeps only the
        orientation of the polarization ellipse. The field arriving at a
        scattering event is generally elliptical and not aligned with the lab x
        axis: S1 and S2 are complex with different phases, so a single
        scattering event already turns linear light elliptical, and the
        polarization is rotated even before the first scattering event by
        refraction at a slanted surface (coarse roughness, or non-normal
        incidence) or by scattering from a surface particle (fine roughness).
        The azimuthal distribution used here is therefore more strongly
        modulated than the true one for elliptically polarized light, and no
        importance weight compensates for the difference.

        Parameters
        ----------
        angles : `xr.Dataset` (dims=..., event, trajectory)
            Sines and cosines of scattering (theta) and azimuthal (phi) angles
            sampled from the phase function.

        Returns
        -------
        Epar_local, Eperp_local : `np.ndarray` (shape=(..., nevents-1, ntraj))
            Complex field components after each scattering event, expressed in
            that event's own local (parallel, perpendicular) basis. Element p
            corresponds to field event p + 2.
        alpha : `xr.DataArray` (dims=..., event, trajectory)
            Cumulative azimuthal rotation gamma + phi for each scattering
            event, which takes the previous scattering plane to the current
            one.

        """
        theta, phi = angles["theta"], angles["phi"]

        n_particle = self.model.sphere.n(self.wavelen)
        n_sample = self.model.index_external(self.wavelen)

        m = sc.index.ratio(n_particle, n_sample)
        # model.sphere is the only sphere in the sample, since
        # Simulation.__init__() does not allow fields to be tracked for
        # mixtures
        x = sc.size_parameter(n_sample, self.model.sphere.radius_q)

        # calculate the Mie amplitude scattering matrix on the grid of angles
        # from which theta was sampled. S1 and S2 have shape (..., num_thetas),
        # where ... are the leading dimensions (such as wavelength)
        thetas = self.p.coords["theta"].to_numpy()
        S1, S2 = mie.amplitude_scattering_matrix(
            m.transpose(*self.leading_dims, ...).to_numpy(),
            x.transpose(*self.leading_dims, ...).to_numpy(), thetas)

        # look up S1 and S2 at the sampled angle of every event. Afterward,
        # they have shape (..., nevents-1, ntraj). For clarity of indexing
        # (0->1) we add a zero element to the list
        theta_ind = angles["theta_index"].to_numpy()[..., np.newaxis]
        S = [0] + [np.take_along_axis(Si[..., np.newaxis, np.newaxis, :],
                                      theta_ind, axis=-1)[..., 0]
                   for Si in (S1, S2)]

        # S3 = S4 = 0 always for a sphere (spherical symmetry), so the
        # amplitude scattering matrix is diagonal in the parallel/
        # perpendicular basis

        En = self.traj["fields"]

        # En has shape (..., 3, nevents+1, ntraj). Events 0 and 1 both hold the
        # incident field, expressed in the lab x, y basis, because the packet
        # propagates into the sample without scattering in the first event.
        Epar = En[..., 0, 1, :].values
        Eperp = En[..., 1, 1, :].values

        # gamma is the polarization angle of the field relative to the basis it
        # is currently expressed in. For the incident field that basis is the
        # lab x, y basis, so gamma is zero for x-polarized light, but not in
        # general (for example for unpolarized light).
        gamma = self._polarization_angle(Epar, Eperp)

        # storage for the field expressed in each event's own local
        # (par, perp) basis, and for the cumulative rotation used to get there
        Epar_local = np.zeros(theta.shape, dtype=complex)
        Eperp_local = np.zeros(theta.shape, dtype=complex)
        alpha = np.zeros(theta.shape)

        # Reminder: there is one less sampled angle than event number,
        # because the first event propogates straight into the sample with
        # no scattering. theta/phi at position p correspond to the
        # scattering event that produces field event n = p + 2.
        for p in range(self.nevents - 1):
            # rotate the basis to align its parallel axis with the incoming
            # polarization (by gamma), then into the scattering plane of this
            # event (by phi)
            alpha_p = gamma + phi.values[..., p, :]
            cos_a = np.cos(alpha_p)
            sin_a = np.sin(alpha_p)

            # this is a basis rotation, so the components rotate by -alpha
            Epar_i = cos_a * Epar + sin_a * Eperp
            Eperp_i = -sin_a * Epar + cos_a * Eperp

            # apply the Mie amplitude scattering matrix, which is diagonal in
            # the scattering plane basis
            #
            # theta rotates the basis about the perpendicular axis, which
            # leaves the (par, perp) components unchanged, so these are
            # already the field in this event's own local basis
            Epar = S[2][..., p, :] * Epar_i
            Eperp = S[1][..., p, :] * Eperp_i

            # Renormalize. The Mie amplitudes are small (|S| ~ 1e-2 is
            # typical), so without this the field decays geometrically and
            # underflows to exactly zero after roughly 230 events, which
            # silently zeroes the fields of every long trajectory in a
            # nevents=300 simulation.
            # calc_fields() discards the per-event magnitude with normalize()
            # anyway, and _polarization_angle() is scale invariant, so this
            # changes nothing except the numerics.
            magnitude = np.sqrt(np.abs(Epar)**2 + np.abs(Eperp)**2)
            magnitude = np.where(magnitude == 0, 1., magnitude)
            Epar = Epar/magnitude
            Eperp = Eperp/magnitude

            # polarization angle relative to this event's local basis, which
            # is what the next event's rotation is measured from
            gamma = self._polarization_angle(Epar, Eperp)

            Epar_local[..., p, :] = Epar
            Eperp_local[..., p, :] = Eperp
            alpha[..., p, :] = alpha_p

        alpha = xr.DataArray(alpha, dims=phi.dims, coords=phi.coords)

        return Epar_local, Eperp_local, alpha

    def calc_fields(self, angles, step, local_fields, alpha, tir_indices=None):
        """
        Calculates the amplitudes of the scattered fields after each scattering
        event, in global x, y, z coordinates.

        Within one trajectory, fields is accounted for by calculating
        the form factor using Mie theory, which gives the scattered fields
        and phase.

        To calculate the effects of interference between different
        trajectories, we include the phase shift calculated from Mie theory, as
        well as the phase shift due to the distances travelled. The structure
        factor contribution comes in through the phase shift due to the
        distances travelled.

        The scattering itself is done by `calc_local_fields()`, which leaves
        the field in the local (parallel, perpendicular) basis of each event.
        Here we rotate those local fields into global x, y, z coordinates and
        add the phase shift due to the distance travelled (calculated as
        k*distance).

        The rotation is not recomputed here. `scatter()` accumulates the
        rotation from the lab basis into each event's local (parallel,
        perpendicular, propagation) basis and stores it as `self.basis`, and we
        reuse it. That is what keeps the field perpendicular to the direction
        of propagation: the local basis is orthogonal to the propagation
        direction by construction, and both are rotated by the same matrices.

        Parameters
        ----------
        angles : `xr.Dataset` (dims=..., event, trajectory)
            Sines and cosines of scattering (theta) and azimuthal (phi) angles
            sampled from the phase function. Currently unused: the rotation is
            taken from `self.basis` instead. Kept because a reimplementation of
            the TIR correction will need the scattering angles.
        step : `xr.DataArray` (dims=..., event, trajectory)
            Step sizes of packets (sampled from scattering lengths)
        local_fields : tuple of `np.ndarray`
            (Epar_local, Eperp_local) as returned by `calc_local_fields()`:
            the field after each scattering event in that event's own local
            basis.
        alpha : `xr.DataArray` (dims=..., event, trajectory)
            Cumulative azimuthal rotation gamma + phi for each scattering
            event, as returned by `calc_local_fields()`. Currently unused here:
            `scatter()` has already applied it in building `self.basis`. Kept
            so that the relationship between the two is explicit at the call
            site.
        tir_indices : `xr.DataArray` (dims=..., trajectory)
            Array of event indices for trajectories with TIR before exit. Not
            currently supported; must be None. See `NotImplementedError` below.

        Returns
        -------
        None, but modifies self.traj["field"] : `xr.DataArray`
            Electric field vector for each trajectory and event in global
            coordinates

        """
        if tir_indices is not None:
            # The old implementation patched costheta/sintheta before building
            # the rotation matrices here. Those matrices are now built once in
            # scatter(), so this correction has to be applied there instead, to
            # the accumulated basis. Nothing in the package or in the analysis
            # scripts passes tir_indices, and the old code path was never
            # tested, so we fail loudly rather than silently doing the wrong
            # thing.
            raise NotImplementedError(
                "TIR correction to the fields needs to be reimplemented "
                "against the cumulative scattering-plane basis built in "
                "Simulation.scatter(); it is not applied by calc_fields() any "
                "more. Call with tir_indices=None.")

        n_sample = self.model.index_external(self.wavelen)
        k = sc.wavevector(n_sample)

        Epar_local, Eperp_local = local_fields

        En = self.traj["fields"]
        E = En.data

        # basis[..., n, :] is the rotation from the lab basis into the local
        # (parallel, perpendicular, propagation) basis of direction event n,
        # as accumulated by scatter(). Reusing it here guarantees that the
        # field is rotated by exactly the same matrices as the direction of
        # propagation, so the field comes out perpendicular to it.
        # shape of En is     (..., 3, nevents+1, ntraj)
        # shape of basis is  (..., 3, 3, nevents, ntraj)
        basis = self.basis

        # write each event's local (par, perp, 0) field into En; it is
        # rotated into global coordinates below. The z (propagation) component
        # stays zero, which is what makes the field transverse in the global
        # frame after the rotation below.
        # Start with event 2 because the 0th event contains the initialized
        # values from before the field enters the sample. The 1st event
        # contains the values for the field after entering the sample, but
        # before scattering
        E[..., 0, 2:, :] = Epar_local
        E[..., 1, 2:, :] = Eperp_local
        E[..., 2, 2:, :] = 0.

        # The incident field is stored in the lab x, y basis, so rotate it into
        # the transverse basis of the initial direction of propagation. This
        # is the identity at normal incidence, and matters when the light
        # enters at an angle or when there is coarse surface roughness.
        E[..., 1, :] = np.einsum("...ijl, ...jl -> ...il",
                                 basis[..., 0, :], E[..., 1, :].copy())

        # The einsum above is a matrix-vector product for each trajectory: i
        # labels the component of the rotated field, l the trajectory, and j
        # is summed over. Written out,
        #
        #     E_new[i] = sum_j basis_0[i, j] * E_1[j].
        #
        # Note that E[..., 1, :] selects event 1 for every component, whereas
        # E[..., i, 1, :] selects one component of it. The equivalent explicit
        # version, much slower but directly readable:
        #
        # E_1 = E[..., 1, :].copy()
        # for i in range(3):
        #     E[..., i, 1, :] = sum(basis[..., i, j, 0, :]*E_1[..., j, :]
        #                           for j in range(3))

        # Rotate each scattered field from its own local basis into lab
        # coordinates. Field event n+1 is produced by the scattering event that
        # sets direction event n, hence the offset in the basis index.
        E[..., 2:, :] = np.einsum("...ijkl, ...jkl -> ...ikl",
                                  basis[..., 1:, :], E[..., 2:, :])

        # The einsum above is the same matrix-vector product as for the
        # incident field, but applied to every event at once: i labels the
        # component of the rotated field, k the event, l the trajectory, and j
        # is summed over. For each event k,
        #
        #     E_new[i, k] = sum_j basis[i, j, k] * E_local[j, k].
        #
        # The basis index is offset by one because field event k + 2 is
        # produced by the scattering event that sets direction event k + 1.
        # The equivalent explicit version, much slower but directly readable:
        #
        # E_local = E[..., 2:, :].copy()
        # for i in range(3):
        #     E[..., i, 2:, :] = sum(
        #         basis[..., i, j, 1:, :]*E_local[..., j, :, :]
        #         for j in range(3))

        # calculate the step propagation factor. Note that step is in units of
        # sc.LENGTH_UNIT and k is in units of 1/sc.LENGTH_UNIT, so the product
        # is the dimensionless accumulated phase k*distance. The phase is set
        # by Re(k); absorption is accounted for separately, through the
        # absorption coefficient (see sc.refraction())
        step_cumul = step.cumsum("event")
        step_phase_factor = np.exp(1j*k.real*step_cumul)
        # shift event coord so that step_phase_factor maps correctly onto field
        step_phase_factor.coords["event"] = range(1, self.nevents + 1)

        # multiply the fields by the phase propagation factor
        # TODO: account for fine roughness by accounting for different phase
        # shift on scattering from fine roughness particles.
        # should multiply by 1 for trajectories do not have fine roughness
        # ntraj_fine = int(round(ntraj * self.fine_roughness))
        En[..., 1:, :] = En[..., 1:, :] * step_phase_factor

        # Normalize
        self.traj["fields"] = normalize(En, return_nan=False)


    def move(self, step):
        """
        Calculates positions of photon packets in all the trajectories.
        After each scattering event, the photon packet gets a new position
        based on the previous position, the step size, and the direction of
        propagation.

        Parameters
        ----------
        step : `xr.DataArray`
            Step sizes between scattering events in each of the trajectories.
            Coordinate `event` should be range(n_events)

        """
        # calculate vector displacement after each event
        disp = self.traj["direction"] * step
        # shift event coord so that displacement maps correctly onto position
        disp.coords["event"] = range(1, self.nevents + 1)

        # The array of positions is a cumulative sum of all of the
        # displacements. Note: we use da.cumsum() because
        # da.cumulative("event").sum() will be much slower if numbagg is not
        # installed. See https://github.com/pydata/xarray/issues/6528
        cumul_disp = disp.cumsum("event")

        # initial position
        r0 = self.traj["position"].sel(event=0)
        # event numbers to update
        events = dict(event=slice(1, None))

        self.traj["position"].loc[events] = (r0 + cumul_disp)

    def plot_coord(self, ntraj, three_dim=False): # pragma: no cover
        """
        Plots the cartesian coordinates of the trajectories as a function of
        the number of scattering events.

        Parameters
        ----------
        ntraj : int
            Number of trajectories.
        three_dim : bool
            If True, it plots the trajectories' coordinates in 3D.

        """

        colormap = plt.cm.gist_ncar
        colors = itertools.cycle([colormap(i) for i in
                                  np.linspace(0, 0.9, ntraj)])

        f, ax = plt.subplots(3, figsize=(8,17), sharex=True)

        ax[0].plot(np.arange(len(self.traj["position"][0,:,0])),
                   self.traj["position"][0,:,:], '-')
        ax[0].set_title('Positions during trajectories')
        ax[0].set_ylabel('x (' + str(sc.LENGTH_UNIT) + ')')

        ax[1].plot(np.arange(len(self.traj["position"][1,:,0])),
                   self.traj["position"][1,:,:], '-')
        ax[1].set_ylabel('y (' + str(sc.LENGTH_UNIT) + ')')

        ax[2].plot(np.arange(len(self.traj["position"][2,:,0])),
                   self.traj["position"][2,:,:], '-')
        ax[2].set_ylabel('z (' + str(sc.LENGTH_UNIT) + ')')
        ax[2].set_xlabel('scattering event')

        if three_dim:
            fig = plt.figure(figsize=(8,6))
            ax3D = fig.add_subplot(111, projection='3d')
            ax3D.set_xlabel('x (' + str(sc.LENGTH_UNIT) + ')')
            ax3D.set_ylabel('y (' + str(sc.LENGTH_UNIT) + ')')
            ax3D.set_zlabel('z (' + str(sc.LENGTH_UNIT) + ')')
            ax3D.set_title('Positions during trajectories')

            for n in np.arange(ntraj):
                ax3D.scatter(self.traj["position"][0,:,n],
                             self.traj["position"][1,:,n],
                             self.traj["position"][2,:,n],
                             color=next(colors))


class MCResult:
    """
    Results from running Monte Carlo simulation.

    Attributes
    ----------
    Methods
    -------

    """
    def __init__(self):
        """
        Constructor for MCResult object.

        Parameters
        ----------

        """
        pass


def coarse_roughness_enter(k, n_medium, n_sample, coarse_roughness, boundary,
                           rng=None):
    """
    Calculates new initial directions based on the coarse roughness of the
    sample.

    Parameters
    ----------
    k : `xr.DataArray`
        Directions of propagation. Has shape of (..., 3, number of events,
        number of trajectories). k0.loc["x"] and k0.loc["y"] are initialized to
        zero, and k0.loc[dict(event=0, component="z")] is initialized to 1.
    n_medium : `xr.DataArray` (dims=...)
        Refractive index of the medium, as output from an `sc.Index` object.
    n_sample : `xr.DataArray` (dims=...)
        Refractive index of the sample, as output from an `sc.Index` object.
    coarse_roughness : float
        Coarse surface roughness should be included when the roughness is large
        on the scale of the wavelength of light. This means that light
        encounters a locally smooth surface that has a slope relative to the
        z=0 plane. Then the model corrects the Fresnel reflection and
        refraction to account for the different angles of incidence due to the
        roughness. The coarse_roughness parameter is the rms slope of the
        surface. If included, it should be larger than 0. There is no upper
        bound, but when the coarse roughness tends to infinity, the surface
        becomes too "spiky" and light can no longer hit it, which reduces the
        reflectance down to 0.
    boundary : string
        Geometrical boundary for Monte Carlo calculations. Current options are
        'film' or 'sphere.' Coarse roughness is currently only implemented for
        a film.
    rng : numpy.random.Generator object (default None)
        If not specified, use the default generator initialized on loading the
        package

    Returns
    -------
    k0_rough : `xr.DataArray`
        Initial direction of propagation, corrected for coarse roughness.
    kz0_rot : `xr.DataArray`
        Initial z-directions that are rotated to account for the fact that
        coarse surface roughness changes the angle of incidence of light. Thus
        these are the incident z-directions relative to the local normal to the
        surface. The array size is (1, ntraj). Only returned if
        coarse_roughness is set to > 0.
    kz0_refl : `xr.DataArray`
        z-directions of the Fresnel reflected light after it hits the sample
        surface for the first time. These directions are in the global
        coordinate system. The array size is (1, ntraj). Only returned if
        coarse_roughness is set to > 0.

    """
    if rng is None:
        rng = sc.rng

    if boundary == 'sphere':
        raise ValueError("course roughness not yet implemented for sphere "
                         "boundary")

    ntraj = k.sizes["trajectory"]

    # for constructing rotation matrices
    zeros = np.zeros(ntraj)
    ones = np.ones(ntraj)
    # "i" is a dummy index that we rename after taking the dot product
    rotcoords = {"i": ["x", "y", "z"],
                 "component": ["x", "y", "z"],
                 "trajectory": range(ntraj)}

    # get the first event only
    k0 = k.sel(event=0)

    # sample the surface roughness angles theta_a
    theta_a_full = np.linspace(0., np.pi / 2, 500)
    with np.errstate(divide='ignore', invalid='ignore'):
        prob_a = (P_theta_a(theta_a_full, coarse_roughness) /
                  sum(P_theta_a(theta_a_full, coarse_roughness)))
    if np.isnan(prob_a).all():
        theta_a = np.zeros(ntraj)
    else:
        theta_a = sc.choice(theta_a_full, ntraj, p=prob_a, rng=rng)

    # In case the surface is rough, then find new coordinates of initial
    # directions after rotating the surface by an angle theta_a around y axis
    sintheta_a = np.sin(theta_a)
    costheta_a = np.cos(theta_a)

    # rotation matrix R_y(theta)
    R = xr.DataArray([[costheta_a, zeros, -sintheta_a],
                      [zeros, ones, zeros],
                      [sintheta_a, zeros, costheta_a]],
                     coords=rotcoords)
    k0_rot = xr.dot(R, k0, dim=("component")).rename({"i": "component"})

    # Find the new angles theta and phi between the incident trajectories and
    # the normal to the new surface after the coordinate axis rotation
    norm = (k0**2).sum(dim="component")
    theta_rot = np.arccos(k0_rot.loc['z'] / norm).drop_vars("component")
    phi_rot = np.arccos(k0_rot.loc['x'] / norm).drop_vars("component")

    # Refraction of incident light upon entering sample
    theta_refr = refraction(theta_rot, n_medium, n_sample)

    k0_rot_refr = xr.concat([np.sin(theta_refr) * np.cos(phi_rot),
                             np.sin(theta_refr) * np.sin(phi_rot),
                             np.cos(theta_refr)],
                            dim="component")
    k0_rot_refr.coords["component"] = rotcoords["component"]

    # Rotate the axes back so that the initial refracted directions are in old
    # (global) coordinates by doing an axis rotation around y by 2pi-theta_a
    R = xr.DataArray(
            [[np.cos(2*np.pi-theta_a), zeros, -np.sin(2*np.pi-theta_a)],
             [zeros, ones, zeros],
             [np.sin(2*np.pi-theta_a), zeros, np.cos(2*np.pi-theta_a)]],
            coords = rotcoords)
    k0_refr = (xr.dot(R, k0_rot_refr, dim=("component"))
               .rename({"i": "component"}))

    # Create an empty array of the initial direction cosines of the right size
    # (shape [..., 3, nevents, ntraj])
    k0_rough = xr.zeros_like(k)

    # Fill up the first row (corresponding to the first scattering event) of
    # the direction cosines array with the randomly generated angles:
    k0_rough.loc[dict(event=0)] = k0_refr

    # Calculate Fresnel reflected directions, which are the same as the initial
    # directions in the local coordinate system but flipping the z sign
    k0_rot_refl = k0_rot.copy()
    k0_rot_refl.loc['z'] = -k0_rot_refl.loc['z']

    # Rotate the axes back so that the reflected directions are in old (global)
    # coordinates by doing an axis rotation around y by 2pi-theta_a
    # We need only the z-component, so perhaps can simplify the expression
    # below
    k0_refl = (xr.dot(R, k0_rot_refl, dim=("component"))
               .rename({"i": "component"}))

    return k0_rough, k0_rot.loc['z'], k0_refl.loc['z']


def P_theta_a(theta_a, r):
    """
    Calculates the probability of surface slope angles as a function of
    surface roughness parameter r.

    Parameters
    ----------
    theta_a : array
        Surface roughness angle between the slope of the surface and the
        z=0 plane.
    r : float (can be structcol.Quantity [dimensionless])
        Surface roughness parameter or rms slope of the surface

    Returns
    -------
    Probability of that the surface will have certain slope angles.

    Reference
    ---------
    B. van Ginneken, M. Stavridi, J. J. Koenderink, “Diffuse and specular
    reflectance from rough surfaces”, Applied Optics, 37, 1 (1998) (has
    definition of rsm slope of the surface).

    """
    term1 = np.sin(theta_a) / r**2 / (np.cos(theta_a))**3
    term2 = np.exp(-(np.tan(theta_a))**2 / (2*r**2))

    return term1 * term2
