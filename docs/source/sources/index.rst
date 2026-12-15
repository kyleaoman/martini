Sources
=======

In the context of mock observations of a simulation, the source is the collection of
particles that produce the emission to be "observed".

Sources in MARTINI
------------------

MARTINI has a collection of classes used to store and manipulate the properties of the
source particles. All of these inherit from the
:class:`martini.sources.sph_source.SPHSource` class. This base class can be created by
providing arrays containing the particle coordinates, velocities, masses, etc. The other
source classes are tailored to specific simulations or data formats and will typically
expect one or more filenames as input, along with an identifier specifying a group of
particles (as defined in a group catalogue, for example). These classes will then take
care of reading data from the input files, annotating them with units, doing any required
calculations or conversions, and so on. There are source classes for the EAGLE_,
IllustrisTNG_, Simba_, FIRE_, Colibre and Magneticum_ simulations. The SWIFTGalaxy_
interface to `SWIFT`_-based simulations with a variety of halo catalogue formats is also
supported.

.. _EAGLE: https://icc.dur.ac.uk/Eagle
.. _IllustrisTNG: https://www.tng-project.org
.. _Simba: http://simba.roe.ac.uk
.. _FIRE: https://fire.northwestern.edu/
.. _Magneticum: http://www.magneticum.org/
.. _SWIFTGalaxy: https://github.com/SWIFTSIM/swiftgalaxy
.. _SWIFT: https://github.com/SWIFTSIM/SWIFT

Units in MARTINI
----------------

MARTINI adopts the astropy_ system of :mod:`astropy.units`. A very brief introduction is
given here for users unfamiliar with this module.

.. _astropy: https://www.astropy.org

The most common unit operation in MARTINI is to attach units to scalars or arrays. This is
intuitively achieved by multiplying (or dividing) the scalar/array by the unit. Units can
also be raised to powers.

.. code-block :: python

    import numpy as np
    import astropy.units as U

    mass = 1 * U.Msun
    speeds = np.array([1000, 1001, 1002]) * U.km / U.s
    density = 1 * U.Msun / U.kpc ** 3

These :class:`astropy.units.Quantity` objects can be used in most of the same ways as
ordinary scalars or arrays, but will check unit consistency and/or propagate units during
calculations. For example, attempting to add two quantities with incompatible dimensions
will raise an exception, and dividing a quantity with dimensions of length by a quantity
with dimensions of time will return a quantity with dimensions of speed. Conversion to
different units with the same dimensions can be achieved with the
:meth:`~astropy.units.Quantity.to` method, while the
:meth:`~astropy.units.Quantity.to_value` method will return the (array or scalar) value in
the specified units, without units attached.

.. code-block :: python

    from astropy.units import UnitConversionError

    speeds.to(U.Mpc / U.Gyr)  # returns a Quantity object
    (mass * speeds).to_value(U.kg * U.m / U.s)  # gives numpy array of momenta in SI units
    try:
        mass + density  # incompatible units raise exception!
    except UnitConversionError:
        pass

MARTINI functions that expect :class:`~astropy.units.Quantity` inputs accept any units
with the correct dimensions, so a mass could be specified in kg, Msun, or other mass
units. Any required unit conversions will then happen internally.

The module :mod:`astropy.constants` provides a wide range of pre-defined physical
constants compatible with :mod:`astropy.units`.

Using MARTINI's source classes
------------------------------

The source module contains the simulation particle data and defines how these should be
oriented in space and on the sky to be mock observed. This section details how particle
data should be provided (either directly or through one of the simulation-specific
classes) and how they can be manipulated and inspected before making the actual mock
observation.

Particle arrays
+++++++++++++++

The core information required by the :class:`~martini.sources.sph_source.SPHSource` module
is the set of arrays containing the properties of the particles making up the source.
These are particle coordinates ``xyz_g``, velocities ``vxyz_g``, gas masses ``m_g``, HI
mass fractions ``fHI_g`` (of the gas mass), smoothing lengths ``hsm_g`` and temperatures
``T_g``. All of these require units attached (see above), except the HI mass fractions,
which are dimensionless (a single value can be given for all particles, e.g.
``fHI_g=1.0``). The HI masses of the particles are then ``m_g * fHI_g``, available as the
``mHI_g`` attribute of the source.

.. note::

    Earlier versions of MARTINI took the HI masses as the ``mHI_g`` argument. This is
    deprecated, but still accepted for now: it is equivalent to ``m_g=mHI_g, fHI_g=1.0``,
    i.e. the gas masses are taken to be the HI masses. This makes no difference to the
    mock observations made with :class:`~martini.martini.Martini`, which depend only on
    the HI masses (``m_g * fHI_g``).

The position of the source is defined by the ``(0, 0, 0)`` coordinate location. The ``y``
axis corresponds to right ascension and the ``z`` axis to declination, such that a
particle at ``y=0`` will be placed at the nominal right ascension of the source (see
below), and a particle at ``z=0`` at its nominal declination. Particles offset from the
centre will correspondingly be offset in angle from the centre RA and Dec according to
their offsets in ``y`` and ``z`` at the distance of the particles. The line of sight
toward the centre of the source is along the ``x``-axis, so loosely speaking the
x-component of the particle velocities determines the channels in which they contribute
flux. A particle at the centre of the source with zero velocity in the ``x`` direction
will contribute flux in the channel corresponding to the systemic velocity of the source.
More accurately, MARTINI implements a full perspective projection (in contrast to a
parallel projection) and accounts for the 3D structure of the source. This means that the
"observer" could even be placed *inside* a galaxy to simulate Galactic observations,
yielding accurate results within the limitations of the resolution of the simulation.
Users can rotate/translate particle coordinates to obtain the desired viewing angle to
their source before passing the arrays to the source module, however the source module
also offers features to manipulate the source orientation and visualise previews of the
mock observation. These are explained below.

The HI masses and temperatures of the particles are straightforward to understand. Both
are often tabulated directly in simulation snapshots. If temperature is not present,
usually a related quantity such as internal energy is, from which the temperatures can be
calculated. If HI masses are not available, calculating neutral hydrogen fractions and
partitioning the neutral hydrogen into its atomic and molecular phases may be necessary.
How best to do this depends on the details of individual simulations. More information is
best sought from relevant publications, the documentation of the simulations in question,
or the teams that developed the simulations. For simulations with a corresponding source
module in MARTINI, any calculations needed to obtain temperatures and HI masses are
implemented in the code.

The smoothing lengths are defined as the full width at half-maximum (FWHM) of the SPH
kernel function. Because there is no standard convention for defining smoothing lengths,
this is usually not equal to the smoothing lengths tabulated in snapshots. Users need to
convert the smoothing lengths from their simulation to the equivalent FWHM before passing
them to MARTINI. Further details are in the :doc:`SPH kernels </sph_kernels/index>`
section of the documentation. Again, for simulations supported with MARTINI source
modules, any conversion of smoothing lengths is handled internally.

Simulation-specific source modules
++++++++++++++++++++++++++++++++++

.. _sim-specific-sources:

MARTINI provides source modules to simplify working with publicly-available simulation
data sets. These currently include the :class:`~martini.sources.eagle_source.EAGLESource`,
:class:`~martini.sources.tng_source.TNGSource`,
:class:`~martini.sources.simba_source.SimbaSource` and
:class:`~martini.sources.fire_source.FIRESource`. Example usage including how to obtain
publicly available data is provided in a set of `Jupyter notebooks`_.

The Magneticum_ simulations are supported with the
:class:`~martini.sources.magneticum_source.MagneticumSource`, however detailed examples
are not provided due to the lack of publicly available snapshot data. Interested users can
refer to the API documentation of the class.

There is also a :class:`~martini.sources.swiftgalaxy_source.SWIFTGalaxySource` source
module for SWIFT_ simulation data in conjunction with SOAP_, Velociraptor_ or Caesar_ halo
catalogues. There is also a variant for the COLIBRE simulations, the
:class:`~martini.sources.colibre_source.ColibreSource` module.

Finally, there is an :class:`~martini.sources.so_source.SOSource` module that interfaces
with the SimObj_ package. That package is no longer maintained, but may facilitate working
with some simulations including APOSTLE, C-EAGLE/Hydrangea and Auriga.

.. _Jupyter notebooks: https://github.com/kyleaoman/martini/tree/main/examples
.. _Velociraptor: https://github.com/pelahi/VELOCIraptor-STF
.. _Caesar: https://github.com/dnarayanan/caesar
.. _HBT+: https://github.com/SWIFTSIM/HBTplus
.. _SOAP: https://github.com/SWIFTSIM/SOAP
.. _SimObj: https://github.com/kyleaoman/simobj

Position: sky coordinates, distance and peculiar velocity
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

All source modules accept the ``position`` keyword argument, an
:class:`~astropy.coordinates.SkyCoord` giving the sky coordinates and distance of the
source centre, and optionally its peculiar velocity and coordinate frame. The sky
coordinates and distance define the offset of the particles relative to the observer.
For example:

.. code-block:: python

    import astropy.units as U
    from astropy.coordinates import SkyCoord
    from martini.sources import SPHSource

    source = SPHSource(
        ...,
        position=SkyCoord(
            ra=45 * U.deg,
            dec=-30 * U.deg,
            distance=10 * U.Mpc,
            radial_velocity=-75 * U.km / U.s,  # optional peculiar velocity
        ),
    )

The source is given a recession velocity that places it in the Hubble flow according to
its distance and the Hubble constant
:math:`H_0=h(100\,\mathrm{km}\,\mathrm{s}^{-1}\,\mathrm{Mpc}^{-1})`. By default ``h=0.7``,
but this can be adjusted with the ``h`` keyword argument.

The velocity of the ``position``, if any, is the peculiar velocity of the source. The
systemic velocity of the source is defined as the sum of the Hubble and (line-of-sight)
peculiar velocities: :math:`v_\mathrm{sys}=v_\mathrm{Hubble}+v_\mathrm{peculiar}`. A
positive peculiar velocity therefore makes the source recede faster than
:math:`v_\mathrm{Hubble}=H_0D`, and vice-versa. The source is assigned a nominal systemic
velocity accessible as the ``vsys`` attribute, but particle velocities are shifted
according to their individual distances (this avoids errors in sources with large extents
along the line of sight).

The peculiar velocity can be a 3D velocity: give proper motions (e.g. ``pm_ra_cosdec`` and
``pm_dec``) as well as the ``radial_velocity`` of the ``position``. Proper motions without
a radial velocity are not accepted.

A note on implementation details: the peculiar velocity is (correctly) applied as a
constant, parallel shift to particle velocities in the source. The Hubble flow velocity
offsets, however, are applied to each particle individually along the radial (not
parallel) vectors joining them to the "observer". The nominal systemic velocity of the
source (provided as the ``vsys`` attribute of a source object) is therefore not exactly
the shift applied to each particle in the source, it is that which would be applied to a
particle at exactly the position of the source centre. The components of a 3D peculiar
velocity across the line of sight typically have a negligible influence on an output data
cube unless the observation subtends a large solid angle or the peculiar velocity is
exceptionally large. In these cases their projections onto the radial vector to a particle
can start to make a significant contribution to its line-of-sight velocity. This is,
again, because MARTINI uses a full perspective projection, not a parallel projection.

Coordinate frame
++++++++++++++++

The conversion from the Cartesian coordinates of particles in a simulation to RA, Dec and
distance is conceptually a straightforward conversion to a spherical coordinate system,
but there are many celestial coordinate frames. For many use cases of MARTINI the specific
choice of coordinate frame is unimportant, but when working closely with observational
data the distinction between frames may become important. The frame is that of the
``position``. The :class:`~astropy.coordinates.ICRS` frame (the default of
:class:`~astropy.coordinates.SkyCoord`) is centred on and at rest with respect to the
Solar System barycentre. The source distance is defined from this origin, as is the radial
velocity. `Other frames`_ implemented by :mod:`astropy` can be used, e.g.
``position=SkyCoord(..., frame=GCRS())``. MARTINI's :class:`~martini.datacube.DataCube`
class also defines a coordinate frame. At present using different coordinate frames for
the two is in principle possible but not well supported, so using the same for both is
recommended.

The ``position`` can also be given in a frame without RA and Dec, such as
:class:`~astropy.coordinates.Galactic`, :class:`~astropy.coordinates.Supergalactic` or
:class:`~astropy.coordinates.Galactocentric` coordinates. It is then transformed to the
:class:`~astropy.coordinates.ICRS` frame (including any velocity: a velocity in
:class:`~astropy.coordinates.Galactocentric` coordinates, for example, then includes the
motion of the Sun) and the source is placed as usual. For example:

.. code-block:: python

    import astropy.units as U
    from astropy.coordinates import SkyCoord, Galactocentric

    source = SPHSource(
        ...,
        position=SkyCoord(
            x=1 * U.Mpc,
            y=2 * U.Mpc,
            z=0.5 * U.Mpc,
            v_x=100 * U.km / U.s,
            v_y=-50 * U.km / U.s,
            v_z=20 * U.km / U.s,
            frame=Galactocentric(),
        ),
    )
    source.position  # in the ICRS frame

The orientation of the source on the sky (see ``rotation`` and ``L_coords``) is always
relative to the RA and Dec axes of the frame used to place it.

.. _Other frames: https://docs.astropy.org/en/stable/
                  coordinates/#module-astropy.coordinates.builtin_frames

Particles already in a sky frame
++++++++++++++++++++++++++++++++

In some simulations the (probably Cartesian) coordinates of the particles are already tied
to a known reference frame, such as :class:`~astropy.coordinates.Galactocentric` or
:class:`~astropy.coordinates.Supergalactic`. Such particles can be used to create a source
with :meth:`~martini.sources.sph_source.SPHSource.from_coordinates_in_frame`,
given their coordinates as an :class:`~astropy.coordinates.SkyCoord` (in any sufficiently
specified frame and representation) and a reference ``position`` for the source (for
example from a halo catalogue, usually in the same frame). For example if the simulation
stores Galactocentric coordinates of e.g. a Milky Way satellite galaxy in a Cartesian
representation as ``(x, y, z)`` and ``(vx, vy, vz)``, and the halo catalogue records a
position for the source ``(x0, y0, z0)`` and ``(vx0, vy0, vz0)``, then the source can be
set up like this:

.. code-block:: python

    import astropy.units as U
    from astropy.coordinates import SkyCoord, Galactocentric
    from martini.sources import SPHSource

    coordinates = SkyCoord(
        x=x, y=y, z=z, v_x=vx, v_y=vy, v_z=vz, frame=Galactocentric()
    )
    position = SkyCoord(
        x=x0, y=y0, z=z0, v_x=vx0, v_y=vy0, v_z=vz0, frame=Galactocentric()
    )
    source = SPHSource.from_coordinates_in_frame(
        coordinates, position=position, m_g=m_g, fHI_g=fHI_g, T_g=T_g, hsm_g=hsm_g
    )

Internally, the particles are transformed to the :class:`~astropy.coordinates.ICRS` frame
(unless they are already in a frame with RA and Dec), including their velocities, so that
for example :class:`~astropy.coordinates.Galactocentric` velocities then include the
motion of the Sun. The velocities should be peculiar velocities: as for any source,
:mod:`martini` adds the Hubble flow to each particle along its line of sight. The
``position`` does not move the particles, it sets the reference centre of the source on
the sky, its distance and its systemic velocity (``vsys``). This simply facilitates
centering a :class:`~martini.datacube.DataCube` on the source with
``DataCube(..., position=source.position, spectral_centre=source.vsys)``, for instance.

Manipulating a source before making a mock
------------------------------------------

While particle arrays can be manipulated before passing them to one of MARTINI's source
modules, sometimes it may be more convenient to manipulate them using tools provided by
the source modules.

Rotation and translation
++++++++++++++++++++++++

MARTINI allows source particles to be rotated on initialization, or later by calling the
:meth:`~martini.sources.sph_source.SPHSource.rotate` method. Particles can be translated
after initialization with the :meth:`~martini.sources.sph_source.SPHSource.translate`
method (for "translations" in velocity use
:meth:`~martini.sources.sph_source.SPHSource.boost`).

MARTINI offers two ways of specifying rotations:

 - Using the :class:`scipy.spatial.transform.Rotation` class. This class allows specifying
   rotations in many ways. For example, if a rotation matrix is known then
   ``Rotation.from_matrix(np.eye(3))`` creates the
   :class:`~scipy.spatial.transform.Rotation` object (here the identity rotation matrix
   ``np.eye(3)`` is used as an example). Or, to rotate around the coordinate axes with
   Euler angles: ``Rotation.from_euler("x", 90, degrees=True)`` (90 degree rotation around
   the :math:`x` axis). Note that this :mod:`scipy` class is not aware of :mod:`astropy`
   units so the ``degrees`` keyword argument should be set accordingly (if omitted radians
   are assumed). Refer to the :class:`~scipy.spatial.transform.Rotation` documentation for
   further details.
 - A rotation that manipulates the angular momentum vector of the HI disc is also
   available, called :class:`~martini.L_coords` (:math:`L` for angular
   momentum). This is intended as a convenience when an (approximate) inclination angle
   and position angle are desired. This method first identifies the plane perpendicular to
   the angular momentum of the source (specifically, the angular momentum of the 1/3 of
   the HI by mass closest to the source centre). The source is then rotated to place this
   plane in the ``y-z`` plane. There is a degree of freedom (a rotation about the angular
   momentum vector) here; this is fixed with an arbitrary (but *not* random) choice. From
   this reference orientation the final orientation can then be manipulated with up to 3
   angles. First the galaxy can be rotated around its angular momentum vector (keeping the
   plane of the disc fixed) by an angle ``az_rot``. Next it can be inclined by ``incl``
   toward/away from the line of sight. Finally, it can be rotated by ``pa`` in the plane
   of the sky. All of these angles should be specified using :mod:`astropy.units`. A
   simple helper class :class:`~martini.L_coords`
   (``from martini import L_coords``) is used to specify the angles. For instance
   ``L_coords(incl=60 * U.deg, az_rot=0 * U.deg, pa=20 * U.deg)``. The ``incl`` and
   ``az_rot`` angles default to zero, but ``pa`` defaults to :math:`270^\circ` following
   the convention that it points to the receding side of the galaxy measured East of
   North.

To specify a rotation when initializing the source, the rotation is passed through the
corresponding keyword argument. For example for a
:class:`~scipy.spatial.transform.Rotation`:

.. code-block:: python

    from scipy.spatial.transform import Rotation
    SPHSource(rotation=Rotation.from_matrix(np.eye(3)), ...)

or for a :class:`~martini.L_coords` rotation:

.. code-block:: python

   from martini import L_coords
   SPHSource(L_coords=L_coords(incl=60 * U.deg, az_rot=0 * U.deg, pa=20 * U.deg))

If the source is already initialized then the same arguments can be passed to
:meth:`~martini.sources.sph_source.SPHSource.rotate`:

.. code-block:: python

    source = SPHSource(...)
    source.rotate(rotation=Rotation.from_euler("x", 20, degrees=True))

or

.. code-block:: python

    source = SPHSource(...)
    source.rotate(L_coords=L_coords(incl=60 * U.deg, az_rot=0 * U.deg, pa=20 * U.deg))

.. note::

   An :class:`~martini.L_coords` rotation sets the orientation of the source
   relative to the axes of the coordinates passed in to MARTINI, whatever rotations were
   applied before: using the same :class:`~martini.L_coords` repeatedly gives
   the same orientation each time.

Saving and loading coordinate transformations
+++++++++++++++++++++++++++++++++++++++++++++

The current rotation state of a source (relative to the state in which the particles were
passed in to MARTINI) can be written out to a file (always as a rotation matrix) using
:meth:`~martini.sources.sph_source.SPHSource.save_current_rotation`. This rotation matrix
alone is not enough to fully specify the transformed particle coordinates because they
could have been rotated multiple times with translations interspersed. To avoid confusion
there is no direct way offered to load a saved rotation matrix (but it could be used to
create a :class:`~scipy.spatial.transform.Rotation`...). The full coordinate
transformation for any arbitrary combination of
:meth:`~martini.sources.sph_source.SPHSource.rotate`,
:meth:`~martini.sources.sph_source.SPHSource.translate` and
:meth:`~martini.sources.sph_source.SPHSource.boost` can be encoded in a pair of 4x4 affine
transformation matrices. A :mod:`martini` source object keeps track of the cumulative
transformation internally and this can be written out, then a series of transformations
can be repeated by loading in the outputted matrices. The two functions used for this are
:meth:`~martini.sources.sph_source.SPHSource.save_current_affine_transformations` and
:meth:`~martini.sources.sph_source.SPHSource.load_affine_transformations`. Refer to the
documentation for these functions for further details including the form of the affine
transformation matrices.

Masking
+++++++

A source can be masked to remove particles, if desired. The method
:meth:`~martini.sources.sph_source.SPHSource.apply_mask` enables this. It accepts a
boolean array (or other objects that can be used to index numpy arrays).

Re-using sources
++++++++++++++++

While a source is used by a :class:`~martini.martini.Martini` object (or other MARTINI
objects such as :class:`~martini.martini.GlobalProfile`), it is locked: it cannot be
modified (e.g. rotated, translated, boosted or masked) or used by another such object.
Particles that will not contribute to the mock observation are set aside (the particle
properties of the source then give only the remaining particles). Creating the
:class:`~martini.martini.Martini` object in a ``with`` block releases the source at the
end of the block: all of its particles are restored, and it can be modified and used again
(see :doc:`/martini/index`).

Combining sources
+++++++++++++++++

Martini can only insert a single source into a mock observation, but multiple sources can
be combined into one using the :class:`~martini.sources.combined_source.CombinedSource`
module. To use this set up individual sources using
:class:`~martini.sources.sph_source.SPHSource` and/or the
:ref:`simulation-specific source modules <sim-specific-sources>`, specifying
their distances, sky positions, particle properties, etc. individually. Then they are
straightforward to combine with:

.. code-block:: python

    from martini.sources import SPHSource, CombinedSource

    source1 = SPHSource(...)
    source2 = SPHSource(...)
    source3 = SPHSource(...)
    source = CombinedSource(sources=[source1, source2, source3])

The individual sources are locked by the combined source as soon as they are combined, for
as long as it exists: set them up (e.g. rotate, translate or mask them) before combining
them.

The resulting datacube is identical to making individual datacubes from the constituent
sources and summing them. Some log messages, however, may be more approximate than usual,
e.g. if the individual sources have very different distances the estimated HI mass in the
datacube is not very accurate. This does not impact the accuracy of the mock data cube
itself.

Inspecting a source before making a mock
----------------------------------------

Creating a high-resolution mock observation can be computationally expensive, so it is
useful to be able to view a quick representation of the source to check that it appears as
desired before investing the effort of making a full mock observation. The source modules
provide the :meth:`~martini.sources.sph_source.SPHSource.preview` to enable this. To
illustrate its usage, let's set up a randomly-oriented source using MARTINI's simple
"demo" toy model of a disc, and call
:meth:`~martini.sources.sph_source.SPHSource.preview`:

.. code-block:: python

    import numpy as np
    import astropy.units as U
    from scipy.spatial.transform import Rotation
    from martini import demo_source

    source = demo_source(N=20000)  # create simple disc with 20000 particles
    # a random rotation matrix:
    rotmat = np.array(
        [
            [-0.20808178, -0.97804544, -0.01136216],
            [0.02991471, -0.01797457, 0.99939083],
            [0.97765387, -0.20761513, -0.03299812],
        ]
    )
    # apply it so that the source has no particular orientation:
    source.rotate(Rotation.from_matrix(rotmat))

    source.preview(fig=1)  # uses matplotlib `plt.figure(1)`

The preview function returns the :class:`~matplotlib.figure.Figure` object, so this can be
captured manipulated, if desired. The resulting preview looks like:

.. image:: preview1.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of randomly-oriented
          galaxy.

The number of particles plotted is limited to 5000 to avoid excessively large
:class:`~matplotlib.figure.Figure` objects, but this can be controlled with the
``max_points`` keyword argument. The first panel shows the particle positions in the
``y-z`` plane (which approximately maps to RA and Dec), coloured by the ``x``-component of
the velocity (which approximately maps to the line-of-sight velocity). The second panel
shows the PV diagram of particle along the ``y`` coordinate direction, and the third panel
the same along the ``z`` coordinate direction. Let's rotate the disc to be edge on and
preview it again:

.. code-block:: python

    from martini import L_coords
    source.rotate(
        L_coords=L_coords(incl=90 * U.deg, az_rot=0 * U.deg, pa=270 * U.deg)
    )
    source.preview(fig=2)

.. image:: preview2.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of edge-on galaxy.

This does look like an edge on disc, and the PV diagrams now correspond to the major
(middle panel) and minor (right panel) axis PV diagrams. Let's switch orientations again
to 60 degrees inclined and a position angle offset 45 degrees from its previous value of
270 degrees, and this time we'll show only 100 points.

.. code-block:: python

    source.rotate(L_coords=L_coords(incl=60 * U.deg, az_rot=0 * U.deg, pa=225 * U.deg))
    source.preview(max_points=100, fig=3)

.. image:: preview3.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of inclined galaxy,
          not very clear.

This doesn't look great. The preview function tries to adjust the transparency and sizes
of the points to qualitatively reflect their HI masses and smoothing lengths, but this may
sometimes lead to results that aren't very useful. The points can be forced to a constant
size and transparency with ``point_scaling="fixed"``.

.. code-block:: python

    source.preview(max_points=100, fig=4, point_scaling="fixed")

.. image:: preview4.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of inclined galaxy.

Let's look at a more realistic example from the TNG simulations.

.. code-block:: python

    from astropy.coordinates import SkyCoord
    from martini.sources import TNGSource

    tng_source = TNGSource(
        "TNG50-1",
        99,
        572840,
        api_key="your-tng-api-key-goes-here",
        position=SkyCoord(ra=0 * U.deg, dec=0 * U.deg, distance=10 * U.Mpc),
    )
    tng_source.preview(fig=5)

.. image:: preview5.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of TNG galaxy,
          zoomed out.

The preview function scales the axes to enclose all particles in the source. In this case
we're mostly seeing the hot circumgalactic gas extending out beyond 200 kpc. The ``lim``
keyword argument sets the (absolute value) angular offset from the centre shown in the
preview, and the ``vlim`` keyword argument similarly limits the velocity offset from
zero. Note
that these keyword arguments have no influence on the particles contained in the source,
just on what's visible in the preview. Let's take a guess at the likely size of a disc and
see what's there.

.. code-block:: python

    # 20 kpc at the distance of the source, as an angle:
    lim = (20 * U.kpc / tng_source.distance).to(U.deg, U.dimensionless_angles())
    tng_source.preview(fig=6, lim=lim, vlim=300 * U.km / U.s)

.. image:: preview6.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams of TNG galaxy,
          zoomed in.

Aha, an inclined disc within the hot halo. From here we could continue to adjust the
orientation, if desired.

Because the :mod:`~martini.sources.tng_source.TNGSource` module has automatically
retrieved and loaded the particle arrays, we did not need to pass them in, and therefore
never had a chance to do anything with them, if we desired to. The particle arrays are
accessible as attributes, for example:

.. code-block:: python

    tng_source.coordinates_g  # positions and velocities
    tng_source.mHI_g
    tng_source.T_g
    tng_source.hsm_g

The same attributes exist for all source modules available in MARTINI. The positions and
velocities are stored using features of the :mod:`astropy.coordinates` module to help
manipulate them. The positions and velocities can be accessed like this:

.. code-block:: python

    tng_source.coordinates_g.get_xyz()  # positions
    tng_source.coordinates_g.differentials["s"].get_d_xyz()  # velocities
