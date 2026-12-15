Data cubes
==========

A data cube contains the flux distribution measured in an observation as a function of
position on the sky (RA and Dec) and frequency (or velocity). The main purpose of MARTINI
is to take a :doc:`source </sources/index>` as input and determine how its flux is
distributed in an output data cube.

Data cubes in MARTINI
---------------------

MARTINI uses the :class:`~martini.datacube.DataCube` class to represent the data cube that
will be output as the end product of creating a mock observation. This defines the extent
of the region to be observed, both in position (angular apertures around a central RA and
Dec) and in frequency or velocity (bandwidth around a central frequency, or velocity
offset around a central velocity). The resolution is also defined by the number of pixels
and channels that subdivide the region to be observed.

Using MARTINI's DataCube class
------------------------------

When using MARTINI, most of the time the only interaction with the
:class:`~martini.datacube.DataCube` class is to initialize it and pass it to the main
:class:`~martini.martini.Martini` class. This section therefore focuses on the parameters
that can be set at initialization, but at the bottom there is a short mention of writing
the state of a data cube to disk (and restoring from this).

Initialization parameters
+++++++++++++++++++++++++

The footprint of the mock observation on the sky is set by the four parameters:
``position``, ``px_size``, ``n_px_ra``, ``n_px_dec``. The ``position`` is an
:class:`~astropy.coordinates.SkyCoord` (any distance or velocity that it has is ignored),
and it may specify a coordinate frame (otherwise ICRS is assumed).
It is recommended to choose even numbers of pixels along each axis for ``n_px_ra`` (RA
axis) and ``n_px_dec`` (Dec axis). The ``position`` then controls the location of the
boundary between the two centremost pixels along each axis, the the boundaries of pixels
going out from this centre are each offset in angle by ``px_size`` from their neighbour.
For users accustomed to the FITS_ standard, the ``px_size`` corresponds to ``CDELT`` and
the RA and Dec of the ``position`` correspond to ``CRVAL``, with ``CRPIX`` set to the
boundary between the two central pixels (or the central pixel if an odd number is
chosen). There is also an option to initialize the data cube from a FITS_ header (see
below). The ``px_size`` parameter should be provided with :mod:`astropy.units` with
dimensions of angle.

.. _FITS: https://fits.gsfc.nasa.gov/fits_standard.html

In the spectral direction, the number of channels is set by ``n_channels`` and the
location of the boundary between the two central channels (for an even number of channels)
or the centre of the central channel (for an odd number of channels) is set by
``spectral_centre`` (similar to ``CRVAL``). The ``spectral_centre`` can be specified
either as a velocity (:mod:`astropy.units` with dimensions of speed) or as a frequency
(dimensions of inverse time). Similarly, the spacing between channels, set by
``channel_width`` (similar to ``CDELT``), can be either a frequency spacing or a velocity
spacing. Frequencies and velocities can be mixed freely, so a ``spectral_centre`` in Hz
could be given along with a ``channel_width`` in km/s. The dimensions of ``channel_width``
are important: if these are speed, then the channels will be evenly spaced in velocity,
while if they are frequency the channels will be evenly spaced in frequency.

If a Stokes' axis is desired, this can be enabled with ``stokes_axis=True``.

.. note::

   The size of the array stored by a :class:`~martini.datacube.DataCube` typically changes
   during the process of using MARTINI because some padding is applied (when the source
   is inserted) to ensure accuracy when convolving with a beam, but will return to its
   original size after convolution, and the padding is not included when writing out a
   mock observation. See the :doc:`core routines </martini/index>` section for an
   explanation.

A possible initialization of a :class:`~martini.datacube.DataCube` looks like:

.. code-block:: python

    import astropy.units as U
    from martini import DataCube
    from astropy.coordinates import SkyCoord

    datacube = DataCube(
        n_px_ra=256,
        n_px_dec=256,
        n_channels=64,
        px_size=15 * U.arcsec,
        channel_width=4 * U.km / U.s,
        spectral_centre=1000 * U.km / U.s,
        position=SkyCoord(ra=45 * U.deg, dec=-30 * U.deg),
        stokes_axis=False,
    )

It often makes sense to place the source centre (defined by its position and systemic
velocity) in the centre of the data cube. A convenient way to do this looks like (omitting
the particle data in the source initialization):

.. code-block:: python

    import astropy.units as U
    from astropy.coordinates import SkyCoord
    from martini.sources import SPHSource
    from martini import DataCube

    source = SPHSource(
        position=SkyCoord(
            ra=45 * U.deg,
            dec=-30 * U.deg,
            distance=10 * U.Mpc,
            radial_velocity=-75 * U.km / U.s,
        ),
        h=0.7,
        T_g=...,
        m_g=...,
        fHI_g=...,
        xyz_g=...,
        vxyz_g=...,
        hsm_g=...,
    )
    # the source provides an attribute called vsys
    # defined as h * 100km/s * distance + peculiar (radial) velocity
    datacube = DataCube(
        n_px_ra=256,
        n_px_dec=256,
        n_channels=64,
        px_size=15 * U.arcsec,
        channel_width=4 * U.km / U.s,
        spectral_centre=source.vsys,
        position=source.position,
        stokes_axis=False,
    )

Memory management
+++++++++++++++++

You can set the precision of the data cube array (see also ``spec_dtype`` in
:mod:`~martini.spectral_models`), for example:

.. code-block:: python

    datacube = DataCube(..., cube_dtype=np.float32)

The default is double-precision (``np.float64``). Setting single-precision
(``np.float32``) instead will reduce the memory footprint of the data cube array by a
factor of ``2``. Consider adjusting this if single-precision is sufficient and memory
is tight. A 1024 pixel by 1024 pixel by 1024 channel data cube at double precision
occupies 8 GB of memory, this scales linearly with the product
``n_px_ra * n_px_dec * n_channels``.

Coordinate frames and standard of rest
++++++++++++++++++++++++++++++++++++++

By default the :class:`~martini.datacube.DataCube` coordinate frame is
:class:`~astropy.coordinates.ICRS` that is centred and at rest with respect to the Solar
System barycentre. Some use cases of MARTINI might require a different frame. The frame
is that of the ``position``, so this can be set as
``DataCube(..., position=SkyCoord(..., frame=FK5(equinox="J2000")))``, for example. Keep
in mind that since this frame defines the coordinate system for an observation within a
World Coordinate System (WCS), the coordinate frame must be one that a WCS can represent:
:class:`~astropy.coordinates.ICRS`, :class:`~astropy.coordinates.FK5` or
:class:`~astropy.coordinates.FK4`. A ``position`` given in another frame, either without
RA and Dec (for example :class:`~astropy.coordinates.Galactic` coordinates) or defined by
an origin of velocities (for example :class:`~astropy.coordinates.GCRS`,
:class:`~astropy.coordinates.HCRS` or :class:`~astropy.coordinates.LSRK`), is
transformed to the :class:`~astropy.coordinates.ICRS` frame, so the data cube then has RA
and Dec axes in that frame. The standard of rest of the spectral axis is set separately,
see below.

Note that the source is also defined in the :class:`~astropy.coordinates.ICRS` frame by
default. If the coordinate frame of the :class:`~martini.datacube.DataCube` is changed
from the default, consider whether the source frame needs to be changed to match. In most
cases leaving both in :class:`~astropy.coordinates.ICRS` is all that's needed. You could
link the two programatically like this (schematically), if desired:

.. code-block:: python

    from martini.sources import SPHSource
    from martini import DataCube
    from astropy.coordinates import SkyCoord, LSRK

    source = SPHSource(..., position=SkyCoord(..., frame=LSRK()))
    datacube = DataCube(
        ...,
        position=source.position,
        specsys=source.coordinate_frame.name,
    )

The "standard of rest" (in FITS headers identified by the ``'SPECSYS'`` card) can also be
controlled. When the source is created its velocity is defined with respect to the origin
of the frame of its ``position`` (:class:`~astropy.coordinates.ICRS`, by default), which
is taken to be at rest. The velocity is converted to the
:class:`~martini.datacube.DataCube` coordinate frame and also its standard of rest. By
default this is ``"icrs"`` (i.e. the origin of the :class:`~astropy.coordinates.ICRS`
frame is taken to be at rest). This can be changed with a keyword argument as
``DataCube(..., specsys="lsrk")``, for example. Any `standard of rest supported`_ by
:mod:`astropy` is allowed, and the coordinate origin can be in motion depending on the
choice of standard of rest. Keep in mind that the velocity of the source in its frame will
be converted to the specified standard of rest - for ease of control of where your source
lands in the channels of your :class:`~martini.datacube.DataCube` it's simplest to define
the source in the same standard of rest (and coordinate frame) as that in which you wish
to observe it.

.. _standard of rest supported: https://docs.astropy.org/en/stable/coordinates/
                                spectralcoord.html#common-velocity-frames

Initializing from a FITS header
+++++++++++++++++++++++++++++++

If you have a precise observational footprint in mind because you want to compare with or
even inject sources into an existing data cube, calculating the initialization parameters
for :class:`~martini.datacube.DataCube` can be quite tedious (especially the
``position`` if the target data cube is not defined by its centre). To simplify this
workflow :class:`~martini.datacube.DataCube` provides a method
:meth:`~martini.datacube.DataCube.from_wcs`. This accepts a :class:`~astropy.wcs.WCS`
instance that describes the World Coordinate System of the data cube, and this can be very
easily created from a FITS header. For example, given a FITS file ``my_cube.fits``:

.. code-block:: python

    from astropy import wcs
    from astropy.io import fits
    from martini.datacube import DataCube

    with fits.open("my_cube.fits") as fitsfile:
        fits_hdr = fitsfile[0].header  # header of the main HDU
    fits_wcs = wcs.WCS(fits_hdr)
    datacube = DataCube.from_wcs(fits_wcs)

`A notebook`_ with a worked example of inserting a simulated galaxy into an observed data
cube is provided in the `examples directory`_ on github.

.. _`A notebook`: https://github.com/kyleaoman/martini/blob/main/examples/
                  martini_TNG.ipynb
.. _`examples directory`: https://github.com/kyleaoman/martini/tree/main/examples

While for "normal" initialization of a :class:`~martini.datacube.DataCube` the coordinate
frame and standard of rest can be set (or default to :class:`~astropy.coordinates.ICRS`
and ``"icrs"``, respectively), when a :class:`~martini.datacube.DataCube` is initialized
from a FITS header, MARTINI will try to determine the coordinate frame and standard of
rest from the header. This generally works well for the coordinate frame (but for headers
that don't conform to the FITS standard, could fail, raising an exception originating in
:mod:`astropy`). The header must have RA and Dec axes (e.g. a header with Galactic
longitude and latitude axes is rejected). The standard of rest is in practice less
standardized. MARTINI will look for a ``specsys`` in the WCS object and try to interpret
this as a `standard of rest supported`_ by :mod:`astropy`. If the WCS specifies
``BARYCENT`` this will be interpreted as ``"icrs"`` (a common barycentric frame of
reference), but since this choice is ambiguous a warning will be produced. If the WCS
doesn't specify a ``specsys`` a warning will be produced (ignoring this one probably
results in a crash later in typical MARTINI use). If the WCS does provide a ``specsys``
but MARTINI fails to interpret it an exception is raised. All of this can be overridden by
explicitly setting the standard of rest with ``DataCube.from_wcs(..., specsys="icrs")``,
for example. For a complete list of options you can do:

.. code-block:: python

    from astropy.coordinates import frame_transform_graph
    frame_transform_graph.get_names()

Properties of the data cube
+++++++++++++++++++++++++++

You can access the World Coordinate System (WCS) as a :class:`~astropy.wcs.WCS` object
with (assuming ``datacube = DataCube(...)``:

 - :attr:`datacube.wcs <martini.datacube.DataCube.wcs>`

The channel edges and centres in their intrinsic units (those in which they are evenly
spaced) can be accessed as:

 - :attr:`datacube.channel_mids <martini.datacube.DataCube.channel_mids>`
 - :attr:`datacube.channel_edges <martini.datacube.DataCube.channel_edges>`

or obtained with specifically frequency or velocity dimensions with:

 - :attr:`datacube.frequency_channel_mids <martini.datacube.DataCube.frequency_channel_mids>`
 - :attr:`datacube.frequency_channel_edges <martini.datacube.DataCube.frequency_channel_edges>`
 - :attr:`datacube.velocity_channel_mids <martini.datacube.DataCube.velocity_channel_mids>`
 - :attr:`datacube.velocity_channel_edges <martini.datacube.DataCube.velocity_channel_edges>`

Iterators over the data cube slices in frequency (i.e. "channel maps") and over the
spectra in each pixel can be obtained as:

 - :attr:`datacube.spatial_slices <martini.datacube.DataCube.spatial_slices>`
 - :attr:`datacube.channel_maps <martini.datacube.DataCube.channel_maps>` (same as ``spatial_slices``)
 - :attr:`datacube.spectra <martini.datacube.DataCube.spectra>`

Saving, loading & copying the data cube state
+++++++++++++++++++++++++++++++++++++++++++++

Because some operations that modify :class:`~martini.datacube.DataCube` objects can be
computationally expensive, especially
:meth:`~martini.martini.Martini.insert_source_in_cube`, some functionality to
load/save/copy the state of a datacube object is provided. For instance, the result of
inserting the source in the cube could be cached and the source insertion step skipped if
the cache file exists like this:

.. code-block:: python

    import os
    from martini import Martini, DataCube
    from martini.sources import SPHSource
    from martini.beams import GaussianBeam
    from martini.noise import GaussianNoise
    from martini.sph_kernels import CubicSplineKernel
    from martini.spectral_models import GaussianSpectrum

    cache_filename = "cache.hdf5"  # note h5py must be installed
    cached = os.path.isfile(cache_filename)

    # initialization parameters omitted for this schematic example:
    source = SPHSource(...)
    beam = GaussianBeam(...)
    noise = GaussianNoise(...)
    sph_kernel = CubicSplineKernel(...)
    spectral_model = GaussianSpectrum(...)
    # re-create the data cube with the source already inserted, if cached:
    datacube = DataCube.load_state(cache_filename) if cached else DataCube(...)

    with Martini(
        source=source,
        datacube=datacube,
        beam=beam,
        noise=noise,
        sph_kernel=sph_kernel,
        spectral_model=spectral_model,
    ) as m:
        if not cached:
            m.insert_source_in_cube()  # expensive step
            m.datacube.save_state(
                cache_filename,
                overwrite=False,  # set to True to allow overwriting existing files
            )
        m.add_noise()
        m.convolve_beam()
        m.write_fits("my_mock.fits")

Note that :meth:`~martini.datacube.DataCube.load_state` will only load files created by
the same version of :mod:`martini`.

A data cube passed to :class:`~martini.martini.Martini` keeps any data that it contains,
so a re-created data cube can be given a different noise realization or beam than the one
originally used. Inserting a source discards any data in the data cube (with a warning),
so to insert several sources into the same data cube, combine them first with
:class:`~martini.sources.combined_source.CombinedSource`.

.. warning::

   The :meth:`~martini.datacube.DataCube.save_state` method is not intended to save the
   result of a mock observation. Use the :class:`~martini.martini.Martini` class's
   :meth:`~martini.martini.Martini.write_fits` or
   :meth:`~martini.martini.Martini.write_hdf5` methods for this purpose.

Another possible workflow is to copy a :class:`~martini.datacube.DataCube` to create two
mock observations that share some common initial steps and then differ later:

.. code-block:: python

    import astropy.units as U
    from martini import Martini, DataCube
    from martini.sources import SPHSource
    from martini.beams import GaussianBeam
    from martini.noise import GaussianNoise
    from martini.sph_kernels import CubicSplineKernel
    from martini.spectral_models import GaussianSpectrum

    # initialization parameters omitted for this schematic example:
    source = SPHSource(...)
    beam1 = GaussianBeam(bmaj=30 * U.arcsec, bmin=30 * U.arcsec)
    beam2 = GaussianBeam(bmaj=15 * U.arcsec, bmin=15 * U.arcsec)
    noise = GaussianNoise(...)
    sph_kernel = CubicSplineKernel(...)
    spectral_model = GaussianSpectrum(...)

    with Martini(
        source=source,
        datacube=DataCube(...),
        beam=beam1,
        noise=noise,
        sph_kernel=sph_kernel,
        spectral_model=spectral_model,
    ) as m1:
        m1.insert_source_in_cube()  # expensive step
        datacube2 = m1.datacube.copy()  # bypass expensive step for the second mock
        m1.add_noise()
        m1.convolve_beam()
        m1.write_fits("my_mock1.fits")
    # the components used by m1 are released at the end of its block, re-use them:
    with Martini(
        source=source,
        datacube=datacube2,
        beam=beam2,
        noise=noise,
        sph_kernel=sph_kernel,
        spectral_model=spectral_model,
    ) as m2:
        m2.add_noise()
        m2.convolve_beam()
        m2.write_fits("my_mock2.fits")

.. warning::

   These examples have a subtle potential pitfall. The data cube is padded in preparation
   for convolution with the beam (see :doc:`core routines </martini/index>` section),
   and a saved, re-created or copied data cube keeps the padding for the beam that it was
   created with. A given beam requires a *minimum* pad size, so the copy example has been
   carefully constructed to copy the datacube associated with ``m1`` (with the larger pad
   associated with the larger beam) for use with ``m2`` (that requires a smaller pad
   because of the smaller beam). Swapping the beams results in a pad that is too small
   when the :meth:`~martini.martini.Martini.convolve_beam` step is reached and raises an
   error similar to:

   .. code-block::

       ValueError: datacube padding insufficient for beam convolution (perhaps you loaded
       a datacube state with datacube.load_state that was previously initialized by
       martini with a smaller beam?)

   In this case the source must be inserted again (which pads the data cube as needed by
   the beam) before convolving.
