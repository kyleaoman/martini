Martini: core routines
======================

The :class:`~martini.martini.Martini` class is the central element of MARTINI.

Putting it all together
-----------------------

Once all of the component modules are set up, creating an instance of
:class:`~martini.martini.Martini` is straightforward, looking something like this:

.. code-block:: python

    source = SPHSource(...)
    datacube = DataCube(...)
    beam = GaussianBeam(...)
    noise = GaussianNoise(...)
    sph_kernel = GaussianKernel(...)
    spectral_model = GaussianSpectrum(...)

    with Martini(
        source=source,
        datacube=datacube,
        beam=beam,
        noise=noise,
        sph_kernel=sph_kernel,
        spectral_model=spectral_model,
    ) as m:
        m.insert_source_in_cube()
        m.add_noise()
        m.convolve_beam()
        m.write_fits("mock.fits")

The arguments to the various modules are omitted here (replaced with ``...``), check the
documentation pages of each module for details. The ``source``, ``datacube`` and
``spectral_model`` arguments are mandatory. The ``sph_kernel`` can be omitted for
sources of simulations with a known SPH kernel (EAGLE, FIRE, Simba, Magneticum and
SWIFT-based simulations such as Colibre), which then use the kernel of the simulation
(see :doc:`SPH kernels </sph_kernels/index>`); for other sources it is mandatory. The
``beam`` is optional in case you want an "intrinsic" observation of the source without
convolution with a beam, and the ``noise`` is also optional in case you don't want any
in your mock observation (or perhaps want to later insert your mock into an observed
noise cube). There is one more optional argument ``quiet`` (defaulting to ``False``)
that can be switched on for batch jobs where you don't want any log messages.

Using the component modules
+++++++++++++++++++++++++++

The :class:`~martini.martini.Martini` object takes ownership of the module instances
passed to it (source, data cube, beam, noise, SPH kernel and spectral model) while it uses
them: they are "locked", so they cannot be modified (for instance the source cannot be
rotated) or passed to another :class:`~martini.martini.Martini` object at the same time.
Creating the :class:`~martini.martini.Martini` object in a ``with`` block, as above,
unlocks the component modules at the end of the block, so that they can be used again -
for example to make another mock observation of the same source from a different viewing
angle:

.. code-block:: python

    for angle in (0, 30, 60):
        source.rotate(Rotation.from_euler("x", angle, degrees=True))  # cumulative
        with Martini(source=source, datacube=DataCube(...), ...) as m:
            m.insert_source_in_cube()
            m.write_fits(f"mock_{angle}.fits")

When the components are unlocked, the source is returned to its state before it was used
(including any particles that were set aside, see below) and the beam and noise are reset
(so that the same noise is produced if the noise module is used again). After the end of
its ``with`` block, the :class:`~martini.martini.Martini` object can only be used to
access its results (e.g. ``m.datacube``), so output files should be written inside the
block. A :class:`~martini.martini.Martini` object can also be created without a ``with``
block, in which case its component modules remain locked for as long as it exists.

Creating the :class:`~martini.martini.Martini` object takes ownership of the components
(see above), but leaves the data cube as it is (including any data that it contains) until
the source is inserted, see below.

Mock observation preview
++++++++++++++++++++++++

Similar to the preview functionality of the :doc:`source module </sources/index>`, the
:class:`~martini.martini.Martini` object has a preview function, but with the added
feature that it can obtain information from the :class:`~martini.datacube.DataCube` member
to draw the boundaries of the observation. The following example sets up a
:class:`~martini.martini.Martini` instance similar to the one used in MARTINI's
:func:`~martini._demo.demo` and generates a preview figure.

.. code-block:: python

    import numpy as np
    from scipy.spatial.transform import Rotation
    import astropy.units as U
    from martini import demo_source, DataCube, Martini
    from martini.beams import GaussianBeam
    from martini.noise import GaussianNoise
    from martini.spectral_models import GaussianSpectrum
    from martini.sph_kernels import CubicSplineKernel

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

    datacube = DataCube(
        n_px_ra=128,
        n_px_dec=128,
        n_channels=32,
        px_size=10.0 * U.arcsec,
        channel_width=10.0 * U.km * U.s**-1,
        spectral_centre=source.vsys,
    )

    beam = GaussianBeam(
        bmaj=30.0 * U.arcsec, bmin=30.0 * U.arcsec, bpa=0.0 * U.deg, truncate=4.0
    )

    noise = GaussianNoise(rms=3.0e-5 * U.Jy * U.beam**-1)

    spectral_model = GaussianSpectrum(sigma=7 * U.km * U.s**-1)

    sph_kernel = CubicSplineKernel()

    m = Martini(
        source=source,
        datacube=datacube,
        beam=beam,
        noise=noise,
        spectral_model=spectral_model,
        sph_kernel=sph_kernel,
    )

    m.preview(fig=1)  # uses matplotlib `plt.figure(1)`

.. image:: preview1.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams, with datacube
          extent overlaid.

The red box marks the extent of the datacube in right ascension, declination and velocity.
The axes limits can also be set to be equal to these extents by setting the keyword
arguments ``lim="datacube"`` and ``vlim="datacube"``:

.. code-block:: python

    m.preview(fig=2, lim="datacube", vlim="datacube")

.. image:: preview2.png
    :width: 800
    :alt: Approximate moment 1 map and major & minor axis PV diagrams, with axes clipped
          to datacube extent.

Check the :doc:`source module documentation </sources/index>` for further usage examples.
Analogous usage works with the :class:`~martini.martini.Martini`
:func:`~martini.martini.Martini.preview` function (except that the extent of the data cube
will be overlaid).

Inserting the source
--------------------

This is the crucial step in creating a mock observation - the flux from the simulation
particles needs to be added into the data cube. Since everything is already set up, all
that needs to be done is to call :meth:`martini.martini.Martini.insert_source_in_cube`:

.. code-block:: python

    m.insert_source_in_cube()

A few things happen behind the scenes before the flux is added:

 - First, any data already in the data cube are discarded (with a warning). To insert
   several sources into the same data cube, combine them into one source with
   :class:`~martini.sources.combined_source.CombinedSource`.
 - If you provided a beam, the :class:`~martini.datacube.DataCube` is padded in
   preparation for convolution with the beam. This is because a beam centred near the
   edge of the region of interest will pick up flux from outside of it, so MARTINI needs
   to fill a buffer region. This padding will be removed after convolution (and is not
   included in output files), but you may notice that your datacube doesn't have the
   shape that you expect if you inspect it closely in the interim.
 - The first time that the source is inserted, it is moved to its orientation and
   location in the "sky" through a series of rotations and translations (in both
   position and velocity). The source modules allow for some inspection of the particles
   before making a mock observation (see source module documentation pages). This is
   almost always best done before passing the source to :class:`~martini.martini.Martini`.
 - Also the first time, the source is checked for particles that are guaranteed not to
   contribute to the datacube because they have no overlap with it in position
   (including their smoothing kernel and the padding region) and/or velocity (including
   spectral broadening). This speeds up later calculations. These particles are set aside
   while the source is in use, so you may notice that some particles have disappeared
   from your source object, but they are restored when the source is released.

There is an optional argument ``skip_validation``. Setting this to ``True`` disables
internal accuracy checks and is only intended for experimentation/prototyping and code
development; it should never be used for science (and anyway doesn't have any benefit in
terms of e.g. speed).

Memory management
+++++++++++++++++

In some regimes, :mod:`martini` is a memory-intensive package. New in ``v3``, the main
source insertion is much faster and can automatically split the job into pieces to keep
memory usage below a desired threshold. You can set the threshold with:

.. code-block:: python

    m.insert_source_in_cube(mem_lim_GB=4.0)

The default is 4GB which should avoid running out of memory on most modern systems. It is
recommended to set this as high as possible given the hardware memory available. The code
will then estimate its memory usage to process all particles in a single batch and if this
exceeds the requested limit will break the process into parts that fit within the limit.
This is less efficient than processing all particles in a single batch, but only slightly,
and will barely be noticeable if :mod:`numba` is installed (see below) and 4-8 threads are
used.

You can also set the precision of the data cube array (see ``cube_dtype`` in
:class:`~martini.datacube.DataCube`) and arrays used to store particle spectra (see
``spec_dtype`` in :mod:`~martini.spectral_models`). These default to double-precision
(``np.float64``). Setting them to single-precision (``np.float32``) instead will reduce
the memory footprint of these and several intermediate arrays used internally by a factor
of ``2``. Consider adjusting these settings if single-precision is sufficient and memory
is tight.

Acceleration and parallelization
++++++++++++++++++++++++++++++++

New in ``v3``, many of the core routines are now implemented with :mod:`numba`
"just-in-time" compiled code. It is strongly recommended to install :mod:`numba`.
:mod:`martini` will still function without :mod:`numba` acceleration but will be
many times slower. If you do not have :mod:`numba` installed, the code will
produce a warning to remind you.

In addition to being "accelerated" with :mod:`numba`, several critical segments also
support multi-threaded execution. Using multiple threads can be enabled with:

.. code-block:: python

    m.insert_source_in_cube(ncpu=2)  # or more

Several steps are multi-threaded and divide their work evenly between threads:

 - Finding the pixels overlapped by each particle's smoothing kernel.
 - Evaluating the spectra of the particles.
 - Evaluating the kernel weights and adding the weighted spectra of the particles into the
   data cube.

Typically, using 4 to 8 threads makes source insertion several times faster than using a
single thread, with diminishing returns beyond this as remaining serial steps (and
memory bandwidth) start to dominate. Setting ``ncpu=-1`` uses all available cores. If
many data cubes need to be created, running several instances of :mod:`martini` in
parallel is also a good option, but keep in mind that :mod:`martini` is most efficient
when it has enough memory to avoid batch-processing particles. Memory demands will
usually be the limiting factor for how many data cubes can be created simultaneously.

Adding noise
------------

If you passed a noise module instance to :class:`~martini.martini.Martini`, this is the
time to use it, after inserting the source into the cube. Simply call
:meth:`~martini.martini.Martini.add_noise`:

.. code-block:: python

    m.add_noise()

This function has no required or optional parameters, so that's all there is to it. Noise
that still needs to be convolved with the beam (such as that from
:class:`~martini.noise.GaussianNoise`) must be added before convolving with the beam, and
noise that is already convolved with the beam (with units of flux density per beam) must
be added afterwards; see :doc:`/noise/index`.

Convolving the beam
-------------------

Since providing a beam is optional, so is actually performing the convolution operation.
Assuming that this is a desired step, all that's needed is to call
:meth:`~martini.martini.Martini.convolve_beam`:

.. code-block:: python

    m.convolve_beam()

This one is simple, with no parameters required or optional. You may notice that the
datacube's units change from something like :math:`\mathrm{Jy}\,\mathrm{arcsec}^2` to
:math:`\mathrm{Jy}\,\mathrm{beam}^{-1}` during this step. The padding region explained
above is also discarded here.

All done!
---------

Your mock observation is now complete! You probably want to write the output to a file -
use :meth:`~martini.martini.Martini.write_fits` or
:meth:`~martini.martini.Martini.write_hdf5` according to your preferred output format. If
you want to save a beam image you can use
:meth:`~martini.martini.Martini.write_beam_fits`. The hdf5-format output can be opened
with the `CARTA <https://cartavis.org/>`_ image viewer, see
:doc:`HDF5 output </hdf5_output_tips/index>`.

Extra utilities
+++++++++++++++

It's possible to dump the datacube to a cache file with
:meth:`~martini.datacube.DataCube.save_state` and later recover it with
:meth:`~martini.datacube.DataCube.load_state`. This might be useful if you want to avoid
repeating an expensive :meth:`~martini.martini.Martini.insert_source_in_cube` call: the
recovered data cube can be passed to a new :class:`~martini.martini.Martini` object (with
a different beam or noise, for instance) to add noise, convolve the beam and write the
output, without inserting the source again (see :doc:`/datacube/index`). Output files can
also be written at any stage (for example both before and after adding noise), the
data cube can still be processed further after writing.

The :meth:`~martini.martini.Martini.reset` function discards the contents of the data cube
(this also happens when the source is inserted), keeping the same
:class:`~martini.datacube.DataCube` object.
