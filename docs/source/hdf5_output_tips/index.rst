Using MARTINI's HDF5 output
===========================

MARTINI offers an option to output mock observation data cubes in `HDF5`_ format, with
:meth:`~martini.martini.Martini.write_hdf5`. The file follows the IDIA schema used by the
`CARTA`_ image viewer (as written by its FITS converter `fits2idia`_), so it can be opened
directly in CARTA:

- The data cube is the dataset ``0/DATA``, in single precision, with axes in the order of
  FITS data in :mod:`astropy` (the order of the ``NAXISn`` axes reversed): (channel, Dec,
  RA), or (Stokes, channel, Dec, RA) with a Stokes axis.
- The FITS header cards of the data cube (as written by
  :meth:`~martini.martini.Martini.write_fits`) are attributes of the group ``0``, in the
  order of the header, after the attributes ``SCHEMA_VERSION``, ``HDF5_CONVERTER`` and
  ``HDF5_CONVERTER_VERSION``. Strings are stored as bytes (e.g.
  ``f["0"].attrs["BUNIT"].decode()``) and logical values as integers.
- With ``write_hdf5(..., compact=False)``, the file also holds the statistics
  (``0/Statistics``), downsampled images (``0/MipMaps``) and the data cube with its axes
  reversed (``0/SwizzledData``) that ``fits2idia`` writes. CARTA uses these instead of
  computing them, which speeds up working with large data cubes, but the file is more
  than twice as large.

.. note::

    The HDF5 output follows the IDIA schema since MARTINI v3.1. Earlier versions wrote the
    data cube as a dataset ``FluxCube`` with axes (RA, Dec, channel) and other datasets
    and attributes with different names.

The coordinates of the pixels and channels can be calculated with the World Coordinate
System (WCS) defined by the header cards. Below is an example illustrating reading the
output and making a plot of the first three moments of a data cube.

.. _HDF5: https://www.hdfgroup.org/solutions/hdf5/
.. _CARTA: https://cartavis.org/
.. _fits2idia: https://github.com/CARTAvis/fits2idia

.. code-block:: python

    import h5py
    import numpy as np
    import matplotlib.pyplot as plt
    from astropy import units as U
    from astropy.io import fits
    from astropy.wcs import WCS
    from martini import demo

    hdf5file = "testcube.hdf5"
    demo(hdf5file=hdf5file)

    with h5py.File(hdf5file, "r") as f:
        # the FITS header cards are the attributes of group "0" (after the first 3):
        header = fits.Header(
            [
                (key, value.decode() if isinstance(value, bytes) else value)
                for key, value in list(f["0"].attrs.items())[3:]
            ]
        )
        # axes (channel, Dec, RA):
        flux_cube = f["0"]["DATA"][()] * U.Unit(header["BUNIT"], format="fits")
    wcs = WCS(header)

    # RA and Dec of the pixel vertices (e.g. for pcolormesh):
    n_chan, n_dec, n_ra = flux_cube.shape
    ra_px, dec_px = np.meshgrid(
        np.arange(n_ra + 1) - 0.5, np.arange(n_dec + 1) - 0.5, indexing="xy"
    )
    vertices = wcs.celestial.pixel_to_world(ra_px, dec_px)
    ra_vertices, dec_vertices = vertices.ra, vertices.dec
    # velocities of the channels:
    vch = (
        wcs.spectral.pixel_to_world(np.arange(n_chan)).to(
            U.km / U.s, doppler_convention="radio"
        )
        - 210 * U.km / U.s  # subtract systemic velocity here
    )

    # if the RA range straddles RA=0 it's easier to plot on a -180<RA<180 range:
    ra_vertices = ra_vertices.wrap_at(180 * U.deg)

    # choose units for plotting, not necessarily the units data are stored in:
    ra_unit = U.deg
    dec_unit = U.deg
    mom0_unit = U.Jy / U.beam
    mom1_unit = U.km / U.s
    mom2_unit = U.km / U.s

    fig = plt.figure(figsize=(16, 5))
    sp1 = fig.add_subplot(1, 3, 1, aspect="equal")
    sp2 = fig.add_subplot(1, 3, 2, aspect="equal")
    sp3 = fig.add_subplot(1, 3, 3, aspect="equal")

    # estimate RMS noise in the cube, in this case from a corner patch with little signal:
    rms = np.std(flux_cube[:, :16, :16])

    # simple 3D source mask by clipping above the noise:
    clip = np.where(flux_cube > 5 * rms, 1, 0)

    mom0 = np.sum(flux_cube, axis=0)

    # mask for higher moments to focus on high-density regions:
    mask = np.where(mom0 > 0.05 * U.Jy / U.beam, 1, np.nan)

    vch = vch[:, np.newaxis, np.newaxis]  # broadcast along the channel axis
    mom1 = np.sum(flux_cube * clip * vch, axis=0) / mom0
    mom2 = np.sqrt(np.sum(flux_cube * clip * np.power(vch - mom1, 2), axis=0) / mom0)
    im1 = sp1.pcolormesh(
        ra_vertices.to_value(ra_unit),
        dec_vertices.to_value(dec_unit),
        mom0.to_value(mom0_unit),
        cmap="Greys",
    )
    plt.colorbar(im1, ax=sp1, label=f"mom0 [{mom0_unit}]")
    im2 = sp2.pcolormesh(
        ra_vertices.to_value(ra_unit),
        dec_vertices.to_value(dec_unit),
        (mom1 * mask).to_value(mom1_unit),
        cmap="RdBu_r",
        vmin=-np.nanmax(np.abs(mom1 * mask)).to_value(mom1_unit),
        vmax=np.nanmax(np.abs(mom1 * mask)).to_value(mom1_unit),
    )
    plt.colorbar(im2, ax=sp2, label=f"mom1 [{mom1_unit}]")
    im3 = sp3.pcolormesh(
        ra_vertices.to_value(ra_unit),
        dec_vertices.to_value(dec_unit),
        (mom2 * mask).to_value(mom2_unit),
        cmap="magma",
        vmin=0,
    )
    plt.colorbar(im3, ax=sp3, label=f"mom2 [{mom2_unit}]")
    for sp in sp1, sp2, sp3:
        sp.set_xlabel(f"RA [{ra_unit}]")
        sp.set_ylabel(f"Dec [{dec_unit}]")
        sp.set_xlim(sp.get_xlim()[::-1])

    plt.subplots_adjust(wspace=0.3)
    plt.show()

This produces the figure:

.. image:: demo_mom_maps.png
    :width: 800
    :alt: 0th moment (surface density map), 1st moment (velocity map) and 2nd moment
          (velocity dispersion map) of the demo data cube.
