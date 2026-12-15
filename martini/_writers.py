"""
Helpers to write mock observations to files.

Provides the FITS headers of the data cube and beam (shared by the FITS and HDF5 outputs)
and writes HDF5 files following the IDIA schema used by the CARTA image viewer
(https://cartavis.org/), as written by its FITS converter ``fits2idia``
(https://github.com/CARTAvis/fits2idia).

The log of a run is recorded in ``HISTORY`` cards of FITS headers.
"""

import os
import re
import textwrap
from collections.abc import Iterator
from typing import TYPE_CHECKING
import numpy as np
import astropy.units as U
from astropy.io import fits
from astropy.time import Time
from astropy import __version__ as astropy_version
from .__version__ import __version__ as martini_version
from .datacube import DataCube
from .beams import _BaseBeam
from ._util import _FITS_COMPRESSED_EXTENSIONS
from warnings import warn

if TYPE_CHECKING:
    import h5py

# characters in the value of a HISTORY card:
_HISTORY_WIDTH = 72

# version of the IDIA schema written:
_IDIA_SCHEMA_VERSION = "0.3"
# FITS keywords that are not stored in IDIA-format files (HISTORY cards are stored as
# numbered attributes, see _IDIA_HISTORY_PREFIX):
_IDIA_SKIPPED_KEYWORDS = frozenset(("COMMENT", ""))
# prefix of the attributes (numbered from 1) storing HISTORY cards in IDIA-format files:
_IDIA_HISTORY_PREFIX = "MLOG"
_IDIA_HISTORY_DIGITS = 4
# mipmaps are made until both image axes are at most twice this size:
_IDIA_MIN_MIPMAP_SIZE = 128


def _frame_cards(wcs_header: fits.Header) -> list[tuple[str, str | float]]:
    """
    Get the FITS header cards of the celestial reference frame of a WCS.

    Parameters
    ----------
    wcs_header : ~astropy.io.fits.Header
        The header of the World Coordinate System (WCS) of the data cube.

    Returns
    -------
    list
        The ``RADESYS`` card (e.g. ``"ICRS"``, ``"FK5"``) and, for frames with an
        equinox (e.g. FK4 and FK5), the ``EQUINOX`` card.
    """
    cards: list[tuple[str, str | float]] = [("RADESYS", wcs_header["RADESYS"])]
    if "EQUINOX" in wcs_header:
        cards.append(("EQUINOX", wcs_header["EQUINOX"]))
    return cards


def _pc_cards(wcs_header: fits.Header) -> list[tuple[str, float]]:
    """
    Get the cards of the PC matrix coupling the RA and Dec axes of a WCS, if any.

    Parameters
    ----------
    wcs_header : ~astropy.io.fits.Header
        The header of the WCS (see :meth:`~astropy.wcs.WCS.to_header`), with RA and Dec
        as its first two axes. It has PC cards only if the PC matrix is not the
        identity.

    Returns
    -------
    list
        The ``(keyword, value)`` cards ``PC1_1``, ``PC1_2``, ``PC2_1`` and ``PC2_2``, or
        none if the PC matrix is the identity.
    """
    keys = ("PC1_1", "PC1_2", "PC2_1", "PC2_2")
    if not any(key in wcs_header for key in keys):
        return []
    identity = {"PC1_1": 1.0, "PC1_2": 0.0, "PC2_1": 0.0, "PC2_2": 1.0}
    return [(key, wcs_header.get(key, identity[key])) for key in keys]


def _cube_fits_header(
    datacube: DataCube, beam: _BaseBeam | None, obj_name: str = "MOCK"
) -> fits.Header:
    """
    Make the FITS header of a data cube.

    The ``BITPIX`` card is a placeholder, to be updated for the data type written.

    Parameters
    ----------
    datacube : ~martini.datacube.DataCube
        The data cube (without padding).

    beam : ~martini.beams._BaseBeam or None
        The beam, if any.

    obj_name : str, optional
        Name to write in the ``OBJECT`` FITS header field (max 16 characters).

    Returns
    -------
    ~astropy.io.fits.Header
        The header.
    """
    wcs_header = datacube.wcs.to_header()
    wcs_header.rename_keyword("WCSAXES", "NAXIS")

    header = fits.Header()
    header.append(("SIMPLE", "T"))
    header.append(("BITPIX", 16))
    header.append(("NAXIS", wcs_header["NAXIS"]))
    header.append(("NAXIS1", datacube.n_px_ra))
    header.append(("NAXIS2", datacube.n_px_dec))
    header.append(("NAXIS3", datacube.n_channels))
    if datacube.stokes_axis:
        header.append(("NAXIS4", 1))
    header.append(("EXTEND", "T"))
    for i in (1, 2, 3):
        for key in ("CDELT", "CRPIX", "CRVAL", "CTYPE", "CUNIT"):
            header.append((f"{key}{i}", wcs_header[f"{key}{i}"]))
    if datacube.stokes_axis:
        for key in ("CDELT", "CRPIX", "CRVAL", "CTYPE"):
            header.append((f"{key}4", wcs_header[f"{key}4"]))
        header.append(("CUNIT4", "PAR"))
    header.extend(_pc_cards(wcs_header))
    header.extend(_frame_cards(wcs_header))
    header.append(("INSTRUME", "MARTINI", martini_version))
    header.append(("BSCALE", 1.0))
    header.append(("BZERO", 0.0))
    datacube_array_units = datacube.current_units
    header.append(("DATAMAX", np.max(datacube._array.to_value(datacube_array_units))))
    header.append(("DATAMIN", np.min(datacube._array.to_value(datacube_array_units))))
    header.append(("ORIGIN", "astropy v" + astropy_version))
    # long names break fits format, don't let the user set this
    if len(obj_name) > 16:
        warn("obj_name longer than 16 characters, truncating", RuntimeWarning)
        obj_name = obj_name[:16]
    header.append(("OBJECT", obj_name))
    if beam is not None:
        header.append(("BPA", beam.bpa.to_value(U.deg)))
    header.append(("OBSERVER", "K. Oman"))
    header.append(("BUNIT", datacube_array_units.to_string("fits")))
    obstime = datacube.obstime if isinstance(datacube.obstime, Time) else Time.now()
    header.append(("DATE-OBS", obstime.to_value("fits")))
    header.append(("MJD-OBS", obstime.mjd))
    if beam is not None:
        header.append(("BMAJ", beam.bmaj.to_value(U.deg)))
        header.append(("BMIN", beam.bmin.to_value(U.deg)))
    header.append(("BTYPE", "Intensity"))
    header.append(("SPECSYS", wcs_header["SPECSYS"]))
    header.append(("RESTFRQ", wcs_header["RESTFRQ"]))
    return header


def _output_filename(filename: str, suffix: str, compressible: bool = True) -> str:
    """
    Append a suffix to a file name, unless it already ends with it.

    For a ``compressible`` format (e.g. FITS), a compression extension (e.g. ``".gz"``,
    see ``_FITS_COMPRESSED_EXTENSIONS``) after the suffix is allowed, e.g.
    ``"cube.fits.gz"``. HDF5 compression at the whole-file level is not supported.

    Parameters
    ----------
    filename : str
        The file name (or a path-like object).

    suffix : str
        The suffix, e.g. ``".fits"``.

    compressible : bool, optional
        Whether the file can be compressed (as a whole, according to its extension).

    Returns
    -------
    str
        The file name with the suffix.

    Raises
    ------
    ValueError
        If the file name ends with ``".zip"``, or with a compression extension for a
        format that cannot be compressed.
    """
    filename = str(filename)
    stem, extension = os.path.splitext(filename)
    if extension.lower() == ".zip":
        raise ValueError(
            f"Cannot write zip-compressed file {filename} (astropy can only read zip "
            "compression), use '.gz', '.bz2' or '.xz' compression instead."
        )
    if extension.lower() in _FITS_COMPRESSED_EXTENSIONS and not compressible:
        raise ValueError(
            f"Cannot write {suffix} file {filename} compressed (as a whole), remove "
            f"the {extension} extension."
        )
    if extension not in _FITS_COMPRESSED_EXTENSIONS:
        stem = filename
    return filename if stem.endswith(suffix) else filename + suffix


def _cube_file_header(
    datacube: DataCube,
    beam: _BaseBeam | None,
    obj_name: str,
    log: str,
    data: np.ndarray,
    bitpix: int | None = None,
) -> fits.Header:
    """
    Make the FITS header of a data cube as written to file, including log in HISTORY.

    The header of :func:`_cube_fits_header`, with the log in ``HISTORY`` cards (see
    :func:`_add_log_history`) and the cards that :mod:`astropy` sets for the data.

    Parameters
    ----------
    datacube : ~martini.datacube.DataCube
        The data cube (without padding).

    beam : ~martini.beams._BaseBeam or None
        The beam, if any.

    obj_name : str
        Name to write in the ``OBJECT`` FITS header field (max 16 characters).

    log : str
        The log, one entry per line.

    data : ~numpy.ndarray
        The data, as written (see :func:`_cube_fits_data`).

    bitpix : int, optional
        The ``BITPIX`` of the data type written, if not that of ``data``.

    Returns
    -------
    ~astropy.io.fits.Header
        The header.
    """
    header = _cube_fits_header(datacube, beam, obj_name)
    _add_log_history(header, log)
    header = fits.PrimaryHDU(header=header, data=data).header.copy()
    if bitpix is not None:
        header["BITPIX"] = bitpix
    return header


def _add_log_history(header: fits.Header, log: str) -> None:
    """
    Record a log in ``HISTORY`` cards of a FITS header, one or more cards per line.

    See :func:`_log_history_lines` for the conversion of the log to the cards.

    Parameters
    ----------
    header : ~astropy.io.fits.Header
        The header, the cards are appended at its end.

    log : str
        The log, one entry per line.
    """
    for line in _log_history_lines(log):
        header.add_history(line)
    return


def _log_history_lines(log: str) -> list[str]:
    """
    Convert a log to the lines of ``HISTORY`` cards of a FITS header.

    Characters that FITS headers cannot hold (non-printable or non-ASCII, e.g. emoji) are
    removed, each with one adjacent space. Lines longer than a card are wrapped, with the
    continuation indented 4 spaces more than the line.

    Parameters
    ----------
    log : str
        The log, one entry per line.

    Returns
    -------
    list
        The lines, each at most 72 characters.
    """
    lines = []
    for line in log.splitlines():
        line = re.sub(r" ?[^\x20-\x7e]", "", line)
        if len(line) <= _HISTORY_WIDTH:
            lines.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip(" "))]
        lines.extend(
            textwrap.wrap(
                line,
                _HISTORY_WIDTH,
                subsequent_indent=indent + "    ",
                break_long_words=True,
                break_on_hyphens=False,
            )
        )
    return lines


def _beam_fits_header(datacube: DataCube, beam: _BaseBeam) -> fits.Header:
    """
    Make the FITS header of a beam image.

    Parameters
    ----------
    datacube : ~martini.datacube.DataCube
        The data cube (without padding), defining the coordinate system.

    beam : ~martini.beams._BaseBeam
        The beam (with its kernel initialized).

    Returns
    -------
    ~astropy.io.fits.Header
        The header.
    """
    assert beam.kernel is not None
    wcs_header = datacube.wcs.to_header()

    beam_kernel_units = beam.kernel.unit
    header = fits.Header()
    header.append(("SIMPLE", "T"))
    header.append(("BITPIX", 16))
    header.append(("NAXIS", 3))
    header.append(("NAXIS1", beam.kernel.shape[0]))
    header.append(("NAXIS2", beam.kernel.shape[1]))
    header.append(("NAXIS3", 1))
    header.append(("EXTEND", "T"))
    header.append(("BSCALE", 1.0))
    header.append(("BZERO", 0.0))
    # the kernel is normalized to sum to 1, so it is dimensionless:
    header.append(("BUNIT", beam_kernel_units.to_string("fits")))
    header.append(("CRPIX1", beam.kernel.shape[0] // 2 + 1))
    for key in ("CDELT1", "CRVAL1", "CTYPE1", "CUNIT1"):
        header.append((key, wcs_header[key]))
    header.append(("CRPIX2", beam.kernel.shape[1] // 2 + 1))
    for key in ("CDELT2", "CRVAL2", "CTYPE2", "CUNIT2"):
        header.append((key, wcs_header[key]))
    header.append(("CRPIX3", 1))
    for key in ("CDELT3", "CRVAL3", "CTYPE3", "CUNIT3", "SPECSYS"):
        header.append((key, wcs_header[key]))
    header.extend(_pc_cards(wcs_header))
    header.append(("BMAJ", beam.bmaj.to_value(U.deg)))
    header.append(("BMIN", beam.bmin.to_value(U.deg)))
    header.append(("BPA", beam.bpa.to_value(U.deg)))
    header.append(("BTYPE", "beam    "))
    header.extend(_frame_cards(wcs_header))
    header.append(("OBSERVER", "K. Oman"))
    # long names break fits format
    header.append(("OBJECT", "MOCKBEAM"))
    header.append(("INSTRUME", "MARTINI", martini_version))
    header.append(("DATAMAX", np.max(beam.kernel.to_value(beam_kernel_units))))
    header.append(("DATAMIN", np.min(beam.kernel.to_value(beam_kernel_units))))
    header.append(("ORIGIN", "astropy v" + astropy_version))
    return header


def _cube_fits_data(datacube: DataCube) -> np.ndarray:
    """
    Get the data cube array in the axis order of FITS data.

    Parameters
    ----------
    datacube : ~martini.datacube.DataCube
        The data cube (without padding).

    Returns
    -------
    ~numpy.ndarray
        A (transposed) view of the data cube array, with axes (Stokes, channel, Dec,
        RA), in the units of the data cube.
    """
    return datacube._array.to_value(datacube.current_units).T


def _beam_fits_data(beam: _BaseBeam) -> np.ndarray:
    """
    Get the beam image in the axis order of FITS data.

    Parameters
    ----------
    beam : ~martini.beams._BaseBeam
        The beam (with its kernel initialized).

    Returns
    -------
    ~numpy.ndarray
        The beam image, with axes (channel, Dec, RA) (one channel).
    """
    assert beam.kernel is not None
    return beam.kernel.to_value(beam.kernel.unit)[..., np.newaxis].T


def _idia_attribute(value: bool | int | float | str) -> np.generic:
    """
    Convert a FITS header value to the value of an attribute in an IDIA-format file.

    The types match those written by ``fits2idia`` and read by CARTA: strings as
    fixed-length (ASCII) bytes, integers as 64-bit integers, floats as 64-bit floats and
    booleans as unsigned 8-bit integers (read as FITS logicals by CARTA).

    Parameters
    ----------
    value : bool, int, float or str
        The FITS header value.

    Returns
    -------
    ~numpy.generic
        The value as a numpy scalar.
    """
    if isinstance(value, str):
        return np.bytes_(value.encode("ascii"))  # fixed-length
    if isinstance(value, (bool, np.bool_)):
        return np.uint8(value)
    if isinstance(value, (int, np.integer)):
        return np.int64(value)
    if isinstance(value, (float, np.floating)):
        return np.float64(value)
    raise TypeError(f"Cannot store FITS header value {value!r} in an IDIA-format file.")


def _idia_chunks(shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    Get the chunk shape of an image dataset in an IDIA-format file: single image planes.

    Parameters
    ----------
    shape : tuple
        The shape of the dataset, with the image axes (Y, X) last.

    Returns
    -------
    tuple
        Chunks of single image planes (so that a channel map is read in one chunk).
    """
    return (1,) * (len(shape) - 2) + tuple(shape[-2:])


def _idia_planes(data: np.ndarray) -> Iterator[tuple[tuple[int, ...], np.ndarray]]:
    """
    Iterate over the image planes of a data cube, as float32.

    Parameters
    ----------
    data : ~numpy.ndarray
        The data, with the image axes (Y, X) last.

    Yields
    ------
    tuple
        The index of the plane (along the leading axes) and the plane (a float32 copy).
    """
    for index in np.ndindex(data.shape[:-2]):
        yield index, np.asarray(data[index], dtype=np.float32)


def _write_idia(
    f: "h5py.File",
    header: fits.Header,
    data: np.ndarray,
    precompute: bool = False,
    log: str | None = None,
) -> None:
    """
    Write an image to an IDIA-format file.

    The image is the dataset ``0/DATA`` (as float32), with the FITS header cards (except
    ``COMMENT`` cards) as attributes of the group ``0`` in the order of the header, after
    the attributes ``SCHEMA_VERSION``, ``HDF5_CONVERTER`` and ``HDF5_CONVERTER_VERSION``.
    Card comments are not stored. ``HISTORY`` cards (which cannot share an attribute
    name) are stored last, in attributes ``MLOG0001``, ``MLOG0002``, etc.

    Parameters
    ----------
    f : ~h5py.File
        The (open, writable) HDF5 file.

    header : ~astropy.io.fits.Header
        The FITS header of the image, as for a float32 image (``BITPIX = -32``).

    data : ~numpy.ndarray
        The image, in the axis order of FITS data (e.g. Stokes, channel, Dec, RA, with
        the order of the ``NAXISn`` axes reversed). It may be a non-contiguous view, it is
        written in image planes.

    precompute : bool, optional
        If ``True``, also write the statistics, mipmaps and (for more than one channel)
        the image with the axes reversed, as ``fits2idia`` does, for CARTA to use instead
        of computing them.

    log : str, optional
        A log to store exactly (with all characters and lines) in the string dataset
        ``0/MartiniLog``. This is not part of the IDIA schema, and is ignored by CARTA.
    """
    import h5py

    group = f.create_group("0", track_order=True)
    group.attrs["SCHEMA_VERSION"] = _idia_attribute(_IDIA_SCHEMA_VERSION)
    group.attrs["HDF5_CONVERTER"] = _idia_attribute("martini")
    group.attrs["HDF5_CONVERTER_VERSION"] = _idia_attribute(martini_version)
    for card in header.cards:
        if card.keyword in _IDIA_SKIPPED_KEYWORDS or card.keyword == "HISTORY":
            continue
        group.attrs[card.keyword] = _idia_attribute(card.value)
    history = [str(value) for value in header.get("HISTORY", ())]
    max_history = 10**_IDIA_HISTORY_DIGITS - 1
    if len(history) > max_history:
        warn(
            f"The log has {len(history)} lines, only the first {max_history - 1} are "
            "stored as header attributes"
            + (" (the full log is in the dataset 0/MartiniLog)." if log else "."),
            RuntimeWarning,
        )
        history = history[: max_history - 1] + ["(rest of the log omitted)"]
    for i, value in enumerate(history, start=1):
        group.attrs[f"{_IDIA_HISTORY_PREFIX}{i:0{_IDIA_HISTORY_DIGITS}d}"] = (
            _idia_attribute(value.replace("'", '"'))
        )
    dataset = group.create_dataset(
        "DATA", shape=data.shape, dtype="<f4", chunks=_idia_chunks(data.shape)
    )
    statistics = _IDIAStatistics(data.shape) if precompute else None
    mipmaps = _create_idia_mipmaps(group, data.shape) if precompute else []
    # one pass over the image planes (to avoid copying the whole, transposed, array):
    for index, plane in _idia_planes(data):
        dataset[index] = plane
        if statistics is not None:
            statistics.add_plane(index, plane)
            for (_, mipmap), plane_mipmap in zip(
                mipmaps, _plane_mipmaps(plane, mipmaps)
            ):
                mipmap[index] = plane_mipmap
    if log is not None:
        group.create_dataset("MartiniLog", data=log, dtype=h5py.string_dtype())
    if statistics is not None:
        if data.ndim > 2 and data.shape[-3] > 1:
            # a second pass, over spectra, for the cube histograms (which need the range
            # of the whole cube) and the data with reversed axes:
            _write_idia_swizzled(group, data, statistics)
        statistics.write(group)
    return


def _plane_statistics(
    plane: np.ndarray,
) -> tuple[float, float, float, float, int]:
    """
    Get the statistics of the finite values of an image plane.

    Parameters
    ----------
    plane : ~numpy.ndarray
        The image plane (float32).

    Returns
    -------
    tuple
        The minimum and maximum (NaN if there are no finite values), sum and sum of
        squares of the finite values and the number of non-finite values.
    """
    finite = plane[np.isfinite(plane)].astype(np.float64)
    nonfinite = plane.size - finite.size
    if finite.size == 0:
        return np.nan, np.nan, 0.0, 0.0, nonfinite
    return (
        finite.min(),
        finite.max(),
        finite.sum(),
        np.sum(finite**2),
        nonfinite,
    )


def _histogram(values: np.ndarray, vmin: float, vmax: float, nbins: int) -> np.ndarray:
    """
    Make a histogram of the finite values, as ``fits2idia`` does.

    Parameters
    ----------
    values : ~numpy.ndarray
        The values (float32).

    vmin : float
        The minimum of the finite values.

    vmax : float
        The maximum of the finite values.

    nbins : int
        The number of bins.

    Returns
    -------
    ~numpy.ndarray
        The counts in each bin, zero if the range of the values is not positive.
    """
    counts = np.zeros(nbins, dtype=np.int64)
    value_range = float(vmax) - float(vmin)
    if not (np.isfinite(value_range) and value_range > 0):
        return counts
    finite = values[np.isfinite(values)].astype(np.float64)
    bins = np.minimum(
        nbins - 1, (nbins * (finite - float(vmin)) / value_range).astype(np.int64)
    )
    counts += np.bincount(bins, minlength=nbins)
    return counts


class _IDIAStatistics:
    """
    Accumulate the statistics of an image for an IDIA-format file.

    Statistics of the finite values (``MIN``, ``MAX``, ``SUM``, ``SUM_SQ``), the number
    of non-finite values (``NAN_COUNT``) and histograms (``HISTOGRAM``) are written per
    image plane (``Statistics/XY``) and, for more than one channel, per cube
    (``Statistics/XYZ``) and per spectrum (``Statistics/Z``, without histograms).

    Parameters
    ----------
    shape : tuple
        The shape of the image, with axes as in the dataset ``DATA``.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.plane_shape = shape[-2:]
        self.lead_shape = shape[:-2]  # (stokes, channel), (channel) or ()
        self.nbins = int(max(np.sqrt(self.plane_shape[0] * self.plane_shape[1]), 2.0))
        self.xy = {
            name: np.zeros(self.lead_shape, dtype=np.float64)
            for name in ("MIN", "MAX", "SUM", "SUM_SQ")
        }
        self.xy_nan = np.zeros(self.lead_shape, dtype=np.int64)
        self.xy_hist = np.zeros(self.lead_shape + (self.nbins,), dtype=np.int64)
        self.cubes = len(shape) > 2 and shape[-3] > 1
        if self.cubes:
            self.cube_shape = self.lead_shape[:-1]
            self.z = {
                name: np.zeros(self.cube_shape + self.plane_shape, dtype=np.float64)
                for name in ("MIN", "MAX", "SUM", "SUM_SQ")
            }
            self.z["MIN"][...] = np.inf
            self.z["MAX"][...] = -np.inf
            self.z_nan = np.zeros(self.cube_shape + self.plane_shape, dtype=np.int64)
            self.xyz_hist = np.zeros(self.cube_shape + (self.nbins,), dtype=np.int64)

    def add_plane(self, index: tuple[int, ...], plane: np.ndarray) -> None:
        """
        Add the statistics of an image plane (and its values per spectrum).

        Parameters
        ----------
        index : tuple
            The index of the plane along the leading axes.

        plane : ~numpy.ndarray
            The image plane (float32).
        """
        (
            self.xy["MIN"][index],
            self.xy["MAX"][index],
            self.xy["SUM"][index],
            self.xy["SUM_SQ"][index],
            self.xy_nan[index],
        ) = _plane_statistics(plane)
        self.xy_hist[index] = _histogram(
            plane, self.xy["MIN"][index], self.xy["MAX"][index], self.nbins
        )
        if not self.cubes:
            return
        cube_index = index[:-1]
        finite = np.isfinite(plane)
        values = np.where(finite, plane, 0).astype(np.float64)
        z_min, z_max = self.z["MIN"][cube_index], self.z["MAX"][cube_index]
        np.minimum(z_min, values, out=z_min, where=finite)
        np.maximum(z_max, values, out=z_max, where=finite)
        self.z["SUM"][cube_index] += values
        np.square(values, out=values)
        self.z["SUM_SQ"][cube_index] += values
        self.z_nan[cube_index] += ~finite

    def cube_range(self, cube_index: tuple[int, ...]) -> tuple[float, float]:
        """
        Get the range of the finite values of a cube, once all planes are added.

        Parameters
        ----------
        cube_index : tuple
            The index of the cube (along the Stokes axis, if any).

        Returns
        -------
        tuple
            The minimum and maximum (NaN if there are no finite values).
        """
        # (fmin/fmax ignore NaN, the result is NaN if all are NaN)
        return (
            np.fmin.reduce(self.xy["MIN"][cube_index]),
            np.fmax.reduce(self.xy["MAX"][cube_index]),
        )

    def add_cube_histogram(
        self, cube_index: tuple[int, ...], block: np.ndarray
    ) -> None:
        """
        Add a block of a cube to the histogram of the cube.

        Parameters
        ----------
        cube_index : tuple
            The index of the cube (along the Stokes axis, if any).

        block : ~numpy.ndarray
            Values of the cube (float32), in any order.
        """
        self.xyz_hist[cube_index] += _histogram(
            block, *self.cube_range(cube_index), self.nbins
        )

    def write(self, group: "h5py.Group") -> None:
        """
        Write the statistics.

        Parameters
        ----------
        group : ~h5py.Group
            The group ``0`` of the IDIA-format file.
        """
        _write_statistics_group(group, "XY", self.xy, self.xy_nan, self.xy_hist)
        if not self.cubes:
            return
        xyz = {
            "MIN": np.fmin.reduce(self.xy["MIN"], axis=-1),
            "MAX": np.fmax.reduce(self.xy["MAX"], axis=-1),
            "SUM": self.xy["SUM"].sum(axis=-1),
            "SUM_SQ": self.xy["SUM_SQ"].sum(axis=-1),
        }
        for name in ("MIN", "MAX"):
            self.z[name][~np.isfinite(self.z[name])] = np.nan  # no finite values
        _write_statistics_group(
            group, "XYZ", xyz, self.xy_nan.sum(axis=-1), self.xyz_hist
        )
        _write_statistics_group(group, "Z", self.z, self.z_nan, None)


def _write_statistics_group(
    group: "h5py.Group",
    name: str,
    values: dict[str, np.ndarray],
    nan_count: np.ndarray,
    histogram: np.ndarray | None,
) -> None:
    """
    Write a group of statistics to an IDIA-format file.

    Parameters
    ----------
    group : ~h5py.Group
        The group ``0`` of the IDIA-format file.

    name : str
        The name of the statistics group (``"XY"``, ``"XYZ"`` or ``"Z"``).

    values : dict
        The ``MIN``, ``MAX``, ``SUM`` and ``SUM_SQ`` arrays (written as float32).

    nan_count : ~numpy.ndarray
        The numbers of non-finite values.

    histogram : ~numpy.ndarray or None
        The histograms, if any.
    """
    for key, array in values.items():
        group.create_dataset(
            f"Statistics/{name}/{key}", data=np.asarray(array, dtype="<f4")
        )
    group.create_dataset(
        f"Statistics/{name}/NAN_COUNT", data=np.asarray(nan_count, dtype="<i8")
    )
    if histogram is not None:
        group.create_dataset(
            f"Statistics/{name}/HISTOGRAM", data=np.asarray(histogram, dtype="<i8")
        )
    return


def _idia_mipmap_levels(height: int, width: int) -> list[tuple[int, int, int]]:
    """
    Get the mipmap levels of an image, as ``fits2idia`` does.

    Parameters
    ----------
    height : int
        The number of pixels along the Y axis.

    width : int
        The number of pixels along the X axis.

    Returns
    -------
    list
        The downsampling factor and the height and width of each mipmap.
    """
    levels = []
    factor = 1
    while True:
        if factor > 1:
            levels.append((factor, height, width))
        factor *= 2
        height, width = int(np.ceil(height / 2)), int(np.ceil(width / 2))
        if not (
            2 * width > _IDIA_MIN_MIPMAP_SIZE or 2 * height > _IDIA_MIN_MIPMAP_SIZE
        ):
            return levels


def _create_idia_mipmaps(
    group: "h5py.Group", shape: tuple[int, ...]
) -> list[tuple[tuple[int, int], "h5py.Dataset"]]:
    """
    Create the datasets of the mipmaps of the image planes.

    Each mipmap ``MipMaps/DATA/DATA_XY_<n>`` holds the means of the finite values in
    blocks of n by n pixels of each image plane (NaN for blocks without finite values),
    see :func:`_plane_mipmaps`.

    Parameters
    ----------
    group : ~h5py.Group
        The group ``0`` of the IDIA-format file.

    shape : tuple
        The shape of the image, with axes as in the dataset ``DATA``.

    Returns
    -------
    list
        The shape of the mipmap of a plane and the dataset, for each level (in order of
        increasing downsampling, by a factor of 2 at each level).
    """
    mipmaps = []
    for factor, mip_height, mip_width in _idia_mipmap_levels(*shape[-2:]):
        mip_shape = shape[:-2] + (mip_height, mip_width)
        dataset = group.create_dataset(
            f"MipMaps/DATA/DATA_XY_{factor}",
            shape=mip_shape,
            dtype="<f4",
            chunks=_idia_chunks(mip_shape),
        )
        mipmaps.append(((mip_height, mip_width), dataset))
    return mipmaps


def _plane_mipmaps(
    plane: np.ndarray, mipmaps: list[tuple[tuple[int, int], "h5py.Dataset"]]
) -> Iterator[np.ndarray]:
    """
    Make the mipmaps of an image plane, each from the sums and counts of the previous one.

    Parameters
    ----------
    plane : ~numpy.ndarray
        The image plane (float32).

    mipmaps : list
        The shape of the mipmap of a plane and the dataset, for each level (see
        :func:`_create_idia_mipmaps`).

    Yields
    ------
    ~numpy.ndarray
        The mipmap of each level: the means of the finite values in blocks of pixels
        (NaN for blocks without finite values).
    """
    finite = np.isfinite(plane)
    sums: np.ndarray = np.where(finite, plane, 0).astype(np.float64)
    counts: np.ndarray = finite.astype(np.int64)
    for (mip_height, mip_width), _ in mipmaps:
        # sums of blocks of 2 by 2 of the previous level:
        sums = _sum_blocks(sums, mip_height, mip_width)
        counts = _sum_blocks(counts, mip_height, mip_width)
        with np.errstate(invalid="ignore", divide="ignore"):
            yield np.where(counts > 0, sums / counts, np.nan)


def _sum_blocks(level: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Sum blocks of 2 by 2 elements of an array (padded with zeros to even sizes).

    Parameters
    ----------
    level : ~numpy.ndarray
        The array (2D).

    height : int
        The number of blocks along the first axis.

    width : int
        The number of blocks along the second axis.

    Returns
    -------
    ~numpy.ndarray
        The sums, shape ``(height, width)``.
    """
    padded = np.pad(
        level, ((0, 2 * height - level.shape[0]), (0, 2 * width - level.shape[1]))
    )
    return padded.reshape(height, 2, width, 2).sum(axis=(1, 3))


def _write_idia_swizzled(
    group: "h5py.Group", data: np.ndarray, statistics: _IDIAStatistics
) -> None:
    """
    Write the image with reversed (spatial and spectral) axes to an IDIA-format file.

    Parameters
    ----------
    group : ~h5py.Group
        The group ``0`` of the IDIA-format file.

    data : ~numpy.ndarray
        The image, with axes (channel, Y, X) or (Stokes, channel, Y, X).

    statistics : _IDIAStatistics
        The statistics, with all image planes added.
    """
    name = "ZYXW" if data.ndim == 4 else "ZYX"
    n_channels, height, width = data.shape[-3:]
    shape = data.shape[:-3] + (width, height, n_channels)
    dataset = group.create_dataset(
        f"SwizzledData/{name}",
        shape=shape,
        dtype="<f4",
        chunks=(1,) * (data.ndim - 3) + (1, 1, n_channels),  # single spectra
    )
    block_width = max(1, width // n_channels)  # blocks of about one image plane
    for cube_index in np.ndindex(data.shape[:-3]):
        for x0 in range(0, width, block_width):
            block = np.asarray(
                data[cube_index + (Ellipsis, slice(x0, x0 + block_width))],
                dtype=np.float32,
            )
            statistics.add_cube_histogram(cube_index, block)
            dataset[cube_index + (slice(x0, x0 + block_width),)] = block.T
    group["PermutedData"] = group["SwizzledData"]
    return
