"""Provide the :class:`~martini.datacube.DataCube` class for creating a data cube."""

import contextlib
from typing import Self
from types import EllipsisType
from collections.abc import Callable, Iterator
import numpy as np
import astropy.units as U
from astropy import wcs
from astropy.wcs.wcs import WCS
from astropy.coordinates import (
    BaseCoordinateFrame,
    BaseRADecFrame,
    ICRS,
    SkyCoord,
    SpectralCoord,
)
import warnings
from astropy.coordinates import frame_transform_graph
from astropy.time import Time
from ._util import (
    HIfreq,
    deprecated_args,
    _position_from_deprecated_args,
    _DATACUBE_POSITION_ARGS,
    _validate_position,
)
from ._locking import _Lockable
from .__version__ import __version__
from ._recording import (
    _Recorded,
    _recorded_init,
    _recorded_call,
    _recorded_constructor,
)


_supported_specsys = frame_transform_graph.get_names()
# FITS standard SPECSYS values (Greisen et al. 2006) of astropy spectral reference frames,
# written to the WCS (other frames are written with their astropy names):
_FITS_SPECSYS = {
    "icrs": "BARYCENT",
    "gcrs": "GEOCENTR",
    "hcrs": "HELIOCEN",
    "lsrk": "LSRK",
    "lsrd": "LSRD",
}


def _fits_specsys(specsys: str) -> str:
    """
    Get the FITS standard ``SPECSYS`` value of a spectral reference frame, if it has one.

    Parameters
    ----------
    specsys : str
        The name of the spectral reference frame in :mod:`astropy` (e.g. ``"icrs"``).

    Returns
    -------
    str
        The FITS standard value (e.g. ``"BARYCENT"``), or the name of the frame if it has
        none.
    """
    return _FITS_SPECSYS.get(specsys, specsys)


def _specsys_depends_on_time(specsys: str | None) -> bool:
    """
    Check whether a spectral reference frame (``specsys``) depends on time.

    Parameters
    ----------
    specsys : str or None
        The name of the frame (or ``None``).

    Returns
    -------
    bool
        ``True`` if the frame has an ``obstime`` attribute (e.g. ``"gcrs"``).
    """
    if specsys is None:
        return False
    return "obstime" in frame_transform_graph.lookup_name(specsys).frame_attributes


def _validate_specsys(specsys: str) -> str:
    """
    Check if a specsys is one recognized by astropy.

    Parameters
    ----------
    specsys : str
        A string specifying a specsys to be checked against the list supported by astropy.

    Returns
    -------
    str
        The input specsys string.

    Raises
    ------
    ValueError
        If the specsys is not one recognized by :mod:`astropy`.
    """
    if specsys is not None and specsys not in _supported_specsys:
        raise ValueError(f"Supported specsys values are {_supported_specsys}.")
    return specsys


def _normalise_pixel_scales(input_wcs: WCS) -> WCS:
    """
    Express the pixel scales of a WCS with CDELT and PC, in the form used by MARTINI.

    The pixel scales may be given by CDELT, CDELT with PC, or CD. The RA and Dec pixels
    must be square, but may be rotated on the sky (e.g. with ``CROTA2``) or mirrored
    (RA increasing towards increasing pixel index). They are expressed with the pixel
    size as ``|CDELT|`` for RA and Dec (``CDELT`` negative for RA unless mirrored,
    positive for Dec) and the rotation in ``PC``. Other axes are expressed with
    ``CDELT`` alone.

    Parameters
    ----------
    input_wcs : ~astropy.wcs.WCS
        The WCS, modified in place.

    Returns
    -------
    ~astropy.wcs.WCS
        The WCS.

    Raises
    ------
    ValueError
        If the RA and Dec pixels are not square, or if the spectral (or Stokes) axis is
        coupled to other axes.
    """
    scales = input_wcs.pixel_scale_matrix  # world axes x pixel axes
    celestial = [input_wcs.wcs.lng, input_wcs.wcs.lat]
    other = [i for i in range(input_wcs.wcs.naxis) if i not in celestial]
    celestial_scales = scales[np.ix_(celestial, celestial)]
    rotated = np.any(celestial_scales[[0, 1], [1, 0]] != 0)
    # pixel size (exactly |CDELT| for RA unless rotated):
    size = (
        np.sqrt(np.abs(np.linalg.det(celestial_scales)))
        if rotated
        else np.abs(celestial_scales[0, 0])
    )
    # the other axes are not coupled to any axis:
    uncoupled = scales.copy()
    uncoupled[np.ix_(celestial, celestial)] = 0
    uncoupled[other, other] = 0
    reference = np.abs(np.concatenate(([size] * len(celestial), scales[other, other])))
    if np.any(np.abs(uncoupled) > 1e-10 * reference[:, np.newaxis]):
        raise ValueError(
            "Martini requires an input WCS with the spectral axis independent of the RA "
            "and Dec axes, but its PC or CD matrix couples them."
        )
    # square pixels: the celestial pixel scale matrix is the pixel size times a
    # rotation (possibly mirrored):
    mirrored = np.linalg.det(celestial_scales) > 0  # (CDELT1 < 0 < CDELT2 is not)
    cdelt = np.array([size if mirrored else -size, size])
    pc = celestial_scales / cdelt[:, np.newaxis]
    pc = np.where(np.isclose(pc, np.round(pc), rtol=0, atol=1e-9), np.round(pc), pc)
    if not np.allclose(pc @ pc.T, np.eye(2), rtol=0, atol=1e-9):
        raise ValueError(
            "Martini requires square pixels but input wcs has non-square or skewed "
            "pixels (the pixel scales of the RA and Dec axes do not match)."
        )
    full_cdelt = np.diag(scales).copy()
    full_cdelt[celestial] = cdelt
    full_pc = np.eye(input_wcs.wcs.naxis)
    full_pc[np.ix_(celestial, celestial)] = pc
    if input_wcs.wcs.has_cd():
        del input_wcs.wcs.cd
    input_wcs.wcs.cdelt = full_cdelt
    input_wcs.wcs.pc = full_pc
    return input_wcs


class DataCube(_Recorded, _Lockable):
    """
    Handles creation and management of the data cube itself.

    Basic usage simply involves initializing with the parameters listed below.
    More advanced usage might arise if designing custom classes for other sub-
    modules, especially beams. To initialize a :class:`~martini.datacube.DataCube`
    from a saved state, see :meth:`~martini.datacube.DataCube.load_state`.

    Parameters
    ----------
    n_px_ra : int
        Pixel count along the RA axis. Even integers strongly preferred.

    n_px_dec : int
        Pixel count along the Dec axis. Even integers strongly preferred.

    n_channels : int
        Number of channels along the spectral axis.

    px_size : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Angular scale of one pixel.

    channel_width : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of velocity or frequency.
        Step size along the spectral axis. Can be provided as a velocity or a
        frequency.

    spectral_centre : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity` with dimensions of velocity or frequency.
        Velocity (or frequency) of the centre along the spectral axis. Defaults to
        0 km/s, normally set this to the systemic velocity of the source.

    position : ~astropy.coordinates.SkyCoord, optional
        Position of the cube centroid on the sky. Defaults to RA and Dec of 0 degrees in
        the :class:`~astropy.coordinates.ICRS` frame. Any distance or velocity of the
        position is ignored, so the position of a source can be used directly (e.g.
        ``position=source.position``). The frame of the position is that of the World
        Coordinate System (WCS) associated with the data cube, for example
        :class:`~astropy.coordinates.ICRS`, :class:`~astropy.coordinates.FK5` or
        :class:`~astropy.coordinates.FK4`. Positions in frames that a WCS cannot
        represent, either other than RA and Dec (e.g.
        :class:`~astropy.coordinates.Galactic`) or defined by an origin of velocities
        (e.g. :class:`~astropy.coordinates.GCRS`, :class:`~astropy.coordinates.HCRS` or
        :class:`~astropy.coordinates.LSRK`, as recommended for sources), are transformed
        to :class:`~astropy.coordinates.ICRS`. The spectral reference frame is set
        separately, by ``specsys``.

    stokes_axis : bool, optional
        Whether the datacube should be initialized with a Stokes' axis.

    specsys : str, optional
        The spectral reference frame (standard of rest) of the World Coordinate System
        (WCS) associated with the data cube. Some common options include ``"gcrs"``,
        ``"icrs"``, ``"hcrs"``, ``"lsrk"``, ``"lsrd"``, ``"lsr"``. For a complete list,
        use :meth:`astropy.coordinates.frame_transform_graph.get_names`.

    obstime : ~astropy.time.Time or str, optional
        Time of the observation, written as ``DATE-OBS`` and ``MJD-OBS`` in output files
        and used for spectral reference frames (``specsys``) that depend on time. Any
        value accepted by :class:`~astropy.time.Time` can be given (e.g.
        ``"2026-03-20T00:00:00"``). The default, ``"now"``, uses the time that each
        output file is written, and leaves time-dependent spectral reference frames at
        the default of :mod:`astropy` (J2000), so that results do not depend on when the
        mock observation is made.

    cube_dtype : type, optional
        Data type of the array storing the data cube, can be used to manage memory usage
        by adjusting precision.

    See Also
    --------
    martini.datacube.DataCube.load_state
    martini.datacube.DataCube.from_wcs

    Notes
    -----
    The ``channel_width`` argument defines the channel spacing in either
    frequency or velocity units. If provided with units of frequency, the
    data cube channels will be evenly spaced in frequency. Conversely, if
    provided with units of velocity, the channels will be evenly spaced in
    velocity. The ``spectral_centre`` is related and can also have units
    of frequency or velocity, but will be converted to have the same units
    as the ``channel_width`` in order to define the channels.

    The configuration of a data cube (size, resolution, position, channels, etc., given
    as arguments) cannot be changed once it is created: create a new data cube with the
    changed arguments instead. A data cube used by a :mod:`martini` object (for example
    :class:`~martini.martini.Martini`) is locked while that object uses it: it cannot be
    used by another such object at the same time.
    """

    _lock_message_name = "datacube"
    # configuration set at construction, read-only after that:
    _settings = frozenset(
        (
            "n_px_ra",
            "n_px_dec",
            "n_channels",
            "px_size",
            "channel_width",
            "spectral_centre",
            "position",
            "stokes_axis",
            "specsys",
            "obstime",
            "cube_dtype",
        )
    )
    px_size: U.Quantity[U.arcsec]
    arcsec2_to_pix: tuple[
        U.Quantity[U.Jy * U.pix**-2],
        U.Quantity[U.Jy * U.arcsec**-2],
        Callable[[U.Quantity[U.Jy * U.pix**-2]], U.Quantity[U.Jy * U.arcsec**-2]],
        Callable[[U.Quantity[U.Jy * U.arcsec**-2]], U.Quantity[U.Jy * U.pix**-2]],
    ]
    channel_width: U.Quantity[U.km / U.s] | U.Quantity[U.Hz]
    spectral_centre: U.Quantity[U.km / U.s]
    position: SkyCoord
    _pad_ra: int
    _pad_dec: int
    _cube_data: (
        U.Quantity[U.Jy * U.pix**-2]
        | U.Quantity[U.Jy * U.arcsec**-2]
        | U.Quantity[U.Jy * U.beam**-1]
    ) | None
    _wcs: WCS | None
    n_px_ra: int
    n_px_dec: int
    n_channels: int
    stokes_axis: bool
    specsys: str
    cube_dtype: type
    _freq_channel_mode: bool
    _channel_edges: U.Quantity[U.Hz] | U.Quantity[U.m / U.s] | None
    _channel_mids: U.Quantity[U.Hz] | U.Quantity[U.m / U.s] | None

    @deprecated_args(
        {"n_px_x": "n_px_ra", "n_px_y": "n_px_dec", **_DATACUBE_POSITION_ARGS},
        combine={"position": _position_from_deprecated_args},
    )
    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        *,
        n_px_ra: int,
        n_px_dec: int,
        n_channels: int,
        px_size: U.Quantity[U.arcsec],
        channel_width: U.Quantity[U.km / U.s] | U.Quantity[U.Hz],
        spectral_centre: U.Quantity[U.km / U.s] | U.Quantity[U.Hz] = 0.0
        * U.km
        * U.s**-1,
        position: SkyCoord | None = None,
        stokes_axis: bool = False,
        specsys: str = "icrs",
        obstime: Time | str = "now",
        cube_dtype: type = np.float64,
    ) -> None:
        self.stokes_axis = stokes_axis
        if position is None:
            position = SkyCoord(0.0 * U.deg, 0.0 * U.deg, frame=ICRS())
        self.position = _validate_position(position, wcs=True)
        self.specsys = _validate_specsys(specsys)
        self.obstime = (
            "now" if isinstance(obstime, str) and obstime == "now" else Time(obstime)
        )
        if not isinstance(self.obstime, Time) and _specsys_depends_on_time(
            self.specsys
        ):
            warnings.warn(
                f"Velocities in the spectral reference frame specsys='{self.specsys}' "
                "depend on the time of observation, the default of astropy (J2000) is "
                "used. Set obstime to choose the time.",
                UserWarning,
            )
        self._cube_data = None
        self.cube_dtype = cube_dtype
        self.n_px_ra, self.n_px_dec, self.n_channels = n_px_ra, n_px_dec, n_channels
        self.px_size = px_size
        self.arcsec2_to_pix = (
            U.Jy * U.pix**-2,
            U.Jy * U.arcsec**-2,
            lambda x: x / self.cube_dtype(self.px_size.to_value(U.arcsec)) ** 2,
            lambda x: x * self.cube_dtype(self.px_size.to_value(U.arcsec)) ** 2,
        )
        # dimensions guaranteed to be frequency or velocity by decorator above:
        self._freq_channel_mode = U.get_physical_type(channel_width) == "frequency"
        self.channel_width = np.abs(channel_width)
        self.spectral_centre = SpectralCoord(
            spectral_centre,
            doppler_convention="radio",
            doppler_rest=HIfreq,
        ).to(channel_width.unit)
        self._pad_ra = 0
        self._pad_dec = 0
        self._channel_edges = None
        self._channel_mids = None
        self._wcs = None
        self._configured = True  # settings are read-only from here on
        return

    def __setattr__(self, name: str, value: object) -> None:
        """
        Set an attribute, unless it is a setting of a data cube that is already created.

        Parameters
        ----------
        name : str
            The name of the attribute.

        value : object
            The value to set.

        Raises
        ------
        AttributeError
            If the attribute is a setting (e.g. ``px_size``) and the data cube is
            already created.
        """
        if name in self._settings and self.__dict__.get("_configured", False):
            raise AttributeError(
                f"The {name} of a DataCube cannot be changed once it is created (the "
                "rest of its configuration would not follow), create a new DataCube "
                "instead."
            )
        super().__setattr__(name, value)

    @property
    def ra(self) -> U.Quantity[U.deg]:
        """
        Right ascension of the cube centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return U.Quantity(self.position.ra).to(U.deg)

    @property
    def dec(self) -> U.Quantity[U.deg]:
        """
        Declination of the cube centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return U.Quantity(self.position.dec).to(U.deg)

    @property
    def coordinate_frame(self) -> BaseRADecFrame:
        """
        Coordinate frame of the World Coordinate System (WCS) of the data cube.

        Returns
        -------
        ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
            The frame (without data) of the cube position.
        """
        return self.position.frame.replicate_without_data()

    @property
    def _specsys_frame(self) -> str | BaseCoordinateFrame:
        """
        Spectral reference frame (standard of rest), at the time of observation if set.

        Returns
        -------
        str or ~astropy.coordinates.BaseCoordinateFrame
            The frame, with its ``obstime`` set to the time of observation if the frame
            depends on time and ``obstime`` is set, otherwise its name (``specsys``).
        """
        if not isinstance(self.obstime, Time) or not _specsys_depends_on_time(
            self.specsys
        ):
            return self.specsys
        return frame_transform_graph.lookup_name(self.specsys)(obstime=self.obstime)

    @property
    def datacube_shape(self) -> list[int]:
        """
        The datacube shape including any active padding.

        Returns
        -------
        list
            The current shape of the datacube array, including any padding.
        """
        shape = [
            self.n_px_ra + 2 * self.pad_ra,
            self.n_px_dec + 2 * self.pad_dec,
            self.n_channels,
        ]
        if self.stokes_axis:
            shape += [1]
        return shape

    def _allocate_cube(self) -> None:
        """Create the datacube array (of zeros, in Jy/pix^2)."""
        if self._cube_data is None:
            self._array = U.Quantity(
                np.zeros(self.datacube_shape, dtype=self.cube_dtype),
                U.Jy * U.pix**-2,
                copy=False,
            )
        return

    @property
    def _array(
        self,
    ) -> (
        U.Quantity[U.Jy * U.pix**-2]
        | U.Quantity[U.Jy * U.arcsec**-2]
        | U.Quantity[U.Jy * U.beam**-1]
    ):
        """
        Access the datacube array itself, allocating it if necessary.

        Returns
        -------
        ~astropy.units.Quantity
            The datacube array.
        """
        if self._cube_data is None:
            self._allocate_cube()
        return self._cube_data

    @_array.setter
    @U.quantity_input
    def _array(
        self,
        value: U.Quantity[U.Jy * U.pix**-2]
        | U.Quantity[U.Jy * U.arcsec**-2]
        | U.Quantity[U.Jy * U.beam**-1],
    ) -> None:
        """
        Set the datacube array itself.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            The array.
        """
        self._cube_data = value

    @classmethod
    @_recorded_constructor
    def from_wcs(cls, input_wcs: WCS, specsys: str | None = None) -> Self:
        """
        Create a DataCube from a World Coordinate System (WCS).

        The WCS can be obtained, for instance, from a FITS header.

        To create a MARTINI data cube with pixels and channels exactly matching an
        observed data cube (stored in a FITS file) would be a bit tedious using the usual
        :meth:`~martini.datacube.DataCube.__init__` since the number of pixels, channel
        spacing and so on must be specified by hand. This function instead constructs a
        :class:`~martini.datacube.DataCube` from a :class:`~astropy.wcs.WCS` instance,
        that can be easily obtained from a FITS file or header (see example below). The
        resulting data cube has exactly the same dimensions (pixels and channels) and
        World Coordinate System (WCS) as the input WCS.

        Parameters
        ----------
        input_wcs : ~astropy.wcs.WCS
            The :class:`~astropy.wcs.WCS` instance to use as the basis for the
            :class:`~martini.datacube.DataCube`.

        specsys : str, optional
            The spectral reference frame (standard of rest) of the World Coordinate System
            (WCS) associated with the data cube, selected from the list ``"gcrs"``,
            ``"icrs"``, ``"hcrs"``, ``"lsrk"``, ``"lsrd"``, ``"lsr"``. Required if the
            input WCS does not specify ``SPECSYS``, otherwise it overrides it.

        See Also
        --------
        martini.datacube.DataCube

        Notes
        -----
        MARTINI's data cubes have a fixed axis ordering: first the RA axis, then the
        Dec axis, then the spectral axis, and finally the Stokes' axis (if present). A
        :class:`~martini.datacube.DataCube` created with
        :meth:`~martini.datacube.DataCube.from_wcs` may therefore have its axes
        re-ordered (tranposed) relative to the ``input_wcs``. The FITS files output by
        MARTINI have the same axis ordering, and may therefore also be transposed
        relative to a data cube used to construct the :class:`~astropy.wcs.WCS` for
        the ``input_wcs`` argument.

        The pixel scales may be given by ``CDELT``, ``CDELT`` with ``PC`` (or
        ``CROTA``), or ``CD``. The pixels must be square, but may be rotated on the sky.

        Examples
        --------
        It is easy to initialize a :class:`~astropy.wcs.WCS` from a FITS-format header.
        For example, given a FITS file ``my_cube.fits``, setting up a
        :class:`~martini.datacube.DataCube` with matching World Coordinate System (WCS)
        looks like::

            from astropy import wcs
            from astropy.io import fits
            from martini.datacube import DataCube

            with fits.open("my_cube.fits") as fitsfile:
                fits_hdr = fitsfile[0].header  # header of the main HDU
            fits_wcs = wcs.WCS(fits_hdr)
            datacube = DataCube.from_wcs(fits_wcs)
        """
        input_wcs = _normalise_pixel_scales(input_wcs.deepcopy())
        init_args: dict = {
            "n_px_ra": None,
            "n_px_dec": None,
            "n_channels": None,
            "px_size": None,
            "channel_width": None,
            "spectral_centre": None,
            "position": None,
            "stokes_axis": None,
            "specsys": None,
        }
        for axis_type in input_wcs.get_axis_types():
            if axis_type["coordinate_type"] == "stokes":
                init_args["stokes_axis"] = True
        if init_args["stokes_axis"] is None:
            init_args["stokes_axis"] = False
        centre_coords = input_wcs.all_pix2world(
            [[n_px // 2 + (1 + n_px % 2) / 2 for n_px in input_wcs.pixel_shape]],
            1,  # origin, i.e. index pixels from 1
        ).squeeze()
        ax_ra, ax_dec, ax_spec = (
            input_wcs.wcs.lng,
            input_wcs.wcs.lat,
            input_wcs.wcs.spec,
        )
        unit_ra = U.Unit(input_wcs.world_axis_units[ax_ra], format="fits")
        unit_dec = U.Unit(input_wcs.world_axis_units[ax_dec], format="fits")
        unit_spec = U.Unit(input_wcs.world_axis_units[ax_spec], format="fits")
        if unit_ra != unit_dec:
            raise ValueError(
                "Martini requires an input WCS with the same units for the RA and Dec "
                f"axes, got {unit_ra} and {unit_dec}."
            )
        init_args["px_size"] = np.abs(input_wcs.wcs.cdelt[ax_ra]) * unit_ra
        init_args["n_px_ra"] = input_wcs.pixel_shape[ax_ra]
        init_args["n_px_dec"] = input_wcs.pixel_shape[ax_dec]
        init_args["channel_width"] = np.abs(input_wcs.wcs.cdelt[ax_spec]) * unit_spec
        init_args["n_channels"] = input_wcs.pixel_shape[ax_spec]
        init_args["spectral_centre"] = centre_coords[ax_spec] * unit_spec
        celestial_frame = wcs.utils.wcs_to_celestial_frame(input_wcs)
        if not isinstance(celestial_frame, BaseRADecFrame):
            raise ValueError(
                "Martini requires an input WCS with RA and Dec axes, but its celestial "
                f"frame is {type(celestial_frame).__name__}."
            )
        init_args["position"] = SkyCoord(
            centre_coords[ax_ra] * unit_ra,
            centre_coords[ax_dec] * unit_dec,
            frame=celestial_frame,
        )
        if specsys is not None:
            _validate_specsys(specsys)
            init_args["specsys"] = specsys
        elif input_wcs.wcs.specsys == "":
            raise ValueError(
                "Input WCS does not specify 'SPECSYS' (the spectral reference frame), "
                "give it with the `specsys` argument of `from_wcs` (e.g. "
                "specsys='icrs' for barycentric velocities or specsys='lsrk')."
            )
        else:
            if input_wcs.wcs.specsys in _supported_specsys:
                init_args["specsys"] = input_wcs.wcs.specsys
            elif input_wcs.wcs.specsys.lower() in _supported_specsys:
                init_args["specsys"] = input_wcs.wcs.specsys.lower()
            elif input_wcs.wcs.specsys in _FITS_SPECSYS.values():
                # FITS standard values (as written by MARTINI):
                init_args["specsys"] = {
                    value: name for name, value in _FITS_SPECSYS.items()
                }[input_wcs.wcs.specsys]
            else:
                raise ValueError(
                    f"Input WCS specified 'SPECSYS' of '{input_wcs.wcs.specsys}' not"
                    " yet supported by MARTINI. Please report using a github issue or"
                    " email kyle.a.oman@durham.ac.uk."
                )

        if init_args["specsys"] is not None:
            # written as a FITS standard value, if there is one:
            input_wcs.wcs.specsys = _fits_specsys(init_args["specsys"])
        if input_wcs.wcs.dateobs:
            init_args["obstime"] = Time(input_wcs.wcs.dateobs)
        elif np.isfinite(input_wcs.wcs.mjdobs):
            init_args["obstime"] = Time(input_wcs.wcs.mjdobs, format="mjd")
        datacube = cls(**init_args)
        # order celestial, then spectral, then other (stokes):
        datacube_wcs = input_wcs.reorient_celestial_first()
        if datacube_wcs.wcs.lat == 0:  # RA & Dec swapped
            datacube_wcs = datacube_wcs.swapaxes(0, 1)
        if input_wcs.wcs.restfrq == 0.0:
            warnings.warn(
                UserWarning(
                    "Input WCS did not specify RESTFRQ, "
                    f"assuming {HIfreq.to_value(U.Hz)} (Hz)."
                )
            )
            datacube_wcs.wcs.restfrq = HIfreq.to_value(U.Hz)
        datacube._wcs = datacube_wcs
        datacube._freq_channel_mode = (
            U.get_physical_type(
                U.Unit(
                    datacube_wcs.world_axis_units[datacube_wcs.wcs.spec], format="fits"
                )
            )
            == "frequency"
        )
        return datacube

    @property
    @U.quantity_input
    def units(
        self,
    ) -> (
        tuple[
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.Hz] | U.Quantity[U.m / U.s],
        ]
        | tuple[
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.Hz] | U.Quantity[U.m / U.s],
            U.Quantity[U.dimensionless_unscaled],
        ]
    ):
        """
        The units of the DataCube's World Coordinate System (WCS).

        Returns
        -------
        tuple
            A tuple containing :class:`~astropy.units.Unit` instances describing the WCS
            units.
        """
        return tuple(U.Unit(unit, format="fits") for unit in self.wcs.wcs.cunit)

    @property
    def wcs(self) -> WCS:
        """
        The DataCube's World Coordinate System (WCS).

        Returns
        -------
        ~astropy.wcs.WCS
            The :class:`~astropy.wcs.WCS` instance that describes the
            :class:`~martini.datacube.DataCube`'s World Coordinate System (WCS).
        """
        if self._wcs is None:
            hdr = wcs.utils.celestial_frame_to_wcs(self.coordinate_frame).to_header()
            hdr.update({"WCSAXES": 3})  # add spectral axis
            hdr.update(
                {
                    "NAXIS1": self.n_px_ra,
                    "NAXIS2": self.n_px_dec,
                    "NAXIS3": self.n_channels,
                }
            )
            hdr.update({"RESTFRQ": HIfreq.to_value(U.Hz)})
            self._wcs = wcs.WCS(hdr)
            self._wcs.wcs.ctype = [
                self._wcs.wcs.ctype[0],
                self._wcs.wcs.ctype[1],
                "FREQ" if self._freq_channel_mode else "VRAD",
            ]
            self._wcs.wcs.specsys = _fits_specsys(self.specsys)
            self._wcs.wcs.cunit = [
                self._wcs.wcs.cunit[0],
                self._wcs.wcs.cunit[1],
                (
                    U.Hz.to_string(format="fits")
                    if self._freq_channel_mode
                    else (U.m / U.s).to_string(format="fits")
                ),
            ]
            self._wcs.wcs.crpix = [
                self.n_px_ra / 2.0 + 0.5 + self.pad_ra,
                self.n_px_dec / 2.0 + 0.5 + self.pad_dec,
                self.n_channels / 2.0 + 0.5,
            ]
            spec_step_sign = 1 if self._freq_channel_mode else -1
            self._wcs.wcs.cdelt = [
                -self.px_size.to_value(self._wcs.wcs.cunit[0]),
                self.px_size.to_value(self._wcs.wcs.cunit[1]),
                spec_step_sign
                * np.abs(self.channel_width.to_value(self._wcs.wcs.cunit[2])),
            ]
            self._wcs.wcs.crval = [
                self.ra.to_value(self._wcs.wcs.cunit[0]),
                self.dec.to_value(self._wcs.wcs.cunit[1]),
                self.spectral_centre.to_value(self._wcs.wcs.cunit[2]),
            ]
            if self.stokes_axis:
                self._wcs = wcs.utils.add_stokes_axis_to_wcs(
                    self._wcs, self._wcs.wcs.naxis
                )
                self._wcs.pixel_shape = (
                    self.n_px_ra,
                    self.n_px_dec,
                    self.n_channels,
                    1,
                )
        return self._wcs

    @property
    def _sky_offset_matrix(self) -> np.ndarray:
        """
        Matrix relating offsets on the sky for the pixel orientation of the data cube.

        Data cubes made by MARTINI have RA (East) along decreasing pixel ``x`` and Dec
        (North) along increasing pixel ``y``. A data cube from a WCS
        (:meth:`~martini.datacube.DataCube.from_wcs`) may have its pixels rotated (or
        mirrored) on the sky. For offsets ``(x, y)`` in pixel directions, in the sense of
        (East, North) for MARTINI's orientation, this matrix gives the offsets (East,
        North) on the sky. It is the identity for MARTINI's orientation.

        Returns
        -------
        ~numpy.ndarray
            The 2x2 matrix.
        """
        pc = self.wcs.wcs.get_pc()[:2, :2]
        signs = np.diag(np.sign(self.wcs.wcs.cdelt[:2]))
        martini_signs = np.diag([-1.0, 1.0])
        return signs.dot(pc).dot(martini_signs)

    @property
    @U.quantity_input
    def channel_mids(self) -> U.Quantity:
        """
        The centres of the channels from the coordinate system.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of frequency or velocity
            containing the channel centres.
        """
        if self._channel_mids is None:
            self._channel_mids = SpectralCoord(
                (
                    self.wcs.sub(("spectral",)).all_pix2world(
                        np.arange(self.n_channels),
                        0,
                    )
                    * self.units[2]
                ).squeeze(),
                doppler_convention="radio",
                doppler_rest=HIfreq,
            )
        return self._channel_mids

    @property
    @U.quantity_input
    def channel_edges(self) -> U.Quantity:
        """
        The edges of the channels from the coordinate system.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of frequency or velocity
            containing the channel edges.
        """
        if self._channel_edges is None:
            self._channel_edges = SpectralCoord(
                (
                    self.wcs.sub(("spectral",)).all_pix2world(
                        np.arange(self.n_channels + 1) - 0.5,
                        0,
                    )
                    * self.units[2]
                ).squeeze(),
                doppler_convention="radio",
                doppler_rest=HIfreq,
            )
        return self._channel_edges

    @property
    @U.quantity_input
    def velocity_channel_mids(self) -> U.Quantity[U.m / U.s]:
        """
        The centres of the channels from the coordinate system in velocity units.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of velocity containing the
            channel centres.
        """
        return self.channel_mids.to(U.m / U.s)

    @property
    @U.quantity_input
    def velocity_channel_edges(self) -> U.Quantity[U.m / U.s]:
        """
        The edges of the channels from the coordinate system in velocity units.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of velocity containing the
            channel edges.
        """
        return self.channel_edges.to(U.m / U.s)

    @property
    @U.quantity_input
    def frequency_channel_mids(self) -> U.Quantity[U.Hz]:
        """
        The centres of the channels from the coordinate system in frequency units.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of frequency containing the
            channel centres.
        """
        return self.channel_mids.to(U.Hz)

    @property
    @U.quantity_input
    def frequency_channel_edges(self) -> U.Quantity[U.Hz]:
        """
        The edges of the channels from the coordinate system in frequency units.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with dimensions of frequency containing the
            channel edges.
        """
        return self.channel_edges.to(U.Hz)

    @property
    def _stokes_index(self) -> int | None:
        """
        The position of the Stokes' axis in the WCS axis order.

        Unlike the RA (``wcs.WCS().wcs.lng``), Dec (``wcs.WCS().wcs.lat``) and spectral
        axis (``wcs.WCS().wcs.spec``), the Stokes' axis isn't exposed in a convenient way,
        so we implement a helper.

        Returns
        -------
        int or None
            Index of the Stokes' axis (or ``None`` if it is not present).
        """
        for index, axis_type in enumerate(self.wcs.get_axis_types()):
            if axis_type["coordinate_type"] == "stokes":
                return index
        return None  # not found

    @property
    @U.quantity_input
    def channel_maps(self) -> Iterator[U.Quantity]:
        """
        An iterator over the channel maps.

        An alias for :meth:`~martini.datacube.DataCube.spatial_slices`.

        Returns
        -------
        iter
            The iterator over the spatial 'slices' of the cube.
        """
        return self.spatial_slices

    @property
    @U.quantity_input
    def spatial_slices(self) -> Iterator[U.Quantity]:
        """
        An iterator over the spatial 'slices' of the cube.

        Returns
        -------
        iter
            The iterator over the spatial 'slices' of the cube.
        """
        if self.stokes_axis:
            return iter(
                self._array.squeeze(self._stokes_index).transpose(
                    (self.wcs.wcs.spec, self.wcs.wcs.lng, self.wcs.wcs.lat)
                )
            )
        else:
            return iter(
                self._array.transpose(
                    (self.wcs.wcs.spec, self.wcs.wcs.lng, self.wcs.wcs.lat)
                )
            )

    @property
    @U.quantity_input
    def spectra(self) -> Iterator[U.Quantity]:
        """
        An iterator over the spectra (one in each spatial pixel).

        Returns
        -------
        iter
            The iterator over the spectra making up the cube.
        """
        spectra_shape = (np.prod(self.datacube_shape[:2]), self.datacube_shape[2])
        if self.stokes_axis:
            return iter(
                self._array.squeeze(self._stokes_index)
                .transpose((self.wcs.wcs.lng, self.wcs.wcs.lat, self.wcs.wcs.spec))
                .reshape(spectra_shape)
            )
        else:
            return iter(
                self._array.transpose(
                    (self.wcs.wcs.lng, self.wcs.wcs.lat, self.wcs.wcs.spec)
                ).reshape(spectra_shape)
            )

    @property
    def current_n_px(self) -> int:
        """
        Get the current pixel count, including any pixels added in padding, if applicable.

        Returns
        -------
        int
            The current pixel count.
        """
        return (self.n_px_ra + self.pad_ra * 2) * (self.n_px_dec + self.pad_dec * 2)

    @property
    def current_units(self) -> U.Unit:
        """
        Get the current units of the data cube.

        Returns
        -------
        ~astropy.units.Unit
            The current units of the data cube array.
        """
        return self._array.unit

    @property
    def pad_ra(self) -> int:
        """
        Number of padding pixels added on each side of the cube in the RA direction.

        Returns
        -------
        int
            The padding in pixels (see :meth:`~martini.datacube.DataCube.add_pad`).
        """
        return self._pad_ra

    @property
    def pad_dec(self) -> int:
        """
        Number of padding pixels added on each side of the cube in the Dec direction.

        Returns
        -------
        int
            The padding in pixels (see :meth:`~martini.datacube.DataCube.add_pad`).
        """
        return self._pad_dec

    @_recorded_call
    def add_pad(self, pad: tuple[int, int]) -> None:
        """
        Resize the cube to add a padding region in the spatial direction.

        Accurate convolution with a beam requires a cube padded according to
        the size of the beam kernel (its representation sampled on a grid with
        the same spacing). The beam class is required to handle defining the
        size of pad required.

        Parameters
        ----------
        pad : tuple
            2-tuple (or other sequence) containing the number of pixels to add in the
            x (RA) and y (Dec) directions.

        See Also
        --------
        martini.datacube.DataCube.drop_pad
        """
        if self.pad_ra > 0 or self.pad_dec > 0:
            raise RuntimeError("Tried to add padding to already padded datacube array.")
        self.wcs  # touch it to ensure it exists
        self._pad_ra, self._pad_dec = (
            pad  # before accessing datacube_shape in this function
        )
        if self._cube_data is not None:
            tmp = self._array
            self._array = U.Quantity(
                np.zeros(self.datacube_shape, dtype=tmp.dtype), tmp.unit, copy=False
            )
            xregion = np.s_[pad[0] : -pad[0]] if pad[0] > 0 else slice(None, None, None)
            yregion = np.s_[pad[1] : -pad[1]] if pad[1] > 0 else slice(None, None, None)
            self._array[xregion, yregion, ...] = tmp
        extend_crpix = [pad[0], pad[1], 0]
        if self.stokes_axis:
            extend_crpix.append(0)
        self.wcs.wcs.crpix = self.wcs.wcs.crpix + np.array(extend_crpix)
        return

    @property
    def pad_mask(self) -> tuple[slice, slice, EllipsisType]:
        """
        Get the mask needed to remove the pad region.

        Returns
        -------
        tuple
            The mask that can be used to drop the pad region from the data cube.
        """
        return np.s_[
            self.pad_ra : -self.pad_ra if self.pad_ra else None,
            self.pad_dec : -self.pad_dec if self.pad_dec else None,
            ...,
        ]

    @_recorded_call
    def drop_pad(self) -> None:
        """
        Remove the padding added using :meth:`~martini.datacube.DataCube.add_pad`.

        After convolution, the pad region contains meaningless information and can be
        discarded.

        See Also
        --------
        martini.datacube.DataCube.add_pad
        """
        if (self.pad_ra == 0) and (self.pad_dec == 0):
            return
        if self._cube_data is not None:
            self._cube_data = self._cube_data[self.pad_mask]
        retract_crpix = [self.pad_ra, self.pad_dec, 0]
        if self.stokes_axis:
            retract_crpix.append(0)
        self.wcs.wcs.crpix = self.wcs.wcs.crpix - np.array(retract_crpix)
        self._pad_ra, self._pad_dec = 0, 0
        return

    @contextlib.contextmanager
    def _without_pad(self) -> Iterator[None]:
        """
        Temporarily remove the padding, keeping the padded data.

        Inside the ``with`` block the data cube appears unpadded: its array is a view of
        the unpadded region and its WCS describes that region. On exit the padding, the
        padded array and the WCS are restored. Changes made to the data through the view
        are kept. This is used to write the cube without discarding the padding.

        Yields
        ------
        None
            Nothing; the data cube itself is temporarily unpadded.
        """
        if self.pad_ra == 0 and self.pad_dec == 0:
            yield
            return
        pad = (self.pad_ra, self.pad_dec)
        data = self._cube_data
        crpix = self.wcs.wcs.crpix.copy()
        self.drop_pad()
        try:
            yield
        finally:
            self._cube_data = data
            self._pad_ra, self._pad_dec = pad
            self.wcs.wcs.crpix = crpix

    def copy(self) -> Self:
        """
        Produce a copy of the :class:`~martini.datacube.DataCube`.

        May be especially useful to create multiple datacubes with differing intermediate
        steps.

        Returns
        -------
        ~martini.datacube.DataCube
            Copy of the :class:`~martini.datacube.DataCube` object.
        """
        copy = type(self)(**self._init_args())
        copy._pad_ra, copy._pad_dec = self.pad_ra, self.pad_dec
        # WCS.copy() is shallow (shares the underlying Wcsprm), so deep copy:
        copy._wcs = self.wcs.deepcopy()
        copy._freq_channel_mode = self._freq_channel_mode
        copy._channel_edges = (
            self._channel_edges.copy() if self._channel_edges is not None else None
        )
        copy._channel_mids = (
            self._channel_mids.copy() if self._channel_mids is not None else None
        )
        copy._cube_data = (
            self._cube_data.copy() if self._cube_data is not None else None
        )
        # configured as this cube, so described the same way:
        copy.__dict__["_init_record"] = self.__dict__.get("_init_record")
        copy.__dict__["_records"] = list(self.__dict__.get("_records", []))
        return copy

    def _init_args(self) -> dict:
        """
        Get the arguments to initialize a data cube configured as this one.

        Used by :meth:`~martini.datacube.DataCube.copy`. Derived classes with other
        initialization arguments override it.

        Returns
        -------
        dict
            The keyword arguments of ``__init__``.
        """
        return dict(
            n_px_ra=self.n_px_ra,
            n_px_dec=self.n_px_dec,
            n_channels=self.n_channels,
            px_size=self.px_size,
            channel_width=self.channel_width,
            spectral_centre=self.spectral_centre,
            position=self.position,
            stokes_axis=self.stokes_axis,
            specsys=self.specsys,
            obstime=self.obstime,
            cube_dtype=self.cube_dtype,
        )

    def save_state(self, filename: str, overwrite: bool = False) -> None:
        """
        Write the :class:`~martini.datacube.DataCube` state to file for re-use.

        The state can be re-initialized (see
        :meth:`~martini.datacube.DataCube.load_state`) by the same version of
        :mod:`martini`. Note that :mod:`h5py` must be installed for use. NOT for
        outputting mock observations, for this see
        :meth:`~martini.martini.Martini.write_fits` and
        :meth:`~martini.martini.Martini.write_hdf5`.

        Parameters
        ----------
        filename : str
            File to write.

        overwrite : bool
            Whether to allow overwriting existing files. (default: ``False``).

        See Also
        --------
        martini.datacube.DataCube.load_state
        """
        import h5py

        mode = "w" if overwrite else "w-"
        with h5py.File(filename, mode=mode) as f:
            array_unit = self.current_units
            f["_array"] = self._array.to_value(array_unit)
            f["_array"].attrs["datacube_unit"] = str(array_unit)
            f["_array"].attrs["cube_dtype"] = self.cube_dtype.__name__
            f["_array"].attrs["n_px_ra"] = self.n_px_ra
            f["_array"].attrs["n_px_dec"] = self.n_px_dec
            f["_array"].attrs["n_channels"] = self.n_channels
            px_size_unit = self.px_size.unit
            f["_array"].attrs["px_size"] = self.px_size.to_value(px_size_unit)
            f["_array"].attrs["px_size_unit"] = str(px_size_unit)
            channel_width_unit = self.channel_width.unit
            f["_array"].attrs["channel_width"] = self.channel_width.to_value(
                channel_width_unit
            )
            f["_array"].attrs["channel_width_unit"] = str(channel_width_unit)
            spectral_centre_unit = self.spectral_centre.unit
            f["_array"].attrs["spectral_centre"] = self.spectral_centre.to_value(
                spectral_centre_unit
            )
            f["_array"].attrs["spectral_centre_unit"] = str(spectral_centre_unit)
            ra_unit = self.ra.unit
            f["_array"].attrs["ra"] = self.ra.to_value(ra_unit)
            f["_array"].attrs["ra_unit"] = str(ra_unit)
            dec_unit = self.dec.unit
            f["_array"].attrs["dec"] = self.dec.to_value(dec_unit)
            f["_array"].attrs["dec_unit"] = str(self.dec.unit)
            f["_array"].attrs["pad_ra"] = self.pad_ra
            f["_array"].attrs["pad_dec"] = self.pad_dec
            f["_array"].attrs["_freq_channel_mode"] = int(self._freq_channel_mode)
            f["_array"].attrs["stokes_axis"] = self.stokes_axis
            f["_array"].attrs["specsys"] = self.specsys
            f["_array"].attrs["martini_version"] = __version__
            if isinstance(self.obstime, Time):
                f["_array"].attrs["obstime"] = self.obstime.isot
                f["_array"].attrs["obstime_scale"] = self.obstime.scale
            else:
                f["_array"].attrs["obstime"] = self.obstime  # "now"
            f["_array"].attrs["wcs_hdr"] = self.wcs.to_header_string()
        return

    @classmethod
    @_recorded_constructor
    def load_state(cls, filename: str) -> Self:
        """
        Initialize a :class:`~martini.datacube.DataCube` from a state saved.

        Note that :mod:`h5py` must be installed for use. Note that ONLY the
        :class:`~martini.datacube.DataCube` state is restored, other modules and their
        configurations are not affected. Only states saved by the same version of
        :mod:`martini` can be loaded.

        Parameters
        ----------
        filename : str
            File to open.

        Returns
        -------
        ~martini.datacube.DataCube
            A suitably initialized :class:`~martini.datacube.DataCube` object.

        Raises
        ------
        ValueError
            If the state was saved by another version of :mod:`martini`.

        See Also
        --------
        martini.datacube.DataCube.save_state
        """
        import h5py

        with h5py.File(filename, mode="r") as f:
            # (files saved before the version was recorded have none):
            saved_version = f["_array"].attrs.get("martini_version", "unknown")
            if saved_version != __version__:
                raise ValueError(
                    f"The state in {filename} was saved by martini version "
                    f"{saved_version}, and can only be loaded by that version (running "
                    f"version: {__version__})."
                )
            n_px_ra = f["_array"].attrs["n_px_ra"]
            n_px_dec = f["_array"].attrs["n_px_dec"]
            n_channels = f["_array"].attrs["n_channels"]
            px_size = f["_array"].attrs["px_size"] * U.Unit(
                f["_array"].attrs["px_size_unit"]
            )
            channel_width = f["_array"].attrs["channel_width"] * U.Unit(
                f["_array"].attrs["channel_width_unit"]
            )
            spectral_centre = f["_array"].attrs["spectral_centre"] * U.Unit(
                f["_array"].attrs["spectral_centre_unit"]
            )
            ra = f["_array"].attrs["ra"] * U.Unit(f["_array"].attrs["ra_unit"])
            dec = f["_array"].attrs["dec"] * U.Unit(f["_array"].attrs["dec_unit"])
            stokes_axis = bool(f["_array"].attrs["stokes_axis"])
            cube_dtype = np.dtype(f["_array"].attrs["cube_dtype"]).type
            specsys = str(f["_array"].attrs["specsys"])
            obstime = str(f["_array"].attrs["obstime"])
            if obstime != "now":
                obstime = Time(obstime, scale=f["_array"].attrs["obstime_scale"])
            saved_wcs = wcs.WCS(f["_array"].attrs["wcs_hdr"])
            D = cls(
                n_px_ra=n_px_ra,
                n_px_dec=n_px_dec,
                n_channels=n_channels,
                px_size=px_size,
                channel_width=channel_width,
                spectral_centre=spectral_centre,
                position=SkyCoord(
                    ra, dec, frame=wcs.utils.wcs_to_celestial_frame(saved_wcs)
                ),
                stokes_axis=stokes_axis,
                specsys=specsys,
                obstime=obstime,
                cube_dtype=cube_dtype,
            )
            D.add_pad((f["_array"].attrs["pad_ra"], f["_array"].attrs["pad_dec"]))
            D._array = U.Quantity(
                np.asarray(f["_array"], dtype=cube_dtype),
                U.Unit(f["_array"].attrs["datacube_unit"]),
            )
            # must be after add_pad:
            D._wcs = saved_wcs
        return D


class _GlobalProfileDataCube(DataCube):
    """
    Helper class that configures a data cube with a single pixel to hold a spectrum.

    Parameters
    ----------
    n_channels : int
        Number of channels along the spectral axis.

    channel_width : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity` with dimensions of velocity or frequency.
        Step size along the spectral axis. Can be provided as a velocity or a
        frequency.

    spectral_centre : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity` with dimensions of velocity or frequency.
        Velocity (or frequency) of the centre along the spectral axis.

    specsys : str, optional
        The spectral reference frame (standard of rest) of the World Coordinate System
        (WCS) associated with the data cube, selected from the list ``"gcrs"``,
        ``"icrs"``, ``"hcrs"``, ``"lsrk"``, ``"lsrd"``, ``"lsr"``.

    cube_dtype : type, optional
        Data type of the array storing the data cube, can be used to manage memory usage
        by adjusting precision.
    """

    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        *,
        n_channels: int,
        channel_width: U.Quantity[U.km / U.s] | U.Quantity[U.Hz],
        spectral_centre: U.Quantity[U.km / U.s] | U.Quantity[U.Hz],
        specsys: str = "icrs",
        cube_dtype: type = np.float64,
    ) -> None:
        super().__init__(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=n_channels,
            px_size=1 * U.deg,  # must be >0, ignored for insertion, needed for units
            channel_width=channel_width,
            spectral_centre=spectral_centre,
            stokes_axis=False,
            specsys=specsys,
            cube_dtype=cube_dtype,
        )

        return

    def _init_args(self) -> dict:
        """
        Get the arguments to initialize a spectrum data cube configured as this one.

        Used by :meth:`~martini.datacube.DataCube.copy`.

        Returns
        -------
        dict
            The keyword arguments of ``__init__``.
        """
        return dict(
            n_channels=self.n_channels,
            channel_width=self.channel_width,
            spectral_centre=self.spectral_centre,
            specsys=self.specsys,
            cube_dtype=self.cube_dtype,
        )
