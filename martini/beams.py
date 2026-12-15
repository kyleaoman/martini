"""Provide classes to represent the beam of a radio telescope."""

from abc import ABCMeta, abstractmethod
from collections.abc import Callable
import scipy.interpolate
import numpy as np
import astropy.units as U
from martini.datacube import DataCube
from martini._locking import _Lockable
from martini._recording import _Recorded, _recorded_init, _recorded_call


class _BaseBeam(_Recorded, _Lockable, metaclass=ABCMeta):
    """
    Implement a radio telescope beam model.

    Classes inheriting from _BaseBeam must implement two methods,
    :meth:`~martini.beams._BaseBeam.f_kernel` and
    :meth:`~martini.beams._BaseBeam.kernel_size_px`, and may implement
    :meth:`~martini.beams._BaseBeam.init_beam_header`.

    :meth:`~martini.beams._BaseBeam.f_kernel` should return a function accepting
    two arguments, the RA and Dec offsets from the beam centroid (provided with
    units of arcsec), and returning the beam amplitude at that location.

    :meth:`~martini.beams._BaseBeam.kernel_px_size` should return a 2-tuple
    containing the half-size (x, y) of the beam image that will be initialized,
    in pixels.

    :meth:`~martini.beams._BaseBeam.init_beam_header` should be defined if the
    major/minor axis FWHM of the beam and its position angle are not defined when
    the beam object is initialized, for instance if modelling a particular telescope
    this function can be used to set the (constant) parameters of the beam of that
    particular facility. Such a beam passes ``bmaj=None`` and ``bpa=None`` to
    ``_BaseBeam.__init__``, and :meth:`~martini.beams._BaseBeam.init_beam_header` is
    called when the beam image is initialized (once the data cube is known). It should
    set the private attributes ``_bmaj``, ``_bmin`` and ``_bpa`` (the public ones cannot
    be set while the beam is locked, see below).

    A beam used by a :mod:`martini` object (for example
    :class:`~martini.martini.Martini`) is locked while that object uses it: it cannot be
    used by another such object at the same time, and its parameters cannot be changed.
    The beam image (``kernel``) and the other values derived for the data cube of that
    object are discarded when the beam is released.

    Parameters
    ----------
    bmaj : ~astropy.units.Quantity or None
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Beam major axis (FWHM) angular size. ``None`` if set later by
        :meth:`~martini.beams._BaseBeam.init_beam_header`.

    bmin : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Beam minor axis (FWHM) angular size. Defaults to major axis size if omitted.

    bpa : ~astropy.units.Quantity or None
        :class:`~astropy.units.Quantity`, with dimesions of angle.
        Beam position angle (East from North). ``None`` if set later by
        :meth:`~martini.beams._BaseBeam.init_beam_header`.

    See Also
    --------
    martini.beams.GaussianBeam
    """

    _lock_message_name = "beam"
    _protected_attributes = frozenset(("bmaj", "bmin", "bpa", "truncate"))

    _bmaj: U.Quantity[U.arcsec]
    _bmin: U.Quantity[U.arcsec]
    _bpa: U.Quantity[U.deg]
    _px_size: U.Quantity[U.arcsec] | None = None
    _kernel: U.Quantity[U.dimensionless_unscaled] | None = None
    _vel: U.Quantity[U.km / U.s] | None = None
    _ra: U.Quantity[U.deg] | None = None
    _dec: U.Quantity[U.deg] | None = None

    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        bmaj: U.Quantity[U.arcsec] | None = 15.0 * U.arcsec,
        bmin: U.Quantity[U.arcsec] | None = None,
        bpa: U.Quantity[U.deg] | None = 0.0 * U.deg,
    ) -> None:
        # Some beams need information from the datacube: they pass bmaj=None and
        # bpa=None (bmin then defaults to None too) and define init_beam_header, called
        # by init_kernel once the ra, dec, vel, etc. of the datacube are known.
        self.bmaj = bmaj
        self.bmin = bmin if bmin is not None else bmaj
        self.bpa = bpa
        return

    @property
    def area(self) -> U.Quantity[U.arcsec**2]:
        r"""
        Beam area (of the Gaussian with the same FWHM along the major and minor axes).

        Since bmaj, bmin are FWHM, need to include conversion to Gaussian-equivalent
        width (:math:`2 \sqrt{2 \ln 2} \sigma = {\rm FWHM}`), and then the area is
        :math:`A=2\pi\sigma_{\rm maj}\sigma_{\rm min}=\pi b_{\rm maj}b_{\rm min}/(4\ln 2)`

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of solid angle.
        """
        return (np.pi * self.bmaj * self.bmin) / 4 / np.log(2)

    @property
    def bmaj(self) -> U.Quantity[U.arcsec]:
        """
        Beam major axis (FWHM) angular size.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return self._bmaj

    @bmaj.setter
    def bmaj(self, value: U.Quantity[U.arcsec]) -> None:
        """
        Set the beam major axis (FWHM) angular size.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        self._bmaj = value

    @property
    def bmin(self) -> U.Quantity[U.arcsec]:
        """
        Beam minor axis (FWHM) angular size.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return self._bmin

    @bmin.setter
    def bmin(self, value: U.Quantity[U.arcsec]) -> None:
        """
        Set the beam minor axis (FWHM) angular size.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        self._bmin = value

    @property
    def bpa(self) -> U.Quantity[U.deg]:
        """
        Beam position angle (East of North).

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return self._bpa

    @bpa.setter
    def bpa(self, value: U.Quantity[U.deg]) -> None:
        """
        Set the beam position angle (East of North).

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        self._bpa = value

    @property
    def kernel(self) -> U.Quantity[U.dimensionless_unscaled] | None:
        """
        Beam image, sampled on the pixel grid of the data cube.

        Returns
        -------
        ~astropy.units.Quantity or None
            Dimensionless :class:`~astropy.units.Quantity`, or ``None`` if not
            initialized (see :meth:`~martini.beams._BaseBeam.init_kernel`).
        """
        return self._kernel

    @property
    def px_size(self) -> U.Quantity[U.arcsec] | None:
        """
        Pixel size of the data cube for which the beam image was initialized.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of angle, or ``None`` if
            not initialized.
        """
        return self._px_size

    @property
    def vel(self) -> U.Quantity[U.km / U.s] | None:
        """
        Spectral centre of the data cube for which the beam image was initialized.

        Returns
        -------
        ~astropy.units.Quantity or None
            The spectral centre, or ``None`` if not initialized.
        """
        return self._vel

    @property
    def ra(self) -> U.Quantity[U.deg] | None:
        """
        Right ascension of the data cube for which the beam image was initialized.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of angle, or ``None`` if
            not initialized.
        """
        return self._ra

    @property
    def dec(self) -> U.Quantity[U.deg] | None:
        """
        Declination of the data cube for which the beam image was initialized.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of angle, or ``None`` if
            not initialized.
        """
        return self._dec

    def _release(self) -> None:
        """Unlock the beam and discard the values derived for a data cube."""
        super()._release()
        self._kernel = None
        self._px_size = None
        self._vel = None
        self._ra = None
        self._dec = None

    def needs_pad(self) -> tuple[int, int]:
        """
        Determine the padding of the datacube required by the beam.

        The beam should be padded enough to prevent edge effects during convolution.

        Returns
        -------
        tuple
            2-tuple, each element an integer, containing pad dimensions (x, y).
        """
        if self.kernel is None:
            raise RuntimeError("Beam kernel not initialized.")
        return self.kernel.shape[0] // 2, self.kernel.shape[1] // 2

    @_recorded_call
    def init_kernel(self, datacube: DataCube) -> None:
        """
        Calculate the required size of the beam image.

        Parameters
        ----------
        datacube : ~martini.datacube.DataCube
            Data cube to use, cube size is required for pixel size, position &
            velocity centroids.
        """
        px_size = datacube.px_size  # local variable placates mypy
        self._px_size = px_size
        self._vel = datacube.spectral_centre
        self._ra = datacube.ra
        self._dec = datacube.dec
        if (self.bmaj is None) or (self.bmin is None) or (self.bpa is None):
            self.init_beam_header()
            if (self.bmaj is None) or (self.bmin is None) or (self.bpa is None):
                raise ValueError(
                    f"The {type(self).__name__} has no bmaj, bmin or bpa: give them "
                    "when it is initialized, or set them in init_beam_header."
                )
        npx_x, npx_y = self.kernel_size_px()
        px_size_unit = px_size.unit
        px_edges_x = np.arange(-npx_x - 0.5, npx_x + 0.50001, 1) * px_size
        px_edges_y = np.arange(-npx_y - 0.5, npx_y + 0.50001, 1) * px_size
        # Elliptical Gaussian has no analytic surface integral in cartesian coordinates
        # and other beam shapes presumably much worse, so let's make a spline interpolator
        # based on a fine sampling of the beam function and integrate that.
        fine_sample_x = np.arange(-npx_x - 0.5, npx_x + 0.501, 0.1) * px_size
        fine_sample_y = np.arange(-npx_y - 0.5, npx_y + 0.501, 0.1) * px_size
        # set meshgrid indexing to avoid unintentional transpose
        sample_x, sample_y = np.meshgrid(fine_sample_x, fine_sample_y, indexing="ij")
        sky_offset_matrix = datacube._sky_offset_matrix
        if not np.array_equal(sky_offset_matrix, np.eye(2)):
            sample_x, sample_y = (
                sky_offset_matrix[0, 0] * sample_x + sky_offset_matrix[0, 1] * sample_y,
                sky_offset_matrix[1, 0] * sample_x + sky_offset_matrix[1, 1] * sample_y,
            )
        rbs = scipy.interpolate.RectBivariateSpline(
            fine_sample_x.to_value(px_size_unit),
            fine_sample_y.to_value(px_size_unit),
            self.f_kernel()(sample_x, sample_y).to_value(px_size_unit**-2),
            kx=3,
            ky=3,
        )
        # rbs.integral only evaluates a point at a time, resort to np.vectorize
        xgrid, ygrid = np.meshgrid(
            px_edges_x.to_value(px_size_unit),
            px_edges_y.to_value(px_size_unit),
            indexing="ij",
        )
        # f_kernel is in px_size_unit ** -2, xgrid and ygrid are in px_size_unit so 2D
        # integral is dimensionless. The kernel is indexed (x, y) like the datacube, and
        # flipped along x since RA offsets increase towards decreasing pixel x:
        self._kernel = (
            np.vectorize(rbs.integral)(
                xgrid[:-1, :-1], xgrid[1:, 1:], ygrid[:-1, :-1], ygrid[1:, 1:]
            )[::-1, :]
            * U.dimensionless_unscaled
        )

        # can turn 2D beam into a 3D beam here; use above for central channel
        # then shift in frequency up and down for other channels
        # then probably need to adjust convolution step to do the 2D
        # convolution on a stack

        return

    @abstractmethod
    def f_kernel(
        self,
    ) -> Callable[[float | np.ndarray, float | np.ndarray], U.Quantity]:
        """
        Return a function defining the beam amplitude as a function of position.

        The function returned by this method should accept two parameters, the
        RA and Dec offset from the beam centroid, and return the beam amplitude
        at that position. The offsets are provided as :class:`~astropy.units.Quantity`
        objects with dimensions of angle (arcsec).
        """
        pass  # pragma: no cover

    @abstractmethod
    def kernel_size_px(self) -> tuple[int, int]:
        """
        Return a 2-tuple specifying the half-size of the beam image to be initialized.

        Size is in pixels.
        """
        pass  # pragma: no cover

    def init_beam_header(self) -> None:
        """
        Set beam major/minor axis lengths and position angle.

        This method is optional (by default it does nothing), and only needs to be
        defined if these parameters are not specified in the call to the ``__init__``
        method of the derived class. It should set the private attributes ``_bmaj``,
        ``_bmin`` and ``_bpa``: it may be called while the beam is locked, when the
        public ones cannot be set.
        """
        return


class GaussianBeam(_BaseBeam):
    """
    Implement a Gaussian beam model.

    Parameters
    ----------
    bmaj : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Beam major axis (FWHM) angular size.

    bmin : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Beam minor axis (FWHM) angular size. Defaults to major axis size if omitted.

    bpa : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Beam position angle (East of North).

    truncate : float
        Number of FWHM at which to truncate the beam image.
    """

    truncate: float

    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        bmaj: U.Quantity[U.arcsec] = 15.0 * U.arcsec,
        bmin: U.Quantity[U.arcsec] | None = None,
        bpa: U.Quantity[U.deg] = 0.0 * U.deg,
        truncate: float = 4.0,
    ) -> None:
        self.truncate = truncate
        super().__init__(bmaj=bmaj, bmin=bmin, bpa=bpa)
        return

    def f_kernel(
        self,
    ) -> Callable[[float | np.ndarray, float | np.ndarray], U.Quantity]:
        """
        Return a function defining the beam amplitude as a function of position.

        The model implemented is a 2D Gaussian with FWHM's specified by ``bmaj``
        and ``bmin`` and orientation by ``bpa``.

        Returns
        -------
        callable
            Accepts 2 arguments (both of :class:`~numpy.ndarray` type) and return an
            :class:`~numpy.ndarray` of corresponding size.
        """

        @U.quantity_input
        def fwhm_to_sigma(fwhm: U.Quantity[U.deg]) -> U.Quantity[U.deg]:
            """
            Convert full-width at half-maximum to Gaussian sigma.

            Parameters
            ----------
            fwhm : ~astropy.units.Quantity
                Full-width at half-maximum.
            """
            return fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        sigmamaj = fwhm_to_sigma(self.bmaj)  # arcsec
        sigmamin = fwhm_to_sigma(self.bmin)  # arcsec

        a = np.power(np.cos(self.bpa), 2) / (2.0 * np.power(sigmamin, 2)) + np.power(
            np.sin(self.bpa), 2
        ) / (2.0 * np.power(sigmamaj, 2))
        # signs set for CCW rotation (PA)
        b = -np.sin(2.0 * self.bpa) / (4 * np.power(sigmamin, 2)) + np.sin(
            2.0 * self.bpa
        ) / (4 * np.power(sigmamaj, 2))
        c = np.power(np.sin(self.bpa), 2) / (2.0 * np.power(sigmamin, 2)) + np.power(
            np.cos(self.bpa), 2
        ) / (2.0 * np.power(sigmamaj, 2))
        A = np.power(2.0 * np.pi * sigmamin * sigmamaj, -1)  # arcsec^-2

        return lambda x, y: (
            A * np.exp(-a * np.power(x, 2) - 2.0 * b * x * y - c * np.power(y, 2))
        )

    def kernel_size_px(self) -> tuple[int, int]:
        """
        Return a 2-tuple specifying the half-size of the beam image to be initialized.

        Size measured in pixels.

        Returns
        -------
        tuple
            2-tuple, each element an integer, specifying the kernel size (x, y) in pixels.
        """
        size = np.ceil(
            (self.bmaj * self.truncate).to_value(
                U.pix, U.pixel_scale(self.px_size / U.pix)
            )
            + 1
        )

        return size, size

    def init_beam_header(self) -> None:
        """Do nothing - beam header initialized in __init__ for this class."""
        pass  # pragma: no cover
