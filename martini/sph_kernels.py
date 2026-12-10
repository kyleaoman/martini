"""Provides classes representing SPH kernels to smooth particles onto the pixel grid."""

from abc import ABCMeta, abstractmethod
from collections.abc import Callable
import functools
import math
from types import EllipsisType
from typing import TYPE_CHECKING
import numpy as np
import astropy.units as U
from scipy.special import erf
from scipy.optimize import fsolve
from martini.sources import SPHSource
from martini.datacube import DataCube
from martini._util import NUMBA_AVAILABLE
from martini._logging import _ProgressLogger
from martini._recording import _Recorded, _recorded_init
from martini._locking import _ParticleCarrier, _ParticleField

if NUMBA_AVAILABLE:
    from numba import njit


def find_fwhm(f: Callable[[np.ndarray], np.ndarray]) -> float:
    """
    Solve for the FWHM of the input function.

    Intended for SPH kernels and therefore assumes maximum occurs at :math:`f(0)` and
    symmetry around :math:`f(0)`.

    Parameters
    ----------
    f : callable
        Function for which to find the FWHM.

    Returns
    -------
    float
        FWHM of the input function.
    """

    def shifted_kernel(q: np.ndarray) -> np.ndarray:
        """
        Shift the kernel funciton by half its maximum.

        Parameters
        ----------
        q : ~numpy.ndarray
            The locations to evaluate the shifted kernel.

        Returns
        -------
        ~numpy.ndarray
            The shifted kernel function evaluations.
        """
        return f(q) - f(np.zeros(1)) / 2

    return 2 * fsolve(shifted_kernel, 0.5)[0]


def _wendland_c6_indef(
    R: np.ndarray | float, z: np.ndarray | float
) -> np.ndarray | float:
    """
    Evaluate the indefinite integral used in the WendlandC6 kernel integral.

    Used by both the vectorized (numpy) kernel integral and the scalar (numba) kernel
    integral.

    Parameters
    ----------
    R : ~numpy.ndarray or float
        Dimensionless cylindrical radii.

    z : ~numpy.ndarray or float
        Dimensionless vertical coordinates.

    Returns
    -------
    ~numpy.ndarray or float
        Result of the expression.
    """
    return (
        -231 * np.power(R, 10) * z
        - 385 * np.power(R, 8) * np.power(z, 3)
        - 1155 * np.power(R, 8) * z
        - 462 * np.power(R, 6) * np.power(z, 5)
        - 1540 * np.power(R, 6) * np.power(z, 3)
        - 462 * np.power(R, 6) * z
        - 330 * np.power(R, 4) * np.power(z, 7)
        - 1386 * np.power(R, 4) * np.power(z, 5)
        - 462 * np.power(R, 4) * np.power(z, 3)
        + 66 * np.power(R, 4) * z
        - (128 + 1 / 3) * np.power(R, 2) * np.power(z, 9)
        - 660 * np.power(R, 2) * np.power(z, 7)
        - 277.2 * np.power(R, 2) * np.power(z, 5)
        + 44 * np.power(R, 2) * np.power(z, 3)
        + 8 / 3 * np.power(z, 11) * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + (16 + 4 / 15)
        * np.power(R, 2)
        * np.power(z, 9)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 70.4 * np.power(z, 9) * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 360.8
        * np.power(R, 2)
        * np.power(z, 7)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 132 * np.power(z, 7) * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 550
        * np.power(R, 2)
        * np.power(z, 5)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        - 11 * np.power(R, 2) * z
        + 7.21875
        * np.power(R, 12)
        * (np.log(np.sqrt(np.power(R, 2) + np.power(z, 2)) + z))
        + 24.7813 * np.power(R, 10) * z * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 173.25
        * np.power(R, 10)
        * (np.log(np.sqrt(np.power(R, 2) + np.power(z, 2)) + z))
        + 530.75 * np.power(R, 8) * z * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 288.75
        * np.power(R, 8)
        * (np.log(np.sqrt(np.power(R, 2) + np.power(z, 2)) + z))
        + 47.4792
        * np.power(R, 8)
        * np.power(z, 3)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 767.25 * np.power(R, 6) * z * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 58.0167
        * np.power(R, 6)
        * np.power(z, 5)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 819.5
        * np.power(R, 6)
        * np.power(z, 3)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 41.7
        * np.power(R, 4)
        * np.power(z, 7)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 752.4
        * np.power(R, 4)
        * np.power(z, 5)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        + 896.5
        * np.power(R, 4)
        * np.power(z, 3)
        * (np.sqrt(np.power(R, 2) + np.power(z, 2)))
        - 21 * np.power(z, 11)
        - (128 + 1 / 3) * np.power(z, 9)
        - 66 * np.power(z, 7)
        + 13.2 * np.power(z, 5)
        - 11 / 3 * np.power(z, 3)
        + z
    )


def _quartic_spline_ia(
    R: np.ndarray | float, z: np.ndarray | float, A: np.ndarray | float
) -> np.ndarray | float:
    """
    Evaluate the expression used in the quartic spline kernel integral.

    Used by both the vectorized (numpy) kernel integral and the scalar (numba) kernel
    integral.

    Parameters
    ----------
    R : ~numpy.ndarray or float
        Dimensionless cylindrical radii.

    z : ~numpy.ndarray or float
        Dimensionless vertical coordinates.

    A : ~numpy.ndarray or float
        Dimensionless amplitudes.

    Returns
    -------
    ~numpy.ndarray or float
        Result of the expression.
    """
    q = np.sqrt(np.power(z, 2) + np.power(R, 2))
    R2 = np.power(R, 2)
    return (
        np.power(A, 4) * z
        - 2 * np.power(A, 3) * z * q
        + 2 * np.power(A, 2) * z * (3 * R2 + np.power(z, 2))
        - A * R2 * (4 * np.power(A, 2) + 3 * R2) * np.arcsinh(z / R) / 2
        - A * z * q * (5 * R2 + 2 * np.power(z, 2)) / 2
        + R2 * R2 * z
        + 2 * R2 * np.power(z, 3) / 3
        + np.power(z, 5) / 5
    )


if TYPE_CHECKING or not NUMBA_AVAILABLE:
    _wendland_c6_indef_compiled = _wendland_c6_indef  # pragma: no cover
    _quartic_spline_ia_compiled = _quartic_spline_ia  # pragma: no cover
else:
    _wendland_c6_indef_compiled = njit(cache=True, inline="always")(_wendland_c6_indef)
    _quartic_spline_ia_compiled = njit(cache=True, inline="always")(_quartic_spline_ia)

ScalarKernelIntegral = Callable[[float, float, float, float, float], float]
ScalarKernel = Callable[[float, float, float, float, float, float, float], float]


@functools.cache
def _compile_scalar_integral(integral: ScalarKernelIntegral) -> ScalarKernelIntegral:
    """
    Compile a scalar kernel integral (once) for use in compiled code.

    All scalar kernel integrals share one signature, so that compiled code can choose
    between them at run time (as numba "first-class functions").

    Parameters
    ----------
    integral : ~collections.abc.Callable
        A ``_scalar_kernel_integral`` static method of a kernel class.

    Returns
    -------
    ~collections.abc.Callable
        The compiled function (the input function if :mod:`numba` is unavailable).
    """
    if not NUMBA_AVAILABLE:  # pragma: no cover
        return integral
    return njit("float64(float64, float64, float64, float64, float64)", cache=True)(
        integral
    )


@functools.cache
def _compile_scalar_kernel(kernel: ScalarKernel) -> ScalarKernel:
    """
    Compile a scalar (spherical) kernel evaluation for use in compiled code.

    All scalar kernel evaluations share one signature, so that compiled code can choose
    between them at run time (as numba "first-class functions").

    Parameters
    ----------
    kernel : ~collections.abc.Callable
        A ``_scalar_kernel`` static method of a kernel class.

    Returns
    -------
    ~collections.abc.Callable
        The compiled function (the input function if :mod:`numba` is unavailable).
    """
    if not NUMBA_AVAILABLE:  # pragma: no cover
        return kernel
    return njit(
        "float64(float64, float64, float64, float64, float64, float64, float64)",
        cache=True,
    )(kernel)


class _BaseSPHKernel(_Recorded, _ParticleCarrier):
    """
    Abstract base class for classes implementing SPH kernels to inherit from.

    Classes inheriting from :class:`~martini.sph_kernels._BaseSPHKernel` must implement
    three methods: :meth:`~martini.sph_kernels._BaseSPHKernel.kernel`,
    :meth:`martini.sph_kernels._BaseSPHKernel._kernel_integral` and
    :meth:`~martini.sph_kernels._BaseSPHKernel_validate`.

    :meth:`~martini.sph_kernels._BaseSPHKernel.kernel` should define the kernel function,
    normalized such that its volume integral is ``1``.

    :meth:`~martini.sph_kernels._BaseSPHKernel._kernel_integral` should define the
    integral of the kernel over a pixel given the distance between the pixel centre and
    the particle centre, and the smoothing length (both in units of pixels). The integral
    should be normalized so that evaluated over the entire kernel it is equal to ``1``.

    :meth:`~martini.sph_kernels._BaseSPHKernel._validate` should check whether any
    approximations converge to sufficient accuracy (for instance, depending on the
    ratio of the pixel size and smoothing length), and raise an error if not. It should
    return a boolean array with ``True`` for particles which pass validation, and
    ``False`` otherwise.

    Optionally (for speed and memory efficiency when :mod:`numba` is available), classes
    can also provide two static methods ``_scalar_kernel(dx, dy, dz, size, h, p0, p1)``
    and ``_scalar_kernel_integral(dx, dy, h, p0, p1)``. The first should evaluate the
    same kernel as :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel` for a single
    particle and grid cell (offsets ``dx``, ``dy``, ``dz`` from the cell centre to the
    particle, cell side length ``size`` and smoothing length ``h``, rescaled as in
    :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`, all in the same units, kernel
    parameters ``p0``, ``p1`` from ``_numba_params``). The second should evaluate the same
    integral as :meth:`~martini.sph_kernels._BaseSPHKernel._kernel_integral` for a single
    particle-pixel pair (offsets ``dx``, ``dy`` and smoothing length ``h`` in pixels,
    kernel parameters ``p0``, ``p1`` from ``_numba_params``). Both must be compilable
    by :mod:`numba`. They are used to evaluate kernel weights on the fly while inserting
    a source; the kernels in this module provide examples. The kernel or its integral are
    evaluated at or through the pixel or cell centre, except for the
    :class:`~martini.sph_kernels.DiracDeltaKernel` that deposits the contribution from the
    particle entirely in the pixel or cell containing it.

    A kernel used by a :mod:`martini` object (for example
    :class:`~martini.martini.Martini`) is locked while that object uses it: its
    parameters cannot be changed. The smoothing lengths and ranges of the particles are
    derived for that object, follow the pruning of the particles of the source, and are
    discarded when the kernel is released.
    """

    __metaclass__ = ABCMeta
    _lock_message_name = "SPH kernel"
    # public attributes that define the kernel or the kernel of each particle:
    _protected_attributes = frozenset(
        (
            "sm_lengths",
            "sm_ranges",
            "size_in_fwhm",
            "_rescale",
            "kernel_indices",
            "kernels",
            "truncate",
            "norm",
            "min_valid_size",
        )
    )
    # smoothing lengths and ranges of the particles, derived for a source and datacube:
    _derived_fields: tuple[str, ...] = ("_sm_lengths", "_sm_ranges")
    sm_lengths = _ParticleField["U.Quantity[U.pix]"]()
    sm_ranges = _ParticleField["U.Quantity[U.pix]"]()
    _sm_lengths: U.Quantity[U.pix] | None = None
    _sm_ranges: U.Quantity[U.pix] | None = None
    size_in_fwhm: float | list[float] | np.ndarray | None
    _rescale: float | np.ndarray
    _scalar_kernel_integral: ScalarKernelIntegral | None = None
    _scalar_kernel: ScalarKernel | None = None
    # Progress logger, set by martini.Martini so that messages nest with its own:
    _logger: _ProgressLogger | None = None

    @_recorded_init
    def __init__(self) -> None:
        self._rescale = 1.0
        return

    @property
    def _n_total(self) -> int:
        """
        Number of particles with stored smoothing lengths, including any pruned.

        Returns
        -------
        int
            The number of particles (``0`` if the smoothing lengths are not initialized).
        """
        return 0 if self._sm_lengths is None else int(self._sm_lengths.size)

    @property
    def _kernel_function_class(self) -> type["_BaseSPHKernel"]:
        """
        The class of the kernel that defines the kernel function.

        Used to check whether two kernels evaluate the same kernel function, e.g. to
        compare a kernel with the kernel preferred by a source.

        Returns
        -------
        type
            The class of this kernel.
        """
        return type(self)

    def _numba_params(self) -> tuple[float, float]:
        """
        Provide parameters for the compiled scalar kernel integral.

        Returns
        -------
        tuple
            Two kernel-specific parameters (unused entries are ``0.0``).
        """
        return (0.0, 0.0)

    def _numba_kernel_arrays(
        self,
    ) -> (
        tuple[np.ndarray, tuple[ScalarKernelIntegral, ...], np.ndarray, np.ndarray]
        | None
    ):
        """
        Describe the kernel of each particle for compiled evaluation.

        Returns
        -------
        tuple or None
            ``None`` if no compiled implementation is available. Otherwise a tuple of
            the index into the kernel table for each particle, the table of compiled
            kernel integrals, the table of kernel parameters (one row per table entry),
            and the rescaled smoothing length of each particle in pixels.
        """
        if self._scalar_kernel_integral is None:
            return None
        h = np.asarray(
            self.sm_lengths.to_value(U.pix) * np.asarray(self._rescale),
            dtype=np.float64,
        )
        return (
            np.zeros(h.size, dtype=np.int32),
            (_compile_scalar_integral(self._scalar_kernel_integral),),
            np.array([self._numba_params()], dtype=np.float64),
            h,
        )

    def _numba_spherical_kernel_arrays(
        self,
    ) -> tuple[np.ndarray, tuple[ScalarKernel, ...], np.ndarray, np.ndarray] | None:
        """
        Describe the (spherical) kernel of each particle for compiled evaluation.

        Returns
        -------
        tuple or None
            ``None`` if no compiled implementation is available. Otherwise a tuple of
            the index into the kernel table for each particle, the table of compiled
            kernel evaluations, the table of kernel parameters (one row per table entry),
            and the rescaled smoothing length of each particle in pixels.
        """
        if self._scalar_kernel is None:
            return None
        h = np.asarray(
            self.sm_lengths.to_value(U.pix) * np.asarray(self._rescale),
            dtype=np.float64,
        )
        return (
            np.zeros(h.size, dtype=np.int32),
            (_compile_scalar_kernel(self._scalar_kernel),),
            np.array([self._numba_params()], dtype=np.float64),
            h,
        )

    @U.quantity_input
    def _px_weight(
        self, dij: U.Quantity[U.pix], mask: np.ndarray | EllipsisType = ...
    ) -> U.Quantity[U.pix**-2]:
        """
        Calculate kernel integral using scaled smoothing lengths.

        This is the method that should be called by other modules in
        :mod:`martini`, rather than
        :meth:`~martini.sph_kernels._BaseSPHKernel._kernel_integral`.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.

        mask : ~numpy.ndarray or Ellipsis, optional
            Boolean mask to apply to any maskable attributes.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels^-2.
            Integral of smoothing kernel over pixel, per unit pixel area.
        """
        if mask is not Ellipsis:
            rescale = (
                self._rescale.astype(dij.dtype)[mask]
                if not isinstance(self._rescale, float)
                else np.array(self._rescale, dtype=dij.dtype)
            )
            rescaled_h = self.sm_lengths.astype(dij.dtype)[mask] * rescale
        else:
            rescaled_h = self.sm_lengths.astype(dij.dtype) * np.array(
                self._rescale, dtype=dij.dtype
            )
        return self._kernel_integral(dij, rescaled_h, mask=mask)

    def _confirm_validation(
        self, noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Verify kernel accuracy using scaled smoothing lengths.

        This is the method that should be called by other modules in
        :mod:`martini`, rather than :meth:`~martini.sph_kernels._BaseSPHKernel._validate`.

        Parameters
        ----------
        noraise : bool
            If ``True``, don't raise error if validation fails.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        return self._validate(self.sm_lengths, noraise=noraise, quiet=quiet)

    @U.quantity_input
    def _validate_error(
        self,
        msg: str,
        sm_lengths: U.Quantity[U.pix],
        valid: np.ndarray,
        noraise: bool = False,
        quiet: bool = False,
    ) -> None:
        """
        Handle kernel validation errors.

        Parameters
        ----------
        msg : str
            Error message.

        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths in pixel units.

        valid : ~numpy.ndarray
            Boolean array specifying which particles fail validation.

        noraise : bool
            If ``True``, don't raise error if validation fails.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        if not quiet:
            logger = self._logger if self._logger is not None else _ProgressLogger()
            logger.message(f"{self.__class__.__name__} validation:")
            logger.message(
                f"Median smoothing length: {np.median(sm_lengths)}",
                f"Minimum smoothing length: {np.min(sm_lengths)}",
                f"Maximum smoothing length: {np.max(sm_lengths)}",
                f"Smoothing length histogram (np.histogram): {np.histogram(sm_lengths)}",
                f"{np.sum(np.logical_not(valid))} / {sm_lengths.size} smoothing lengths"
                " fail validation.",
                extra_indent=1,
            )
        if not noraise:
            raise RuntimeError(msg)
        return

    def eval_kernel(
        self, r: np.ndarray | U.Quantity[U.arcsec], h: np.ndarray | U.Quantity[U.arcsec]
    ) -> U.Quantity | np.ndarray:
        """
        Evaluate the kernel, handling array casting and rescaling.

        Parameters
        ----------
        r : ~numpy.ndarray or ~astropy.units.Quantity
            Distance parameter, same units (if applicable) as ``h``.
        h : ~numpy.ndarray or ~astropy.units.Quantity
            Smoothing scale parameter (FWHM), same units (if applicable) as ``r``.

        Returns
        -------
        ~numpy.ndarray or ~astropy.units.Quantity
            Kernel value at position(s) ``r``, with units of inverse volume if ``h`` has
            units.
        """
        q = r / h / self._rescale
        if isinstance(q, U.Quantity):
            q = q.to_value(U.dimensionless_unscaled)
        q = np.asarray(q)
        scalar_input = q.ndim == 0
        W = self.kernel(q) / np.power(h * self._rescale, 3)
        if scalar_input:
            return W.item()
        else:
            return W

    def _apply_mask(self, mask: np.ndarray) -> None:
        """
        Apply a mask to maskable attributes.

        Not allowed while the kernel is locked (used by a :mod:`martini` object).

        Parameters
        ----------
        mask : ~numpy.ndarray
            Boolean mask to apply to any maskable attributes.
        """
        self._check_unlocked(action="apply a mask to")
        self._apply_particle_mask(mask)

        return

    def _init_sm_lengths(self, source: SPHSource, datacube: DataCube) -> None:
        """
        Determine kernel sizes in pixel units.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source providing the kernel sizes.

        datacube : martini.datacube.DataCube
            The datacube providing the pixel scale.
        """
        assert source.skycoords is not None, (
            "Initialize source skycoords before initializing smoothing lengths."
        )
        if self._n_active is not None:
            raise RuntimeError("Initialize smoothing lengths before pruning particles.")
        self._sm_lengths = np.arctan(
            source.hsm_g
            / source.skycoords.transform_to(datacube.coordinate_frame).distance
        ).to(U.pix, U.pixel_scale(datacube.px_size / U.pix))

        return

    def _init_sm_ranges(self, *, ndim: int) -> None:
        """
        Determine maximum number of pixels reached by kernel.

        Parameters
        ----------
        ndim : int
            Dimensionality of the grid that the kernel is inserted into: ``2`` for
            kernel line integrals over pixels, or ``3`` for spherical kernels over 3D
            cells. The ranges of a single kernel are the same for both, but adaptive
            kernels differ (see
            :meth:`~martini.sph_kernels._AdaptiveKernel._init_sm_ranges`).
        """
        if ndim not in (2, 3):
            raise ValueError(f"Kernel grid dimensionality must be 2 or 3, got {ndim}.")
        assert self._sm_lengths is not None  # placate mypy
        # store as float: use case for np.inf in GlobalProfile:
        self._sm_ranges = self._sm_lengths * self.size_in_fwhm

        return

    @abstractmethod
    def kernel(self, q: np.ndarray) -> np.ndarray:
        """
        Abstract method; evaluate the kernel.

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        pass  # pragma: no cover

    @abstractmethod
    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Abstract method; calculate the kernel integral over a pixel.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to
            mask, it may use this.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels^-2.
            Integral of smoothing kernel over pixel, per unit pixel area.
        """
        pass  # pragma: no cover

    @abstractmethod
    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Abstract method; check conditions for validity of kernel integral calculation.

        Some approximations may only converge if the ratio of the pixel size
        and the smoothing length is sufficiently large, or sufficiently small.
        This method should check these conditions and raise errors when
        appropriate. The smoothing lengths are provided normalized to the pixel
        size. :class:`~martini.sph_kernels._AdaptiveKernel` needs to force errors
        not to raise, other classes should just define ``**kwargs`` in the signature.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in units of pixels.

        noraise : bool
            If ``True``, suppress exceptions.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        pass  # pragma: no cover


class _WendlandC2Kernel(_BaseSPHKernel):
    r"""
    Implementation of the Wendland C2 kernel integral.

    The Wendland C2 kernel is used in the EAGLE code and derivatives (not in
    Gadget/Gadget2!). The exact integral is usually too slow to be practical;
    the implementation here approximates the kernel amplitude as constant
    across the pixel, which converges to within 1% of the exact integral
    provided the SPH smoothing lengths are at least 1.51 pixels in size.

    The expression:

    .. math::
        W(q) = \begin{cases}
        \frac{21}{2\pi}(1-q)^4(4q+1)
        &{\rm for}\;0 \leq q < 1\\
        0 &{\rm for}\;q \geq 1
        \end{cases}

    defines the WendlandC2 kernel.
    """

    min_valid_size: float = 1.51

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the WendlandC2 kernel.

        Mirrors :meth:`kernel` (including the normalization by the volume, as in
        :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`) for a single particle
        and grid cell, evaluated at the cell centre, for use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell (unused).

        h : float
            Rescaled smoothing length, in the same units as the offsets.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        q = math.sqrt(dx * dx + dy * dy + dz * dz) / h
        if q >= 1:
            return 0.0
        return (1 - q) ** 4 * (4 * q + 1) * (21 / 2 / np.pi) / (h * h * h)

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the WendlandC2 kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        R2 = (dx * dx + dy * dy) / (h * h)
        if R2 == 0:
            retval = 2.0 / 3.0
        elif R2 < 1:
            A = math.sqrt(1 - R2)
            retval = 5 * R2 * R2 * (0.5 * R2 + 3) * math.log(
                (1 + A) / math.sqrt(R2)
            ) + A * (-27.0 / 2.0 * R2 * R2 - 14.0 / 3.0 * R2 + 2.0 / 3.0)
        else:
            return 0.0
        return retval * (21 / 2 / np.pi) / (h * h)

    @_recorded_init
    def __init__(self) -> None:
        super().__init__()
        _unscaled_fwhm = find_fwhm(lambda r: self.eval_kernel(r, 1))
        self.size_in_fwhm = 1 / _unscaled_fwhm
        assert isinstance(self._rescale, float)
        self._rescale /= _unscaled_fwhm

        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The WendlandC2 kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            \frac{21}{2\pi}(1-q)^4(4q+1)
            &{\rm for}\;0 \leq q < 1\\
            0 &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        W = np.where(q < 1, np.power(1 - q, 4) * (4 * q + 1), 0)
        W *= 21 / 2 / np.pi
        return W

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The formula used approximates the kernel amplitude as constant
        across the pixel area and converges to the true value within 1%
        for smoothing lengths >= 1.51 pixels.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Approximate kernel integral over the pixel area.
        """
        dr2 = np.power(dij, 2).sum(axis=0)
        retval = np.zeros(h.shape, dtype=dij.dtype)
        R2 = dr2 / (h * h)
        retval[R2 == 0] = 2.0 / 3.0
        use = np.logical_and(R2 < 1, R2 != 0)
        R2 = R2[use]
        A = np.sqrt(1 - R2)
        retval[use] = 5 * R2 * R2 * (0.5 * R2 + 3) * np.log(
            (1 + A) / np.sqrt(R2)
        ) + A * (-27.0 / 2.0 * R2 * R2 - 14.0 / 3.0 * R2 + 2.0 / 3.0)
        norm = 21 / 2 / np.pi
        return retval * norm / np.power(h, 2)

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths >= self.min_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._WendlandC2Kernel._validate:\n"
                f"SPH smoothing lengths must be >= {self.min_valid_size:f} px in "
                "size for WendlandC2 kernel integral "
                "approximation accuracy within 1%.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care.\n",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )

        return valid


class _WendlandC6Kernel(_BaseSPHKernel):
    r"""
    Implementation of the Wendland C6 kernel integral.

    The Wendland C6 kernel is used in the Magneticum code (not in
    Gadget/Gadget2!). The exact integral is usually too slow to be practical;
    the implementation here approximates the kernel amplitude as constant
    across the pixel, which converges to within 1% of the exact integral
    provided the SPH smoothing lengths are at least 1.29 pixels in size.

    The expression:

    .. math::
        W(q) = \begin{cases}
        \frac{1365}{64 \pi} (1 - q)^8 (1 + 8q + 25q^2 + 32q^3)
        &{\rm for}\;0 \leq q < 1\\
        0 &{\rm for}\;q \geq 1
        \end{cases}

    defines the WendlandC6 kernel.
    """

    min_valid_size: float = 1.29

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the WendlandC6 kernel.

        Mirrors :meth:`kernel` (including the normalization by the volume, as in
        :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`) for a single particle
        and grid cell, evaluated at the cell centre, for use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell (unused).

        h : float
            Rescaled smoothing length, in the same units as the offsets.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        q = math.sqrt(dx * dx + dy * dy + dz * dz) / h
        if q >= 1:
            return 0.0
        return (
            (1 - q) ** 8
            * (1 + 8 * q + 25 * q * q + 32 * q * q * q)
            * (1365 / 64 / np.pi)
            / (h * h * h)
        )

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the WendlandC6 kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        R = math.sqrt(dx * dx + dy * dy) / h
        norm = 1365 / 64 / np.pi
        if R == 0:
            retval = norm * 2 * (4 / 15)
        elif R < 1:
            zmax = math.sqrt(1 - R * R)
            retval = (
                norm
                * 2
                * float(
                    _wendland_c6_indef_compiled(R, zmax)
                    - _wendland_c6_indef_compiled(R, 0.0)
                )
            )
        else:
            return 0.0
        return retval / (h * h)

    @_recorded_init
    def __init__(self) -> None:
        super().__init__()
        _unscaled_fwhm = find_fwhm(lambda r: self.eval_kernel(r, 1))
        self.size_in_fwhm = 1 / _unscaled_fwhm
        self._rescale /= _unscaled_fwhm
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The WendlandC6 kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            \frac{1365}{64 \pi} (1 - q)^8 (1 + 8q + 25q^2 + 32q^3)
            &{\rm for}\;0 \leq q < 1\\
            0 &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        W = np.where(
            q < 1,
            np.power(1 - q, 8)
            * (1 + 8 * q + 25 * np.power(q, 2) + 32 * np.power(q, 3)),
            0,
        )
        W *= 1365 / 64 / np.pi
        return W

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The formula used approximates the kernel amplitude as constant
        across the pixel area and converges to the true value within 1%
        for smoothing lengths >= 1.29 pixels.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Approximate kernel integral over the pixel area.
        """
        dr2 = np.power(dij, 2).sum(axis=0)
        retval = np.zeros(h.shape, dtype=dij.dtype)
        R = np.sqrt(dr2) / h
        use = np.logical_and(R < 1, R != 0)
        norm = 1365 / 64 / np.pi
        zmax = np.sqrt(1 - np.power(R[use], 2))
        retval[use] = (
            norm
            * 2
            * (_wendland_c6_indef(R[use], zmax) - _wendland_c6_indef(R[use], 0.0))
        )
        retval[R == 0] = norm * 2 * (4 / 15)
        retval = retval / np.power(h, 2)
        return retval

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths >= self.min_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._WendlandC6Kernel._validate:\n"
                f"SPH smoothing lengths must be >= {self.min_valid_size:f} px in "
                "size for WendlandC6 kernel integral "
                "approximation accuracy within 1%.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care.",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )
        return valid


class _CubicSplineKernel(_BaseSPHKernel):
    r"""
    Implementation of the cubic spline (M4) kernel integral.

    The cubic spline is the 'classic' SPH kernel. The exact integral is usually
    too slow to be practical; the implementation here approximates the kernel
    amplitude as constant across the pixel, which converges to within 1% of
    the exact integral provided the SPH smoothing lengths are at least 1.16
    pixels in size.

    The expression:

    .. math ::
        W(q) = \frac{8}{\pi}\begin{cases}
        (1 - 6q^2(1 - q))
        &{\rm for}\;0 \leq q < \frac{1}{2}\\
        2(1 - q)^3
        &{\rm for}\;\frac{1}{2} \leq q < 1\\
        0
        &{\rm for}\;q \geq 1
        \end{cases}

    defines the cubic spline kernel.
    """

    min_valid_size: float = 1.16

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the cubic spline kernel.

        Mirrors :meth:`kernel` (including the normalization by the volume, as in
        :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`) for a single particle
        and grid cell, evaluated at the cell centre, for use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell (unused).

        h : float
            Rescaled smoothing length, in the same units as the offsets.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        q = math.sqrt(dx * dx + dy * dy + dz * dz) / h
        if q < 0.5:
            W = 1 - 6 * q * q + 6 * q * q * q
        elif q <= 1:
            W = 2 * (1 - q) ** 3
        else:
            return 0.0
        return W * (8 / np.pi) / (h * h * h)

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the cubic spline kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        R2 = 4 * (dx * dx + dy * dy) / (h * h)
        if R2 == 0:
            retval = 11.0 / 16.0 + 0.25 * 0.25
        elif R2 <= 1:
            A = math.sqrt(1 - R2)
            B = math.sqrt(4 - R2)
            I1 = (
                A
                - 0.5 * A**3
                - 1.5 * R2 * A
                + 3.0 / 32.0 * A * (3 * R2 + 2)
                + 9.0 / 32.0 * R2 * R2 * (math.log(1 + A) - math.log(math.sqrt(R2)))
            )
            I3 = (
                -B * (3 * R2 + 56) / 4.0
                + A * (4 * R2 + 50) / 8.0
                - 3.0 / 8.0 * R2 * (R2 + 16) * math.log((2 + B) / (1 + A))
                + 2 * (3 * R2 + 4) * (B - A)
                + 2 * (B**3 - A**3)
            )
            retval = I1 + 0.25 * I3
        elif R2 <= 4:
            B = math.sqrt(4 - R2)
            I2 = (
                -B * (3 * R2 + 56) / 4.0
                - 3.0 / 8.0 * R2 * (R2 + 16) * math.log((2 + B) / math.sqrt(R2))
                + 2 * (3 * R2 + 4) * B
                + 2 * B**3
            )
            retval = 0.25 * I2
        else:
            return 0.0
        # 1.597 is normalization s.t. kernel integral = 1 for particle mass = 1
        # rescaling from interval [0, 2) to [0, 1) requires mult. by 4
        return retval / 1.59689476201133 / (h * h) * 4

    @_recorded_init
    def __init__(self) -> None:
        super().__init__()
        _unscaled_fwhm = find_fwhm(lambda r: self.eval_kernel(r, 1))
        self.size_in_fwhm = 1 / _unscaled_fwhm
        self._rescale /= _unscaled_fwhm
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The cubic spline kernel is here defined as:

        .. math ::
            W(q) = \frac{8}{\pi}\begin{cases}
            (1 - 6q^2(1 - q))
            &{\rm for}\;0 \leq q < \frac{1}{2}\\
            2(1 - q)^3
            &{\rm for}\;\frac{1}{2} \leq q < 1\\
            0
            &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        W = np.where(
            q < 0.5, 1 - 6 * np.power(q, 2) + 6 * np.power(q, 3), 2 * np.power(1 - q, 3)
        )
        W[q > 1] = 0
        W *= 8 / np.pi
        return W

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The formula used approximates the kernel amplitude as constant across
        the pixel area and converges to the true value within 1% for smoothing
        lengths >= 1.16 pixels.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels
            Particle smoothing lengths, in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Approximate kernel integral over the pixel area.
        """
        dij *= 2  # changes interval from [0, 2) to [0, 1)
        dr2 = np.power(dij, 2).sum(axis=0)
        retval = np.zeros(h.shape, dtype=dij.dtype)
        R2 = dr2 / (h * h)
        retval[R2 == 0] = 11.0 / 16.0 + 0.25 * 0.25
        case1 = np.logical_and(R2 > 0, R2 <= 1)
        case2 = np.logical_and(R2 > 1, R2 <= 4)

        R2_1 = R2[case1]
        R2_2 = R2[case2]
        A_1 = np.sqrt(1 - R2_1)
        B_1 = np.sqrt(4 - R2_1)
        B_2 = np.sqrt(4 - R2_2)
        I1 = (
            A_1
            - 0.5 * np.power(A_1, 3)
            - 1.5 * R2_1 * A_1
            + 3.0 / 32.0 * A_1 * (3 * R2_1 + 2)
            + 9.0 / 32.0 * R2_1 * R2_1 * (np.log(1 + A_1) - np.log(np.sqrt(R2_1)))
        )
        I2 = (
            -B_2 * (3 * R2_2 + 56) / 4.0
            - 3.0 / 8.0 * R2_2 * (R2_2 + 16) * np.log((2 + B_2) / np.sqrt(R2_2))
            + 2 * (3 * R2_2 + 4) * B_2
            + 2 * np.power(B_2, 3)
        )
        I3 = (
            -B_1 * (3 * R2_1 + 56) / 4.0
            + A_1 * (4 * R2_1 + 50) / 8.0
            - 3.0 / 8.0 * R2_1 * (R2_1 + 16) * np.log((2 + B_1) / (1 + A_1))
            + 2 * (3 * R2_1 + 4) * (B_1 - A_1)
            + 2 * (np.power(B_1, 3) - np.power(A_1, 3))
        )
        retval[case1] = I1 + 0.25 * I3
        retval[case2] = 0.25 * I2
        # 1.597 is normalization s.t. kernel integral = 1 for particle mass = 1
        # rescaling from interval [0, 2) to [0, 1) requires mult. by 4
        return retval / 1.59689476201133 / np.power(h, 2) * 4

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths >= self.min_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._CubicSplineKernel._validate:\n"
                f"SPH smoothing lengths must be >= {self.min_valid_size:f} px in "
                "size for CubicSplineKernel kernel integral "
                "approximation accuracy within 1%.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care.",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )
        return valid


class _GaussianKernel(_BaseSPHKernel):
    r"""
    Implementation of a (truncated) Gaussian kernel integral.

    Calculates the kernel integral over a pixel. The 3 integrals (along dx,
    dy, dz) are evaluated exactly, however the truncation is implemented
    approximately, erring on the side of integrating slightly further than
    the truncation radius.

    The Gaussian kernel is here defined as:

    .. math::
        W(q) = \begin{cases}
        (\sqrt{2\pi}\sigma)^{-3}
        \exp\left(-\frac{1}{2}\left(\frac{q}{\sigma}\right)^2\right)
        &{\rm for}\;0 \leq q < t\\
        0 &{\rm for}\;q > t
        \end{cases}

    with :math:`\sigma=(2\sqrt{2\log(2)})^{-1}`, s.t. FWHM = 1, and
    :math:`t` being the truncation radius.

    Parameters
    ----------
    truncate : float, optional
        Number of standard deviations at which to truncate kernel.
        Truncation radii <2 would lead to large errors and are not permitted.
    """

    no6sigwarn: bool
    truncate: float
    lims: tuple[int, int]
    norm: float

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the Gaussian kernel.

        Mirrors :meth:`kernel` (including the normalization by the volume, as in
        :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`) for a single particle
        and grid cell, evaluated at the cell centre, for use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell (unused).

        h : float
            Rescaled smoothing length, in the same units as the offsets.

        p0 : float
            Truncation radius in standard deviations.

        p1 : float
            Normalization of the truncated kernel.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        sig = 1 / (2 * math.sqrt(2 * math.log(2)))  # s.t. FWHM = 1
        q = math.sqrt(dx * dx + dy * dy + dz * dz) / h
        if q >= p0 * sig:
            return 0.0
        return (
            math.exp(-((q / sig) ** 2) / 2)
            / (sig * math.sqrt(2 * np.pi)) ** 3
            / p1
            / (h * h * h)
        )

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the truncated Gaussian kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Truncation radius in standard deviations.

        p1 : float
            Normalization of the truncated kernel.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        truncate, norm = p0, p1
        sig = 1 / (2 * math.sqrt(2 * math.log(2)))  # s.t. FWHM = 1
        dr = math.sqrt(dx * dx + dy * dy)
        if (dr - math.sqrt(0.5)) / h / sig > truncate:
            return 0.0
        q = dr / h / sig
        zmax = math.sqrt(truncate * truncate - q * q) if truncate > q else 0.0
        s = math.sqrt(2.0) * sig * h
        retval = (
            0.25
            * math.erf(zmax / math.sqrt(2.0))
            * (math.erf((dx + 0.5) / s) - math.erf((dx - 0.5) / s))
            * (math.erf((dy + 0.5) / s) - math.erf((dy - 0.5) / s))
        )
        return retval / norm

    @_recorded_init
    def __init__(self, truncate: float = 3.0) -> None:
        self.truncate = truncate
        if self.truncate < 2:
            raise RuntimeError(
                "GaussianKernel with truncation <2sigma will "
                "cause large errors in total mass."
            )
        elif (self.truncate >= 2) and (self.truncate < 3):
            self.min_valid_size = 3.7
        elif (self.truncate >= 3) and (self.truncate < 4):
            self.min_valid_size = 2.3357
        elif (self.truncate >= 4) and (self.truncate < 5):
            self.min_valid_size = 1.1288
        elif (self.truncate >= 5) and (self.truncate < 6):
            self.min_valid_size = 0.45
        elif self.truncate >= 6:
            self.min_valid_size = 0.336

        self.norm = erf(self.truncate / np.sqrt(2)) - 2 * self.truncate / np.sqrt(
            2 * np.pi
        ) * np.exp(-np.power(self.truncate, 2) / 2)
        super().__init__()
        self.size_in_fwhm = self.truncate / (2 * np.sqrt(2 * np.log(2)))
        return

    def _numba_params(self) -> tuple[float, float]:
        """
        Provide parameters for the compiled scalar kernel integral.

        Returns
        -------
        tuple
            The truncation radius (in standard deviations) and normalization.
        """
        return (float(self.truncate), float(self.norm))

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The Gaussian kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            (\sqrt{2\pi}\sigma)^{-3}
            \exp\left(-\frac{1}{2}\left(\frac{q}{\sigma}\right)^2\right)
            &{\rm for}\;0 \leq q < t\\
            0 &{\rm for}\;q > t
            \end{cases}

        with :math:`\sigma=(2\sqrt{2\log(2)})^{-1}`, s.t. FWHM = 1, and
        :math:`t` being the truncation radius.

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        sig = 1 / (2 * np.sqrt(2 * np.log(2)))  # s.t. FWHM = 1
        return (
            np.where(
                q < self.truncate * sig,
                np.power(sig * np.sqrt(2 * np.pi), -3)
                * np.exp(-np.power(q / sig, 2) / 2),
                0,
            )
            / self.norm
        )

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The 3 integrals (along :math:`dx`, :math:`dy`, :math:`dz`) are evaluated exactly,
        however the truncation is implemented approximately, erring on the side of
        integrating slightly further than the truncation radius.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Kernel integral over the pixel area.
        """
        sig = np.array(
            1 / (2 * np.sqrt(2 * np.log(2))), dtype=dij.dtype
        )  # s.t. FWHM = 1
        dr = np.sqrt(np.power(dij, 2).sum(axis=0))
        with np.errstate(invalid="ignore"):
            zmax = np.sqrt(
                np.power(self.truncate, 2).astype(dij.dtype) - np.power(dr / h / sig, 2)
            )
        zmax = np.where(
            self.truncate > dr / h / sig, zmax, np.array(0, dtype=dij.dtype)
        )
        half_px = U.Quantity(np.array(0.5, dtype=dij.dtype), U.pix, copy=False)
        sqrt2 = np.sqrt(np.array(2, dtype=dij.dtype))
        x0 = (dij[0] - half_px) / h / sqrt2 / sig
        x1 = (dij[0] + half_px) / h / sqrt2 / sig
        y0 = (dij[1] - half_px) / h / sqrt2 / sig
        y1 = (dij[1] + half_px) / h / sqrt2 / sig

        retval = 0.25 * erf(zmax / sqrt2) * (erf(x1) - erf(x0)) * (erf(y1) - erf(y0))

        # explicit truncation not required as only pixels inside
        # truncation radius should be passed, next line useful for
        # testing, however
        retval[(dr - np.sqrt(0.5) * U.pix) / h / sig > self.truncate] = 0

        retval /= self.norm
        return retval * h.unit**-2

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths >= self.min_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._GaussianKernel._validate:\n"
                f"SPH smoothing lengths must be >= {self.min_valid_size:f} px in "
                "size for GaussianKernel kernel integral "
                "approximation accuracy within 1%.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care. Note that the minimum size depends on the kernel truncation.",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )
        return valid


class DiracDeltaKernel(_BaseSPHKernel):
    r"""
    Implementation of a Dirac-delta kernel integral.

    The Dirac-delta kernel is here defined as:

    .. math::
        W(q) = \begin{cases}
        \infty &{\rm for}\;q = 0\\
        0 &{\rm for}\;q > 0
        \end{cases}

    Parameters
    ----------
    size_in_fwhm : float
        In principle the width of a Dirac-delta kernel is 0, but this would
        lead to no particles contributing to any pixels. Ideally this would
        be set to approximately the size of the pixel, but setting it to
        the smoothing length (1.0) is acceptable given the validation condition.
    """

    max_valid_size: float = 0.5

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the Dirac-delta kernel.

        All of the mass of the particle is deposited in the grid cell containing it,
        so the kernel is ``1 / size**3`` in that cell and zero elsewhere, unlike
        :meth:`kernel` (which can't be sampled on a grid). For use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell.

        h : float
            Unused.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        # Cells are half-open intervals so that a particle exactly on a cell boundary is
        # assigned to exactly one cell.
        half = size / 2
        if -half <= dx < half and -half <= dy < half and -half <= dz < half:
            return 1.0 / (size * size * size)
        return 0.0

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the Dirac-delta kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        # Pixels are half-open intervals so that a particle exactly on a pixel boundary
        # is assigned to exactly one pixel.
        return 1.0 if (-0.5 <= dx < 0.5 and -0.5 <= dy < 0.5) else 0.0

    @_recorded_init
    def __init__(self, size_in_fwhm: float = 1.0) -> None:
        super().__init__()
        self.size_in_fwhm = size_in_fwhm
        self._rescale = 1.0  # need this to be present
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The Dirac-delta kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            \infty &{\rm for}\;q = 0\\
            0 &{\rm for}\;q > 0
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return np.where(q, 0, np.inf)

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The particles are approximated as point-like, ignoring any finite-sized
        kernel. This is a reasonable approximation provided the smoothing
        length is < 0.5 pixel in size, ideally << 1 pixel in size.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in pixels.
        mask : ~numpy.ndarray or slice, optional
            Boolean mask to apply to any maskable attributes.

        Returns
        -------
        ~numpy.ndarray
            Kernel integral over the pixel area.
        """
        # Pixels are half-open intervals so that a particle exactly on a pixel boundary
        # is assigned to exactly one pixel.
        return U.Quantity(
            np.where(
                np.logical_and(dij >= -0.5 * U.pix, dij < 0.5 * U.pix).all(axis=0),
                np.array(1, dtype=dij.dtype),
                np.array(0, dij.dtype),
            ),
            U.pix**-2,
            copy=False,
        )

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        The Dirac-delta model approaches the exact integral when the smoothing
        length is << 1 pixel in size; at a minimum the smoothing length should
        be less than half the pixel size.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths <= self.max_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels.DiracDeltaKernel._validate:\n"
                f"provided smoothing scale (FWHM) must be <= {self.max_valid_size:f} "
                "px in size for DiracDelta kernel to be a "
                "reasonable approximation. Call "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True' to override at the "
                "cost of accuracy, but use this with care.",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )
        return valid


class _AdaptiveKernel(_BaseSPHKernel):
    """
    Allow use of multiple kernels to adapt to sph kernel-to-pixel size ratio.

    Other provided kernels generally use approximations which break down if
    the ratio of the pixel size and the sph smoothing length are above or below
    some threshold. This (meta-)kernel accepts a list of other kernels in order
    of decreasing priority. The validity of the approximations used in each
    will be checked in turn and the first usable kernel for a given particle
    will be used to smooth the particle onto the pixel grid. Note that the
    initialized source and datacube instances are required as the smoothing
    lengths and pixel sizes must be known at initialization of the
    :class:`~martini.sph_kernels._AdaptiveKernel` class. Note that if ``skip_validation``
    is used, any particles with no valid kernel will default to the first kernel in the
    list.

    Parameters
    ----------
    kernels : iterable
        An iterable containing classes inheriting from
        :class:`~martini.sph_kernels._BaseSPHKernel`.
        Kernels to use, ordered by decreasing priority.
    """

    kernels: tuple[_BaseSPHKernel, ...]
    # the kernel chosen for each particle, and its size and rescaling, are derived with
    # the smoothing lengths:
    _derived_fields = _BaseSPHKernel._derived_fields + (
        "_kernel_indices",
        "_size_in_fwhm",
        "_rescale_values",
    )
    kernel_indices = _ParticleField["np.ndarray"]()
    size_in_fwhm = _ParticleField["np.ndarray"]()
    _rescale = _ParticleField["np.ndarray"](storage_name="_rescale_values")
    _kernel_indices: np.ndarray | None = None
    _size_in_fwhm: np.ndarray | None = None
    _rescale_values: float | np.ndarray = 1.0

    @_recorded_init
    def __init__(self, kernels: tuple[_BaseSPHKernel, ...]) -> None:
        self.kernels = kernels
        super().__init__()
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def _release(self) -> None:
        """Unlock the kernel and discard the kernels chosen for the particles."""
        super()._release()
        self._rescale_values = 1.0

    def _init_sm_lengths(self, source: SPHSource, datacube: DataCube) -> None:
        """
        Determine kernel sizes in pixel units.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source providing the kernel sizes.

        datacube : martini.datacube.DataCube
            The datacube providing the pixel scale.
        """
        super()._init_sm_lengths(source=source, datacube=datacube)
        assert self._sm_lengths is not None  # placate mypy
        kernel_indices = -1 * np.ones(self._sm_lengths.shape, dtype=int)
        for ik, K in enumerate(self.kernels):
            # if valid and not already assigned an earlier kernel, assign
            kernel_indices[
                np.logical_and(
                    kernel_indices == -1,
                    K._validate(
                        self._sm_lengths * K._rescale, noraise=True, quiet=True
                    ),
                )
            ] = ik
        self._kernel_indices = kernel_indices
        _sizes_in_fwhm = np.array([K.size_in_fwhm for K in self.kernels])
        self._size_in_fwhm = _sizes_in_fwhm[kernel_indices]
        # ensure default is 0th entry
        self._size_in_fwhm[kernel_indices == -1] = _sizes_in_fwhm[0]
        _rescales = np.array([K._rescale for K in self.kernels])
        rescale_values = _rescales[kernel_indices]
        # ensure default is 0th entry
        rescale_values[kernel_indices == -1] = _rescales[0]
        self._rescale_values = rescale_values

        return

    @property
    def _kernel_function_class(self) -> type[_BaseSPHKernel]:
        """
        The class of the kernel that defines the kernel function.

        The kernel function is that of the first (preferred) kernel, the others are
        fallbacks where its approximations break down.

        Returns
        -------
        type
            The class of the first kernel.
        """
        return type(self.kernels[0])

    def _init_sm_ranges(self, ndim: int = 2) -> None:
        """
        Determine maximum number of pixels reached by kernel.

        Parameters
        ----------
        ndim : int, optional
            Dimensionality of the grid that the kernel is inserted into. For ``2``, the
            kernel line integrals over pixels use the kernel chosen for each particle by
            validation, so the ranges follow that kernel. For ``3``, spherical kernels
            are evaluated over 3D cells using the preferred (first) kernel for all
            particles, so the ranges are those of the preferred kernel.
        """
        if ndim not in (2, 3):
            raise ValueError(f"Kernel grid dimensionality must be 2 or 3, got {ndim}.")
        assert self._sm_lengths is not None  # placate mypy
        if ndim == 3:
            self._sm_ranges = self._sm_lengths * self.kernels[0].size_in_fwhm
        else:
            self._sm_ranges = self._sm_lengths * self._size_in_fwhm

        return

    def _numba_kernel_arrays(
        self,
    ) -> (
        tuple[np.ndarray, tuple[ScalarKernelIntegral, ...], np.ndarray, np.ndarray]
        | None
    ):
        """
        Describe the kernel of each particle for compiled evaluation.

        Each particle uses the sub-kernel selected for it (the first kernel if none
        passed validation).

        Returns
        -------
        tuple or None
            ``None`` if any sub-kernel has no compiled implementation. Otherwise a tuple
            of the index into the kernel table for each particle, the table of compiled
            kernel integrals, the table of kernel parameters (one row per table entry),
            and the rescaled smoothing length of each particle in pixels.
        """
        integrals = [K._scalar_kernel_integral for K in self.kernels]
        if any(integral is None for integral in integrals):
            return None
        h = np.asarray(
            self.sm_lengths.to_value(U.pix) * np.asarray(self._rescale),
            dtype=np.float64,
        )
        return (
            np.where(self.kernel_indices == -1, 0, self.kernel_indices).astype(
                np.int32
            ),
            tuple(_compile_scalar_integral(integral) for integral in integrals),
            np.array([K._numba_params() for K in self.kernels], dtype=np.float64),
            h,
        )

    def _numba_spherical_kernel_arrays(
        self,
    ) -> tuple[np.ndarray, tuple[ScalarKernel, ...], np.ndarray, np.ndarray] | None:
        """
        Describe the (spherical) kernel of each particle for compiled evaluation.

        As in :meth:`~martini.sph_kernels._AdaptiveKernel.eval_kernel`, every particle
        uses the preferred (first) kernel.

        Returns
        -------
        tuple or None
            ``None`` if the preferred kernel has no compiled implementation. Otherwise a
            tuple of the index into the kernel table for each particle, the table of
            compiled kernel evaluations, the table of kernel parameters (one row per table
            entry), and the rescaled smoothing length of each particle in pixels.
        """
        preferred = self.kernels[0]
        if preferred._scalar_kernel is None:
            return None
        h = np.asarray(
            self.sm_lengths.to_value(U.pix) * preferred._rescale, dtype=np.float64
        )
        return (
            np.zeros(h.size, dtype=np.int32),
            (_compile_scalar_kernel(preferred._scalar_kernel),),
            np.array([preferred._numba_params()], dtype=np.float64),
            h,
        )

    def eval_kernel(
        self, r: np.ndarray | U.Quantity[U.arcsec], h: np.ndarray | U.Quantity[U.arcsec]
    ) -> U.Quantity | np.ndarray:
        """
        Evaluate the kernel, handling array casting and rescaling.

        Parameters
        ----------
        r : ~numpy.ndarray or ~astropy.units.Quantity
            Distance parameter, same units as ``h``.
        h : ~numpy.ndarray or ~astropy.units.Quantity
            Smoothing scale parameter (FWHM), same units as ``r``.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at position(s) ``r``.
        """
        return self.kernels[0].eval_kernel(r, h)

    def kernel(self, q: np.ndarray) -> np.ndarray:
        """
        Evaluate the kernel function of the preferred kernel.

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return self.kernels[0].kernel(q)

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        Adaptively determines which kernel to use.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Approximate kernel integral over the pixel area.
        """
        retval = U.Quantity(np.zeros(h.shape, dtype=dij.dtype), h.unit**-2, copy=False)
        for ik in np.unique(self.kernel_indices[mask]):
            K = self.kernels[0] if ik == -1 else self.kernels[ik]
            kmask = self.kernel_indices[mask] == ik
            retval[kmask] = K._kernel_integral(dij[:, kmask], h[kmask])
        return retval

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths (FWHM), in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = self.kernel_indices >= 0
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._AdaptiveKernel._validate:\n"
                "Some particles have no kernel candidate for which "
                "accuracy passes validation.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care.\n",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )

        return valid


class _QuarticSplineKernel(_BaseSPHKernel):
    r"""
    Implementation of the quartic spline kernel integral.

    The quartic spline (M5) kernel is used in the SPHENIX scheme (e.g. in Colibre). The
    exact integral is usually too slow to be practical; the implementation here
    approximates the kernel amplitude as constant across the pixel, which converges to
    within 1% of the exact integral provided the SPH smoothing lengths are at least 1.2385
    pixels in size.

    The expression:

    .. math ::
        W(q) = \frac{15625}{512\pi}\begin{cases}
        (1 - q)^4 - 5(\frac{3}{5} - q)^4 + 10(\frac{1}{5}-q)^4
        &{\rm for}\;0 \leq q < \frac{1}{5}\\
        (1 - q)^4 - 5(\frac{3}{5} - q)^4
        &{\rm for}\;\frac{1}{5} \leq q < \frac{3}{5}\\
        (1 - q)^4
        &{\rm for}\;\frac{3}{5} \leq q < 1\\
        0
        &{\rm for}\;q \geq 1
        \end{cases}

    defines the quartic spline kernel.
    """

    min_valid_size: float = 1.2385

    @staticmethod
    def _scalar_kernel(
        dx: float, dy: float, dz: float, size: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the quartic spline kernel.

        Mirrors :meth:`kernel` (including the normalization by the volume, as in
        :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`) for a single particle
        and grid cell, evaluated at the cell centre, for use in compiled code (see
        :func:`_compile_scalar_kernel`).

        Parameters
        ----------
        dx : float
            Offset from the cell centre to the particle along the first axis.

        dy : float
            Offset from the cell centre to the particle along the second axis.

        dz : float
            Offset from the cell centre to the particle along the third axis.

        size : float
            Side length of the cell (unused).

        h : float
            Rescaled smoothing length, in the same units as the offsets.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel value, with implicit units of inverse volume.
        """
        q = math.sqrt(dx * dx + dy * dy + dz * dz) / h
        if q < 0.2:
            W = (1 - q) ** 4 - 5 * (0.6 - q) ** 4 + 10 * (0.2 - q) ** 4
        elif q < 0.6:
            W = (1 - q) ** 4 - 5 * (0.6 - q) ** 4
        elif q < 1:
            W = (1 - q) ** 4
        else:
            return 0.0
        return W * (15625 / 512 / np.pi) / (h * h * h)

    @staticmethod
    def _scalar_kernel_integral(
        dx: float, dy: float, h: float, p0: float, p1: float
    ) -> float:
        """
        Evaluate the quartic spline kernel integral over a pixel.

        Mirrors :meth:`_kernel_integral` for a single particle-pixel pair, for use in
        compiled code (see :func:`_compile_scalar_integral`).

        Parameters
        ----------
        dx : float
            Offset from the pixel centre to the particle along the first axis, in pixels.

        dy : float
            Offset from the pixel centre to the particle along the second axis, in
            pixels.

        h : float
            Rescaled smoothing length, in pixels.

        p0 : float
            Unused.

        p1 : float
            Unused.

        Returns
        -------
        float
            Kernel integral over the pixel area, per unit pixel area.
        """
        R = math.sqrt(dx * dx + dy * dy) / h
        if R == 0:
            retval = 384 / 3125
        elif R < 1:
            retval = 0.0
            if R < 0.2:
                retval += 10 * float(
                    _quartic_spline_ia_compiled(R, math.sqrt(0.2**2 - R * R), 0.2)
                )
            if R < 0.6:
                retval -= 5 * float(
                    _quartic_spline_ia_compiled(R, math.sqrt(0.6**2 - R * R), 0.6)
                )
            retval += float(_quartic_spline_ia_compiled(R, math.sqrt(1 - R * R), 1.0))
        else:
            return 0.0
        # factor of 2 is because all integrals above are half-intervals
        return retval * 2 * 15625 / 512 / np.pi / (h * h)

    @_recorded_init
    def __init__(self) -> None:
        super().__init__()
        _unscaled_fwhm = find_fwhm(lambda r: self.eval_kernel(r, 1))
        self.size_in_fwhm = 1 / _unscaled_fwhm
        self._rescale /= _unscaled_fwhm
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function.

        The quartic spline kernel is here defined as:

        .. math ::
            W(q) = \frac{15625}{512\pi}\begin{cases}
            (1 - q)^4 - 5(\frac{3}{5} - q)^4 + 10(\frac{1}{5}-q)^4
            &{\rm for}\;0 \leq q < \frac{1}{5}\\
            (1 - q)^4 - 5(\frac{3}{5} - q)^4
            &{\rm for}\;\frac{1}{5} \leq q < \frac{3}{5}\\
            (1 - q)^4
            &{\rm for}\;\frac{3}{5} \leq q < 1\\
            0
            &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        q = np.asarray(q)
        W = np.zeros(q.shape)
        mask1 = q < 0.2
        W[mask1] = (
            np.power(1 - q[mask1], 4)
            - 5 * np.power(0.6 - q[mask1], 4)
            + 10 * np.power(0.2 - q[mask1], 4)
        )
        mask2 = np.logical_and(q >= 0.2, q < 0.6)
        W[mask2] = np.power(1 - q[mask2], 4) - 5 * np.power(0.6 - q[mask2], 4)
        mask3 = np.logical_and(q >= 0.6, q < 1)
        W[mask3] = np.power(1 - q[mask3], 4)
        W *= 15625 / 512 / np.pi
        return W

    @U.quantity_input
    def _kernel_integral(
        self,
        dij: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        mask: np.ndarray | slice | EllipsisType = np.s_[...],
    ) -> np.ndarray:
        """
        Calculate the kernel integral over a pixel.

        The formula used approximates the kernel amplitude as constant across
        the pixel area and converges to the true value within 1% for smoothing
        lengths >= 1.2385 pixels.

        Parameters
        ----------
        dij : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Distances from pixel centre to particle positions, in pixels.
        h : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in pixels.
        mask : ~numpy.ndarray or slice
            Boolean array, or slice. If the kernel has other internal properties to mask,
            it may use this.

        Returns
        -------
        ~numpy.ndarray
            Approximate kernel integral over the pixel area.
        """
        dr = np.sqrt(np.power(dij, 2).sum(axis=0))
        retval = np.zeros(h.shape, dtype=dij.dtype)
        R = (dr / h).to_value(U.dimensionless_unscaled)

        m1 = np.logical_and(R > 0, R < 0.2)
        retval[m1] += 10 * _quartic_spline_ia(
            R[m1], np.sqrt(0.2**2 - np.power(R[m1], 2)), 0.2
        )
        m2 = np.logical_and(R > 0, R < 0.6)
        retval[m2] -= 5 * _quartic_spline_ia(
            R[m2], np.sqrt(0.6**2 - np.power(R[m2], 2)), 0.6
        )
        m3 = np.logical_and(R > 0, R < 1.0)
        retval[m3] += _quartic_spline_ia(R[m3], np.sqrt(1 - np.power(R[m3], 2)), 1.0)
        retval[R == 0] = 384 / 3125
        # factor of 2 is because all integrals above are half-intervals
        retval *= 2 * 15625 / 512 / np.pi
        return retval / np.power(h, 2)

    @U.quantity_input
    def _validate(
        self, sm_lengths: U.Quantity[U.pix], noraise: bool = False, quiet: bool = False
    ) -> np.ndarray:
        """
        Check conditions for validity of kernel integral calculation.

        Parameters
        ----------
        sm_lengths : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels.
            Particle smoothing lengths, in units of pixels.

        noraise : bool
            If ``True``, suppress kernel validation errors.

        quiet : bool
            If ``True``, suppress reports on smoothing lengths.
        """
        valid = sm_lengths >= self.min_valid_size * U.pix
        if np.logical_not(valid).any():
            self._validate_error(
                "martini.sph_kernels._QuarticSplineKernel._validate:\n"
                "SPH smoothing lengths must be >= {self.min_valid_size:f} px in "
                "size for QuarticSplineKernel kernel integral "
                "approximation accuracy within 1%.\nThis check "
                "may be disabled by calling "
                "martini.martini.Martini.insert_source_in_cube with "
                "'skip_validation=True', but use this with "
                "care.",
                sm_lengths,
                valid,
                noraise=noraise,
                quiet=quiet,
            )
        return valid


class WendlandC2Kernel(_AdaptiveKernel):
    r"""
    Implementation of the Wendland C2 kernel integral.

    The Wendland C2 kernel is used in the EAGLE code and derivatives (not in
    Gadget/Gadget2!). The exact integral is usually too slow to be practical;
    the implementation here approximates the kernel amplitude as constant
    across the pixel, which converges to within 1% of the exact integral
    provided the SPH smoothing lengths are at least 1.51 pixels in size.

    The WendlandC2 kernel is here defined as:

    .. math::
        W(q) = \begin{cases}
        \frac{21}{2\pi}(1-q)^4(4q+1)
        &{\rm for}\;0 \leq q < 1\\
        0 &{\rm for}\;q \geq 1
        \end{cases}

    This class falls back to the :class:`~martini.sph_kernels.DiracDeltaKernel` and
    :class:`~martini.sph_kernels.GaussianKernel` when the approximation used for the
    surface integral of the WendlandC2 kernel is not accurate to within better than 1%.
    To strictly use the WendlandC2 kernel, use
    :class:`~martini.sph_kernels._WendlandC2Kernel` instead.
    """

    @_recorded_init
    def __init__(self) -> None:
        super().__init__(
            (_WendlandC2Kernel(), DiracDeltaKernel(), _GaussianKernel(truncate=6.0))
        )
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function of the WendlandC2 kernel.

        The WendlandC2 kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            \frac{21}{2\pi}(1-q)^4(4q+1)
            &{\rm for}\;0 \leq q < 1\\
            0 &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return super().kernel(q)


class WendlandC6Kernel(_AdaptiveKernel):
    r"""
    Implementation of the Wendland C6 kernel integral.

    The Wendland C6 kernel is used in the Magneticum code (not in
    Gadget/Gadget2!). The exact integral is usually too slow to be practical;
    the implementation here approximates the kernel amplitude as constant
    across the pixel, which converges to within 1% of the exact integral
    provided the SPH smoothing lengths are at least 1.29 pixels in size.

    The WendlandC6 kernel is here defined as:

    .. math::
        W(q) = \begin{cases}
        \frac{1365}{64 \pi} (1 - q)^8 (1 + 8q + 25q^2 + 32q^3)
        &{\rm for}\;0 \leq q < 1\\
        0 &{\rm for}\;q \geq 1
        \end{cases}

    This class falls back to the :class:`~martini.sph_kernels.DiracDeltaKernel` and
    :class:`~martini.sph_kernels.GaussianKernel` when the approximation used for the
    surface integral of the WendlandC6 kernel is not accurate to within better than 1%.
    To strictly use the WendlandC6 kernel, use
    :class:`~martini.sph_kernels._WendlandC6Kernel` instead.
    """

    @_recorded_init
    def __init__(self) -> None:
        super().__init__(
            (_WendlandC6Kernel(), DiracDeltaKernel(), _GaussianKernel(truncate=6.0))
        )
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function of the WendlandC6 kernel.

        The WendlandC6 kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            \frac{1365}{64 \pi} (1 - q)^8 (1 + 8q + 25q^2 + 32q^3)
            &{\rm for}\;0 \leq q < 1\\
            0 &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return super().kernel(q)


class CubicSplineKernel(_AdaptiveKernel):
    r"""
    Implementation of the cubic spline (M4) kernel integral.

    The cubic spline is the 'classic' SPH kernel. The exact integral is usually
    too slow to be practical; the implementation here approximates the kernel
    amplitude as constant across the pixel, which converges to within 1% of
    the exact integral provided the SPH smoothing lengths are at least 1.16
    pixels in size.

    The cubic spline kernel is here defined as:

    .. math ::
        W(q) = \frac{8}{\pi}\begin{cases}
        (1 - 6q^2(1 - \frac{q}{2}))
        &{\rm for}\;0 \leq q < \frac{1}{2}\\
        2(1 - q)^3
        &{\rm for}\;\frac{1}{2} \leq q < 1\\
        0
        &{\rm for}\;q \geq 1
        \end{cases}

    This class falls back to the :class:`~martini.sph_kernels.DiracDeltaKernel` and
    :class:`~martini.sph_kernels.GaussianKernel` when the approximation used for the
    surface integral of the cubic spline kernel is not accurate to within better than 1%.
    To strictly use the cubic spline kernel, use
    :class:`~martini.sph_kernels._CubicSplineKernel` instead.
    """

    @_recorded_init
    def __init__(self) -> None:
        super().__init__(
            (_CubicSplineKernel(), DiracDeltaKernel(), _GaussianKernel(truncate=6.0))
        )
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function of the cubic spline kernel.

        The cubic spline kernel is here defined as:

        .. math ::
            W(q) = \frac{8}{\pi}\begin{cases}
            (1 - 6q^2(1 - \frac{q}{2}))
            &{\rm for}\;0 \leq q < \frac{1}{2}\\
            2(1 - q)^3
            &{\rm for}\;\frac{1}{2} \leq q < 1\\
            0
            &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return super().kernel(q)


class GaussianKernel(_AdaptiveKernel):
    r"""
    Implementation of a (truncated) Gaussian kernel integral.

    Calculates the kernel integral over a pixel. The 3 integrals (along :math:`dx`,
    :math:`dy`, :math:`dz`) are evaluated exactly, however the truncation is implemented
    approximately, erring on the side of integrating slightly further than
    the truncation radius.

    The Gaussian kernel is here defined as:

    .. math::
        W(q) = \begin{cases}
        (\sqrt{2\pi}\sigma)^{-3}
        \exp\left(-\frac{1}{2}\left(\frac{q}{\sigma}\right)^2\right)
        &{\rm for}\;0 \leq q < t\\
        0 &{\rm for}\;q > t
        \end{cases}

    with :math:`\sigma=(2\sqrt{2\log(2)})^{-1}`, s.t. FWHM = 1, and
    :math:`t` being the truncation radius.

    This class falls back to the :class:`~martini.sph_kernels.DiracDeltaKernel` and
    :class:`~martini.sph_kernels.GaussianKernel` (with large truncation) when the
    approximation used for the surface integral of the Gaussian kernel is not accurate to
    within better than 1%. To strictly use the Gaussian kernel, use
    :class:`~martini.sph_kernels._GaussianKernel` instead.

    Parameters
    ----------
    truncate : float, optional
        Number of standard deviations at which to truncate kernel.
        Truncation radii <2 would lead to large errors and are not permitted.
    """

    @_recorded_init
    def __init__(self, truncate: float = 3.0) -> None:
        super().__init__(
            (
                _GaussianKernel(truncate=truncate),
                DiracDeltaKernel(),
                _GaussianKernel(truncate=6.0),
            )
        )
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function of the Gaussian kernel.

        The Gaussian kernel is here defined as:

        .. math::
            W(q) = \begin{cases}
            (\sqrt{2\pi}\sigma)^{-3}
            \exp\left(-\frac{1}{2}\left(\frac{q}{\sigma}\right)^2\right)
            &{\rm for}\;0 \leq q < t\\
            0 &{\rm for}\;q > t
            \end{cases}

        with :math:`\sigma=(2\sqrt{2\log(2)})^{-1}`, s.t. FWHM = 1, and
        :math:`t` being the truncation radius.

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return super().kernel(q)


class QuarticSplineKernel(_AdaptiveKernel):
    r"""
    Implementation of the quartic spline kernel integral.

    The quartic spline (M5) kernel is used in the SPHENIX scheme (e.g. in Colibre). The
    exact integral is usually too slow to be practical; the implementation here
    approximates the kernel amplitude as constant across the pixel, which converges to
    within 1% of the exact integral provided the SPH smoothing lengths are at least 1.2385
    pixels in size.

    The quartic spline kernel is here defined as:

    .. math ::
        W(q) = \frac{15625}{512\pi}\begin{cases}
        (1 - q)^4 - 5(\frac{3}{5} - q)^4 + 10(\frac{1}{5}-q)^4
        &{\rm for}\;0 \leq q < \frac{1}{5}\\
        (1 - q)^4 - 5(\frac{3}{5} - q)^4
        &{\rm for}\;\frac{1}{5} \leq q < \frac{3}{5}\\
        (1 - q)^4
        &{\rm for}\;\frac{3}{5} \leq q < 1\\
        0
        &{\rm for}\;q \geq 1
        \end{cases}

    This class falls back to the :class:`~martini.sph_kernels.DiracDeltaKernel` and
    :class:`~martini.sph_kernels.GaussianKernel` when the approximation used for the
    surface integral of the quartic spline kernel is not accurate to within better
    than 1%. To strictly use the quartic spline kernel, use
    :class:`~martini.sph_kernels._QuarticSplineKernel` instead.
    """

    @_recorded_init
    def __init__(self) -> None:
        super().__init__(
            (_QuarticSplineKernel(), DiracDeltaKernel(), _GaussianKernel(truncate=6.0))
        )
        # self.size_in_fwhm initialized during Martini.__init__
        # self._rescale initialized during Martini.__init__
        return

    def kernel(self, q: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the kernel function of the quartic spline kernel.

        The quartic spline kernel is here defined as:

        .. math ::
            W(q) = \frac{15625}{512\pi}\begin{cases}
            (1 - q)^4 - 5(\frac{3}{5} - q)^4 + 10(\frac{1}{5}-q)^4
            &{\rm for}\;0 \leq q < \frac{1}{5}\\
            (1 - q)^4 - 5(\frac{3}{5} - q)^4
            &{\rm for}\;\frac{1}{5} \leq q < \frac{3}{5}\\
            (1 - q)^4
            &{\rm for}\;\frac{3}{5} \leq q < 1\\
            0
            &{\rm for}\;q \geq 1
            \end{cases}

        Parameters
        ----------
        q : ~numpy.ndarray
            Dimensionless distance parameter.

        Returns
        -------
        ~numpy.ndarray
            Kernel value at positions ``q``.
        """
        return super().kernel(q)


class AdaptiveKernel(object):
    """
    Pre-configured adaptive kernels have been implemented in v2.0.3.

    See the SPH Kernels page in the documentation for details. You most likely
    want to use ``WendlandC2Kernel()``, ``WendlandC6Kernel()``, ``CubicSplineKernel()`` or
    ``QuarticSplineKernel()`` where you previously used ``AdaptiveKernel(...)``.

    Parameters
    ----------
    *args : any
        Any arguments, this class just raises an exception on attempted use.

    **kwargs : any
        Any keyword arguemnts; this class just raises an exception on attempted use.
    """

    def __init__(self, *args: tuple, **kwargs: dict) -> None:
        raise NotImplementedError(
            "Pre-configured adaptive kernels have been implemented in v2.0.3, see "
            "the SPH Kernels page in the documentation for details. You most likely "
            "want to use WendlandC2Kernel(), WendlandC6Kernel(), CubicSplineKernel() or "
            "QuarticSplineKernel() where you previously used AdaptiveKernel(...)."
        )  # pragma: no cover
