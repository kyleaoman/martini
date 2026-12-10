"""Provides classes for modelling the 21-cm spectral line emitted by a SPH particle."""

from types import EllipsisType
from typing import NamedTuple, Type
import numpy as np
from scipy.special import erf
import astropy.units as U
from astropy import constants as C
from abc import ABCMeta, abstractmethod
from martini.datacube import DataCube
from martini.sources import SPHSource
from martini._unit_conversion import MHI_to_Jy_inplace
from martini._util import NUMBA_AVAILABLE, numba_threads
from martini._recording import _Recorded, _recorded_init

if NUMBA_AVAILABLE:
    import math
    from numba import njit, prange


class _FlatSpectra(NamedTuple):
    """
    Spectra evaluated over an interval of channels for each particle (or cell).

    The spectrum of row ``p`` is stored in ``values[offset[p]:offset[p + 1]]`` and covers
    the channels ``first[p]`` to ``first[p] + length[p] - 1``. Channels outside the
    interval are zero.
    """

    values: U.Quantity
    """The spectra of all rows, concatenated."""

    first: np.ndarray
    """The first channel of the channel interval of each row."""

    length: np.ndarray
    """The number of channels in the channel interval of each row."""

    offset: np.ndarray
    """The start of each row in ``values``, with a final entry ``values.size``."""

    def scale(
        self,
        row_factors: np.ndarray,
        channel_divisors: np.ndarray | None = None,
        compiled: bool = NUMBA_AVAILABLE,
        ncpu: int = 1,
    ) -> None:
        """
        Scale the spectra in place, by a factor per row and a divisor per channel.

        Each element becomes ``value * row_factor / channel_divisor``, in a single pass
        and without temporary copies of the spectra when compiled. The unit of
        :attr:`values` is unchanged.

        Parameters
        ----------
        row_factors : ~numpy.ndarray
            Factor for each row, as a bare array.

        channel_divisors : ~numpy.ndarray, optional
            Divisor for each channel, as a bare array. Default: no division.

        compiled : bool, optional
            If ``True`` (the default if :mod:`numba` is available), scale in compiled
            code, otherwise with :mod:`numpy`.

        ncpu : int, optional
            Number of threads to use in compiled code.
        """
        values = self.values.view(np.ndarray)
        if compiled:
            n_channels = (
                int((self.first + self.length).max(initial=0))
                if channel_divisors is None
                else channel_divisors.size
            )
            with numba_threads(ncpu):
                _scale_flat_spectra_loop(
                    values,
                    self.first,
                    self.length,
                    self.offset,
                    np.ascontiguousarray(row_factors),
                    (
                        np.ones(n_channels)
                        if channel_divisors is None
                        else np.ascontiguousarray(channel_divisors)
                    ),
                )
            return
        rows, channels = _flat_rows_and_channels(self.first, self.length, self.offset)
        values *= row_factors[rows]
        if channel_divisors is not None:
            values /= channel_divisors[channels]

    def elements(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Locate the elements of the spectra of a selection of rows.

        Parameters
        ----------
        rows : ~numpy.ndarray
            The indices of the selected rows.

        Returns
        -------
        tuple
            For each element of the selected rows, in order: its row (position in the
            selection), its channel and its index in :attr:`values`.
        """
        first, length = self.first[rows], self.length[rows]
        selected_rows, channels = _flat_rows_and_channels(
            first, length, np.concatenate(([0], np.cumsum(length)))
        )
        return (
            selected_rows,
            channels,
            channels + np.repeat(self.offset[:-1][rows] - first, length),
        )


def _scale_flat_spectra_loop(
    values: np.ndarray,
    first: np.ndarray,
    count: np.ndarray,
    offset: np.ndarray,
    row_factors: np.ndarray,
    channel_divisors: np.ndarray,
) -> None:
    """
    Scale flat spectra in place, by a factor per row and a divisor per channel.

    Each element becomes ``value * row_factor / channel_divisor``. Compiled with
    :mod:`numba` if it is available.

    Parameters
    ----------
    values : ~numpy.ndarray
        The concatenated spectra (see :class:`_FlatSpectra`), modified in place.

    first : ~numpy.ndarray
        The first channel of the channel interval of each row.

    count : ~numpy.ndarray
        The number of channels in the channel interval of each row.

    offset : ~numpy.ndarray
        The start of each row in ``values``.

    row_factors : ~numpy.ndarray
        Factor for each row.

    channel_divisors : ~numpy.ndarray
        Divisor for each channel.
    """
    for p in prange(count.size):
        # slices indexed by the loop variable alone let the compiler drop negative-index
        # checks and vectorize:
        n = count[p]
        row = values[offset[p] : offset[p] + n]
        divisors = channel_divisors[first[p] : first[p] + n]
        factor = row_factors[p]
        for k in range(n):
            row[k] = row[k] * factor / divisors[k]


if NUMBA_AVAILABLE:
    _scale_flat_spectra_loop = njit(parallel=True, cache=True)(_scale_flat_spectra_loop)


def _flat_rows_and_channels(
    first: np.ndarray, count: np.ndarray, offset: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the row and the channel of each element of flat spectra.

    Parameters
    ----------
    first : ~numpy.ndarray
        The first channel of the channel interval of each row.

    count : ~numpy.ndarray
        The number of channels in the channel interval of each row.

    offset : ~numpy.ndarray
        The start of each row in the concatenated spectra.

    Returns
    -------
    tuple
        The row and the channel of each element, as arrays of length ``offset[-1]``.
    """
    rows = np.repeat(np.arange(count.size), count)
    channels = np.arange(offset[-1]) - np.repeat(offset[:-1] - first, count)
    return rows, channels


class _BaseSpectrum(_Recorded, metaclass=ABCMeta):
    """
    Abstract base class for implementions of spectral models to inherit from.

    Classes inheriting from :class:`~martini.spectral_models._BaseSpectrum` must implement
    two methods: :meth:`~martini.spectral_models._BaseSpectrum.half_width` and
    :meth:`~martini.spectral_models._BaseSpectrum.spectral_function`.

    :meth:`~martini.spectral_models._Base_spectrum.half_width` should define a
    characteristic width for the model, measured from the peak to the characteristic
    location. Note that particles whose spectra within +/- 4 half-widths of the peak do
    not intersect the data cube bandpass will be discarded to speed computation (or, if
    the spectral model declares an interval with
    :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval`, particles whose
    interval does not intersect the bandpass).

    :meth:`~martini.spectral_models._BaseSpectrum.spectral_function` should define the
    model spectrum. The spectrum should integrate to 1, the amplitude is handled
    separately.

    They may also override
    :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval` to declare, for
    each particle, a velocity interval outside which the spectrum is zero (or negligible).
    The spectra are then evaluated, stored and inserted into the data cube only over the
    channels overlapping that interval, which saves time and memory when the spectra are
    narrow compared to the bandpass. By default the spectra are evaluated over all
    channels.

    They may also override the method
    :meth:`~martini.spectral_models._BaseSpectrum.get_spectral_function_extra_data` to
    make information that depends on the :class:`~martini.sources.sph_source.SPHSource`
    (or derived class) or :class:`~martini.datacube.DataCube` properties available
    internally. This is required because the source object is not accessible at class
    initialization. Classes that override it should also override
    :meth:`~martini.spectral_models._BaseSpectrum.extra_data_source_fields` to list the
    attributes of the source that it reads, so that they can be made available where
    there is no source of particles (e.g. interpolated onto cells).

    Parameters
    ----------
    spec_dtype : type, optional
        Data type of the arrays storing spectra of each particle, can be used to manage
        memory usage by adjusting precision.

    See Also
    --------
    martini.spectral_models.GaussianSpectrum
    martini.spectral_models.DiracDeltaSpectrum
    """

    spec_dtype: type
    _numba_enabled: bool = NUMBA_AVAILABLE  # enables switching off in tests

    @_recorded_init
    def __init__(self, spec_dtype: type = np.float64) -> None:
        self.spec_dtype = spec_dtype
        return

    def evaluation_interval(
        self,
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
    ) -> tuple[U.Quantity[U.km / U.s], U.Quantity[U.km / U.s]] | None:
        """
        Declare the velocity interval outside which the spectrum of each particle is zero.

        Only the channels overlapping the interval (including its end points) are
        evaluated, stored and inserted into the data cube, the spectrum is assumed to be
        zero in the other channels. The default, ``None``, means that the spectra are
        evaluated over all channels. Derived classes can override this method to declare
        an interval.

        Parameters
        ----------
        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function (see
            :meth:`~martini.spectral_models._BaseSpectrum.get_spectral_function_extra_data`).

        Returns
        -------
        tuple or None
            The lower and upper bounds of the interval (each a
            :class:`~astropy.units.Quantity` with dimensions of velocity, broadcastable
            to the shape of ``vmids``), or ``None`` to evaluate all channels.
        """
        return None

    @staticmethod
    def _channel_intervals(
        interval: tuple[U.Quantity, U.Quantity] | None,
        channel_edges: U.Quantity[U.km / U.s],
        n_rows: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Find the channels overlapping a velocity interval, for each particle (or cell).

        A channel overlaps the interval if they share at least one point, including their
        end points (so a zero-width interval on a channel edge overlaps the channels on
        both sides of it).

        Parameters
        ----------
        interval : tuple or None
            Lower and upper bounds of the interval of each row, broadcastable to shape
            ``(n_rows,)``, as returned by
            :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval`. If
            ``None``, the channel intervals cover all channels.

        channel_edges : ~astropy.units.Quantity
            Edges of the channels, with dimensions of velocity, in increasing or
            decreasing order.

        n_rows : int
            Number of particles (or cells).

        Returns
        -------
        tuple
            The first channel and the length of the channel interval of each row
            (``0`` channels if the interval is outside the bandpass).
        """
        n_channels = channel_edges.size - 1
        if interval is None:
            return (
                np.zeros(n_rows, dtype=np.int64),
                np.full(n_rows, n_channels, dtype=np.int64),
            )
        lower, upper = (
            np.broadcast_to(np.ravel(bound.to_value(U.km / U.s)), (n_rows,))
            for bound in interval
        )
        edges = np.asarray(channel_edges.to_value(U.km / U.s))
        descending = edges[0] > edges[-1]
        ascending_edges = edges[::-1] if descending else edges
        # channel j (in increasing order) spans ascending_edges[j:j + 2]:
        start = np.searchsorted(ascending_edges[1:], lower, side="left")
        stop = np.searchsorted(ascending_edges[:-1], upper, side="right")
        count = np.maximum(stop - start, 0)
        first = n_channels - stop if descending else start
        return (
            np.where(count > 0, first, 0).astype(np.int64),
            count.astype(np.int64),
        )

    def _spec_dtype_edges(
        self, channel_edges: U.Quantity[U.km / U.s]
    ) -> U.Quantity[U.km / U.s]:
        """
        Get channel edges as used to evaluate spectra: in km/s, with type ``spec_dtype``.

        Parameters
        ----------
        channel_edges : ~astropy.units.Quantity
            Edges of the channels, with dimensions of velocity.

        Returns
        -------
        ~astropy.units.Quantity
            The edges, in km/s, with type ``spec_dtype`` (a plain
            :class:`~astropy.units.Quantity`).
        """
        return U.Quantity(
            channel_edges.to_value(U.km / U.s), U.km / U.s, dtype=self.spec_dtype
        )

    def _source_channel_intervals(
        self, source: SPHSource, datacube: DataCube
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Find the channel interval of each particle of a source.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object containing arrays of particle properties.

        datacube : ~martini.datacube.DataCube
            :class:`~martini.datacube.DataCube` object defining the spectral channels.

        Returns
        -------
        tuple or None
            The first channel and the length of the channel interval of each particle
            (see :meth:`~martini.spectral_models._BaseSpectrum._channel_intervals`), or
            ``None`` if the spectral model declares no interval (all channels).
        """
        assert source.specsys_velocities is not None, (
            "Initialize source.pixcoords before evaluating spectra."
        )
        vmids = source.specsys_velocities[:, np.newaxis].astype(self.spec_dtype)
        interval = self.evaluation_interval(
            vmids, self.get_spectral_function_extra_data(source, datacube)
        )
        if interval is None:
            return None
        return self._channel_intervals(
            interval,
            self._spec_dtype_edges(datacube.velocity_channel_edges),
            vmids.shape[0],
        )

    def _source_interval_extent(
        self, source: SPHSource, datacube: DataCube
    ) -> U.Quantity[U.km / U.s] | None:
        """
        Get the extent of the declared interval of each particle of a source.

        The extent is the largest distance from the velocity of the particle to an end of
        its interval (see
        :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval`).

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object containing arrays of particle properties.

        datacube : ~martini.datacube.DataCube
            :class:`~martini.datacube.DataCube` object.

        Returns
        -------
        ~astropy.units.Quantity or None
            The extent of the interval of each particle, with dimensions of velocity, or
            ``None`` if the spectral model declares no interval.
        """
        assert source.specsys_velocities is not None, (
            "Initialize source.pixcoords before evaluating spectra."
        )
        vmids = source.specsys_velocities[:, np.newaxis].astype(self.spec_dtype)
        interval = self.evaluation_interval(
            vmids, self.get_spectral_function_extra_data(source, datacube)
        )
        if interval is None:
            return None
        lower, upper = interval
        # both differences have the shape of vmids:
        return np.maximum(vmids - lower, upper - vmids)[:, 0]

    def _eval_flat_spectra(
        self,
        channel_edges: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
        channel_intervals: tuple[np.ndarray, np.ndarray] | None = None,
        ncpu: int = 1,
    ) -> _FlatSpectra:
        """
        Evaluate the (dimensionless) spectral model over the channel interval of each row.

        Parameters
        ----------
        channel_edges : ~astropy.units.Quantity
            Edges of the channels, with dimensions of velocity.

        vmids : ~astropy.units.Quantity
            Velocities along the line of sight, shape ``(N, 1)``, with type
            ``spec_dtype``.

        extra_data : dict
            The extra data of the spectral function (see
            :meth:`~martini.spectral_models._BaseSpectrum.get_spectral_function_extra_data`).

        channel_intervals : tuple, optional
            The first channel and the length of the channel interval of each row (see
            :meth:`~martini.spectral_models._BaseSpectrum._channel_intervals`). Default:
            from :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval`.

        ncpu : int, optional
            Number of threads to use in evaluation.

        Returns
        -------
        _FlatSpectra
            The spectra (dimensionless) over the channel interval of each row.
        """
        n_rows = vmids.shape[0]
        edges = self._spec_dtype_edges(channel_edges)
        if channel_intervals is None:
            channel_intervals = self._channel_intervals(
                self.evaluation_interval(vmids, extra_data), edges, n_rows
            )
        first, count = channel_intervals
        offset = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum(count, out=offset[1:])
        values = self._eval_interval_spectra(
            edges[1:],
            edges[:-1],
            vmids,
            extra_data,
            first,
            count,
            offset,
            ncpu=ncpu,
        )
        return _FlatSpectra(values, first, count, offset)

    def _eval_interval_spectra(
        self,
        lower_edges: U.Quantity[U.km / U.s],
        upper_edges: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
        first: np.ndarray,
        count: np.ndarray,
        offset: np.ndarray,
        ncpu: int = 1,
    ) -> U.Quantity[U.dimensionless_unscaled]:
        """
        Evaluate the spectral function over the channel interval of each row.

        This generic implementation lays out one element per row and channel of the
        channel intervals, as flat arrays of channel edges, velocities and extra data,
        and evaluates :meth:`~martini.spectral_models._BaseSpectrum.spectral_function`
        element-wise.
        Derived classes can override it with a faster implementation.

        Parameters
        ----------
        lower_edges : ~astropy.units.Quantity
            Lower edge of each channel, with dimensions of velocity.

        upper_edges : ~astropy.units.Quantity
            Upper edge of each channel, with dimensions of velocity.

        vmids : ~astropy.units.Quantity
            Velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function (scalars, or arrays with a first axis
            of length ``N``).

        first : ~numpy.ndarray
            The first channel of the channel interval of each row.

        count : ~numpy.ndarray
            The number of channels in the channel interval of each row.

        offset : ~numpy.ndarray
            The start of each row in the concatenated spectra.

        ncpu : int, optional
            Number of threads to use in evaluation.

        Returns
        -------
        ~astropy.units.Quantity
            The concatenated spectra of the rows (dimensionless).
        """
        n_rows = count.size
        rows, channels = _flat_rows_and_channels(first, count, offset)

        def per_element(value: U.Quantity) -> U.Quantity:
            """
            Lay out per-row values per element of the channel intervals (keep scalars).

            Parameters
            ----------
            value : ~astropy.units.Quantity
                A scalar, or an array with a first axis of length ``n_rows``.

            Returns
            -------
            ~astropy.units.Quantity
                The value for each element, or the scalar.
            """
            if n_rows > 1 and np.size(value) == n_rows:
                return value.reshape(-1)[rows]
            return value

        spectra = self.spectral_function(
            lower_edges[channels],
            upper_edges[channels],
            vmids.reshape(-1)[rows],
            extra_data={k: per_element(v) for k, v in extra_data.items()},
            ncpu=ncpu,
        )
        return spectra.reshape(-1)

    def _eval_spectra(
        self,
        source: SPHSource,
        datacube: DataCube,
        ncpu: int = 1,
        mask: slice = slice(None),
        channel_intervals: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> _FlatSpectra:
        """
        Evaluate the spectra of each particle, optionally a masked subset.

        The spectral model defined in
        :meth:`~martini.spectral_models._BaseSpectrum.spectral_function` is evaluated
        using the channel edges from the :class:`~martini.datacube.DataCube` instance and
        the particle velocities of the :class:`~martini.sources.sph_source.SPHSource` (or
        derived class) instance provided, over the channel interval of each particle (see
        :meth:`~martini.spectral_models._BaseSpectrum.evaluation_interval`).

        If ``ncpu > 1`` and :mod:`numba` is installed then the calculation is
        multi-threaded (but this usually doesn't speed it up much, likely because the
        bottleneck is memory access).

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object containing arrays of particle properties.

        datacube : ~martini.datacube.DataCube
            :class:`~martini.datacube.DataCube` object defining the observational
            parameters, including spectral channels.

        ncpu : int
            Number of threads to use for evaluation of spectra. Can be set to ``-1`` to
            use as many threads as available cores. Currently speedup for multiple cores
            is limited, see full documentation for details.

        mask : slice
            Evaluate spectra only for a subset of particles, enables processing particles
            in batches.

        channel_intervals : tuple, optional
            The first channel and the length of the channel interval of each selected
            particle, if already known (see
            :meth:`~martini.spectral_models._BaseSpectrum._channel_intervals`).

        Returns
        -------
        _FlatSpectra
            The spectra (flux densities) over the channel interval of each particle.
        """
        channel_edges = datacube.velocity_channel_edges
        channel_widths = np.abs(np.diff(channel_edges.to(U.km * U.s**-1)))
        assert source.skycoords is not None
        assert source.specsys_velocities is not None, (
            "Initialize source.pixcoords before evaluating spectra."
        )
        vmids = source.specsys_velocities[mask]
        A = source.mHI_g[mask] * np.power(source.skycoords.distance[mask].to(U.Mpc), -2)
        extra_data = self.get_spectral_function_extra_data(source, datacube, mask=mask)
        spectra = self._eval_flat_spectra(
            channel_edges,
            vmids[:, np.newaxis].astype(self.spec_dtype),
            extra_data,
            channel_intervals=channel_intervals,
            ncpu=ncpu,
        )
        # scale in place, keep memory usage minimal:
        A = A.astype(self.spec_dtype)
        MHI_to_Jy_inplace(A)
        channel_widths = channel_widths.astype(self.spec_dtype)
        spectra.scale(
            A.value,
            channel_divisors=channel_widths.value,
            compiled=self._numba_enabled,
            ncpu=ncpu,
        )
        values = U.Quantity(
            spectra.values.view(np.ndarray), A.unit / channel_widths.unit, copy=False
        )
        return spectra._replace(values=values)

    @abstractmethod
    @U.quantity_input
    def half_width(self, source: SPHSource) -> U.Quantity[U.km / U.s]:
        """
        Abstract method; get the half-width of the spectrum, globally or per-particle.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source object will be provided to allow access to particle
            properties.
        """
        pass  # pragma: no cover

    @abstractmethod
    @U.quantity_input
    def spectral_function(
        self,
        a: U.Quantity[U.km / U.s],
        b: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict | None = None,
        ncpu: int = 1,
    ) -> U.dimensionless_unscaled:
        """
        Abstract method; implementation of the spectral model.

        Should calculate the flux in each spectral channel, calculation should
        be vectorized (with :mod:`numpy`).

        Parameters
        ----------
        a : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Lower spectral channel edge(s).

        b : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Upper spectral channel edge(s).

        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight.

        extra_data : dict, optional
            ``dict`` containing arrays of extra data for the spectral function
            evaluation.

        ncpu : int
            Number of threads to use in evaluation.

        See Also
        --------
        martini.spectral_models._BaseSpectrum.get_spectral_function_extra_data
        """
        pass  # pragma: no cover

    def get_spectral_function_extra_data(
        self,
        source: SPHSource,
        datacube: DataCube,
        mask: slice | EllipsisType = np.s_[...],
        extra_data: dict[str, U.Quantity] | None = None,
    ) -> dict[str, U.Quantity]:
        """
        Initialize extra data needed by spectral function. Default is no extra data.

        Derived classes should override this function, if needed, to populate the dict
        with any information from the source that is required by the
        :meth:`~martini.spectral_models._BaseSpectrum.spectral_function`,
        then call ``super().get_spectral_function_extra_data`` with the ``extra_data``
        argument set to the dictionary that they loaded. This function then handles
        setting up the array for broadcasting.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object, making particle properties available.

        datacube : ~martini.datacube.DataCube
            :class:`~martini.datacube.DataCube` object defining the observational
            parameters, including spectral channels.

        mask : slice, optional
            Slice defining the subset of particles to operate on.

        extra_data : dict, optional
            ``dict`` containing additional data arrays needed for the spectral function
            evaluation. The dictionary entries should contain scalars or 1D arrays of
            particle properties.

        Returns
        -------
        dict
            The extra data that have been read in and prepared for use.

        See Also
        --------
        martini.spectral_models.GaussianSpectrum.get_spectral_function_extra_data
        """
        if extra_data is None:
            return {}
        return {
            k: (v[mask, np.newaxis] if not v.isscalar else v).astype(self.spec_dtype)
            for k, v in extra_data.items()
        }

    def extra_data_source_fields(self) -> tuple[str, ...]:
        """
        List the source attributes that the extra data of the spectral function need.

        :meth:`~martini.spectral_models._BaseSpectrum.get_spectral_function_extra_data`
        only reads these attributes of the source, so it can be evaluated from any object
        providing them (e.g. particle properties interpolated onto cells). Default is no
        attributes.

        Returns
        -------
        tuple
            The names of the source attributes (e.g. ``"T_g"``).
        """
        return ()


if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _gaussian_numba_kernel(
        a: np.ndarray,
        b: np.ndarray,
        vmids: np.ndarray,
        sigma: np.ndarray,
        spec_dtype: Type[np.number],
    ) -> np.ndarray:
        """
        Fast evaluation for the Gaussian spectral function.

        Parameters
        ----------
        a : np.ndarray
            Lower boundaries of the spectral channels, shape (1, N).

        b : np.ndarray
            Upper boundaries of the spectral channels, shape (1, N).

        vmids : np.ndarray
            Spectral centres of particles, shape (M, 1).

        spec_dtype : Type[np.number]
            The data type for output.

        Returns
        -------
        np.ndarray
            Evaluated spectra, shape (M, N).
        """
        M = vmids.shape[0]
        N = a.shape[1]
        spectrum = np.zeros((M, N), dtype=spec_dtype)
        sqrt_2 = math.sqrt(2.0)
        # one sigma per particle unless a single value is given (also if there are no
        # particles, then there is no single value to read):
        is_row_varying = sigma.ndim == 2 and sigma.shape[0] != 1
        s_global = 0.0 if is_row_varying else float(sigma.flat[0])
        for i in prange(M):
            v = vmids[i, 0]
            s_val = sigma[i, 0] if is_row_varying else s_global
            denom = sqrt_2 * s_val
            for j in range(N):
                val_b = (b[0, j] - v) / denom
                val_a = (a[0, j] - v) / denom
                spectrum[i, j] = (math.erf(val_b) - math.erf(val_a)) * 0.5
        return spectrum

    @njit(parallel=True, cache=True)
    def _gaussian_interval_numba_kernel(
        lower: np.ndarray,
        upper: np.ndarray,
        vmids: np.ndarray,
        sigma: np.ndarray,
        first: np.ndarray,
        count: np.ndarray,
        offset: np.ndarray,
        spec_dtype: Type[np.number],
    ) -> np.ndarray:
        """
        Fast evaluation for the Gaussian spectral function over channel intervals.

        Evaluates the same expression as :func:`_gaussian_numba_kernel`, only in the
        channel interval of each particle.

        Parameters
        ----------
        lower : np.ndarray
            Lower boundaries of the spectral channels, shape (N,).

        upper : np.ndarray
            Upper boundaries of the spectral channels, shape (N,).

        vmids : np.ndarray
            Spectral centres of particles, shape (M,).

        sigma : np.ndarray
            Velocity dispersions, shape (M,), or a single value, shape (1,).

        first : np.ndarray
            The first channel of the channel interval of each particle, shape (M,).

        count : np.ndarray
            The number of channels in the channel interval of each particle, shape (M,).

        offset : np.ndarray
            The start of the spectrum of each particle in the output, shape (M + 1,).

        spec_dtype : Type[np.number]
            The data type for output.

        Returns
        -------
        np.ndarray
            Evaluated spectra, concatenated, shape (offset[-1],).
        """
        M = vmids.shape[0]
        spectra = np.zeros(offset[M], dtype=spec_dtype)
        sqrt_2 = math.sqrt(2.0)
        is_row_varying = sigma.size != 1
        s_global = 0.0 if is_row_varying else float(sigma[0])
        for i in prange(M):
            v = vmids[i]
            s_val = sigma[i] if is_row_varying else s_global
            denom = sqrt_2 * s_val
            n = count[i]
            row = spectra[offset[i] : offset[i] + n]
            row_lower = lower[first[i] : first[i] + n]
            row_upper = upper[first[i] : first[i] + n]
            for k in range(n):
                val_b = (row_upper[k] - v) / denom
                val_a = (row_lower[k] - v) / denom
                row[k] = (math.erf(val_b) - math.erf(val_a)) * 0.5
        return spectra


class GaussianSpectrum(_BaseSpectrum):
    r"""
    Class implementing a Gaussian model for the spectrum of the HI line.

    The line is modelled as a Gaussian of either fixed width, or of width
    scaling with the particle temperature as :math:`\\sqrt{k_B T / m_p}`, centered
    at the particle velocity.

    Parameters
    ----------
    sigma : ~astropy.units.Quantity or str, optional
        :class:`~astropy.units.Quantity`, with dimensions of velocity, or string
        ``"thermal"``.
        Width of the Gaussian modelling the line (constant for all particles),
        or specify ``"thermal"`` for width equal to :math:`\\sqrt{k_B T / m_p}` where
        :math:`k_B` is Boltzmann's constant, :math:`T` is the particle temperature and
        :math:`m_p` is the proton mass (not a mean molecular weight).

    truncate : float or None, optional
        Evaluate the spectrum of each particle only within ``truncate`` standard
        deviations of its centre, it is taken to be zero beyond and is not
        renormalized. This saves time and memory when the bandpass is much wider
        than the line. If ``None``, the spectrum is evaluated in all channels.
        Default: ``5.0``.

    spec_dtype : type, optional
        Data type of the arrays storing spectra of each particle, can be used to manage
        memory usage by adjusting precision.

    See Also
    --------
    martini.spectral_models._BaseSpectrum
    martini.spectral_models.DiracDeltaSpectrum
    """

    @_recorded_init
    def __init__(
        self,
        sigma: str | U.Quantity[U.km / U.s] = 7.0 * U.km * U.s**-1,
        truncate: float | None = 5.0,
        spec_dtype: type = np.float64,
    ) -> None:
        if truncate is not None and not truncate > 0:
            raise ValueError(
                f"GaussianSpectrum 'truncate' must be positive or None, got {truncate}."
            )
        self.sigma_mode = sigma
        self.truncate = truncate
        super().__init__(spec_dtype=spec_dtype)

        return

    def evaluation_interval(
        self,
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
    ) -> tuple[U.Quantity[U.km / U.s], U.Quantity[U.km / U.s]] | None:
        """
        Get the interval within ``truncate`` standard deviations of the line centres.

        Parameters
        ----------
        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function, including ``"sigma"``.

        Returns
        -------
        tuple or None
            The lower and upper bounds of the interval, or ``None`` if ``truncate`` is
            ``None`` (all channels).
        """
        if self.truncate is None:
            return None
        half_width = self.truncate * extra_data["sigma"]
        return vmids - half_width, vmids + half_width

    def _eval_interval_spectra(
        self,
        lower_edges: U.Quantity[U.km / U.s],
        upper_edges: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
        first: np.ndarray,
        count: np.ndarray,
        offset: np.ndarray,
        ncpu: int = 1,
    ) -> U.Quantity[U.dimensionless_unscaled]:
        """
        Evaluate the Gaussian spectral function over the channel interval of each row.

        Uses compiled code if :mod:`numba` is available, see
        :meth:`~martini.spectral_models._BaseSpectrum._eval_interval_spectra` for the
        parameters.

        Parameters
        ----------
        lower_edges : ~astropy.units.Quantity
            Lower edge of each channel, with dimensions of velocity.

        upper_edges : ~astropy.units.Quantity
            Upper edge of each channel, with dimensions of velocity.

        vmids : ~astropy.units.Quantity
            Velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function, including ``"sigma"``.

        first : ~numpy.ndarray
            The first channel of the channel interval of each row.

        count : ~numpy.ndarray
            The number of channels in the channel interval of each row.

        offset : ~numpy.ndarray
            The start of each row in the concatenated spectra.

        ncpu : int, optional
            Number of threads to use in evaluation.

        Returns
        -------
        ~astropy.units.Quantity
            The concatenated spectra of the rows (dimensionless).
        """
        if not self._numba_enabled:
            return super()._eval_interval_spectra(
                lower_edges,
                upper_edges,
                vmids,
                extra_data,
                first,
                count,
                offset,
                ncpu=ncpu,
            )
        with numba_threads(ncpu):
            spectra = _gaussian_interval_numba_kernel(
                np.asarray(lower_edges.to_value(U.km / U.s)),
                np.asarray(upper_edges.to_value(U.km / U.s)),
                np.asarray(vmids.to_value(U.km / U.s)).reshape(-1),
                np.asarray(extra_data["sigma"].to_value(U.km / U.s)).reshape(-1),
                first,
                count,
                offset,
                self.spec_dtype,
            )
        return U.Quantity(spectra, U.dimensionless_unscaled, copy=False)

    @U.quantity_input
    def spectral_function(
        self,
        a: U.Quantity[U.km / U.s],
        b: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity] | None = None,
        ncpu: int = 1,
    ) -> U.dimensionless_unscaled:
        """
        Evaluate a Gaussian integral in a channel.

        Requires sigma to be available from
        :attr:`~martini.spectral_models.GaussianSpectrum.spectral_function_extra_data`.

        Parameters
        ----------
        a : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Lower spectral channel edge(s).

        b : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Upper spectral channel edge(s).

        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight.

        extra_data : dict, optional
            ``dict`` containing arrays of extra data for the spectral function
            evaluation.

        ncpu : int
            Number of threads to use in evaluation.

        Returns
        -------
        ~astropy.units.Quantity
            The evaluated spectral model (dimensionless).
        """
        assert extra_data is not None
        sigma = extra_data["sigma"]

        if self._numba_enabled and a.ndim == 2 and b.ndim == 2 and vmids.ndim == 2:
            a_val = np.asarray(a.to_value(U.km / U.s))
            b_val = np.asarray(b.to_value(U.km / U.s))
            vmids_val = np.asarray(vmids.to_value(U.km / U.s))
            sigma_val = np.asarray(sigma.to_value(U.km / U.s))

            with numba_threads(ncpu):
                raw_spectrum = _gaussian_numba_kernel(
                    a_val, b_val, vmids_val, sigma_val, self.spec_dtype
                )
            return raw_spectrum * U.dimensionless_unscaled

        # work in-place as much as possible to limit memory usage:
        @U.quantity_input
        def term_in_place(
            x: U.Quantity[U.km / U.s],
            vmids: U.Quantity[U.km / U.s],
            sigma: U.Quantity[U.km / U.s],
        ) -> U.dimensionless_unscaled:
            """
            Evaluate partial expression for spectrum, working in-place in memory.

            Parameters
            ----------
            x : ~astropy.units.Quantity
                :class:`~astropy.units.Quantity`, with dimensions of velocity.

            vmids : ~astropy.units.Quantity
                :class:`~astropy.units.Quantity`, with dimensions of velocity.

            sigma : ~astropy.units.Quantity
                :class:`~astropy.units.Quantity`, with dimensions of velocity.

            Returns
            -------
            ~astropy.units.Quantity
                :class:`~astropy.units.Quantity` (dimensionless).
            """
            term = x - vmids  # individually small, broadcast 2D array here
            np.divide(term, np.sqrt(self.spec_dtype(2.0)), out=term)
            np.divide(term, sigma, out=term)
            term <<= U.dimensionless_unscaled
            erf(term, out=term)
            return term

        spectrum = term_in_place(b, vmids, sigma)
        np.subtract(
            spectrum,
            term_in_place(a, vmids, sigma),
            out=spectrum,
        )
        np.multiply(self.spec_dtype(0.5), spectrum, out=spectrum)
        return spectrum

    def get_spectral_function_extra_data(
        self,
        source: SPHSource,
        datacube: DataCube,
        mask: slice | EllipsisType = np.s_[...],
        extra_data: dict[str, U.Quantity] | None = None,
    ) -> dict[str, U.Quantity]:
        """
        Expose particle velocity dispersions.

        Access to these is needed by
        :meth:`~martini.spectral_models.GaussianSpectrum.spectral_function`.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object.

        datacube : ~martini.datacube.DataCube
            :class:`~martini.datacube.DataCube` object.

        mask : slice, optional
            Slice defining the subset of particles to operate on.

        extra_data : dict, optional
            ``dict`` containing arrays of extra data for the spectral function
            evaluation.

        Returns
        -------
        dict
            The extra data that have been read in and prepared for use.
        """
        extra_data = {"sigma": self.half_width(source)}
        return super().get_spectral_function_extra_data(
            source, datacube, mask=mask, extra_data=extra_data
        )

    def extra_data_source_fields(self) -> tuple[str, ...]:
        """
        List the source attributes that the extra data of the spectral function need.

        The particle temperatures (``"T_g"``) are needed for thermal broadening, nothing
        for a constant velocity dispersion.

        Returns
        -------
        tuple
            The names of the source attributes.
        """
        return ("T_g",) if self.sigma_mode == "thermal" else ()

    @U.quantity_input
    def half_width(self, source: SPHSource) -> U.Quantity[U.km / U.s]:
        """
        Get 1D velocity dispersions from particle temperatures, or return constant.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object, making particle properties available.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Velocity dispersion (constant, or per particle).
        """
        if self.sigma_mode == "thermal":
            # 3D velocity dispersion of an ideal gas is sqrt(3 * kB * T / mp)
            # So 1D velocity dispersion is sqrt(kB * T / mp)
            return np.sqrt(C.k_B * source.T_g / C.m_p).to(U.km * U.s**-1)
        else:
            return self.sigma_mode


if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _diracdelta_numba_kernel(
        a: np.ndarray, b: np.ndarray, vmids: np.ndarray, spec_dtype: Type[np.number]
    ) -> np.ndarray:
        """
        Fast evaluation for the Dirac-delta spectral function.

        Parameters
        ----------
        a : np.ndarray
            Lower boundaries of the spectral channels, shape (1, N).

        b : np.ndarray
            Upper boundaries of the spectral channels, shape (1, N).

        vmids : np.ndarray
            Spectral centres of particles, shape (M, 1).

        spec_dtype : Type[np.number]
            The data type for output.

        Returns
        -------
        np.ndarray
            Evaluated spectra, shape (M, N).
        """
        M = vmids.shape[0]
        N = a.shape[1]
        spectra = np.zeros((M, N), dtype=spec_dtype)
        for i in prange(M):
            v = vmids[i, 0]
            for j in range(N):
                t1 = 1.0 if (v - a[0, j]) > 0.0 else 0.0
                t2 = 1.0 if (b[0, j] - v) >= 0.0 else 0.0
                spectra[i, j] = t1 * t2
        return spectra

    @njit(parallel=True, cache=True)
    def _diracdelta_interval_numba_kernel(
        lower: np.ndarray,
        upper: np.ndarray,
        vmids: np.ndarray,
        first: np.ndarray,
        count: np.ndarray,
        offset: np.ndarray,
        spec_dtype: Type[np.number],
    ) -> np.ndarray:
        """
        Fast evaluation for the Dirac-delta spectral function over channel intervals.

        Evaluates the same expression as :func:`_diracdelta_numba_kernel`, only in the
        channel interval of each particle.

        Parameters
        ----------
        lower : np.ndarray
            Lower boundaries of the spectral channels, shape (N,).

        upper : np.ndarray
            Upper boundaries of the spectral channels, shape (N,).

        vmids : np.ndarray
            Spectral centres of particles, shape (M,).

        first : np.ndarray
            The first channel of the channel interval of each particle, shape (M,).

        count : np.ndarray
            The number of channels in the channel interval of each particle, shape (M,).

        offset : np.ndarray
            The start of the spectrum of each particle in the output, shape (M + 1,).

        spec_dtype : Type[np.number]
            The data type for output.

        Returns
        -------
        np.ndarray
            Evaluated spectra, concatenated, shape (offset[-1],).
        """
        M = vmids.shape[0]
        spectra = np.zeros(offset[M], dtype=spec_dtype)
        for i in prange(M):
            v = vmids[i]
            n = count[i]
            row = spectra[offset[i] : offset[i] + n]
            row_lower = lower[first[i] : first[i] + n]
            row_upper = upper[first[i] : first[i] + n]
            for k in range(n):
                t1 = 1.0 if (v - row_lower[k]) > 0.0 else 0.0
                t2 = 1.0 if (row_upper[k] - v) >= 0.0 else 0.0
                row[k] = t1 * t2
        return spectra


class DiracDeltaSpectrum(_BaseSpectrum):
    """
    Class implemeting a Dirac-delta model for the spectrum of the HI line.

    The line is modelled as a Dirac-delta function, centered at the particle
    velocity. Each channel includes its upper (but not its lower) edge in velocity.

    Parameters
    ----------
    spec_dtype : type, optional
        Data type of the arrays storing spectra of each particle, can be used to manage
        memory usage by adjusting precision.
    """

    @_recorded_init
    def __init__(self, spec_dtype: type = np.float64) -> None:
        super().__init__(spec_dtype=spec_dtype)
        return

    def evaluation_interval(
        self,
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
    ) -> tuple[U.Quantity[U.km / U.s], U.Quantity[U.km / U.s]]:
        """
        Get the (zero-width) interval at the line centres.

        The spectrum of each particle is then evaluated in the channel containing its
        velocity only.

        Parameters
        ----------
        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function (unused).

        Returns
        -------
        tuple
            The lower and upper bounds of the interval, both ``vmids``.
        """
        return vmids, vmids

    def _eval_interval_spectra(
        self,
        lower_edges: U.Quantity[U.km / U.s],
        upper_edges: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity],
        first: np.ndarray,
        count: np.ndarray,
        offset: np.ndarray,
        ncpu: int = 1,
    ) -> U.Quantity[U.dimensionless_unscaled]:
        """
        Evaluate the Dirac-delta spectral function over the channel interval of each row.

        Uses compiled code if :mod:`numba` is available, see
        :meth:`~martini.spectral_models._BaseSpectrum._eval_interval_spectra` for the
        parameters.

        Parameters
        ----------
        lower_edges : ~astropy.units.Quantity
            Lower edge of each channel, with dimensions of velocity.

        upper_edges : ~astropy.units.Quantity
            Upper edge of each channel, with dimensions of velocity.

        vmids : ~astropy.units.Quantity
            Velocities along the line of sight, shape ``(N, 1)``.

        extra_data : dict
            The extra data of the spectral function (unused).

        first : ~numpy.ndarray
            The first channel of the channel interval of each row.

        count : ~numpy.ndarray
            The number of channels in the channel interval of each row.

        offset : ~numpy.ndarray
            The start of each row in the concatenated spectra.

        ncpu : int, optional
            Number of threads to use in evaluation.

        Returns
        -------
        ~astropy.units.Quantity
            The concatenated spectra of the rows (dimensionless).
        """
        if not self._numba_enabled:
            return super()._eval_interval_spectra(
                lower_edges,
                upper_edges,
                vmids,
                extra_data,
                first,
                count,
                offset,
                ncpu=ncpu,
            )
        with numba_threads(ncpu):
            spectra = _diracdelta_interval_numba_kernel(
                np.asarray(lower_edges.to_value(U.km / U.s)),
                np.asarray(upper_edges.to_value(U.km / U.s)),
                np.asarray(vmids.to_value(U.km / U.s)).reshape(-1),
                first,
                count,
                offset,
                self.spec_dtype,
            )
        return U.Quantity(spectra, U.dimensionless_unscaled, copy=False)

    @U.quantity_input
    def spectral_function(
        self,
        a: U.Quantity[U.km / U.s],
        b: U.Quantity[U.km / U.s],
        vmids: U.Quantity[U.km / U.s],
        extra_data: dict[str, U.Quantity] | None = None,
        ncpu: int = 1,
    ) -> U.dimensionless_unscaled:
        """
        Evaluate a Dirac-delta function in a channel.

        Parameters
        ----------
        a : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Lower spectral channel edge(s).

        b : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Upper spectral channel edge(s).

        vmids : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Particle velocities along the line of sight.

        extra_data : dict, optional
            ``dict`` containing arrays of extra data for the spectral function
            evaluation.

        ncpu : int
            Number of threads to use in evaluation.

        Returns
        -------
        ~astropy.units.Quantity
            The evaluated spectral model (dimensionless).
        """
        if self._numba_enabled and a.ndim == 2 and b.ndim == 2 and vmids.ndim == 2:
            a_val = np.asarray(a.to_value(U.km / U.s))
            b_val = np.asarray(b.to_value(U.km / U.s))
            vmids_val = np.asarray(vmids.to_value(U.km / U.s))
            with numba_threads(ncpu):
                raw_spectrum = _diracdelta_numba_kernel(
                    a_val, b_val, vmids_val, self.spec_dtype
                )
            return raw_spectrum * U.dimensionless_unscaled

        @U.quantity_input
        def term_in_place(
            x1: U.Quantity[U.km / U.s], x2: U.Quantity[U.km / U.s], at_zero: float
        ) -> U.dimensionless_unscaled:
            """
            Evaluate partial expression for spectrum, working in-place in memory.

            Parameters
            ----------
            x1 : ~astropy.units.Quantity
                :class:`~astropy.units.Quantity`, with dimensions of velocity.

            x2 : ~astropy.units.Quantity
                :class:`~astropy.units.Quantity`, with dimensions of velocity.

            at_zero : float
                The value where ``x1 == x2``.

            Returns
            -------
            ~astropy.units.Quantity
                :class:`~astropy.units.Quantity` (dimensionless).
            """
            term = x1 - x2  # individually small, broadcast 2D array here
            np.heaviside(term, at_zero, out=term)
            term <<= U.dimensionless_unscaled
            return term

        spectrum = term_in_place(vmids, a, 0.0)
        np.multiply(spectrum, term_in_place(b, vmids, 1.0), out=spectrum)
        return spectrum

    @U.quantity_input
    def half_width(self, source: SPHSource) -> U.Quantity[U.km / U.s]:
        """
        Dirac-delta function has 0 width.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Source object, making particle properties available.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
            Velocity dispersion of ``0 * U.km * U.s**-1``.
        """
        return 0 * U.km * U.s**-1
